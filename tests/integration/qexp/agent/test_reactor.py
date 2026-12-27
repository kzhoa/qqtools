"""Integration tests for Wave 2 Card G2-AG06 (``agent/reactor.py``)."""

from __future__ import annotations

import os
import select
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.agent import reactor as reactor_mod
from qqtools.plugins.qexp.agent.dispatch import ClaimProposal, DispatchCoordinator
from qqtools.plugins.qexp.agent.idle_controller import IdleController
from qqtools.plugins.qexp.agent.local_lanes import (
    LocalCommitCompletion,
    LocalCommitLane,
    LocalCommitOp,
    TelemetryWriter,
)
from qqtools.plugins.qexp.agent.local_probes import GpuProbeSnapshot, IdleReadSlot, IdleReadSnapshot
from qqtools.plugins.qexp.agent.progress_mailbox import LiveAttemptRef
from qqtools.plugins.qexp.agent.reactor import LOCAL_CLEANUP_DEFERRAL_SECONDS, AgentReactor, ReactorTickOutcome
from qqtools.plugins.qexp.agent.state import (
    BindingRuntimeState,
    IdleCommitKey,
    LocalCommitKind,
    QuiescenceLane,
    ReactorState,
)
from qqtools.plugins.qexp.agent.sync_adapter import AgentExecutionSyncSink, AgentResponsibilitySink, BindingContext
from qqtools.plugins.qexp.agent.telemetry import AgentReasonCode, FaultStore, TelemetryReader, VerifiedProcessIdentity
from qqtools.plugins.qexp.agent.working_set import WorkingSetManager
from qqtools.plugins.qexp.execution import (
    AttemptSupervisor,
    DetachedRunnerLauncher,
    ProbeVerdict,
    create_or_load_termination_decision,
    mark_termination_shared_committed,
    probe_process_group,
)
from qqtools.plugins.qexp.execution import ports as exec_ports
from qqtools.plugins.qexp.isolation import (
    OPERATION_CONTRACTS,
    AdmitSend,
    AdvanceObligationStepRequestPayload,
    AdvanceObligationStepResponsePayload,
    BindingKey,
    LocalCleanupIntent,
    ObserveScopeStateResponsePayload,
    OperationKind,
    PoolHealthSnapshot,
    PortEvent,
    PortRequest,
    PublishMachineSnapshotResponsePayload,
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
    LaunchClaimant,
    LaunchId,
    MachineName,
    Nonce,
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
    TxId,
    WaitScope,
    WorkBudget,
    WorkBudgetPolicy,
    effective_capabilities,
)
from qqtools.plugins.qexp.machine import (
    AgentLifecycleStore,
    CapacityLedger,
    HandoffFenceSnapshot,
    IdleInstanceId,
    MachineIdentity,
    MachinePaths,
    MarkClaimCommitted,
    MarkLaunchAuthorized,
    MarkLaunchPending,
    MarkLive,
    MarkLocalExited,
    MarkSharedSettled,
    MarkTerminating,
    ProjectBinding,
    ProvisionalReserveRequest,
    RegistrySnapshot,
    WaitingForIdleExit,
)
from qqtools.plugins.qexp.storage import DurableStore, LockHierarchy, canonical_json_digest, os_env

INSTANCE_1 = InstanceId("a1b2c3d4e5f60718293a4b5c6d7e8f90")
HOST_1 = HostId("host-reactor-01")
BOOT_1 = BootId("550e8400-e29b-41d4-a716-446655440000")
MACH_1 = MachineName("node-rx")
DIG_1 = Digest("a" * 64)
DIG_2 = Digest("b" * 64)
NOW_UTC = "2026-12-22T01:00:00Z"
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


def _binding(runtime_id: RuntimeId, idx: int, root: Path, *, enabled: bool = True) -> ProjectBinding:
    pid = ProjectId(f"proj-{idx:03d}")
    shared = str(root / "shared" / pid.value / ".qexp")
    return ProjectBinding(pid, shared, MACH_1, enabled, _gen(idx), runtime_id, str(root / "runtime"))


def _state(
    runtime_id: RuntimeId,
    bindings: Sequence[ProjectBinding],
    *,
    agent_mode: str = "daemon",
    loop_interval_s: float = 5.0,
    rev: int = 1,
    census: bool = True,
) -> ReactorState:
    scope = os_env.current_process_scope()
    self_obs = os_env.observe_process_identity(os.getpid())
    start_ticks = self_obs.stat.start_time_ticks if self_obs.stat is not None else 1
    st = ReactorState(
        runtime_id=runtime_id,
        instance_id=INSTANCE_1,
        startup_sequence=2,
        host_id=HostId(scope.host_id),
        boot_id=BootId(scope.boot_id),
        pid=os.getpid(),
        start_ticks=start_ticks,
        executor_epoch=Epoch(1),
        registry_revision=Revision(rev),
        local_wake_turn=1,
        agent_mode=agent_mode,  # type: ignore[arg-type]
        loop_interval_s=loop_interval_s,
        cold_census_complete=census,
    )
    for b in bindings:
        entry = BindingRuntimeState(b, validated_registry_rev=Revision(rev), local_wake_turn=1)
        st.bindings[entry.binding_key] = entry
    return st


def _mk_runtime(tmp_path: Path) -> tuple[MachinePaths, RuntimeId, CapacityLedger]:
    paths = MachinePaths(tmp_path / "runtime", allow_volatile_for_test=True)
    paths.ensure_layout()
    ident = MachineIdentity(paths).load_or_initialize()
    AgentLifecycleStore(paths).initialize_fresh(
        runtime_id=ident.runtime_id, registry_revision=Revision(0), now_iso=NOW_UTC
    )
    ledger = CapacityLedger(paths, runtime_id=ident.runtime_id, runtime_generation=1)
    ledger.initialize_preemptible_lease_slot(runtime_generation=1, capabilities=LOCAL_CAPS, blocking=True)
    ledger.run_cold_start_census(blocking=True)
    return paths, ident.runtime_id, ledger


def _seed_responsibility(
    ledger: CapacityLedger,
    runtime_id: RuntimeId,
    binding: ProjectBinding,
    acq: AcquisitionId,
    task_id: TaskId,
    attempt_id: AttemptId,
    *,
    transitions: Sequence[Any],
    gpu_ids: tuple[int, ...] = (0,),
) -> None:
    req = ProvisionalReserveRequest(
        project_id=binding.project_id,
        shared_root=Path(binding.shared_root),
        machine_name=MACH_1,
        binding_generation=binding.binding_generation,
        task_id=task_id,
        group_name=None,
        lane="gpu",
        gpu_ids=gpu_ids,
        cpu_slots=None,
        admission_role="primary",
        admitted_as_borrow=False,
        gpu_limit_gpus=None,
        group_worker_set_epoch=None,
        worker_state_epoch=None,
        expected_registry_revision=Revision(1),
        acquisition_id=acq,
    )
    out = ledger.reserve_provisional(req, capabilities=LOCAL_CAPS, blocking=True)
    assert hasattr(out, "record")
    rev = Revision(out.record.rev)
    tx_id = TxId(f"{1:032x}")
    req_id = RequestId(f"{2:032x}")
    gate = ledger.commit_send_gate(
        acq,
        ExpectedRevision(rev),
        capabilities=LOCAL_CAPS,
        tx_id=tx_id,
        epoch=Epoch(1),
        request_id=req_id,
        blocking=True,
    )
    assert hasattr(gate, "record")
    for tr in transitions:
        cur = ledger.get_responsibility(acq)
        assert cur is not None
        res = ledger.apply_transition(acq, ExpectedRevision(Revision(cur.rev)), tr, capabilities=LOCAL_CAPS)
        assert hasattr(res, "record")


class FakePort:
    """Deterministic fake ``ProjectPort`` supporting ``poll()`` and ``poll_interests()``."""

    def __init__(self, epoch: Epoch = Epoch(1), *, free_slots: int = 4) -> None:
        self._epoch = epoch
        self.capacity = free_slots
        self.submitted: list[tuple[PortRequest[Any], AdmitSend | None]] = []
        self.in_flight: dict[BindingKey, PortRequest[Any]] = {}
        self.pending_events: list[PortEvent[Any]] = []
        self.unfinished_work = False
        self.poll_count = 0
        self.fail_on: Callable[[PortRequest[Any]], Exception | None] | None = None
        self._r_fd, self._w_fd = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)

    def signal_readable(self) -> None:
        os.write(self._w_fd, b"\x01")

    def drain_pipe(self) -> None:
        while True:
            try:
                if not os.read(self._r_fd, 4_096):
                    return
            except BlockingIOError:
                return

    def close(self) -> None:
        for fd in (self._r_fd, self._w_fd):
            try:
                os.close(fd)
            except OSError:
                pass

    @property
    def current_epoch(self) -> Epoch:
        return self._epoch

    def poll_interests(self) -> tuple[tuple[int, int], ...]:
        return ((self._r_fd, select.POLLIN),)

    def has_unfinished_work(self) -> bool:
        return self.unfinished_work or bool(self.in_flight) or bool(self.pending_events)

    def in_flight_bindings(self) -> frozenset[BindingKey]:
        return frozenset(self.in_flight)

    def submit(self, request: PortRequest[Any], *, gate_token: AdmitSend | None = None) -> SubmitReceipt:
        validate_port_request(request, contract=OPERATION_CONTRACTS[request.operation_kind])
        if self.fail_on is not None and (err := self.fail_on(request)) is not None:
            raise err
        if OPERATION_CONTRACTS[request.operation_kind].requires_send_gate:
            assert gate_token is not None
            gate_token.consume(request_id=request.request_id, tx_id=request.tx_id, executor_epoch=self._epoch)
        self.submitted.append((request, gate_token))
        self.in_flight[request.binding_key] = request
        return SubmitReceipt(
            request.request_id, request.tx_id, request.operation_kind, request.binding_key, self._epoch, 0, 0.0
        )

    def poll(self, *, now_mono: float | None = None, max_events: int = 64) -> tuple[PortEvent[Any], ...]:
        self.poll_count += 1
        self.drain_pipe()
        out = tuple(self.pending_events[:max_events])
        del self.pending_events[:max_events]
        return out

    def queue_event(
        self, req: PortRequest[Any], *, effect: EffectStatus, payload: Any, reason: ReasonRef | None = None
    ) -> PortEvent[Any]:
        self.in_flight.pop(req.binding_key, None)
        ev = PortEvent(
            req.request_id,
            req.tx_id,
            req.operation_kind,
            req.binding_key,
            self._epoch,
            req.registry_revision,
            AuthorityStatus.CURRENT,
            effect,
            reason,
            payload,
            0,
            1.0,
        )
        self.pending_events.append(ev)
        return ev

    def health_snapshot(self, *, now_mono: float | None = None) -> PoolHealthSnapshot:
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
            buffered_event_count=len(self.pending_events),
            free_slot_count=free,
            envelope="healthy",
            oldest_overdue_mono=None,
            blocking_project_ids=(),
            slot_states=(),
        )


def _wait_for(pred: Callable[[], bool], timeout_s: float = 3.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not pred():
        assert time.monotonic() < deadline, "Timed out waiting for condition"
        time.sleep(0.01)


def _wait_telemetry_seq(paths: MachinePaths, expected_seq: int, runtime_st: ReactorState) -> Any:
    reader = TelemetryReader(paths.root)
    verified = VerifiedProcessIdentity(runtime_st.boot_id, runtime_st.pid, runtime_st.start_ticks)
    snap = None
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        snap = reader.read_snapshot(
            verified_process=verified, expected_instance_id=runtime_st.instance_id, now_mono=10.0
        )
        if (
            snap.telemetry_coverage == "complete"
            and snap.health is not None
            and snap.sample_seq == expected_seq
            and snap.instance is not None
            and snap.instance.get("sample_seq") == expected_seq
        ):
            return snap
        time.sleep(0.01)
    assert snap is not None
    raise AssertionError(f"Telemetry did not converge to seq={expected_seq}: {snap}")


def test_full_six_phase_routing_and_atomic_telemetry(tmp_path: Path) -> None:
    assert LOCAL_CLEANUP_DEFERRAL_SECONDS == 5.0
    assert set(reactor_mod.__all__) == {"LOCAL_CLEANUP_DEFERRAL_SECONDS", "AgentReactor", "ReactorTickOutcome"}

    paths, rid, ledger = _mk_runtime(tmp_path)
    b1 = _binding(rid, 1, tmp_path)
    st = _state(rid, [b1])
    bk1 = b1.runtime_id
    binding_key = BindingKey(bk1, b1.project_id, b1.binding_generation)
    port = FakePort()
    lane = LocalCommitLane(ledger, slow_threshold_s=2.0)
    writer = TelemetryWriter(paths)
    faults = FaultStore()
    ws = WorkingSetManager(state=st)
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, fault_store=faults, machine_name=MACH_1)
    sync_sink = AgentExecutionSyncSink(
        port,
        binding_resolver=lambda pid: BindingContext(binding_key, b1.shared_root, Revision(1), True),
    )
    resp_sink = AgentResponsibilitySink(
        ledger,
        lane,
        owner_instance_id=st.instance_id,
        executor_epoch=st.executor_epoch,
        registry_revision=Revision(1),
    )
    scope = os_env.current_process_scope()
    idle_ctrl = IdleController(
        paths,
        ledger,
        lane,
        runtime_id=rid,
        instance_id=st.instance_id,
        executor_epoch=st.executor_epoch,
        registry_revision=Revision(1),
        host_id=HostId(scope.host_id),
        boot_id=BootId(scope.boot_id),
        pid_ns=scope.pid_ns_inode,
        pid=st.pid,
        start_ticks=st.start_ticks,
        startup_sequence=st.startup_sequence,
        handoff_check=lambda: HandoffFenceSnapshot(0, 0),
        telemetry_writer=writer,
    )
    # Spy on idle/dispatch/sync/resp routing while still calling real ingest logic.
    idle_seen: list[LocalCommitCompletion] = []
    orig_idle_ingest = idle_ctrl.ingest_completion

    def _spy_idle(c: LocalCommitCompletion) -> bool:
        res = orig_idle_ingest(c)
        if res:
            idle_seen.append(c)
        return res

    idle_ctrl.ingest_completion = _spy_idle  # type: ignore[method-assign]
    dispatch_comp_seen: list[LocalCommitCompletion] = []
    orig_disp_comp = dispatch.ingest_local_completion

    def _spy_disp_comp(c: LocalCommitCompletion, *, now_mono: float | None = None) -> bool:
        res = orig_disp_comp(c, now_mono=now_mono)
        if res:
            dispatch_comp_seen.append(c)
        return res

    dispatch.ingest_local_completion = _spy_disp_comp  # type: ignore[method-assign]
    reactor = AgentReactor(
        st,
        port,
        lane,
        dispatch,
        working_set=ws,
        idle_controller=idle_ctrl,
        execution_sync_sink=sync_sink,
        responsibility_sink=resp_sink,
        telemetry_writer=writer,
        fault_store=faults,
        registry_loader=lambda: RegistrySnapshot(Revision(1), (b1,), {}),
        clock_mono=lambda: 10.0,
        clock_wall=lambda: 1_766_365_200.0,
    )
    try:
        # Verify WaitingForIdleExit auto-wiring to idle_controller.request_preemption.
        assert dispatch._on_preempt is not None
        preempt_calls: list[Any] = []
        orig_preempt = idle_ctrl.request_preemption
        idle_ctrl.request_preemption = lambda r, now_mono=None: (  # type: ignore[method-assign]
            preempt_calls.append(r) or orig_preempt(r, now_mono=now_mono)
        )
        dispatch._on_preempt(WaitingForIdleExit(None, "RUNNING", Revision(1), True, ReasonRef("agent", "train")))
        assert len(preempt_calls) == 1

        # Tick 1 submits snapshot for b1; complete it so the next tick submits renewal.
        tick1 = reactor.run_once(now_mono=10.0, now_wall=1_766_365_200.0)
        assert tick1.sample_seq == 1
        assert tick1.errors == ()
        if port.submitted and port.submitted[-1][0].operation_kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT:
            port.queue_event(
                port.submitted[-1][0],
                effect=EffectStatus.COMMITTED,
                payload=PublishMachineSnapshotResponsePayload(MACH_1, Revision(1), False, NOW_UTC),
            )
            reactor.run_once(now_mono=10.5, now_wall=1_766_365_200.5)
        ren_req = next(
            r for r, _ in port.submitted if r.operation_kind is OperationKind.VALIDATE_AND_RENEW_REGISTRATION
        )
        port.queue_event(
            ren_req,
            effect=EffectStatus.COMMITTED,
            payload=ValidateAndRenewRegistrationResponsePayload(
                "renew", MACH_1, b1.binding_generation, Revision(1), True, NOW_UTC
            ),
        )
        tid = TaskId("000000000001")
        aid = AttemptId(tid, 1)
        sync_ticket = sync_sink.submit_observe_attempt(exec_ports.ObserveAttemptRequest(b1.project_id, tid, aid))
        sync_req = next(r for r, _ in port.submitted if r.request_id == sync_ticket.request_id)
        port.queue_event(sync_req, effect=EffectStatus.COMMITTED, payload={"scope_kind": "attempt"})

        # Seed 3 LocalCommitCompletions: IdleCommitKey, Dispatch RESERVE_PROVISIONAL, RespSink APPLY_TRANSITION.
        acq_disp = AcquisitionId("acq-disp-0001")
        acq_resp = AcquisitionId("acq-resp-0001")
        _seed_responsibility(
            ledger,
            rid,
            b1,
            acq_resp,
            tid,
            aid,
            transitions=[
                MarkClaimCommitted(aid, 1, FencingToken(1), TxId(f"{1:032x}")),
                MarkLaunchAuthorized(LaunchId("launch-1"), True),
            ],
        )
        prop_req = ProvisionalReserveRequest(
            project_id=b1.project_id,
            shared_root=Path(b1.shared_root),
            machine_name=MACH_1,
            binding_generation=b1.binding_generation,
            task_id=tid,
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
            acquisition_id=acq_disp,
        )
        dispatch.queue_claim_proposal(ClaimProposal(binding_key, prop_req, ExpectedRevision(Revision(1)), DIG_1))
        dispatch.run_tick(now_mono=11.0, enable_renewals=False, enable_snapshots=False)
        cur_resp = ledger.get_responsibility(acq_resp)
        assert cur_resp is not None
        resp_sink.submit_transition(
            acq_resp,
            ExpectedRevision(Revision(cur_resp.rev)),
            MarkLaunchPending(
                LaunchClaimant(
                    rid,
                    b1.project_id,
                    b1.binding_generation,
                    acq_resp,
                    aid,
                    FencingToken(1),
                    LaunchId("launch-1"),
                    Nonce("c" * 32),
                    HOST_1,
                    BOOT_1,
                    123,
                    st.pid,
                    st.start_ticks,
                )
            ),
            capabilities=LOCAL_CAPS,
            op_id=OperationId("op-resp-1"),
        )
        idle_key = IdleCommitKey(IdleInstanceId("idle-route-01"))
        lane.submit(
            idle_key,
            None,
            op_id=OperationId("op-idle-1"),
            owner_instance_id=st.instance_id,
            executor_epoch=st.executor_epoch,
            registry_revision=Revision(1),
            binding_key=None,
            op=LocalCommitOp(LocalCommitKind.RELEASE_PREEMPTIBLE_LEASE, lambda _lg: True),
        )
        _wait_for(lambda: lane.in_flight_oldest_age(time.monotonic()) == 0.0)

        prev_seq = st.sample_seq
        tick2 = reactor.run_once(now_mono=12.0, now_wall=1_766_365_202.0)
        assert tick2.sample_seq == prev_seq + 1
        assert tick2.port_events_consumed == 2
        assert tick2.local_completions_consumed == 3
        assert len(idle_seen) == 1 and idle_seen[0].commit_key == idle_key
        assert len(dispatch_comp_seen) == 1 and dispatch_comp_seen[0].commit_key == acq_disp
        assert len(sync_sink.poll_results()) == 1
        assert len(resp_sink.poll_completed_transitions()) == 1
        assert dispatch.renewal_health(binding_key).last_renewed_mono == 12.0  # type: ignore[union-attr]

        snap = _wait_telemetry_seq(paths, tick2.sample_seq, st)
        assert snap.telemetry_coverage == "complete"
        assert snap.sample_seq == snap.instance["sample_seq"] == tick2.sample_seq
    finally:
        reactor.close()
        idle_ctrl.close()
        writer.close()
        lane.stop()
        port.close()


def test_telemetry_replacement_and_section_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from qqtools.plugins.qexp.agent import local_lanes, telemetry

    paths, rid, ledger = _mk_runtime(tmp_path)
    st = _state(rid, [])
    port, lane = FakePort(), LocalCommitLane(ledger)
    writer, faults = TelemetryWriter(paths), FaultStore()
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, fault_store=faults, machine_name=MACH_1)
    reactor = AgentReactor(st, port, lane, dispatch, telemetry_writer=writer, fault_store=faults)
    reader = TelemetryReader(paths.root)
    verified = VerifiedProcessIdentity(st.boot_id, st.pid, st.start_ticks)

    def read():
        return reader.read_snapshot(
            verified_process=verified, expected_runtime_id=rid, expected_instance_id=st.instance_id, now_mono=15.0
        )

    def publish(n):
        return reactor.run_once(now_mono=10.0 + n, now_wall=1_766_365_200.0 + n)

    def flush(n):
        for channel in ("telemetry", "instance"):
            assert writer.flush_channel(channel, n, budget_s=3.0)[1]

    entered, release = threading.Event(), threading.Event()
    replace = local_lanes.atomic_replace_json

    def paused(path, value, **kwargs):
        if path == paths.diagnostics_telemetry_file and value["sample_seq"] == 2:

            def barrier(_):
                entered.set()
                assert release.wait(5)

            kwargs["before_replace"] = barrier
        return replace(path, value, **kwargs)

    monkeypatch.setattr(local_lanes, "atomic_replace_json", paused)
    try:
        publish(1)
        flush(1)
        faults.record(code="test_fault", subject_key="project:x", source_revision=1, observed_at="2026-12-20T14:05:00Z")
        publish(2)
        assert entered.wait(3)
        old = read()
        assert old.telemetry_coverage == "complete" and old.sample_seq == 1
        assert old.health["reactor"]["last_completed_mono"] == 11 and not old.faults["active"]
        release.set()
        flush(2)
        new = read()
        assert new.telemetry_coverage == "complete" and new.sample_seq == 2
        assert new.health["reactor"]["last_completed_mono"] == 12 and new.faults["active"][0]["code"] == "test_fault"
        assert new.summary_health_state != "healthy"
        with monkeypatch.context() as patch:
            patch.setattr(telemetry, "HEALTH_MAX_BYTES", 1)
            assert "phase4_build_health:ValueError" in publish(3).errors
            flush(3)
            partial = read()
            assert partial.telemetry_coverage == "partial" and partial.health is None and partial.faults["active"]
            patch.setattr(faults, "to_payload", lambda: 1 / 0)
            publish(4)
            flush(4)
            empty = read()
            assert empty.sample_seq == 4 and empty.telemetry_coverage == "partial"
            assert empty.faults is empty.health is None
        publish(5)
        flush(5)
        assert read().telemetry_coverage == "complete"
    finally:
        release.set()
        reactor.close()
        writer.close()
        lane.stop()
        port.close()


def test_per_source_exception_isolation(tmp_path: Path) -> None:
    paths, rid, ledger = _mk_runtime(tmp_path)
    b1, b2 = _binding(rid, 1, tmp_path), _binding(rid, 2, tmp_path)
    bk1 = BindingKey(rid, b1.project_id, b1.binding_generation)
    bk2 = BindingKey(rid, b2.project_id, b2.binding_generation)
    st = _state(rid, [b1, b2])
    port = FakePort()
    port.fail_on = lambda req: RuntimeError("b1_boom") if req.binding_key == bk1 else None
    lane = LocalCommitLane(ledger)
    writer = TelemetryWriter(paths)
    writer.publish_coalesced = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("telem_boom"))  # type: ignore[method-assign]
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, machine_name=MACH_1)

    safety_calls = 0

    class _FakeSupervisor:
        @property
        def is_startup_complete(self) -> bool:
            return True

        @property
        def admission_backpressure(self) -> bool:
            return False

        def step_local_safety_path(self, _budget: WorkBudget) -> exec_ports.SafetyStepResult:
            nonlocal safety_calls
            safety_calls += 1
            return exec_ports.SafetyStepResult(probed_count=2, signals_advanced=1)

        def step_sync_and_reconcile(self, _budget: WorkBudget, **_: Any) -> exec_ports.ReconcileStepResult:
            return exec_ports.ReconcileStepResult()

        def quiescence_summary(self, project_id: ProjectId | None = None) -> exec_ports.ExecutionQuiescenceSummary:
            return exec_ports.ExecutionQuiescenceSummary(True, 0, 0, 0, 0, 0, 0)

    reactor = AgentReactor(
        st,
        port,
        lane,
        dispatch,
        supervisor=_FakeSupervisor(),  # type: ignore[arg-type]
        telemetry_writer=writer,
        registry_loader=lambda: (_ for _ in ()).throw(RuntimeError("reg_boom")),
        live_attempts_loader=lambda: (_ for _ in ()).throw(RuntimeError("prog_boom")),
        clock_mono=lambda: 20.0,
        clock_wall=lambda: 1_766_365_210.0,
    )
    try:
        out = reactor.run_once(now_mono=20.0, now_wall=1_766_365_210.0)
        assert safety_calls == 1
        assert out.safety_steps == 3
        assert out.sample_seq == 1
        # Healthy binding bk2 still received port dispatch despite bk1, registry, progress, and telemetry failures.
        assert any(r.binding_key == bk2 for r, _ in port.submitted)
        err_text = " ".join(out.errors)
        for expected in ("phase1_registry", "phase2_live_attempts", "phase4_publish_telemetry", "b1"):
            assert expected in err_text or "port_submit" in err_text
        assert "phase1_registry:RuntimeError" in out.errors
        assert "phase2_live_attempts:RuntimeError" in out.errors
        assert "phase4_publish_telemetry:RuntimeError" in out.errors
        assert "phase4_publish_instance:RuntimeError" in out.errors
    finally:
        reactor.close()
        writer.close()
        lane.stop()
        port.close()


def test_stalled_local_commit_lane_degrades_while_phase0_advances_in_subsecond(tmp_path: Path) -> None:
    paths, rid, ledger = _mk_runtime(tmp_path)
    b1 = _binding(rid, 1, tmp_path)
    bk1 = BindingKey(rid, b1.project_id, b1.binding_generation)
    st = _state(rid, [b1])
    port = FakePort()
    lane = LocalCommitLane(ledger, slow_threshold_s=0.1)
    faults = FaultStore()
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, fault_store=faults, machine_name=MACH_1)
    sync_sink = AgentExecutionSyncSink(
        port, binding_resolver=lambda pid: BindingContext(bk1, b1.shared_root, Revision(1), True)
    )
    resp_sink = AgentResponsibilitySink(
        ledger, lane, owner_instance_id=st.instance_id, executor_epoch=st.executor_epoch, registry_revision=Revision(1)
    )
    locks = LockHierarchy()
    store = DurableStore()
    sup = AttemptSupervisor(
        machine_root=paths.root,
        instance_id=st.instance_id,
        capabilities=LOCAL_CAPS,
        responsibilities=resp_sink,
        sync_sink=sync_sink,
        locks=locks,
        storage=store,
    )

    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    block_release = threading.Event()
    entered_block = threading.Event()
    try:
        obs = os_env.observe_process_identity(child.pid)
        assert obs.state == "present" and obs.stat is not None
        scope = os_env.current_process_scope()
        pi = ProcessIdentity(
            HostId(scope.host_id),
            BootId(scope.boot_id),
            scope.pid_ns_inode,
            child.pid,
            obs.stat.start_time_ticks,
            child.pid,
            obs.stat.start_time_ticks,
        )
        tid = TaskId("000000000002")
        aid = AttemptId(tid, 1)
        acq = AcquisitionId("acq-term-0001")
        dec, _created = create_or_load_termination_decision(
            paths.root,
            project_id=b1.project_id,
            binding_gen=b1.binding_generation,
            acquisition_id=acq,
            task_id=tid,
            attempt_id=aid,
            fencing_token=FencingToken(1),
            cause="cancel_test",
            process_identity=pi,
            grace_seconds=10.0,
            now_utc=NOW_UTC,
            locks=locks,
            storage=store,
        )
        assert dec is not None
        mark_termination_shared_committed(
            paths.root,
            project_id=b1.project_id,
            attempt_id=aid,
            decision_id=dec.decision_id,
            committed_at=NOW_UTC,
            locks=locks,
            storage=store,
        )
        _seed_responsibility(
            ledger,
            rid,
            b1,
            acq,
            tid,
            aid,
            transitions=[
                MarkClaimCommitted(aid, 1, FencingToken(1), TxId(f"{1:032x}")),
                MarkLaunchAuthorized(LaunchId("launch-2"), True),
                MarkLive(pi, NOW_UTC),
                MarkTerminating(dec.decision_id, "cancel_test"),
            ],
        )
        sup.cold_start_census(WorkBudget(WorkBudgetPolicy(64, 128, 500), clock_ns=time.monotonic_ns))

        # Block LocalCommitLane for up to 20s (released cleanly in finally).
        def _stalled_op(_lg: CapacityLedger) -> bool:
            entered_block.set()
            block_release.wait(20.0)
            return True

        assert lane.submit(
            AcquisitionId("acq-stall-01"),
            None,
            op_id=OperationId("op-stall-1"),
            owner_instance_id=st.instance_id,
            executor_epoch=st.executor_epoch,
            registry_revision=Revision(1),
            binding_key=None,
            op=LocalCommitOp(LocalCommitKind.RELEASE_PREEMPTIBLE_LEASE, _stalled_op),
            now_mono=10.0,
        )
        assert entered_block.wait(timeout=2.0)

        # Queue a PortEvent to verify Phase 0 consumes it immediately while lane is blocked.
        obs_req = port.submitted
        assert obs_req == []
        tk = sync_sink.submit_observe_attempt(exec_ports.ObserveAttemptRequest(b1.project_id, tid, aid))
        sent = port.submitted[-1][0]
        port.queue_event(sent, effect=EffectStatus.COMMITTED, payload={"scope_kind": "attempt"})
        assert tk.request_id == sent.request_id

        # Queue a new ClaimProposal to confirm degraded mode suppresses new admission.
        new_prop_req = ProvisionalReserveRequest(
            b1.project_id,
            Path(b1.shared_root),
            MACH_1,
            b1.binding_generation,
            TaskId("000000000003"),
            None,
            "gpu",
            (1,),
            None,
            "primary",
            False,
            None,
            None,
            None,
            Revision(1),
            AcquisitionId("acq-blocked-01"),
        )
        dispatch.queue_claim_proposal(ClaimProposal(bk1, new_prop_req, ExpectedRevision(Revision(1)), DIG_2))

        sync_seen: list[PortEvent[Any]] = []
        orig_sync_ingest = sync_sink.ingest_event

        def _spy_sync(ev: PortEvent[Any]) -> bool:
            ok = orig_sync_ingest(ev)
            if ok:
                sync_seen.append(ev)
            return ok

        sync_sink.ingest_event = _spy_sync  # type: ignore[method-assign]
        mono_base = 12.0 - time.monotonic()
        tick_elapsed: list[float] = []
        tick_count = 0
        reached_three = threading.Event()
        stop_ev = threading.Event()
        last_t = [time.monotonic()]

        def _hook(_now: float) -> None:
            nonlocal tick_count
            now_real = time.monotonic()
            tick_elapsed.append(now_real - last_t[0])
            last_t[0] = now_real
            tick_count += 1
            if tick_count >= 3:
                reached_three.set()

        reactor = AgentReactor(
            st,
            port,
            lane,
            dispatch,
            supervisor=sup,
            execution_sync_sink=sync_sink,
            responsibility_sink=resp_sink,
            fault_store=faults,
            periodic_hooks=(_hook,),
            clock_mono=lambda: mono_base + time.monotonic(),
        )
        try:
            # Sustained multi-tick stall under run_loop(stop_event=...).
            loop_err: list[BaseException] = []

            def _run() -> None:
                try:
                    reactor.run_loop(stop_event=stop_ev)
                except BaseException as exc:  # noqa: BLE001 — surface thread failure.
                    loop_err.append(exc)

            last_t[0] = time.monotonic()
            th = threading.Thread(target=_run, daemon=True)
            th.start()
            assert reached_three.wait(timeout=3.0), f"Only ran {tick_count} ticks under stall"
            _wait_for(lambda: probe_process_group(pi).verdict is ProbeVerdict.ABSENT, timeout_s=3.0)
            # Shutdown MUST respond in < 1s while LocalCommitLane is STILL blocked.
            t_stop = time.monotonic()
            stop_ev.set()
            reactor.wake()
            th.join(timeout=1.5)
            stop_elapsed = time.monotonic() - t_stop
            assert not th.is_alive(), "run_loop failed to stop while LocalCommitLane remained blocked"
            assert stop_elapsed < 1.0, f"Shutdown took {stop_elapsed:.3f}s (expected < 1s)"
            assert not loop_err, f"run_loop raised: {loop_err}"
            assert tick_elapsed[0] < 1.0, f"First stalled Phase 0 tick took {tick_elapsed[0]:.3f}s"
            assert st.admission_degraded.active is True
            assert len(sync_seen) == 1 and sync_seen[0].request_id == sent.request_id
            assert any(f.code == AgentReasonCode.LOCAL_COMMIT_LANE_STALLED.value for f in faults.active)
            assert ledger.get_responsibility(AcquisitionId("acq-blocked-01")) is None

            # Release stalled op and verify degraded state and fault resolve cleanly on next tick.
            block_release.set()
            _wait_for(lambda: lane.in_flight_oldest_age(time.monotonic()) == 0.0, timeout_s=2.0)
            out2 = reactor.run_once(now_mono=13.0, now_wall=1_766_365_221.0)
            assert out2.degraded_admission_active is False
            assert not any(f.code == AgentReasonCode.LOCAL_COMMIT_LANE_STALLED.value for f in faults.active)
        finally:
            stop_ev.set()
            reactor.wake()
            reactor.close()
    finally:
        block_release.set()
        if child.poll() is None:
            child.kill()
        child.wait(timeout=5.0)
        lane.stop()
        port.close()


def test_local_blocker_dedup_deferral_and_ack_before_retire(tmp_path: Path) -> None:
    paths, rid, ledger = _mk_runtime(tmp_path)
    b1 = _binding(rid, 1, tmp_path)
    bk1 = BindingKey(rid, b1.project_id, b1.binding_generation)
    st = _state(rid, [b1])
    port = FakePort()
    lane = LocalCommitLane(ledger)
    sync_sink = AgentExecutionSyncSink(
        port, binding_resolver=lambda pid: BindingContext(bk1, b1.shared_root, Revision(1), True)
    )
    resp_sink = AgentResponsibilitySink(
        ledger, lane, owner_instance_id=st.instance_id, executor_epoch=st.executor_epoch, registry_revision=Revision(1)
    )
    sup = AttemptSupervisor(
        machine_root=paths.root,
        instance_id=st.instance_id,
        capabilities=LOCAL_CAPS,
        responsibilities=resp_sink,
        sync_sink=sync_sink,
        locks=LockHierarchy(),
        storage=DurableStore(),
    )
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, supervisor=sup, machine_name=MACH_1)
    orig_rt = dispatch.run_tick
    dispatch.run_tick = lambda **kw: orig_rt(**{**kw, "enable_renewals": False, "enable_snapshots": False})  # type: ignore[method-assign]
    tid, aid, acq = TaskId("000000000010"), AttemptId(TaskId("000000000010"), 1), AcquisitionId("acq-cln-0010")
    _seed_responsibility(
        ledger,
        rid,
        b1,
        acq,
        tid,
        aid,
        transitions=[
            MarkClaimCommitted(aid, 1, FencingToken(1), TxId(f"{1:032x}")),
            MarkLaunchAuthorized(LaunchId("launch-10"), True),
            MarkLocalExited({"exit_code": 0}, ReasonRef("execution", "exited")),
            MarkSharedSettled("succeeded", "terminal_attempt", "ref-10", DIG_1),
        ],
    )
    sup.cold_start_census(WorkBudget(WorkBudgetPolicy(64, 128, 500), clock_ns=time.monotonic_ns))
    reactor = AgentReactor(
        st, port, lane, dispatch, supervisor=sup, execution_sync_sink=sync_sink, responsibility_sink=resp_sink
    )
    try:
        ob_id = OperationId("ob-cleanup-rx-10")
        ob_req = dispatch._mk_req(
            bk1,
            OperationKind.ADVANCE_OBLIGATION_STEP,
            AdvanceObligationStepRequestPayload(ob_id, "task_cleanup", None, None),
        )
        dispatch.queue_port_request(ob_req)
        reactor.run_once(now_mono=1.0, now_wall=1_766_365_201.0)
        sent_ob = next(r for r, _ in port.submitted if r.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP)
        intent = LocalCleanupIntent(ob_id, tid, Revision(1), MACH_1, (aid,), "terminal_attempt", "ref-10", DIG_1)
        blocker_pl = AdvanceObligationStepResponsePayload(
            ob_id, ProgressScope.LOCAL, WaitScope.LOCAL_BLOCKER, None, True, True, intent
        )
        # Deliver two duplicate LOCAL_BLOCKER events through reactor Phase 0.
        port.queue_event(sent_ob, effect=EffectStatus.COMMITTED, payload=blocker_pl)
        dup_req = dispatch._mk_req(
            bk1,
            OperationKind.ADVANCE_OBLIGATION_STEP,
            AdvanceObligationStepRequestPayload(ob_id, "task_cleanup", None, None),
        )
        dup_ev = port.queue_event(dup_req, effect=EffectStatus.COMMITTED, payload=blocker_pl)
        dispatch._inflight[dup_req.request_id] = type("_M", (), {"req": dup_req, "ack_key": None})()  # type: ignore[assignment]
        assert dup_ev.request_id == dup_req.request_id

        o_blk = reactor.run_once(now_mono=2.0, now_wall=1_766_365_202.0)
        assert o_blk.errors == ()
        assert len(st.pending_local_cleanups) == 1
        assert dispatch.is_obligation_deferred(ob_id, binding_key=bk1, now_mono=6.9)
        assert not dispatch.is_obligation_deferred(ob_id, binding_key=bk1, now_mono=7.1)
        # P2-4: make binding publication- & scheduler-ready so generic #11 WOULD fire if not deferred!
        from qqtools.plugins.qexp.agent.dispatch import RegistrationRenewalHealth

        e1 = st.bindings[bk1]
        e1.snapshot_instance_id = st.instance_id
        e1.scope_vector_digest = DIG_1
        reactor._working_set.mark_lane_state(
            b1.project_id, QuiescenceLane.SCHEDULER, "quiescent", scope_vector_digest=DIG_1, now_mono=2.0
        )
        dispatch._rhealth[bk1] = RegistrationRenewalHealth(bk1, status="renewed", last_renewed_mono=2.0)

        # P1-3: generic ADVANCE_OBLIGATION_STEP(obligation_id=None) suppressed during 5s deferral.
        # Isolate cleanup dispatch from periodic scope probes the fake port does not answer.
        reactor._obs_backoff_until[bk1] = float("inf")
        reactor.run_once(now_mono=3.0, now_wall=1_766_365_203.0)
        assert not any(
            r.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP and r.payload.obligation_id is None
            for r, _ in port.submitted
        )

        # Let the asynchronous writer finish before the test reads the same ledger.
        # Polling the ledger concurrently can force the nonblocking writer to yield.
        poller = select.poll()
        poller.register(lane.wake_fd(), select.POLLIN)

        def wait_for_commit(deadline: float) -> None:
            if lane.pending_count():
                assert poller.poll(max(0, int((deadline - time.monotonic()) * 1000))), "commit lane did not wake"

        now_t = 3.0
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            wait_for_commit(deadline)
            cur = ledger.get_responsibility(acq)
            if cur is not None and cur.state.value == "CLEANUP_RECEIPT_ISSUED":
                break
            now_t += 5.1
            reactor.run_once(now_mono=now_t, now_wall=1_766_365_200.0 + now_t)
        cur_after_receipt = ledger.get_responsibility(acq)
        assert cur_after_receipt is not None and cur_after_receipt.state.value == "CLEANUP_RECEIPT_ISSUED"

        # Next tick past deferral emits pinned #11 ack (NO retire yet!).
        now_t += 5.1
        reactor.run_once(now_mono=now_t, now_wall=1_766_365_200.0 + now_t)
        ack_reqs = [
            r
            for r, _ in port.submitted
            if r.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP and r.payload.completed_local_cleanup_acks
        ]
        assert len(ack_reqs) == 1
        assert ack_reqs[0].payload.obligation_id == ob_id
        # Responsibility MUST remain persisted until #11 ack COMMITTED arrives!
        assert ledger.get_responsibility(acq) is not None

        # Deliver #11 COMMITTED and drive retirement through reactor ticks (tolerating BusyLockYield).
        port.queue_event(
            ack_reqs[0],
            effect=EffectStatus.COMMITTED,
            payload=AdvanceObligationStepResponsePayload(
                ob_id, ProgressScope.LOCAL, WaitScope.NONE, None, False, False
            ),
        )
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and (ledger.get_responsibility(acq) is not None or st.pending_local_cleanups):
            now_t += 5.1
            reactor.run_once(now_mono=now_t, now_wall=1_766_365_200.0 + now_t)
            wait_for_commit(deadline)
        assert ledger.get_responsibility(acq) is None
        assert not st.pending_local_cleanups

        # Once cleanup & deferral clear, generic #11 IS emitted when outbox_tail_confirmed=False (non-vacuous proof!).
        e1.outbox_tail_confirmed = False
        port.in_flight.clear()
        port.submitted.clear()
        now_t += 5.1
        reactor.run_once(now_mono=now_t, now_wall=1_766_365_200.0 + now_t)
        assert any(
            r.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP and r.payload.obligation_id is None
            for r, _ in port.submitted
        )
    finally:
        reactor.close()
        lane.stop()
        port.close()


def test_event_driven_poll_multiplexing_wakes_immediately(tmp_path: Path) -> None:
    paths, rid, ledger = _mk_runtime(tmp_path)
    b1 = _binding(rid, 1, tmp_path)
    st = _state(rid, [b1], loop_interval_s=5.0)
    port = FakePort()
    lane = LocalCommitLane(ledger)
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, machine_name=MACH_1)

    idle_r, idle_w = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)

    class _FakeIdlePoll:
        def poll_fds(self) -> tuple[tuple[int, int], ...]:
            return ((idle_r, select.POLLIN),)

        def has_active_lease(self) -> bool:
            return False

        def ingest_completion(self, _comp: LocalCommitCompletion) -> bool:
            return False

        def request_preemption(self, _reason: Any, *, now_mono: float | None = None) -> None:
            return None

        def state(self) -> Any:
            return None

        def tick(self, **_: Any) -> Any:
            return None

    reactor = AgentReactor(
        st,
        port,
        lane,
        dispatch,
        idle_controller=_FakeIdlePoll(),  # type: ignore[arg-type]
    )
    try:
        for source_name, trigger in (
            ("self_pipe", reactor.wake),
            ("port_interest", port.signal_readable),
            ("idle_fd", lambda: os.write(idle_w, b"\x01")),
        ):
            timer = threading.Timer(0.05, trigger)
            t0 = time.monotonic()
            timer.start()
            events = reactor._poll_wait(5.0)
            elapsed = time.monotonic() - t0
            timer.join(timeout=1.0)
            assert events, f"{source_name} failed to wake select.poll()"
            assert elapsed < 0.5, f"{source_name} took {elapsed:.3f}s (expected << 500ms)"
            if source_name == "port_interest":
                port.drain_pipe()
            elif source_name == "idle_fd":
                os.read(idle_r, 4_096)
    finally:
        reactor.close()
        lane.stop()
        port.close()
        for fd in (idle_r, idle_w):
            os.close(fd)

    # P2-11: custom cleanup_deferral_seconds bounds pending cleanup poll timeout.
    st_cd = _state(rid, [b1], loop_interval_s=5.0)
    from qqtools.plugins.qexp.agent.state import LocalCleanupKey, PendingLocalCleanup

    bk1 = BindingKey(rid, b1.project_id, b1.binding_generation)
    ob = OperationId("ob-cd-1")
    tid = TaskId("000000000099")
    ck = LocalCleanupKey(bk1, ob, tid, Revision(1))
    ci = LocalCleanupIntent(ob, tid, Revision(1), MACH_1, (AttemptId(tid, 1),), "terminal_attempt", "ref-99", DIG_1)
    st_cd.pending_local_cleanups[ck] = PendingLocalCleanup(ck, ci, stage="pending_local", defer_until_mono=100.0)
    port_cd = FakePort()
    lane_cd = LocalCommitLane(ledger)
    disp_cd = DispatchCoordinator(st_cd, port_cd, lane_cd, ledger=ledger, machine_name=MACH_1)
    r_cd = AgentReactor(st_cd, port_cd, lane_cd, disp_cd, cleanup_deferral_seconds=0.15)
    try:
        assert r_cd._compute_next_timeout_s(10.0) <= 0.15 + 1e-6
        assert r_cd._cleanup_deferral_s == disp_cd._defer_s == 0.15
    finally:
        r_cd.close()
    r_cd_def = AgentReactor(st_cd, port_cd, lane_cd, disp_cd)
    try:
        assert r_cd_def._cleanup_deferral_s == disp_cd._defer_s == 0.15
    finally:
        r_cd_def.close()
        lane_cd.stop()
        port_cd.close()


class _EmptySupervisor:
    @property
    def is_startup_complete(self) -> bool:
        return True

    @property
    def admission_backpressure(self) -> bool:
        return False

    def step_local_safety_path(self, _budget: WorkBudget) -> exec_ports.SafetyStepResult:
        return exec_ports.SafetyStepResult()

    def step_sync_and_reconcile(self, _budget: WorkBudget, **_: Any) -> exec_ports.ReconcileStepResult:
        return exec_ports.ReconcileStepResult()

    def quiescence_summary(self, project_id: ProjectId | None = None) -> exec_ports.ExecutionQuiescenceSummary:
        return exec_ports.ExecutionQuiescenceSummary(True, 0, 0, 0, 0, 0, 0)


def _complete_normal_quiescence(
    reactor: AgentReactor,
    port: FakePort,
    b1: ProjectBinding,
    *,
    start_t: float = 10.0,
) -> None:
    """Drive autonomous snapshot -> renewal -> scope_fence -> obligation tail progression."""
    seen_snap = sum(1 for r, _ in port.submitted if r.operation_kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT)
    seen_ren = sum(1 for r, _ in port.submitted if r.operation_kind is OperationKind.VALIDATE_AND_RENEW_REGISTRATION)
    seen_obs = sum(1 for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE)
    seen_adv = sum(1 for r, _ in port.submitted if r.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP)

    reactor.run_once(now_mono=start_t, now_wall=1_766_365_200.0 + start_t)
    snaps = [r for r, _ in port.submitted if r.operation_kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT]
    assert len(snaps) == seen_snap + 1
    port.queue_event(
        snaps[-1],
        effect=EffectStatus.COMMITTED,
        payload=PublishMachineSnapshotResponsePayload(MACH_1, Revision(1), False, NOW_UTC),
    )

    reactor.run_once(now_mono=start_t + 0.5, now_wall=1_766_365_200.5 + start_t)
    rens = [r for r, _ in port.submitted if r.operation_kind is OperationKind.VALIDATE_AND_RENEW_REGISTRATION]
    assert len(rens) == seen_ren + 1
    port.queue_event(
        rens[-1],
        effect=EffectStatus.COMMITTED,
        payload=ValidateAndRenewRegistrationResponsePayload(
            "renew", MACH_1, b1.binding_generation, Revision(1), True, NOW_UTC
        ),
    )

    reactor.run_once(now_mono=start_t + 1.0, now_wall=1_766_365_201.0 + start_t)
    obs_reqs = [r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE]
    assert len(obs_reqs) == seen_obs + 1
    assert obs_reqs[-1].payload.scope_kind == "scope_fence"
    port.queue_event(
        obs_reqs[-1],
        effect=EffectStatus.COMMITTED,
        payload=ObserveScopeStateResponsePayload(
            scope_kind="scope_fence",
            verdict=ProofVerdict.VERIFIED,
            scope_vector_digest=DIG_1,
            quiescent=True,
            outbox_revision=1,
        ),
    )

    reactor.run_once(now_mono=start_t + 1.5, now_wall=1_766_365_201.5 + start_t)
    adv_reqs = [r for r, _ in port.submitted if r.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP]
    assert len(adv_reqs) == seen_adv + 1
    assert adv_reqs[-1].payload.obligation_id is None
    assert adv_reqs[-1].payload.draining_only is False
    port.queue_event(
        adv_reqs[-1],
        effect=EffectStatus.COMMITTED,
        payload=AdvanceObligationStepResponsePayload(
            None, ProgressScope.LOCAL, WaitScope.NONE, None, False, False, outbox_revision=1
        ),
    )


def test_phase5_idle_exit_proof_abort_and_commit(tmp_path: Path) -> None:
    paths, rid, ledger = _mk_runtime(tmp_path)
    b1 = _binding(rid, 1, tmp_path)
    bk1 = BindingKey(rid, b1.project_id, b1.binding_generation)
    st = _state(rid, [], agent_mode="on_demand", loop_interval_s=5.0, census=True)
    port = FakePort()
    lane = LocalCommitLane(ledger)
    ws = WorkingSetManager(state=st)
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, machine_name=MACH_1)
    launcher = DetachedRunnerLauncher()

    exit_decisions = [False, False, True]
    calls: list[Any] = []
    now_box = [10.0]

    def _on_exit(proof: Any) -> bool:
        calls.append(proof)
        return exit_decisions.pop(0)

    reactor = AgentReactor(
        st,
        port,
        lane,
        dispatch,
        working_set=ws,
        supervisor=_EmptySupervisor(),  # type: ignore[arg-type]
        launcher=launcher,
        registry_loader=lambda: RegistrySnapshot(Revision(1), (b1,), {}),
        on_idle_exit=_on_exit,
        clock_mono=lambda: now_box[0],
        clock_wall=lambda: 1_766_365_200.0 + now_box[0],
    )
    try:
        # Autonomous progression: snapshot -> renewal -> scope_fence -> obligation tail -> dormant.
        _complete_normal_quiescence(reactor, port, b1, start_t=10.0)
        assert st.has_consumed_binding is True
        o1 = reactor.run_once(now_mono=12.0, now_wall=1_766_365_212.0)
        assert o1.errors == ()
        entry = st.bindings[bk1]
        assert entry.initially_reconciled is True
        assert entry.residency == "dormant"
        assert all(entry.lane_states[lk].state == "quiescent" for lk in QuiescenceLane)
        assert o1.idle_exit_proof is not None and o1.idle_exit_proof.can_exit is True
        assert o1.idle_exit_committed is False and calls == []

        # Background snapshot/renewal suppressed once all bindings are dormant in on_demand mode.
        assert not port.in_flight

        # Tick completes stability window, callback returns False -> aborts back to ACTIVE.
        o2 = reactor.run_once(now_mono=17.0, now_wall=1_766_365_217.0)
        assert len(calls) == 1 and o2.idle_exit_committed is False
        assert st.idle_since_mono is None and reactor.idle_exit_committed is False

        # P2-6: busy dormant binding MUST NOT consume cold-probe timestamp or cursor.
        dummy_obs = next(r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE)
        port.in_flight[bk1] = dummy_obs
        before_cold_ts = entry.last_cold_probe_mono
        before_cold_n = ws.cold_probe_count
        reactor.run_once(now_mono=73.0, now_wall=1_766_365_273.0)
        assert entry.last_cold_probe_mono == before_cold_ts
        assert ws.cold_probe_count == before_cold_n
        port.in_flight.pop(bk1, None)

        # Cold probe fires after ON_DEMAND_COLD_RESCAN_SECONDS (60s) once binding is no longer busy.
        obs_before = sum(1 for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE)
        o_cold = reactor.run_once(now_mono=73.5, now_wall=1_766_365_273.5)
        obs_after = [r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE]
        assert len(obs_after) == obs_before + 1
        assert entry.last_cold_probe_mono == 73.5
        cold_req = obs_after[-1]
        assert cold_req.payload.scope_kind == "scope_fence"
        port.queue_event(
            cold_req,
            effect=EffectStatus.COMMITTED,
            payload=ObserveScopeStateResponsePayload(
                scope_kind="scope_fence",
                verdict=ProofVerdict.VERIFIED,
                scope_vector_digest=DIG_1,
                quiescent=True,
                outbox_revision=1,
            ),
        )
        # While cold probe is in flight, exit is blocked; after reply, window restarts and commits exit.
        assert o_cold.idle_exit_proof is not None and o_cold.idle_exit_proof.can_exit is False
        now_box[0] = 74.0
        o3 = reactor.run_once(now_mono=74.0)
        assert o3.idle_exit_proof is not None and o3.idle_exit_proof.can_exit is True
        now_box[0] = 79.0
        o4 = reactor.run_once(now_mono=79.0)
        assert len(calls) == 2 and o4.idle_exit_committed is False
        now_box[0] = 80.0
        reactor.run_once(now_mono=80.0)
        now_box[0] = 85.0
        final = reactor.run_loop(max_ticks=3)
        assert final is not None and final.idle_exit_committed is True
        assert reactor.idle_exit_committed is True and len(calls) == 3

        # Active idle_controller lease blocks exit even when all other conditions pass.
        st2 = _state(rid, [], agent_mode="on_demand", loop_interval_s=5.0, census=True)
        ws2 = WorkingSetManager(state=st2)
        port2 = FakePort()
        d2 = DispatchCoordinator(st2, port2, lane, ledger=ledger, machine_name=MACH_1)

        class _ActiveLeaseIdle:
            def poll_fds(self) -> tuple[tuple[int, int], ...]:
                return ()

            def has_active_lease(self) -> bool:
                return True

            def ingest_completion(self, _comp: LocalCommitCompletion) -> bool:
                return False

            def request_preemption(self, _reason: Any, *, now_mono: float | None = None) -> None:
                return None

            def state(self) -> Any:
                return None

            def tick(self, **_: Any) -> Any:
                return None

        r2 = AgentReactor(
            st2,
            port2,
            lane,
            d2,
            working_set=ws2,
            supervisor=_EmptySupervisor(),  # type: ignore[arg-type]
            launcher=launcher,
            idle_controller=_ActiveLeaseIdle(),  # type: ignore[arg-type]
            registry_loader=lambda: RegistrySnapshot(Revision(1), (b1,), {}),
            on_idle_exit=lambda _p: pytest.fail("must not exit"),
        )
        try:
            _complete_normal_quiescence(r2, port2, b1, start_t=10.0)
            ob = r2.run_once(now_mono=12.0, now_wall=1_766_365_212.0)
            assert ob.idle_exit_proof is not None and ob.idle_exit_proof.can_exit is False
            assert "idle_controller_active_lease" in ob.idle_exit_proof.blocking_reasons
            assert "preemptible_lease_invalid" in ob.idle_exit_proof.blocking_reasons
        finally:
            r2.close()
            port2.close()
    finally:
        reactor.close()
        launcher.close()
        lane.stop()
        port.close()


def test_wake_turn_invalidation_clears_stale_proof_inputs_until_reobserved(tmp_path: Path) -> None:
    paths, rid, ledger = _mk_runtime(tmp_path)
    b1 = _binding(rid, 1, tmp_path)
    bk1 = BindingKey(rid, b1.project_id, b1.binding_generation)
    st = _state(rid, [], agent_mode="on_demand", loop_interval_s=5.0, census=True)
    port = FakePort()
    lane = LocalCommitLane(ledger)
    ws = WorkingSetManager(state=st)
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, machine_name=MACH_1)
    launcher = DetachedRunnerLauncher()
    wake_box = [1]
    reactor = AgentReactor(
        st,
        port,
        lane,
        dispatch,
        working_set=ws,
        supervisor=_EmptySupervisor(),  # type: ignore[arg-type]
        launcher=launcher,
        registry_loader=lambda: RegistrySnapshot(Revision(1), (b1,), {}),
        wake_turn_loader=lambda: wake_box[0],
    )
    try:
        _complete_normal_quiescence(reactor, port, b1, start_t=10.0)
        o_dorm = reactor.run_once(now_mono=12.0, now_wall=1_766_365_212.0)
        assert st.bindings[bk1].residency == "dormant"
        assert o_dorm.idle_exit_proof is not None and o_dorm.idle_exit_proof.can_exit is True

        # P2-3: verify failed port.submit() prunes _req_turns entry immediately (zero leak).
        from qqtools.plugins.qexp.isolation import ObserveScopeStateRequestPayload

        fail_req = dispatch._mk_req(
            bk1, OperationKind.OBSERVE_SCOPE_STATE, ObserveScopeStateRequestPayload("scope_fence")
        )
        port.fail_on = lambda r: RuntimeError("injected_submit_fail") if r.request_id == fail_req.request_id else None
        dispatch.queue_port_request(fail_req)
        o_fail = reactor.run_once(now_mono=12.5, now_wall=1_766_365_212.5)
        port.fail_on = None
        assert any("port_submit:ObserveScopeState:" in err for err in o_fail.errors)
        assert fail_req.request_id not in reactor._req_turns

        # Queue a lane-bound primary demand observation under turn 1
        # and leave it in flight across the wake increment.
        ext_pd_req = dispatch._mk_req(
            bk1,
            OperationKind.OBSERVE_SCOPE_STATE,
            ObserveScopeStateRequestPayload("primary_demand", scope_keys=("gpu",)),
        )
        reactor._obs_req_lanes[ext_pd_req.request_id] = "gpu"
        dispatch.queue_port_request(ext_pd_req)
        reactor.run_once(now_mono=73.0, now_wall=1_766_365_273.0)
        assert ext_pd_req.request_id in reactor._req_turns
        assert reactor._req_turns[ext_pd_req.request_id] == (Revision(1), 1)
        late_obs_req = [r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE][-1]
        assert late_obs_req.request_id == ext_pd_req.request_id

        # Advance wake turn to 2 -> stale proof inputs cleared, cannot re-enter dormancy in the same tick.
        wake_box[0] = 2
        o_wake = reactor.run_once(now_mono=73.5, now_wall=1_766_365_273.5)
        e = st.bindings[bk1]
        assert e.residency == "resident"
        assert e.scope_vector_digest is None
        assert e.outbox_tail_confirmed is False
        assert e.pending_obligations_blocking_idle is True
        assert e.primary_emptiness_proof is None
        assert e.initially_reconciled is False
        assert e.lane_states[QuiescenceLane.SCHEDULER].state == "unknown"
        assert e.lane_states[QuiescenceLane.AUTHORITY].state == "unknown"
        assert e.lane_states[QuiescenceLane.OBLIGATIONS].state == "unknown"
        assert o_wake.idle_exit_proof is not None and o_wake.idle_exit_proof.can_exit is False

        # P1-2: late pre-wake CURRENT OBSERVE_SCOPE_STATE response MUST be discarded!
        port.queue_event(
            late_obs_req,
            effect=EffectStatus.COMMITTED,
            payload=ObserveScopeStateResponsePayload(
                scope_kind="primary_demand",
                verdict=ProofVerdict.VERIFIED,
                scope_vector_digest=DIG_1,
                has_demand=False,
                quiescent=True,
            ),
        )
        o_late_obs = reactor.run_once(now_mono=74.0, now_wall=1_766_365_274.0)
        assert e.scope_vector_digest is None
        assert e.primary_emptiness_proof is None
        assert e.residency == "resident"
        assert o_late_obs.idle_exit_proof is not None and o_late_obs.idle_exit_proof.can_exit is False

        # Snapshot/renewal are due after the 60s cold-probe gap; complete them so turn=2 proof ops run.
        snap_t2 = [r for r, _ in port.submitted if r.operation_kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT][-1]
        port.queue_event(
            snap_t2,
            effect=EffectStatus.COMMITTED,
            payload=PublishMachineSnapshotResponsePayload(MACH_1, Revision(1), False, NOW_UTC),
        )
        reactor.run_once(now_mono=74.2, now_wall=1_766_365_274.2)
        ren_t2 = [r for r, _ in port.submitted if r.operation_kind is OperationKind.VALIDATE_AND_RENEW_REGISTRATION][-1]
        port.queue_event(
            ren_t2,
            effect=EffectStatus.COMMITTED,
            payload=ValidateAndRenewRegistrationResponsePayload(
                "renew", MACH_1, b1.binding_generation, Revision(1), True, NOW_UTC
            ),
        )
        reactor.run_once(now_mono=74.4, now_wall=1_766_365_274.4)

        # Respond to fresh turn=2 OBSERVE_SCOPE_STATE so reactor submits a turn=2 ADVANCE_OBLIGATION_STEP.
        obs_t2 = [r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE][-1]
        assert obs_t2.request_id != late_obs_req.request_id
        port.queue_event(
            obs_t2,
            effect=EffectStatus.COMMITTED,
            payload=ObserveScopeStateResponsePayload(
                scope_kind="scope_fence",
                verdict=ProofVerdict.VERIFIED,
                scope_vector_digest=DIG_1,
                quiescent=True,
                outbox_revision=1,
            ),
        )
        adv_before = sum(1 for r, _ in port.submitted if r.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP)
        reactor.run_once(now_mono=74.6, now_wall=1_766_365_274.6)
        adv_after = [r for r, _ in port.submitted if r.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP]
        assert len(adv_after) == adv_before + 1
        late_adv_req = adv_after[-1]

        # Bump wake turn to 3 while turn=2 ADVANCE_OBLIGATION_STEP is still in flight, then deliver it late.
        wake_box[0] = 3
        reactor.run_once(now_mono=75.0, now_wall=1_766_365_275.0)
        port.queue_event(
            late_adv_req,
            effect=EffectStatus.COMMITTED,
            payload=AdvanceObligationStepResponsePayload(
                None, ProgressScope.LOCAL, WaitScope.NONE, None, False, False, outbox_revision=1
            ),
        )
        o_late_adv = reactor.run_once(now_mono=75.5, now_wall=1_766_365_275.5)
        assert e.outbox_tail_confirmed is False
        assert e.pending_obligations_blocking_idle is True
        assert e.residency == "resident"
        assert o_late_adv.idle_exit_proof is not None and o_late_adv.idle_exit_proof.can_exit is False

        # Fresh turn=3 OBSERVE_SCOPE_STATE + ADVANCE_OBLIGATION_STEP cleanly restore dormancy.
        obs_t3 = [r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE][-1]
        assert obs_t3.request_id != obs_t2.request_id
        port.queue_event(
            obs_t3,
            effect=EffectStatus.COMMITTED,
            payload=ObserveScopeStateResponsePayload(
                scope_kind="scope_fence",
                verdict=ProofVerdict.VERIFIED,
                scope_vector_digest=DIG_1,
                quiescent=True,
                outbox_revision=1,
            ),
        )
        reactor.run_once(now_mono=76.0, now_wall=1_766_365_276.0)
        adv_t3 = [r for r, _ in port.submitted if r.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP][-1]
        assert adv_t3.request_id != late_adv_req.request_id
        port.queue_event(
            adv_t3,
            effect=EffectStatus.COMMITTED,
            payload=AdvanceObligationStepResponsePayload(
                None, ProgressScope.LOCAL, WaitScope.NONE, None, False, False, outbox_revision=1
            ),
        )
        o_back = reactor.run_once(now_mono=76.5, now_wall=1_766_365_276.5)
        assert e.residency == "dormant"
        assert o_back.idle_exit_proof is not None and o_back.idle_exit_proof.can_exit is True
    finally:
        reactor.close()
        launcher.close()
        lane.stop()
        port.close()


def test_active_scheduler_binding_reobserves_and_returns_dormant(tmp_path: Path) -> None:
    paths, rid, ledger = _mk_runtime(tmp_path)
    b1 = _binding(rid, 1, tmp_path)
    bk1 = BindingKey(rid, b1.project_id, b1.binding_generation)
    st = _state(rid, [], agent_mode="on_demand", loop_interval_s=5.0, census=True)
    port = FakePort()
    lane = LocalCommitLane(ledger)
    ws = WorkingSetManager(state=st)
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, machine_name=MACH_1)
    launcher = DetachedRunnerLauncher()
    reactor = AgentReactor(
        st,
        port,
        lane,
        dispatch,
        working_set=ws,
        supervisor=_EmptySupervisor(),  # type: ignore[arg-type]
        launcher=launcher,
        registry_loader=lambda: RegistrySnapshot(Revision(1), (b1,), {}),
    )
    try:
        _complete_normal_quiescence(reactor, port, b1, start_t=10.0)
        reactor.run_once(now_mono=12.0, now_wall=1_766_365_212.0)
        e = st.bindings[bk1]
        assert e.residency == "dormant"

        # Establish real latched primary demand (has_demand=True) via OBSERVE_SCOPE_STATE -> wakes binding to resident.
        from qqtools.plugins.qexp.isolation import ObserveScopeStateRequestPayload

        pd_req = dispatch._mk_req(
            bk1,
            OperationKind.OBSERVE_SCOPE_STATE,
            ObserveScopeStateRequestPayload("primary_demand", scope_keys=("gpu",)),
        )
        reactor._obs_req_lanes[pd_req.request_id] = "gpu"
        dispatch.queue_port_request(pd_req)
        reactor.run_once(now_mono=12.4, now_wall=1_766_365_212.4)
        port.queue_event(
            pd_req,
            effect=EffectStatus.COMMITTED,
            payload=ObserveScopeStateResponsePayload(
                scope_kind="primary_demand",
                verdict=ProofVerdict.VERIFIED,
                scope_vector_digest=DIG_1,
                has_demand=True,
                quiescent=False,
                outbox_revision=1,
            ),
        )
        reactor.run_once(now_mono=12.5, now_wall=1_766_365_212.5)
        assert bk1 in reactor._primary_demand
        assert e.residency == "resident"
        obs_before = sum(1 for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE)

        # Once loop_interval_s elapses, complete due snapshot/renewal and verify autonomous re-observation.
        reactor.run_once(now_mono=18.0, now_wall=1_766_365_218.0)
        snap_req = [r for r, _ in port.submitted if r.operation_kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT][-1]
        port.queue_event(
            snap_req,
            effect=EffectStatus.COMMITTED,
            payload=PublishMachineSnapshotResponsePayload(MACH_1, Revision(1), False, NOW_UTC),
        )
        reactor.run_once(now_mono=18.2, now_wall=1_766_365_218.2)
        ren_req = [r for r, _ in port.submitted if r.operation_kind is OperationKind.VALIDATE_AND_RENEW_REGISTRATION][
            -1
        ]
        port.queue_event(
            ren_req,
            effect=EffectStatus.COMMITTED,
            payload=ValidateAndRenewRegistrationResponsePayload(
                "renew", MACH_1, b1.binding_generation, Revision(1), True, NOW_UTC
            ),
        )
        reactor.run_once(now_mono=18.4, now_wall=1_766_365_218.4)
        obs_after = [r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE]
        assert len(obs_after) == obs_before + 1
        assert obs_after[-1].payload.scope_kind == "scope_fence"
        port.queue_event(
            obs_after[-1],
            effect=EffectStatus.COMMITTED,
            payload=ObserveScopeStateResponsePayload(
                scope_kind="scope_fence",
                verdict=ProofVerdict.VERIFIED,
                scope_vector_digest=DIG_1,
                quiescent=True,
                outbox_revision=1,
            ),
        )
        o_ret = reactor.run_once(now_mono=18.6, now_wall=1_766_365_218.6)
        assert bk1 not in reactor._primary_demand
        assert e.lane_states[QuiescenceLane.SCHEDULER].state == "quiescent"
        assert e.residency == "dormant"
        assert o_ret.idle_exit_proof is not None and o_ret.idle_exit_proof.can_exit is True
    finally:
        reactor.close()
        launcher.close()
        lane.stop()
        port.close()


def test_training_signal_demand_and_unknown_gpu_propagation(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.isolation import ObserveScopeStateRequestPayload

    paths, rid, ledger = _mk_runtime(tmp_path)
    b1 = _binding(rid, 1, tmp_path)
    bk1 = BindingKey(rid, b1.project_id, b1.binding_generation)
    st = _state(rid, [b1], agent_mode="daemon", loop_interval_s=5.0, census=True)
    port = FakePort()
    lane = LocalCommitLane(ledger)
    ws = WorkingSetManager(state=st)
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, machine_name=MACH_1)
    seen_signals: list[tuple[dict[str, Any], str]] = []
    orig_sig = ws.compute_training_signal

    def _spy_sig(**kw: Any) -> Any:
        out = orig_sig(**kw)
        seen_signals.append((kw, out.state))
        return out

    ws.compute_training_signal = _spy_sig  # type: ignore[method-assign]
    tick_signals: list[str] = []

    class _SpyIdle:
        def poll_fds(self) -> tuple[tuple[int, int], ...]:
            return ()

        def has_active_lease(self) -> bool:
            return False

        def ingest_completion(self, _comp: LocalCommitCompletion) -> bool:
            return False

        def request_preemption(self, _reason: Any, *, now_mono: float | None = None) -> None:
            return None

        def state(self) -> Any:
            return None

        def tick(self, **kw: Any) -> Any:
            tick_signals.append(kw["training_signal"])
            return None

    launcher = DetachedRunnerLauncher()
    reactor = AgentReactor(
        st,
        port,
        lane,
        dispatch,
        working_set=ws,
        supervisor=_EmptySupervisor(),  # type: ignore[arg-type]
        launcher=launcher,
        idle_controller=_SpyIdle(),  # type: ignore[arg-type]
        clock_mono=lambda: 10.0,
    )
    try:
        # 1. Missing GPU probe and unreconciled binding -> unknown.
        reactor.run_once(now_mono=10.0, now_wall=1_766_365_210.0)
        assert seen_signals[-1][0]["gpu_probe_unknown"] is True
        assert seen_signals[-1][0]["unreconciled_enabled_binding_count"] == 1
        assert seen_signals[-1][1] == "unknown" and tick_signals[-1] == "unknown"

        # 2. Valid GPU probe + primary_demand(has_demand=True) -> initially_reconciled=True, busy.
        st.gpu_probe = GpuProbeSnapshot("available", 10.0, NOW_UTC, (0, 1), (), (), (), "soft", Revision(1))
        obs_req = dispatch._mk_req(
            bk1,
            OperationKind.OBSERVE_SCOPE_STATE,
            ObserveScopeStateRequestPayload("primary_demand", scope_keys=("gpu",)),
        )
        reactor._obs_req_lanes[obs_req.request_id] = "gpu"
        port.queue_event(
            obs_req,
            effect=EffectStatus.COMMITTED,
            payload=ObserveScopeStateResponsePayload(
                scope_kind="primary_demand",
                verdict=ProofVerdict.VERIFIED,
                scope_vector_digest=DIG_1,
                has_demand=True,
                quiescent=False,
                outbox_revision=1,
            ),
        )
        reactor.run_once(now_mono=11.0, now_wall=1_766_365_211.0)
        assert st.bindings[bk1].initially_reconciled is True
        assert seen_signals[-1][0]["unreconciled_enabled_binding_count"] == 0
        assert seen_signals[-1][0]["has_primary_demand"] is True
        assert seen_signals[-1][1] == "busy" and tick_signals[-1] == "busy"

        # 3. primary_demand(has_demand=False, quiescent=True) -> idle mapped to "quiet".
        obs_req2 = dispatch._mk_req(
            bk1,
            OperationKind.OBSERVE_SCOPE_STATE,
            ObserveScopeStateRequestPayload("primary_demand", scope_keys=("gpu",)),
        )
        reactor._obs_req_lanes[obs_req2.request_id] = "gpu"
        port.queue_event(
            obs_req2,
            effect=EffectStatus.COMMITTED,
            payload=ObserveScopeStateResponsePayload(
                scope_kind="primary_demand",
                verdict=ProofVerdict.VERIFIED,
                scope_vector_digest=DIG_1,
                has_demand=False,
                quiescent=True,
            ),
        )
        reactor.run_once(now_mono=12.0, now_wall=1_766_365_212.0)
        assert seen_signals[-1][0]["has_primary_demand"] is False
        assert seen_signals[-1][1] == "idle" and tick_signals[-1] == "quiet"

        # 4. Queued borrow ClaimProposal -> has_active_borrow_demand=True -> busy.
        tid = TaskId("000000000077")
        breq = ProvisionalReserveRequest(
            b1.project_id,
            Path(b1.shared_root),
            MACH_1,
            b1.binding_generation,
            tid,
            None,
            "gpu",
            (0,),
            None,
            "borrow",
            True,
            1,
            None,
            None,
            Revision(1),
            AcquisitionId("acq-bor-0077"),
        )
        dispatch.queue_claim_proposal(ClaimProposal(bk1, breq, ExpectedRevision(Revision(1)), DIG_2))
        reactor.run_once(now_mono=13.0, now_wall=1_766_365_213.0)
        assert seen_signals[-1][0]["has_active_borrow_demand"] is True
        assert seen_signals[-1][1] == "busy" and tick_signals[-1] == "busy"
    finally:
        reactor.close()
        launcher.close()
        lane.stop()
        port.close()


def test_idle_read_slot_active_scheduling_and_fail_closed_exit(tmp_path: Path) -> None:
    paths, rid, ledger = _mk_runtime(tmp_path)
    b1 = _binding(rid, 1, tmp_path)
    st = _state(rid, [], agent_mode="on_demand", loop_interval_s=5.0, census=True)
    port = FakePort()
    lane = LocalCommitLane(ledger)
    ws = WorkingSetManager(state=st)
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, machine_name=MACH_1)
    launcher = DetachedRunnerLauncher()
    ir_slot = IdleReadSlot()
    scope = os_env.current_process_scope()
    # P1-4: real IdleController MUST NOT perform synchronous cold-start lease adoption on reactor thread.
    idle_ctrl = IdleController(
        paths,
        ledger,
        lane,
        runtime_id=rid,
        instance_id=st.instance_id,
        executor_epoch=st.executor_epoch,
        registry_revision=Revision(1),
        host_id=HostId(scope.host_id),
        boot_id=BootId(scope.boot_id),
        pid_ns=scope.pid_ns_inode,
        pid=st.pid,
        start_ticks=st.start_ticks,
        startup_sequence=st.startup_sequence,
        handoff_check=lambda: HandoffFenceSnapshot(0, 0),
    )
    reactor_tid = threading.get_ident()
    cfg_tids: list[int] = []
    obs_tids: list[int] = []
    orig_obs = ledger.observe_preemptible_lease_readonly

    def _spy_obs() -> Any:
        obs_tids.append(threading.get_ident())
        return orig_obs()

    ledger.observe_preemptible_lease_readonly = _spy_obs  # type: ignore[method-assign]
    entered = threading.Event()
    release = threading.Event()

    class _BarrierCfgStore:
        def load_readonly(self) -> Any:
            return None

        def load_idle_job_config_readonly(self) -> Any:
            cfg_tids.append(threading.get_ident())
            entered.set()
            release.wait(timeout=3.0)
            return None

    reactor = AgentReactor(
        st,
        port,
        lane,
        dispatch,
        working_set=ws,
        supervisor=_EmptySupervisor(),  # type: ignore[arg-type]
        launcher=launcher,
        idle_controller=idle_ctrl,
        config_store=_BarrierCfgStore(),  # type: ignore[arg-type]
        idle_read_slot=ir_slot,
        registry_loader=lambda: RegistrySnapshot(Revision(1), (b1,), {}),
    )
    try:
        # P2-8: deterministic barrier keeps IdleReadSlot worker blocked during fail-closed assertions.
        _complete_normal_quiescence(reactor, port, b1, start_t=10.0)
        assert entered.wait(timeout=2.0)
        assert all(tid != reactor_tid for tid in cfg_tids)
        o1 = reactor.run_once(now_mono=12.0, now_wall=1_766_365_212.0)
        assert o1.idle_outcome is None
        assert o1.idle_exit_proof is not None and o1.idle_exit_proof.can_exit is False
        assert o1.idle_exit_proof.no_active_preemptible_lease is False
        assert "preemptible_lease_invalid" in o1.idle_exit_proof.blocking_reasons
        assert reactor_tid not in obs_tids

        # P1-3: overdue worker invalidates a previously cached valid snapshot (never retains stale clear!).
        valid_obs = orig_obs()
        st.idle_read = IdleReadSnapshot(seq=50, observed_mono=10.0, lease_observation=valid_obs)
        o_ov = reactor.run_once(now_mono=12.2, now_wall=1_766_365_212.2)
        assert st.idle_read is not None and st.idle_read.timed_out is True
        assert o_ov.idle_outcome is None
        assert o_ov.idle_exit_proof is not None and o_ov.idle_exit_proof.no_active_preemptible_lease is False
        assert o_ov.idle_exit_proof.can_exit is False
        assert reactor_tid not in obs_tids

        # P2-5: release barrier and loop past any discarded >50ms read until a fresh snapshot lands.
        release.set()
        deadline = time.monotonic() + 2.0
        t_cur = 12.4
        o2: ReactorTickOutcome | None = None
        while time.monotonic() < deadline:
            o2 = reactor.run_once(now_mono=t_cur, now_wall=1_766_365_200.0 + t_cur)
            if st.idle_read is not None and not st.idle_read.timed_out and st.idle_read.lease_observation is not None:
                break
            time.sleep(0.01)
            t_cur += 1.1
        assert o2 is not None and st.idle_read is not None and st.idle_read.timed_out is False
        assert st.idle_read.lease_observation is not None
        assert o2.idle_outcome is not None
        assert o2.idle_exit_proof is not None and o2.idle_exit_proof.no_active_preemptible_lease is True
        assert o2.idle_exit_proof.can_exit is True
        assert obs_tids and all(tid != reactor_tid for tid in obs_tids)
        assert all(tid != reactor_tid for tid in cfg_tids)

        # Stale verified observation fails closed once age exceeds 3 * max(loop_interval_s, 1.0).
        _wait_for(lambda: not ir_slot.is_busy(), timeout_s=2.0)
        ir_slot.drain_latest()
        st.idle_read = IdleReadSnapshot(seq=100, observed_mono=1.0, lease_observation=valid_obs)
        reactor._ir_recv_mono = 1.0
        reactor._last_ir_mono = 100.0
        o4 = reactor.run_once(now_mono=100.0, now_wall=1_766_365_300.0)
        assert o4.idle_exit_proof is not None and o4.idle_exit_proof.no_active_preemptible_lease is False
        assert o4.idle_exit_proof.can_exit is False
    finally:
        release.set()
        reactor.close()
        idle_ctrl.close()
        launcher.close()
        ir_slot.close()
        lane.stop()
        port.close()


def test_census_backpressure_marks_local_capacity_unknown(tmp_path: Path) -> None:
    paths, rid, ledger = _mk_runtime(tmp_path)
    b1 = _binding(rid, 1, tmp_path)
    bk1 = BindingKey(rid, b1.project_id, b1.binding_generation)
    st = _state(rid, [b1], agent_mode="daemon", loop_interval_s=5.0, census=True)
    st.gpu_probe = GpuProbeSnapshot("available", 10.0, NOW_UTC, (0, 1), (), (), (), "soft", Revision(1))
    st.bindings[bk1].scope_vector_digest = DIG_1
    port = FakePort()
    lane = LocalCommitLane(ledger)
    ws = WorkingSetManager(state=st)
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, machine_name=MACH_1)
    launcher = DetachedRunnerLauncher()
    seen_kw: list[dict[str, Any]] = []
    seen_sig: list[str] = []
    orig_sig = ws.compute_training_signal

    def _spy_sig(**kw: Any) -> Any:
        out = orig_sig(**kw)
        seen_kw.append(kw)
        seen_sig.append(out.state)
        return out

    ws.compute_training_signal = _spy_sig  # type: ignore[method-assign]

    class _BackpressureSup(_EmptySupervisor):
        @property
        def admission_backpressure(self) -> bool:
            return True

    class _IdleNoop:
        def poll_fds(self) -> tuple[tuple[int, int], ...]:
            return ()

        def has_active_lease(self) -> bool:
            return False

        def ingest_completion(self, _comp: LocalCommitCompletion) -> bool:
            return False

        def request_preemption(self, _reason: Any, *, now_mono: float | None = None) -> None:
            return None

        def state(self) -> Any:
            return None

        def tick(self, **_: Any) -> Any:
            return None

    reactor = AgentReactor(
        st,
        port,
        lane,
        dispatch,
        working_set=ws,
        supervisor=_BackpressureSup(),  # type: ignore[arg-type]
        launcher=launcher,
        idle_controller=_IdleNoop(),  # type: ignore[arg-type]
    )
    try:
        reactor.run_once(now_mono=10.0, now_wall=1_766_365_210.0)
        assert st.cold_census_complete is True
        assert seen_kw[-1]["local_capacity_unknown"] is True
        assert seen_sig[-1] == "unknown"
    finally:
        reactor.close()
        launcher.close()
        lane.stop()
        port.close()


def test_same_tick_zero_age_local_commit_blocks_phase5_exit(tmp_path: Path) -> None:
    paths, rid, ledger = _mk_runtime(tmp_path)
    b1 = _binding(rid, 1, tmp_path)
    st = _state(rid, [], agent_mode="on_demand", loop_interval_s=5.0, census=True)
    port = FakePort()
    lane = LocalCommitLane(ledger)
    ws = WorkingSetManager(state=st)
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, machine_name=MACH_1)
    launcher = DetachedRunnerLauncher()
    reactor = AgentReactor(
        st,
        port,
        lane,
        dispatch,
        working_set=ws,
        supervisor=_EmptySupervisor(),  # type: ignore[arg-type]
        launcher=launcher,
        registry_loader=lambda: RegistrySnapshot(Revision(1), (b1,), {}),
        on_idle_exit=lambda _p: pytest.fail("must not exit with same-tick local commit in flight"),
    )
    release = threading.Event()
    entered = threading.Event()
    try:
        _complete_normal_quiescence(reactor, port, b1, start_t=10.0)
        assert lane.submit(
            AcquisitionId("acq-zero-age-1"),
            None,
            op_id=OperationId("op-zero-1"),
            owner_instance_id=st.instance_id,
            executor_epoch=st.executor_epoch,
            registry_revision=Revision(1),
            binding_key=None,
            op=LocalCommitOp(
                LocalCommitKind.RELEASE_PREEMPTIBLE_LEASE,
                lambda _lg: (entered.set(), release.wait(5.0))[1],
            ),
            now_mono=12.0,
        )
        assert entered.wait(timeout=2.0)
        assert lane.in_flight_oldest_age(12.0) == 0.0
        out = reactor.run_once(now_mono=12.0, now_wall=1_766_365_212.0)
        assert out.idle_exit_proof is not None
        assert out.idle_exit_proof.no_in_flight_local_commits is False
        assert out.idle_exit_proof.can_exit is False
    finally:
        release.set()
        reactor.close()
        launcher.close()
        lane.stop()
        port.close()


def test_empty_registry_keeps_waiting_for_first_registration(tmp_path: Path) -> None:
    paths, rid, ledger = _mk_runtime(tmp_path)
    st = _state(rid, [], agent_mode="on_demand", loop_interval_s=5.0, census=True)
    port = FakePort()
    lane = LocalCommitLane(ledger)
    writer = TelemetryWriter(paths)
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, machine_name=MACH_1)
    reactor = AgentReactor(
        st,
        port,
        lane,
        dispatch,
        supervisor=_EmptySupervisor(),  # type: ignore[arg-type]
        telemetry_writer=writer,
        registry_loader=lambda: RegistrySnapshot(Revision(1), (), {}),
        on_idle_exit=lambda _p: pytest.fail("must not exit before first enabled binding"),
    )
    try:
        o1 = reactor.run_once(now_mono=10.0, now_wall=1_766_365_210.0)
        o2 = reactor.run_once(now_mono=20.0, now_wall=1_766_365_220.0)
        assert st.has_consumed_binding is False
        assert o1.idle_exit_committed is False and o2.idle_exit_committed is False
        snap = _wait_telemetry_seq(paths, o2.sample_seq, st)
        assert snap.instance["waiting_for_first_registration"] is True
        assert snap.instance["ready"] is False
    finally:
        reactor.close()
        writer.close()
        lane.stop()
        port.close()


def test_phase1_zero_rank40_and_census_deferred_to_phase2(tmp_path: Path) -> None:
    paths, rid, ledger = _mk_runtime(tmp_path)
    b1 = _binding(rid, 1, tmp_path)
    st = _state(rid, [b1], agent_mode="daemon", loop_interval_s=5.0, census=False)
    port = FakePort()
    lane = LocalCommitLane(ledger, slow_threshold_s=0.1)
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, machine_name=MACH_1)
    order: list[str] = []

    class _OrderSup:
        def __init__(self) -> None:
            self.done = False

        @property
        def is_startup_complete(self) -> bool:
            return self.done

        @property
        def admission_backpressure(self) -> bool:
            return False

        def step_local_safety_path(self, _budget: WorkBudget) -> exec_ports.SafetyStepResult:
            order.append("phase0_safety")
            return exec_ports.SafetyStepResult()

        def cold_start_census(self, _budget: WorkBudget) -> Any:
            order.append("phase2_census")
            self.done = True
            return type("_C", (), {"total_records": 0, "backpressure_active": False})()

        def step_sync_and_reconcile(self, _budget: WorkBudget, **_: Any) -> exec_ports.ReconcileStepResult:
            return exec_ports.ReconcileStepResult()

        def quiescence_summary(self, project_id: ProjectId | None = None) -> exec_ports.ExecutionQuiescenceSummary:
            return exec_ports.ExecutionQuiescenceSummary(True, 0, 0, 0, 0, 0, 0)

    def _reg() -> RegistrySnapshot:
        order.append("phase1_registry")
        return RegistrySnapshot(Revision(1), (b1,), {})

    sup = _OrderSup()
    reactor = AgentReactor(
        st,
        port,
        lane,
        dispatch,
        supervisor=sup,
        registry_loader=_reg,  # type: ignore[arg-type]
    )
    release = threading.Event()
    entered = threading.Event()
    try:
        # While lane is degraded, cold_start_census MUST NOT run at all.
        assert lane.submit(
            AcquisitionId("acq-deg-census"),
            None,
            op_id=OperationId("op-deg-c"),
            owner_instance_id=st.instance_id,
            executor_epoch=st.executor_epoch,
            registry_revision=Revision(1),
            binding_key=None,
            op=LocalCommitOp(
                LocalCommitKind.RELEASE_PREEMPTIBLE_LEASE,
                lambda _lg: (entered.set(), release.wait(5.0))[1],
            ),
            now_mono=10.0,
        )
        assert entered.wait(timeout=2.0)
        reactor.run_once(now_mono=12.0, now_wall=1_766_365_212.0)
        assert st.admission_degraded.active is True
        assert "phase2_census" not in order
        assert order == ["phase0_safety", "phase1_registry"]

        # Once degraded clears, cold_start_census runs strictly AFTER phase1_registry (in Phase 2).
        release.set()
        _wait_for(lambda: lane.in_flight_oldest_age(time.monotonic()) == 0.0, timeout_s=2.0)
        order.clear()
        reactor.run_once(now_mono=13.0, now_wall=1_766_365_213.0)
        assert order == ["phase0_safety", "phase1_registry", "phase2_census"]
        assert st.cold_census_complete is True
    finally:
        release.set()
        reactor.close()
        lane.stop()
        port.close()


def test_heartbeat_lane_tracks_local_enqueue_failure_not_remote_snapshot_overdue(tmp_path: Path) -> None:
    paths, rid, ledger = _mk_runtime(tmp_path)
    b1 = _binding(rid, 1, tmp_path)
    bk1 = BindingKey(rid, b1.project_id, b1.binding_generation)
    st = _state(rid, [b1], agent_mode="daemon", loop_interval_s=5.0, census=True)
    port = FakePort()
    lane = LocalCommitLane(ledger)
    writer = TelemetryWriter(paths)
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, machine_name=MACH_1)
    reactor = AgentReactor(
        st,
        port,
        lane,
        dispatch,
        supervisor=_EmptySupervisor(),
        telemetry_writer=writer,  # type: ignore[arg-type]
    )
    try:
        # Part A: remote snapshot overdue without local enqueue failure keeps heartbeat healthy.
        st.bindings[bk1].snapshot_overdue = True
        o1 = reactor.run_once(now_mono=10.0, now_wall=1_766_365_210.0)
        snap1 = _wait_telemetry_seq(paths, o1.sample_seq, st)
        assert snap1.health["heartbeat"]["state"] == "healthy"
        assert snap1.health["heartbeat"]["consecutive_failures"] == 0

        # Complete Part A snapshot and renewal via normal port events so snapshot is due again at t=16.0.
        snap_req = next(r for r, _ in port.submitted if r.operation_kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT)
        port.queue_event(
            snap_req,
            effect=EffectStatus.COMMITTED,
            payload=PublishMachineSnapshotResponsePayload(MACH_1, Revision(1), False, NOW_UTC),
        )
        reactor.run_once(now_mono=10.5, now_wall=1_766_365_210.5)
        ren_req = next(
            r for r, _ in port.submitted if r.operation_kind is OperationKind.VALIDATE_AND_RENEW_REGISTRATION
        )
        port.queue_event(
            ren_req,
            effect=EffectStatus.COMMITTED,
            payload=ValidateAndRenewRegistrationResponsePayload(
                "renew", MACH_1, b1.binding_generation, Revision(1), True, NOW_UTC
            ),
        )
        reactor.run_once(now_mono=11.5, now_wall=1_766_365_211.5)
        obs_req = next(r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE)
        port.queue_event(
            obs_req,
            effect=EffectStatus.COMMITTED,
            payload=ObserveScopeStateResponsePayload(
                scope_kind="scope_fence",
                verdict=ProofVerdict.VERIFIED,
                scope_vector_digest=DIG_1,
                quiescent=True,
                outbox_revision=1,
            ),
        )
        reactor.run_once(now_mono=12.0, now_wall=1_766_365_212.0)
        adv_req = next(r for r, _ in port.submitted if r.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP)
        port.queue_event(
            adv_req,
            effect=EffectStatus.COMMITTED,
            payload=AdvanceObligationStepResponsePayload(
                None, ProgressScope.LOCAL, WaitScope.NONE, None, False, False, outbox_revision=1
            ),
        )
        reactor.run_once(now_mono=12.5, now_wall=1_766_365_212.5)

        # Part B: local PublishMachineSnapshot enqueue failure faults the heartbeat lane.
        port.fail_on = lambda req: (
            RuntimeError("enqueue_boom") if req.operation_kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT else None
        )
        o2 = reactor.run_once(now_mono=16.0, now_wall=1_766_365_216.0)
        assert "port_submit:PublishMachineSnapshot:RuntimeError" in o2.errors
        snap2 = _wait_telemetry_seq(paths, o2.sample_seq, st)
        assert snap2.health["heartbeat"]["state"] != "healthy"
        assert snap2.health["heartbeat"]["consecutive_failures"] >= 1
    finally:
        reactor.close()
        writer.close()
        lane.stop()
        port.close()


def test_dispatch_latched_degraded_admission_syncs_reactor_fault_store(tmp_path: Path) -> None:
    _paths, rid, ledger = _mk_runtime(tmp_path)
    b1 = _binding(rid, 1, tmp_path)
    st = _state(rid, [b1], agent_mode="daemon", loop_interval_s=5.0, census=True)
    port = FakePort()
    lane = LocalCommitLane(ledger, slow_threshold_s=0.05)
    faults = FaultStore()
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, fault_store=faults, machine_name=MACH_1)

    entered = threading.Event()
    release = threading.Event()
    stall_injected = False

    def _block_commit(_lg: Any) -> bool:
        entered.set()
        return release.wait(5.0)

    def _inject_stall_before_dispatch() -> tuple[Any, ...]:
        nonlocal stall_injected
        if not stall_injected:
            stall_injected = True
            assert lane.submit(
                AcquisitionId("acq-phase2-stall"),
                None,
                op_id=OperationId("op-phase2-stall"),
                owner_instance_id=st.instance_id,
                executor_epoch=st.executor_epoch,
                registry_revision=Revision(1),
                binding_key=None,
                op=LocalCommitOp(
                    LocalCommitKind.RELEASE_PREEMPTIBLE_LEASE,
                    _block_commit,
                ),
                now_mono=max(0.0, time.monotonic() - 1.0),
            )
            assert entered.wait(timeout=2.0)
        return ()

    reactor = AgentReactor(
        st,
        port,
        lane,
        dispatch,
        fault_store=faults,
        live_attempts_loader=_inject_stall_before_dispatch,
    )
    try:
        # Phase 0 sees a healthy lane; Phase 2 injects a stalled op right before dispatch.run_tick().
        out1 = reactor.run_once(now_mono=10.0, now_wall=1_766_365_210.0)
        assert out1.degraded_admission_active is True
        assert st.admission_degraded.active is True
        assert any(rec.code == AgentReasonCode.LOCAL_COMMIT_LANE_STALLED.value for rec in faults.active)

        # Release the stalled op and confirm dispatch clears both state and FaultStore via unified owner.
        release.set()
        _wait_for(lambda: lane.in_flight_oldest_age(time.monotonic()) == 0.0, timeout_s=2.0)
        summary = dispatch.run_tick(now_mono=11.0, enable_renewals=False, enable_snapshots=False)
        assert summary.degraded_admission_active is False
        assert st.admission_degraded.active is False
        assert not any(rec.code == AgentReasonCode.LOCAL_COMMIT_LANE_STALLED.value for rec in faults.active)
        assert any(entry.code == AgentReasonCode.LOCAL_COMMIT_LANE_STALLED.value for entry in faults.history_ring)

        # Mid-tick _is_deg() check also routes newly active stalls through the unified latch + FaultStore.
        entered2 = threading.Event()
        release2 = threading.Event()

        def _block_commit_mid(_lg: Any) -> bool:
            entered2.set()
            return release2.wait(5.0)

        try:
            assert lane.submit(
                AcquisitionId("acq-mid-tick-stall"),
                None,
                op_id=OperationId("op-mid-tick-stall"),
                owner_instance_id=st.instance_id,
                executor_epoch=st.executor_epoch,
                registry_revision=Revision(1),
                binding_key=None,
                op=LocalCommitOp(LocalCommitKind.RELEASE_PREEMPTIBLE_LEASE, _block_commit_mid),
                now_mono=max(0.0, time.monotonic() - 1.0),
            )
            assert entered2.wait(timeout=2.0)
            assert dispatch._is_deg() is True
            assert st.admission_degraded.active is True
            assert any(rec.code == AgentReasonCode.LOCAL_COMMIT_LANE_STALLED.value for rec in faults.active)
        finally:
            release2.set()
            _wait_for(lambda: lane.in_flight_oldest_age(time.monotonic()) == 0.0, timeout_s=2.0)
    finally:
        release.set()
        reactor.close()
        lane.stop()
        port.close()


def test_standalone_dispatch_degraded_latch_transfers_ownership_to_reactor(tmp_path: Path) -> None:
    """Standalone dispatch latch + pre-installed observer still transfers clean clearing ownership to reactor."""
    _paths, rid, ledger = _mk_runtime(tmp_path)
    b1 = _binding(rid, 1, tmp_path)
    st = _state(rid, [b1], agent_mode="daemon", loop_interval_s=5.0, census=True)
    port = FakePort()
    lane = LocalCommitLane(ledger, slow_threshold_s=0.05)
    faults = FaultStore()
    observed: list[bool] = []

    def _observe_degraded(deg: Any) -> None:
        observed.append(deg.active)

    dispatch = DispatchCoordinator(
        st,
        port,
        lane,
        ledger=ledger,
        fault_store=faults,
        machine_name=MACH_1,
        on_degraded_state=_observe_degraded,
    )

    entered = threading.Event()
    release = threading.Event()

    def _block_commit(_lg: Any) -> bool:
        entered.set()
        return release.wait(5.0)

    reactor: AgentReactor | None = None
    try:
        # 1. Standalone dispatch with a constructor observer must still latch degraded admission.
        assert lane.submit(
            AcquisitionId("acq-standalone-stall"),
            None,
            op_id=OperationId("op-standalone-stall"),
            owner_instance_id=st.instance_id,
            executor_epoch=st.executor_epoch,
            registry_revision=Revision(1),
            binding_key=None,
            op=LocalCommitOp(LocalCommitKind.RELEASE_PREEMPTIBLE_LEASE, _block_commit),
            now_mono=max(0.0, time.monotonic() - 1.0),
        )
        assert entered.wait(timeout=2.0)
        dispatch.run_tick(now_mono=10.0, enable_renewals=False, enable_snapshots=False)
        assert st.admission_degraded.active is True
        assert True in observed

        # 2. Lane recovers, then reactor takes authoritative ownership while keeping the observer active.
        release.set()
        _wait_for(lambda: lane.in_flight_oldest_age(time.monotonic()) == 0.0, timeout_s=2.0)
        reactor = AgentReactor(st, port, lane, dispatch, fault_store=faults)

        # 3. Healthy reactor tick must clear the transferred degraded latch and notify observer.
        out = reactor.run_once(now_mono=11.0, now_wall=1_766_365_211.0)
        assert out.degraded_admission_active is False
        assert st.admission_degraded.active is False
        assert False in observed
    finally:
        release.set()
        if reactor is not None:
            reactor.close()
        lane.stop()
        port.close()


def test_gpu_empty_rotates_to_cpu_and_retains_candidate_continuation_cursor(tmp_path: Path) -> None:
    """P1-3 + P1-4: Free GPU with empty GPU queue rotates to CPU, and INCOMPLETE cursors resume across ticks."""
    from qqtools.plugins.qexp.agent.dispatch import RegistrationRenewalHealth
    from qqtools.plugins.qexp.isolation import ObserveCandidatesResponsePayload

    paths, rid, ledger = _mk_runtime(tmp_path)
    ledger.set_cpu_lane_capacity(2, blocking=True)
    b1 = _binding(rid, 1, tmp_path)
    st = _state(rid, [b1], agent_mode="daemon", loop_interval_s=5.0, census=True)
    bk1 = next(iter(st.bindings))
    port = FakePort()
    lane = LocalCommitLane(ledger)
    launcher = DetachedRunnerLauncher()
    dispatch = DispatchCoordinator(
        st,
        port,
        lane,
        ledger=ledger,
        launcher=launcher,
        machine_name=MACH_1,
        runtime_root=paths.root,
        available_gpus=(0,),
        runner_argv_builder=lambda **_kw: ("/usr/bin/python3",),
    )
    reactor = AgentReactor(st, port, lane, dispatch, launcher=launcher)
    try:
        # Mark snapshot + renewal + active scheduler state with digest DIG_1.
        dispatch._sync_roster()
        dispatch._snaps[bk1].due = 999.0
        entry = st.bindings[bk1]
        entry.snapshot_instance_id = st.instance_id
        dispatch._rhealth[bk1] = dispatch._rhealth.get(bk1) or RegistrationRenewalHealth(bk1)
        dispatch._rhealth[bk1].status = "renewed"
        dispatch._rhealth[bk1].last_renewed_mono = 10.0
        reactor._working_set.mark_lane_state(
            bk1.project_id, QuiescenceLane.SCHEDULER, "active", scope_vector_digest=DIG_1, now_mono=10.0
        )
        reactor._last_res_obs_mono[bk1] = 10.0

        # Tick 1: both GPU and CPU free -> asks for GPU first.
        reactor.run_once(now_mono=10.1, now_wall=1_766_365_210.0)
        cand_reqs = [r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_CANDIDATES]
        assert len(cand_reqs) == 1 and cand_reqs[0].payload.lane == "gpu"

        # GPU returns verified empty -> Tick 2 MUST rotate to CPU (no GPU starvation!).
        port.queue_event(
            cand_reqs[0],
            effect=EffectStatus.PROVEN_NO_EFFECT,
            payload=ObserveCandidatesResponsePayload(
                round_id=cand_reqs[0].payload.round_id,
                verdict=ProofVerdict.VERIFIED,
                candidate_task_ids=(),
                scope_vector_digest=DIG_1,
            ),
        )
        reactor.run_once(now_mono=10.2, now_wall=1_766_365_210.0)
        cand_reqs = [r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_CANDIDATES]
        assert len(cand_reqs) == 2 and cand_reqs[1].payload.lane == "cpu"

        # CPU returns INCOMPLETE with continuation_cursor="cur-page-2" -> Tick 3 resumes exact round_id + cursor!
        port.queue_event(
            cand_reqs[1],
            effect=EffectStatus.PROVEN_NO_EFFECT,
            payload=ObserveCandidatesResponsePayload(
                round_id=cand_reqs[1].payload.round_id,
                verdict=ProofVerdict.INCOMPLETE,
                candidate_task_ids=(),
                continuation_cursor="cur-page-2",
                more=True,
                scope_vector_digest=DIG_1,
            ),
        )
        reactor.run_once(now_mono=10.3, now_wall=1_766_365_210.0)
        cand_reqs = [r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_CANDIDATES]
        assert len(cand_reqs) == 3
        assert cand_reqs[2].payload.lane == "cpu"
        assert cand_reqs[2].payload.round_id == cand_reqs[1].payload.round_id
        assert cand_reqs[2].payload.continuation_cursor == "cur-page-2"
    finally:
        reactor.close()
        launcher.close()
        lane.stop()
        port.close()


def test_inconclusive_cold_probe_blocks_on_demand_exit_and_invalidates_proof(tmp_path: Path) -> None:
    """P1-5: Queued/in-flight/inconclusive cold probe blocks on_demand exit and invalidates stale proof."""
    _paths, rid, ledger = _mk_runtime(tmp_path)
    b1 = _binding(rid, 1, tmp_path)
    st = _state(rid, [b1], agent_mode="on_demand", loop_interval_s=5.0, census=True)
    bk1 = next(iter(st.bindings))
    port = FakePort()
    lane = LocalCommitLane(ledger)
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, machine_name=MACH_1)
    exited: list[Any] = []
    reactor = AgentReactor(
        st,
        port,
        lane,
        dispatch,
        supervisor=_EmptySupervisor(),  # type: ignore[arg-type]
        on_idle_exit=lambda p: exited.append(p) or True,
    )
    try:
        _complete_normal_quiescence(reactor, port, b1, start_t=10.0)
        o0 = reactor.run_once(now_mono=12.0, now_wall=1_766_365_212.0)
        assert o0.errors == ()
        assert st.bindings[bk1].residency == "dormant"

        # Advance past ON_DEMAND_COLD_RESCAN_SECONDS (60s) so cold probe is enqueued on dormant binding.
        o1 = reactor.run_once(now_mono=80.0, now_wall=1_766_365_280.0)
        assert o1.idle_exit_proof is not None and o1.idle_exit_proof.can_exit is False
        assert not exited
        cold_reqs = [r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE]
        cold_req = cold_reqs[-1]

        # Deliver UNVERIFIED cold probe -> must invalidate stale QuiescenceProof and wake binding!
        port.queue_event(
            cold_req,
            effect=EffectStatus.PROVEN_NO_EFFECT,
            payload=ObserveScopeStateResponsePayload(scope_kind="scope_fence", verdict=ProofVerdict.UNVERIFIED),
        )
        o2 = reactor.run_once(now_mono=82.0, now_wall=1_766_365_282.0)
        assert st.bindings[bk1].residency == "resident"
        assert o2.idle_exit_proof is not None and o2.idle_exit_proof.can_exit is False
        assert not exited
    finally:
        reactor.close()
        lane.stop()
        port.close()


def test_port_selectors_event_write_translates_to_select_pollout(tmp_path: Path) -> None:
    """Port poll_interests() selectors.EVENT_WRITE must translate to select.POLLOUT (not POLLPRI)."""
    import select
    import selectors

    _paths, rid, ledger = _mk_runtime(tmp_path)
    b1 = _binding(rid, 1, tmp_path)
    st = _state(rid, [b1], agent_mode="daemon", loop_interval_s=5.0, census=True)
    port = FakePort()
    r_fd, w_fd = os.pipe()
    port.poll_interests = lambda: ((w_fd, selectors.EVENT_READ | selectors.EVENT_WRITE),)  # type: ignore[method-assign]
    lane = LocalCommitLane(ledger)
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, machine_name=MACH_1)
    reactor = AgentReactor(st, port, lane, dispatch)
    try:
        interests = reactor._collect_poll_interests([])
        assert interests[w_fd] == (select.POLLIN | select.POLLOUT)
        assert (interests[w_fd] & select.POLLPRI) == 0
    finally:
        reactor.close()
        lane.stop()
        port.close()
        os.close(r_fd)
        os.close(w_fd)


def test_no_free_capacity_and_overdue_scope_refresh_do_not_starve_gpu_lane(tmp_path: Path) -> None:
    """P1-2: NoFreeCapacity clears on capacity change, and overdue scope refresh takes precedence over scanning."""
    from qqtools.plugins.qexp.agent.dispatch import RegistrationRenewalHealth
    from qqtools.plugins.qexp.isolation import ObserveCandidatesResponsePayload
    from qqtools.plugins.qexp.kernel import ReasonRef

    paths, rid, ledger = _mk_runtime(tmp_path)
    ledger.set_cpu_lane_capacity(2, blocking=True)
    b1 = _binding(rid, 1, tmp_path)
    st = _state(rid, [b1], agent_mode="daemon", loop_interval_s=5.0, census=True)
    bk1 = next(iter(st.bindings))
    port = FakePort()
    lane = LocalCommitLane(ledger)
    launcher = DetachedRunnerLauncher()
    dispatch = DispatchCoordinator(
        st,
        port,
        lane,
        ledger=ledger,
        launcher=launcher,
        machine_name=MACH_1,
        runtime_root=paths.root,
        available_gpus=(0,),
        runner_argv_builder=lambda **_kw: ("/usr/bin/python3",),
    )
    reactor = AgentReactor(st, port, lane, dispatch, launcher=launcher)
    try:
        dispatch._sync_roster()
        dispatch._snaps[bk1].due = 999.0
        st.bindings[bk1].snapshot_instance_id = st.instance_id
        st.bindings[bk1].outbox_revision = 1
        st.bindings[bk1].outbox_tail_confirmed = True
        dispatch._rhealth[bk1] = RegistrationRenewalHealth(bk1, status="renewed", last_renewed_mono=10.0)
        reactor._working_set.mark_lane_state(
            bk1.project_id, QuiescenceLane.SCHEDULER, "active", scope_vector_digest=DIG_1, now_mono=10.0
        )
        reactor._last_res_obs_mono[bk1] = 10.0
        reactor._last_res_obs_mono[bk1] = 10.0

        # Tick 1 (10.1): scans GPU first.
        reactor.run_once(now_mono=10.1, now_wall=1_766_365_210.0)
        cand_reqs = [r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_CANDIDATES]
        assert len(cand_reqs) == 1 and cand_reqs[0].payload.lane == "gpu"

        # GPU returns UNVERIFIED no_free_capacity (NOT verified queue exhaustion!).
        port.queue_event(
            cand_reqs[0],
            effect=EffectStatus.PROVEN_NO_EFFECT,
            reason=ReasonRef("scheduler", "no_free_capacity"),
            payload=ObserveCandidatesResponsePayload(
                round_id=cand_reqs[0].payload.round_id,
                verdict=ProofVerdict.UNVERIFIED,
                candidate_task_ids=(),
                scope_vector_digest=DIG_1,
            ),
        )
        # Tick 2 (10.2): rotates to CPU while capacity signature is unchanged.
        reactor.run_once(now_mono=10.2, now_wall=1_766_365_210.0)
        cand_reqs = [r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_CANDIDATES]
        assert len(cand_reqs) == 2 and cand_reqs[1].payload.lane == "cpu"

        # CPU completes with INCOMPLETE (so CPU remains eligible to keep scanning!), AND GPU capacity changes!
        dispatch._available_gpus = (0, 1)
        port.queue_event(
            cand_reqs[1],
            effect=EffectStatus.PROVEN_NO_EFFECT,
            payload=ObserveCandidatesResponsePayload(
                round_id=cand_reqs[1].payload.round_id,
                verdict=ProofVerdict.INCOMPLETE,
                candidate_task_ids=(),
                continuation_cursor="cpu-cur-1",
                more=True,
                scope_vector_digest=DIG_1,
            ),
        )
        # Tick 3 (10.3): capacity changed -> GPU is IMMEDIATELY eligible again (rotates back to GPU!).
        reactor.run_once(now_mono=10.3, now_wall=1_766_365_210.0)
        cand_reqs = [r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_CANDIDATES]
        assert len(cand_reqs) == 3 and cand_reqs[2].payload.lane == "gpu"

        # Now GPU returns VERIFIED empty queue.
        port.queue_event(
            cand_reqs[2],
            effect=EffectStatus.PROVEN_NO_EFFECT,
            payload=ObserveCandidatesResponsePayload(
                round_id=cand_reqs[2].payload.round_id,
                verdict=ProofVerdict.VERIFIED,
                candidate_task_ids=(),
                scope_vector_digest=DIG_1,
            ),
        )
        # Advance past loop_interval_s (16.0 - 10.0 >= 5.0) while CPU is still eligible!
        # Overdue scope refresh MUST take precedence over CPU candidate scanning and clear GPU exhaustion!
        dispatch._rhealth[bk1].last_renewed_mono = 16.0
        obs_before = len([r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE])
        reactor.run_once(now_mono=16.0, now_wall=1_766_365_216.0)
        obs_reqs = [r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE]
        assert len(obs_reqs) == obs_before + 1

        # Deliver refresh scope_fence (same digest DIG_1, still active) -> exhaustion cleared; fair rotation resumes!
        port.queue_event(
            obs_reqs[-1],
            effect=EffectStatus.PROVEN_NO_EFFECT,
            payload=ObserveScopeStateResponsePayload(
                scope_kind="scope_fence",
                verdict=ProofVerdict.VERIFIED,
                scope_vector_digest=DIG_1,
                has_demand=True,
                outbox_revision=1,
                quiescent=False,
            ),
        )
        reactor.run_once(now_mono=16.1, now_wall=1_766_365_216.0)
        cand_reqs = [r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_CANDIDATES]
        assert len(cand_reqs) == 4 and cand_reqs[3].payload.lane == "cpu"
        port.queue_event(
            cand_reqs[3],
            effect=EffectStatus.PROVEN_NO_EFFECT,
            payload=ObserveCandidatesResponsePayload(
                round_id=cand_reqs[3].payload.round_id,
                verdict=ProofVerdict.INCOMPLETE,
                candidate_task_ids=(),
                continuation_cursor="cpu-cur-2",
                more=True,
                scope_vector_digest=DIG_1,
            ),
        )
        reactor.run_once(now_mono=16.2, now_wall=1_766_365_216.0)
        cand_reqs = [r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_CANDIDATES]
        assert len(cand_reqs) == 5 and cand_reqs[4].payload.lane == "gpu"
    finally:
        reactor.close()
        launcher.close()
        lane.stop()
        port.close()


def test_capacity_blocked_gpu_unblocks_on_snapshot_commit_and_bounded_expiry(tmp_path: Path) -> None:
    """P1-2: Capacity-blocked GPU unblocks on PublishMachineSnapshot commit AND on bounded timer expiry."""
    from qqtools.plugins.qexp.agent.dispatch import RegistrationRenewalHealth
    from qqtools.plugins.qexp.isolation import ObserveCandidatesResponsePayload, PublishMachineSnapshotResponsePayload
    from qqtools.plugins.qexp.kernel import ReasonRef

    paths, rid, ledger = _mk_runtime(tmp_path)
    ledger.set_cpu_lane_capacity(2, blocking=True)
    b1 = _binding(rid, 1, tmp_path)
    st = _state(rid, [b1], agent_mode="daemon", loop_interval_s=5.0, census=True)
    bk1 = next(iter(st.bindings))
    port = FakePort()
    lane = LocalCommitLane(ledger)
    launcher = DetachedRunnerLauncher()
    dispatch = DispatchCoordinator(
        st,
        port,
        lane,
        ledger=ledger,
        launcher=launcher,
        machine_name=MACH_1,
        runtime_root=paths.root,
        available_gpus=(0,),
        runner_argv_builder=lambda **_kw: ("/usr/bin/python3",),
    )
    reactor = AgentReactor(st, port, lane, dispatch, launcher=launcher)
    try:
        dispatch._sync_roster()
        dispatch._snaps[bk1].due = 999.0
        st.bindings[bk1].snapshot_instance_id = st.instance_id
        st.bindings[bk1].outbox_tail_confirmed = True
        dispatch._rhealth[bk1] = RegistrationRenewalHealth(bk1, status="renewed", last_renewed_mono=10.0)
        reactor._working_set.mark_lane_state(
            bk1.project_id, QuiescenceLane.SCHEDULER, "active", scope_vector_digest=DIG_1, now_mono=10.0
        )
        reactor._last_res_obs_mono[bk1] = 10.0

        # Part A: GPU returns no_free_capacity -> snapshot commits (local capacity unchanged!) -> GPU unblocks!
        reactor.run_once(now_mono=10.1, now_wall=1_766_365_210.0)
        c1 = [r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_CANDIDATES][-1]
        assert c1.payload.lane == "gpu"
        port.queue_event(
            c1,
            effect=EffectStatus.PROVEN_NO_EFFECT,
            reason=ReasonRef("scheduler", "no_free_capacity"),
            payload=ObserveCandidatesResponsePayload(
                round_id=c1.payload.round_id, verdict=ProofVerdict.UNVERIFIED, scope_vector_digest=DIG_1
            ),
        )
        reactor.run_once(now_mono=10.2, now_wall=1_766_365_210.0)
        c2 = [r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_CANDIDATES][-1]
        assert c2.payload.lane == "cpu"
        assert (bk1, "gpu") in reactor._cap_blocked_lanes

        # Complete CPU scan + trigger a PublishMachineSnapshot commit with identical local capacity.
        port.queue_event(
            c2,
            effect=EffectStatus.PROVEN_NO_EFFECT,
            payload=ObserveCandidatesResponsePayload(
                round_id=c2.payload.round_id,
                verdict=ProofVerdict.INCOMPLETE,
                continuation_cursor="cpu-1",
                more=True,
                scope_vector_digest=DIG_1,
            ),
        )
        dispatch._snaps[bk1].due = 10.3
        reactor.run_once(now_mono=10.3, now_wall=1_766_365_210.0)
        snap_req = [r for r, _ in port.submitted if r.operation_kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT][-1]
        port.queue_event(
            snap_req,
            effect=EffectStatus.COMMITTED,
            payload=PublishMachineSnapshotResponsePayload(machine_name=MACH_1, accepted_snapshot_seq=Revision(1)),
        )
        dispatch._snaps[bk1].due = 999.0
        reactor.run_once(now_mono=10.4, now_wall=1_766_365_210.0)
        assert (bk1, "gpu") not in reactor._cap_blocked_lanes
        # Tick 10.4 drains the queued CPU request from tick 10.3; tick 10.5 immediately scans unblocked GPU!
        c2b = [r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_CANDIDATES][-1]
        if c2b.payload.lane == "cpu":
            port.queue_event(
                c2b,
                effect=EffectStatus.PROVEN_NO_EFFECT,
                payload=ObserveCandidatesResponsePayload(
                    round_id=c2b.payload.round_id,
                    verdict=ProofVerdict.INCOMPLETE,
                    continuation_cursor="cpu-1b",
                    more=True,
                    scope_vector_digest=DIG_1,
                ),
            )
            reactor.run_once(now_mono=10.45, now_wall=1_766_365_210.0)
        c3 = [r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_CANDIDATES][-1]
        assert c3.payload.lane == "gpu"

        # Part B: GPU returns no_free_capacity again; WITHOUT snapshot commit or capacity change, bounded timer
        # expires after loop_interval_s (5.0s) so GPU is unblocked while CPU continues scanning!
        port.queue_event(
            c3,
            effect=EffectStatus.PROVEN_NO_EFFECT,
            reason=ReasonRef("scheduler", "no_free_capacity"),
            payload=ObserveCandidatesResponsePayload(
                round_id=c3.payload.round_id, verdict=ProofVerdict.UNVERIFIED, scope_vector_digest=DIG_1
            ),
        )
        reactor.run_once(now_mono=10.5, now_wall=1_766_365_210.0)
        c4 = [r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_CANDIDATES][-1]
        assert c4.payload.lane == "cpu"
        assert (bk1, "gpu") in reactor._cap_blocked_lanes

        # Advance past loop_interval_s (16.0 >= 10.5 + 5.0): GPU cap-block expires automatically!
        port.queue_event(
            c4,
            effect=EffectStatus.PROVEN_NO_EFFECT,
            payload=ObserveCandidatesResponsePayload(
                round_id=c4.payload.round_id,
                verdict=ProofVerdict.INCOMPLETE,
                continuation_cursor="cpu-2",
                more=True,
                scope_vector_digest=DIG_1,
            ),
        )
        dispatch._snaps[bk1].due = 999.0
        dispatch._rhealth[bk1].last_renewed_mono = 16.0
        reactor._last_res_obs_mono[bk1] = 15.0
        reactor.run_once(now_mono=16.0, now_wall=1_766_365_216.0)
        assert (bk1, "gpu") not in reactor._cap_blocked_lanes
        c5 = [r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_CANDIDATES][-1]
        assert c5.payload.lane == "gpu"
    finally:
        reactor.close()
        launcher.close()
        lane.stop()
        port.close()


def test_external_attempt_observe_none_payload_does_not_poison_scheduler_proof_or_backoff(tmp_path: Path) -> None:
    """External attempt observe failures with payload=None consumed by sync_sink must not poison scheduler state."""
    from qqtools.plugins.qexp.agent.dispatch import RegistrationRenewalHealth
    from qqtools.plugins.qexp.agent.state import PrimaryEmptinessProof
    from qqtools.plugins.qexp.agent.sync_adapter import AgentExecutionSyncSink, BindingContext
    from qqtools.plugins.qexp.execution import ObserveAttemptRequest
    from qqtools.plugins.qexp.kernel import AttemptId, FencingToken, Revision, TaskId

    paths, rid, ledger = _mk_runtime(tmp_path)
    b1 = _binding(rid, 1, tmp_path)
    st = _state(rid, [b1], agent_mode="daemon", loop_interval_s=5.0, census=True)
    bk1 = next(iter(st.bindings))
    port = FakePort()
    lane = LocalCommitLane(ledger)
    launcher = DetachedRunnerLauncher()
    sync_sink = AgentExecutionSyncSink(
        port,
        binding_resolver=lambda _pid: BindingContext(bk1, b1.shared_root, Revision(1), True),
    )
    dispatch = DispatchCoordinator(
        st,
        port,
        lane,
        ledger=ledger,
        launcher=launcher,
        machine_name=MACH_1,
        runtime_root=paths.root,
        available_gpus=(0,),
        runner_argv_builder=lambda **_kw: ("/usr/bin/python3",),
    )
    sync_sink.set_submitter(dispatch.queue_external_port_request)
    reactor = AgentReactor(st, port, lane, dispatch, launcher=launcher, execution_sync_sink=sync_sink)
    try:
        dispatch._sync_roster()
        dispatch._snaps[bk1].due = 999.0
        entry = st.bindings[bk1]
        entry.snapshot_instance_id = st.instance_id
        dispatch._rhealth[bk1] = dispatch._rhealth.get(bk1) or RegistrationRenewalHealth(bk1)
        dispatch._rhealth[bk1].status = "renewed"
        dispatch._rhealth[bk1].last_renewed_mono = 10.0
        entry.scope_vector_digest = DIG_1
        proof = PrimaryEmptinessProof(bk1, Revision(1), 0, DIG_1, 10.0)
        entry.primary_emptiness_proof = proof
        reactor._last_res_obs_mono[bk1] = 10.0

        tid = TaskId("000000000011")
        ticket = sync_sink.submit_observe_attempt(
            ObserveAttemptRequest(bk1.project_id, tid, AttemptId(tid, 1), AcquisitionId("acq-ext-1"), FencingToken(1))
        )
        # Submit via dispatch tick, then return UNKNOWN event with payload=None (worker exit/timeout shape).
        reactor.run_once(now_mono=10.1, now_wall=1_766_365_210.0)
        sent = next(r for r, _ in port.submitted if r.request_id == ticket.request_id)
        port.queue_event(sent, effect=EffectStatus.UNKNOWN, payload=None)
        reactor.run_once(now_mono=10.2, now_wall=1_766_365_210.0)

        results = sync_sink.poll_results()
        assert len(results) == 1 and results[0].request_id == ticket.request_id
        assert entry.primary_emptiness_proof == proof
        assert entry.scope_vector_digest == DIG_1
        assert bk1 not in reactor._obs_backoff_until
    finally:
        reactor.close()
        launcher.close()
        lane.stop()
        port.close()
