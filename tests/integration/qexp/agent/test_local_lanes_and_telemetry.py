"""Integration tests for ``qexp_v2.agent.{state, local_lanes}`` and lazy isolation."""

from __future__ import annotations

import errno
import fcntl
import json
import os
import select
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from qqtools.plugins.qexp.agent import local_lanes as local_lanes_mod
from qqtools.plugins.qexp.agent.local_lanes import (
    IDLE_STATUS_MAX_BYTES,
    AdmissionDecision,
    LocalCommitCompletion,
    LocalCommitLane,
    LocalCommitOp,
    PreemptibleGoGate,
    TelemetryWriter,
    compose_monotonic_status_seq,
)
from qqtools.plugins.qexp.agent.state import IdleCommitKey, LocalCommitKind
from qqtools.plugins.qexp.agent.telemetry import (
    FAULTS_MAX_BYTES,
    HEALTH_MAX_BYTES,
    INSTANCE_MAX_BYTES,
    AgentReasonCode,
    agent_reason,
)
from qqtools.plugins.qexp.isolation import (
    AuthoritySnapshot,
    BindingKey,
    CommitClaimRequestPayload,
    CommitSendGate,
    OperationKind,
    PortRequest,
    SendGateTicket,
    StaleGateCompletion,
)
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    BootId,
    Digest,
    Epoch,
    ExpectedRevision,
    FencingToken,
    HostId,
    Incarnation,
    InstanceId,
    MachineName,
    OperationId,
    PrincipalCapabilities,
    PrincipalKind,
    ProcessIdentity,
    ProjectId,
    RequestId,
    Revision,
    RuntimeId,
    TaskId,
    TxId,
    ValidationError,
    effective_capabilities,
)
from qqtools.plugins.qexp.machine import (
    AgentConfig,
    AgentLifecycleStore,
    BusyLockYield,
    CapacityLedger,
    HandoffFenceSnapshot,
    IdleInstanceId,
    LeaseOwnerIdentity,
    LocalAdmissionLockRank,
    LocalResponsibilityState,
    MachineConfigStore,
    MachineIdentity,
    MachinePaths,
    MarkClaimCommitted,
    PreemptibleActivated,
    PreemptibleActivateRejected,
    PreemptibleActivateRequest,
    PreemptiblePrepareCommitted,
    PreemptiblePrepareRequest,
    PreemptibleRetryReceipt,
    PreemptibleSendResult,
    PreemptibleTransitionCommitted,
    ProvisionalReserveRequest,
    ReservedProvisional,
    ReserveRejected,
    SendGateCommitted,
    TransitionApplied,
    WaitingForIdleExit,
)
from qqtools.plugins.qexp.storage import (
    LockHierarchy,
    LockKey,
    canonical_json_digest,
    encoded_json_size,
    os_env,
    read_json_limited,
)

_AGENT_INST = InstanceId("1" * 32)
_GEN_1 = Incarnation("gen-1")
_PROJ_A = ProjectId("proj-a")
_TASK_1 = TaskId("0123456789ab")
_ATT_1 = AttemptId(_TASK_1, 1)
_NODE_A = MachineName("node-a")
_SHARED_A = Path("/mnt/shared/proj-a/.qexp")
_TX_1 = TxId("tx-001")
_REQ_1 = RequestId("req-001")
_EPOCH_1 = Epoch(1)
_EPOCH_2 = Epoch(2)
_OP_1 = OperationId("op-001")
_OP_2 = OperationId("op-002")
_DIGEST_1 = Digest("d" * 64)
_CAPS = PrincipalCapabilities.MUTATE_CAPACITY | PrincipalCapabilities.PUBLISH_EXECUTION_STATE


def _make_ledger(tmp_path: Path) -> tuple[MachinePaths, RuntimeId, CapacityLedger]:
    root = tmp_path / "machine-runtime"
    paths = MachinePaths.resolve(root, allow_volatile_for_test=True)
    paths.ensure_layout()
    identity = MachineIdentity(paths).load_or_initialize()
    lifecycle_res = AgentLifecycleStore(paths).initialize_fresh(
        runtime_id=identity.runtime_id,
        registry_revision=Revision(0),
        blocking=True,
    )
    assert not isinstance(lifecycle_res, BusyLockYield)
    ledger = CapacityLedger(paths, runtime_id=identity.runtime_id)
    summary = ledger.run_cold_start_census(blocking=True)
    assert not isinstance(summary, BusyLockYield)
    assert summary.census_complete
    ledger.initialize_preemptible_lease_slot(capabilities=_CAPS)
    return paths, identity.runtime_id, ledger


def _current_owner_identity() -> LeaseOwnerIdentity:
    scope = os_env.current_process_scope()
    status = os_env.observe_exact_process(os.getpid(), 0, expected_boot_id=scope.boot_id)
    assert status.stat is not None
    return LeaseOwnerIdentity(
        host_id=scope.host_id,
        boot_id=BootId(scope.boot_id),
        pid_ns=scope.pid_ns_inode,
        pid=os.getpid(),
        start_ticks=status.stat.start_time_ticks,
    )


def _guardian_identity(owner: LeaseOwnerIdentity, *, pgid: int = 4242, pg_ticks: int = 99) -> ProcessIdentity:
    return ProcessIdentity(
        host_id=HostId(owner.host_id),
        boot_id=owner.boot_id,
        pid_ns=owner.pid_ns,
        wrapper_pid=None,
        wrapper_start_ticks=None,
        process_group_id=pgid,
        process_group_start_ticks=pg_ticks,
    )


def _write_idle_configs(
    paths: MachinePaths,
    *,
    visible_gpu_ids: tuple[int, ...] = (0, 1, 2, 3),
    gpu_ids: tuple[int, ...] = (0,),
) -> tuple[Digest, Digest]:
    MachineConfigStore(paths).save_config(
        AgentConfig(
            schema_version=2,
            revision=Revision(1),
            machine_name=_NODE_A,
            agent_mode="daemon",
            updated_at="2026-12-21T00:00:00Z",
        )
    )
    paths.idle_job_dir.mkdir(parents=True, exist_ok=True)
    idle_cfg = {
        "schema_version": 2,
        "enabled": True,
        "revision": 1,
        "gpu_ids": list(gpu_ids),
        "command": "python3 -c pass",
    }
    paths.idle_job_config_file.write_text(json.dumps(idle_cfg), encoding="utf-8")
    gpu_policy = {
        "schema_version": 2,
        "revision": 1,
        "visible_gpu_ids": list(visible_gpu_ids),
    }
    paths.gpu_policy_file.write_text(json.dumps(gpu_policy), encoding="utf-8")
    return Digest(canonical_json_digest(gpu_policy)), Digest(canonical_json_digest(idle_cfg))


def _make_reserve_req(acq_id: AcquisitionId) -> ProvisionalReserveRequest:
    return ProvisionalReserveRequest(
        project_id=_PROJ_A,
        shared_root=_SHARED_A,
        machine_name=_NODE_A,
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
        expected_registry_revision=Revision(5),
        acquisition_id=acq_id,
    )


def _wait_for_completion(lane: LocalCommitLane, *, timeout_s: float = 2.0) -> LocalCommitCompletion:
    poller = select.poll()
    poller.register(lane.wake_fd(), select.POLLIN)
    deadline = time.monotonic() + timeout_s
    while True:
        remaining_ms = max(0, int((deadline - time.monotonic()) * 1_000))
        events = poller.poll(remaining_ms)
        if events:
            batch = lane.drain_completions()
            if batch:
                assert len(batch) == 1
                return batch[0]
        if time.monotonic() >= deadline:
            raise AssertionError("Timed out waiting for LocalCommitLane completion wakeup via wake_fd()")


def _wait_until(predicate: Any, *, timeout_s: float = 2.0, step_s: float = 0.01) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(step_s)
    raise AssertionError("Timed out waiting for condition")


def test_local_commit_lane_async_reserve_gate_transition_with_poll_wakeup(tmp_path: Path) -> None:
    _, runtime_id, ledger = _make_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    acq_id = AcquisitionId("acq-0001")
    bkey = BindingKey(runtime_id=runtime_id, project_id=_PROJ_A, binding_gen=_GEN_1)
    try:
        # 1. reserve_provisional -> rev 1
        assert lane.submit(
            acq_id,
            None,
            op_id=_OP_1,
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(5),
            binding_key=bkey,
            op=LocalCommitOp.reserve_provisional(_make_reserve_req(acq_id), capabilities=_CAPS),
        )
        c1 = _wait_for_completion(lane)
        assert c1.outcome == "committed"
        assert c1.kind is LocalCommitKind.RESERVE_PROVISIONAL
        assert c1.new_rev == Revision(1)
        assert c1.commit_key == acq_id
        assert lane.in_flight_oldest_age() == 0.0

        # 2. commit_send_gate -> rev 2 (MAY_HAVE_SENT)
        assert lane.submit(
            acq_id,
            ExpectedRevision(Revision(1)),
            op_id=_OP_2,
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(5),
            binding_key=bkey,
            tx_id=_TX_1,
            request_id=_REQ_1,
            op=LocalCommitOp.commit_send_gate(
                acq_id,
                ExpectedRevision(Revision(1)),
                capabilities=_CAPS,
                tx_id=_TX_1,
                epoch=_EPOCH_1,
                request_id=_REQ_1,
            ),
        )
        c2 = _wait_for_completion(lane)
        assert c2.outcome == "committed"
        assert c2.kind is LocalCommitKind.COMMIT_SEND_GATE
        assert c2.new_rev == Revision(2)
        assert c2.tx_id == _TX_1
        assert c2.request_id == _REQ_1
        assert isinstance(c2.payload, SendGateCommitted)
        assert c2.payload.record.state is LocalResponsibilityState.MAY_HAVE_SENT

        # 3. apply_transition -> rev 3 (AUTH_PENDING)
        transition = MarkClaimCommitted(
            attempt_id=_ATT_1,
            attempt_number=1,
            fencing_token=FencingToken(1),
            claim_tx_id=_TX_1,
        )
        assert lane.submit(
            acq_id,
            ExpectedRevision(Revision(2)),
            op_id=OperationId("op-003"),
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(5),
            binding_key=bkey,
            op=LocalCommitOp.apply_transition(
                acq_id,
                ExpectedRevision(Revision(2)),
                transition,
                capabilities=_CAPS,
            ),
        )
        c3 = _wait_for_completion(lane)
        assert c3.outcome == "committed"
        assert c3.kind is LocalCommitKind.APPLY_TRANSITION
        assert c3.new_rev == Revision(3)
        assert isinstance(c3.payload, TransitionApplied)
        assert c3.payload.record.state is LocalResponsibilityState.AUTH_PENDING

        persisted = ledger.get_responsibility(acq_id)
        assert persisted is not None
        assert persisted.rev == 3
        assert persisted.state is LocalResponsibilityState.AUTH_PENDING
    finally:
        assert lane.stop(join_timeout_s=1.0) is True


def test_local_commit_lane_per_commit_key_deduplication_and_distinct_idle_key(tmp_path: Path) -> None:
    _, runtime_id, ledger = _make_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    bkey = BindingKey(runtime_id=runtime_id, project_id=_PROJ_A, binding_gen=_GEN_1)
    entered = threading.Event()
    release = threading.Event()
    shared_str = "idle-001"
    acq_key = AcquisitionId(shared_str)
    idle_key = IdleCommitKey(IdleInstanceId(shared_str))

    def _blocking_fn(_ledger: CapacityLedger) -> Any:
        entered.set()
        release.wait(timeout=5.0)
        return False

    try:
        # First submit for AcquisitionId succeeds; duplicate returns False.
        assert lane.submit(
            acq_key,
            None,
            op_id=_OP_1,
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(5),
            binding_key=bkey,
            op=LocalCommitOp(kind=LocalCommitKind.APPLY_TRANSITION, fn=_blocking_fn),
        )
        assert entered.wait(timeout=2.0)
        assert not lane.submit(
            acq_key,
            None,
            op_id=_OP_2,
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(5),
            binding_key=bkey,
            op=LocalCommitOp(kind=LocalCommitKind.APPLY_TRANSITION, fn=lambda _l: False),
        )

        # IdleCommitKey with identical underlying string is distinct and accepted.
        assert lane.submit(
            idle_key,
            None,
            op_id=OperationId("op-idle-1"),
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(5),
            binding_key=None,
            op=LocalCommitOp(kind=LocalCommitKind.CONFIRM_PREEMPTIBLE_LEASE_RUNNING, fn=lambda _l: False),
        )
        # Duplicate IdleCommitKey while in flight returns False.
        assert not lane.submit(
            idle_key,
            None,
            op_id=OperationId("op-idle-2"),
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(5),
            binding_key=None,
            op=LocalCommitOp(kind=LocalCommitKind.CONFIRM_PREEMPTIBLE_LEASE_RUNNING, fn=lambda _l: False),
        )

        release.set()
        _wait_until(lambda: lane.in_flight_oldest_age() == 0.0)
        completions = lane.drain_completions()
        assert [c.commit_key for c in completions] == [acq_key, idle_key]
        assert all(c.outcome == "rejected" for c in completions)
    finally:
        release.set()
        assert lane.stop(join_timeout_s=1.0) is True


def test_local_commit_lane_cross_thread_lock_contention_yields_busy(tmp_path: Path) -> None:
    paths, runtime_id, ledger = _make_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    acq_id = AcquisitionId("acq-busy")
    bkey = BindingKey(runtime_id=runtime_id, project_id=_PROJ_A, binding_gen=_GEN_1)
    hierarchy = LockHierarchy()
    lock_key = LockKey("local", int(LocalAdmissionLockRank.LOCAL_ADMISSION), paths.local_admission_lock)
    try:
        with hierarchy.exclusive(lock_key, blocking=True, create=True) as acq:
            assert acq.acquired
            assert lane.submit(
                acq_id,
                None,
                op_id=_OP_1,
                owner_instance_id=_AGENT_INST,
                executor_epoch=_EPOCH_1,
                registry_revision=Revision(5),
                binding_key=bkey,
                op=LocalCommitOp.reserve_provisional(_make_reserve_req(acq_id), capabilities=_CAPS),
            )
            completion = _wait_for_completion(lane)
            assert completion.outcome == "busy_yield"
            assert isinstance(completion.payload, BusyLockYield)
            assert completion.new_rev is None
            assert completion.reason == completion.payload.reason
    finally:
        assert lane.stop(join_timeout_s=1.0) is True


def test_local_commit_lane_outcomes_conflict_rejected_and_error(tmp_path: Path) -> None:
    _, runtime_id, ledger = _make_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    acq_id = AcquisitionId("acq-outcomes")
    bkey = BindingKey(runtime_id=runtime_id, project_id=_PROJ_A, binding_gen=_GEN_1)
    try:
        # Reserve first (rev 1).
        assert lane.submit(
            acq_id,
            None,
            op_id=_OP_1,
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(5),
            binding_key=bkey,
            op=LocalCommitOp.reserve_provisional(_make_reserve_req(acq_id), capabilities=_CAPS),
        )
        assert _wait_for_completion(lane).outcome == "committed"

        # Wrong expected_rev on commit_send_gate -> conflict.
        assert lane.submit(
            acq_id,
            ExpectedRevision(Revision(9)),
            op_id=_OP_2,
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(5),
            binding_key=bkey,
            op=LocalCommitOp.commit_send_gate(
                acq_id,
                ExpectedRevision(Revision(9)),
                capabilities=_CAPS,
                tx_id=_TX_1,
                epoch=_EPOCH_1,
                request_id=_REQ_1,
            ),
        )
        assert _wait_for_completion(lane).outcome == "conflict"

        # Missing acquisition on commit_send_gate -> rejected.
        missing = AcquisitionId("acq-missing")
        assert lane.submit(
            missing,
            ExpectedRevision(Revision(1)),
            op_id=OperationId("op-missing"),
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(5),
            binding_key=bkey,
            op=LocalCommitOp.commit_send_gate(
                missing,
                ExpectedRevision(Revision(1)),
                capabilities=_CAPS,
                tx_id=_TX_1,
                epoch=_EPOCH_1,
                request_id=_REQ_1,
            ),
        )
        assert _wait_for_completion(lane).outcome == "rejected"

        # Reserve same GPU again -> rejected (ReserveRejected).
        dup_acq = AcquisitionId("acq-dup-gpu")
        assert lane.submit(
            dup_acq,
            None,
            op_id=OperationId("op-dup"),
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(5),
            binding_key=bkey,
            op=LocalCommitOp.reserve_provisional(_make_reserve_req(dup_acq), capabilities=_CAPS),
        )
        dup_completion = _wait_for_completion(lane)
        assert dup_completion.outcome == "rejected"
        assert isinstance(dup_completion.payload, ReserveRejected)

        # Unexpected exception -> error.
        err_key = AcquisitionId("acq-err")

        def _boom(_ledger: CapacityLedger) -> Any:
            raise RuntimeError("boom")

        assert lane.submit(
            err_key,
            None,
            op_id=OperationId("op-err"),
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(5),
            binding_key=bkey,
            op=LocalCommitOp(kind=LocalCommitKind.APPLY_TRANSITION, fn=_boom),
        )
        err_completion = _wait_for_completion(lane)
        assert err_completion.outcome == "error"
        assert isinstance(err_completion.payload, RuntimeError)
    finally:
        assert lane.stop(join_timeout_s=1.0) is True


def test_local_commit_lane_stall_degraded_and_bounded_stop(tmp_path: Path) -> None:
    _, runtime_id, ledger = _make_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    acq_id = AcquisitionId("acq-stalled")
    bkey = BindingKey(runtime_id=runtime_id, project_id=_PROJ_A, binding_gen=_GEN_1)
    entered = threading.Event()
    release = threading.Event()

    def _blocked(_ledger: CapacityLedger) -> Any:
        entered.set()
        release.wait(timeout=10.0)
        return False

    try:
        assert lane.submit(
            acq_id,
            None,
            op_id=_OP_1,
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(5),
            binding_key=bkey,
            now_mono=100.0,
            op=LocalCommitOp(kind=LocalCommitKind.COMMIT_SEND_GATE, fn=_blocked),
        )
        assert entered.wait(timeout=2.0)

        assert lane.in_flight_oldest_age(now_mono=100.5) == pytest.approx(0.5)
        assert lane.evaluate_degraded_state(now_mono=100.5, slow_threshold_s=1.0).active is False

        degraded = lane.evaluate_degraded_state(now_mono=101.2, slow_threshold_s=1.0)
        assert degraded.active is True
        assert degraded.reason == agent_reason(AgentReasonCode.LOCAL_COMMIT_LANE_STALLED)
        assert degraded.stalled_op_id == _OP_1
        assert degraded.since_mono == pytest.approx(100.0)

        t0 = time.monotonic()
        exited = lane.stop(join_timeout_s=0.3)
        elapsed = time.monotonic() - t0
        assert exited is False
        assert elapsed < 0.6
    finally:
        release.set()


def test_local_commit_lane_admit_new_work_gates_and_keeps_submit_independent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths, runtime_id, ledger = _make_ledger(tmp_path)
    lane = LocalCommitLane(ledger, slow_threshold_s=1.0)
    bkey = BindingKey(runtime_id=runtime_id, project_id=_PROJ_A, binding_gen=_GEN_1)
    healthy_acq = AcquisitionId("acq-healthy")
    stalled_acq = AcquisitionId("acq-stalled-gate")
    reconcile_acq = AcquisitionId("acq-reconcile")
    suppressed_reserve_acq = AcquisitionId("acq-suppressed-reserve")
    suppressed_gate_acq = AcquisitionId("acq-suppressed-gate")
    suppressed_idle_id = IdleInstanceId("idle-suppressed")
    recovered_acq = AcquisitionId("acq-recovered")

    real_submit = lane.submit
    submit_calls = 0

    def _spying_submit(*args: Any, **kwargs: Any) -> bool:
        nonlocal submit_calls
        submit_calls += 1
        return real_submit(*args, **kwargs)

    monkeypatch.setattr(lane, "submit", _spying_submit)

    entered = threading.Event()
    release = threading.Event()

    def _blocked_reconcile(_ledger: CapacityLedger) -> Any:
        entered.set()
        release.wait(timeout=10.0)
        return False

    try:
        # Invalid op / threshold fail fast without entering queue.
        with pytest.raises(ValidationError):
            lane.admit_new_work(
                healthy_acq,
                None,
                op_id=_OP_1,
                owner_instance_id=_AGENT_INST,
                executor_epoch=_EPOCH_1,
                registry_revision=Revision(5),
                binding_key=bkey,
                op="not-an-op",  # type: ignore[arg-type]
            )
        with pytest.raises(ValidationError):
            lane.admit_new_work(
                healthy_acq,
                None,
                op_id=_OP_1,
                owner_instance_id=_AGENT_INST,
                executor_epoch=_EPOCH_1,
                registry_revision=Revision(5),
                binding_key=bkey,
                op=LocalCommitOp.reserve_provisional(_make_reserve_req(healthy_acq), capabilities=_CAPS),
                slow_threshold_s=0.0,
            )

        # 1. Healthy control calls reach lane.submit() and execute normally.
        d_reserve = lane.admit_new_work(
            healthy_acq,
            None,
            op_id=_OP_1,
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(5),
            binding_key=bkey,
            op=LocalCommitOp.reserve_provisional(_make_reserve_req(healthy_acq), capabilities=_CAPS),
        )
        assert isinstance(d_reserve, AdmissionDecision)
        assert d_reserve.admitted is True
        assert d_reserve.enqueued is True
        assert d_reserve.suppressed_reason is None
        assert d_reserve.degraded_state.active is False
        assert submit_calls == 1
        c_reserve = _wait_for_completion(lane)
        assert c_reserve.outcome == "committed"
        assert c_reserve.new_rev == Revision(1)

        d_gate = lane.admit_new_work(
            healthy_acq,
            ExpectedRevision(Revision(1)),
            op_id=_OP_2,
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(5),
            binding_key=bkey,
            tx_id=_TX_1,
            request_id=_REQ_1,
            op=LocalCommitOp.commit_send_gate(
                healthy_acq,
                ExpectedRevision(Revision(1)),
                capabilities=_CAPS,
                tx_id=_TX_1,
                epoch=_EPOCH_1,
                request_id=_REQ_1,
            ),
        )
        assert d_gate.admitted is True
        assert d_gate.enqueued is True
        assert d_gate.suppressed_reason is None
        assert d_gate.degraded_state.active is False
        assert submit_calls == 2
        c_gate = _wait_for_completion(lane)
        assert c_gate.outcome == "committed"
        assert c_gate.new_rev == Revision(2)

        # 2. Stall an in-flight non-admission commit via submit().
        stalled_op_id = OperationId("op-stall-holder")
        assert lane.submit(
            stalled_acq,
            None,
            op_id=stalled_op_id,
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(5),
            binding_key=bkey,
            now_mono=100.0,
            op=LocalCommitOp(kind=LocalCommitKind.APPLY_TRANSITION, fn=_blocked_reconcile),
        )
        assert entered.wait(timeout=2.0)

        # Below slow_threshold_s, duplicate key passes the gate and is deduplicated by submit().
        d_dup = lane.admit_new_work(
            stalled_acq,
            None,
            op_id=OperationId("op-dup-below-thresh"),
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(5),
            binding_key=bkey,
            now_mono=100.5,
            op=LocalCommitOp.reserve_provisional(_make_reserve_req(stalled_acq), capabilities=_CAPS),
        )
        assert d_dup.admitted is True
        assert d_dup.enqueued is False
        assert d_dup.suppressed_reason is None
        assert d_dup.degraded_state.active is False

        pre_suppress_submits = submit_calls

        # Past slow_threshold_s, all three new-admission kinds are suppressed without calling submit().
        owner = _current_owner_identity()
        idle_act_req = PreemptibleActivateRequest(
            idle_instance_id=suppressed_idle_id,
            owner_instance_id=_AGENT_INST,
            runtime_id=runtime_id,
            runtime_generation=1,
            expected_record_rev=ExpectedRevision(Revision(2)),
            owner_identity=owner,
            process_identity=_guardian_identity(owner),
            resolved_gpu_ids=(1,),
            idle_config_revision=Revision(1),
            agent_config_revision=Revision(1),
            gpu_policy_revision=Revision(1),
            gpu_policy_fingerprint=_DIGEST_1,
            handoff_membership_rev=0,
            config_digest=_DIGEST_1,
            expires_mono=time.monotonic() + 60.0,
            expected_demand_revision=Revision(1),
        )
        suppressed_decisions = (
            lane.admit_new_work(
                suppressed_reserve_acq,
                None,
                op_id=OperationId("op-suppressed-reserve"),
                owner_instance_id=_AGENT_INST,
                executor_epoch=_EPOCH_2,
                registry_revision=Revision(5),
                binding_key=bkey,
                now_mono=101.2,
                op=LocalCommitOp.reserve_provisional(
                    ProvisionalReserveRequest(
                        project_id=ProjectId("proj-suppressed"),
                        shared_root=Path("/mnt/shared/proj-suppressed/.qexp"),
                        machine_name=_NODE_A,
                        binding_generation=_GEN_1,
                        task_id=TaskId("fedcba987654"),
                        group_name=None,
                        lane="gpu",
                        gpu_ids=(1,),
                        cpu_slots=None,
                        admission_role="primary",
                        admitted_as_borrow=False,
                        gpu_limit_gpus=1,
                        group_worker_set_epoch=None,
                        worker_state_epoch=None,
                        expected_registry_revision=Revision(5),
                        acquisition_id=suppressed_reserve_acq,
                    ),
                    capabilities=_CAPS,
                ),
            ),
            lane.admit_new_work(
                suppressed_gate_acq,
                ExpectedRevision(Revision(1)),
                op_id=OperationId("op-suppressed-gate"),
                owner_instance_id=_AGENT_INST,
                executor_epoch=_EPOCH_2,
                registry_revision=Revision(5),
                binding_key=bkey,
                tx_id=TxId("tx-suppressed"),
                request_id=RequestId("req-suppressed"),
                now_mono=101.2,
                op=LocalCommitOp.commit_send_gate(
                    suppressed_gate_acq,
                    ExpectedRevision(Revision(1)),
                    capabilities=_CAPS,
                    tx_id=TxId("tx-suppressed"),
                    epoch=_EPOCH_2,
                    request_id=RequestId("req-suppressed"),
                ),
            ),
            lane.admit_new_work(
                IdleCommitKey(suppressed_idle_id),
                None,
                op_id=OperationId("op-suppressed-idle"),
                owner_instance_id=_AGENT_INST,
                executor_epoch=_EPOCH_2,
                registry_revision=Revision(5),
                binding_key=None,
                now_mono=101.2,
                op=LocalCommitOp.activate_preemptible_lease_and_send(
                    idle_act_req,
                    capabilities=_CAPS,
                    handoff_check=lambda: HandoffFenceSnapshot(membership_rev=0, pending_count=0),
                    send_go=lambda: PreemptibleSendResult("definitely_unsent", "suppressed"),
                ),
            ),
        )
        expected_reason = agent_reason(AgentReasonCode.LOCAL_COMMIT_LANE_STALLED)
        for decision in suppressed_decisions:
            assert decision.admitted is False
            assert decision.enqueued is False
            assert decision.suppressed_reason == expected_reason
            assert decision.degraded_state.active is True
            assert decision.degraded_state.reason == expected_reason
            assert decision.degraded_state.stalled_op_id == stalled_op_id
        assert submit_calls == pre_suppress_submits

        # Ordinary submit() for non-admission reconciliation/cleanup remains independent.
        assert lane.submit(
            reconcile_acq,
            None,
            op_id=OperationId("op-reconcile-independent"),
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_2,
            registry_revision=Revision(5),
            binding_key=bkey,
            now_mono=101.3,
            op=LocalCommitOp(kind=LocalCommitKind.RELEASE_UNPREPARED_OFFER, fn=lambda _l: False),
        )
        assert submit_calls == pre_suppress_submits + 1

        # 3. Release stall: only stalled holder + reconciliation op run; suppressed ops never run.
        release.set()
        _wait_until(lambda: lane.in_flight_oldest_age(now_mono=200.0) == 0.0)
        completions = lane.drain_completions()
        assert [c.commit_key for c in completions] == [stalled_acq, reconcile_acq]
        assert ledger.get_responsibility(suppressed_reserve_acq) is None
        assert ledger.get_responsibility(suppressed_gate_acq) is None
        obs = ledger.observe_preemptible_lease_readonly()
        assert obs.present and obs.valid and obs.slot is not None and obs.slot.lease is None

        # 4. After recovery, admit_new_work() re-opens and commits normally.
        d_recovered = lane.admit_new_work(
            recovered_acq,
            None,
            op_id=OperationId("op-recovered"),
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_2,
            registry_revision=Revision(5),
            binding_key=bkey,
            op=LocalCommitOp.reserve_provisional(
                ProvisionalReserveRequest(
                    project_id=ProjectId("proj-recovered"),
                    shared_root=Path("/mnt/shared/proj-recovered/.qexp"),
                    machine_name=_NODE_A,
                    binding_generation=_GEN_1,
                    task_id=TaskId("abcdef123456"),
                    group_name=None,
                    lane="gpu",
                    gpu_ids=(1,),
                    cpu_slots=None,
                    admission_role="primary",
                    admitted_as_borrow=False,
                    gpu_limit_gpus=1,
                    group_worker_set_epoch=None,
                    worker_state_epoch=None,
                    expected_registry_revision=Revision(5),
                    acquisition_id=recovered_acq,
                ),
                capabilities=_CAPS,
            ),
        )
        assert d_recovered.admitted is True
        assert d_recovered.enqueued is True
        assert d_recovered.suppressed_reason is None
        assert d_recovered.degraded_state.active is False
        c_recovered = _wait_for_completion(lane)
        assert c_recovered.outcome == "committed"
        assert c_recovered.new_rev == Revision(1)
    finally:
        release.set()
        assert lane.stop(join_timeout_s=1.0) is True


def test_local_commit_lane_stale_send_gate_after_epoch_flip(tmp_path: Path) -> None:
    _, runtime_id, ledger = _make_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    acq_id = AcquisitionId("acq-stale-gate")
    bkey = BindingKey(runtime_id=runtime_id, project_id=_PROJ_A, binding_gen=_GEN_1)
    entered = threading.Event()
    release = threading.Event()

    def _delayed_gate(target_ledger: CapacityLedger) -> Any:
        entered.set()
        release.wait(timeout=5.0)
        return target_ledger.commit_send_gate(
            acq_id,
            ExpectedRevision(Revision(1)),
            capabilities=_CAPS,
            tx_id=_TX_1,
            epoch=_EPOCH_1,
            request_id=_REQ_1,
            blocking=False,
        )

    try:
        assert lane.submit(
            acq_id,
            None,
            op_id=_OP_1,
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(5),
            binding_key=bkey,
            op=LocalCommitOp.reserve_provisional(_make_reserve_req(acq_id), capabilities=_CAPS),
        )
        assert _wait_for_completion(lane).outcome == "committed"

        assert lane.submit(
            acq_id,
            ExpectedRevision(Revision(1)),
            op_id=_OP_2,
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(5),
            binding_key=bkey,
            tx_id=_TX_1,
            request_id=_REQ_1,
            op=LocalCommitOp(kind=LocalCommitKind.COMMIT_SEND_GATE, fn=_delayed_gate),
        )
        assert entered.wait(timeout=2.0)

        # Epoch flips E1 -> E2 before the slow gate commit finishes.
        release.set()
        completion = _wait_for_completion(lane)
        assert completion.outcome == "committed"
        assert completion.new_rev == Revision(2)
        assert completion.executor_epoch == _EPOCH_1

        ticket = SendGateTicket(
            acquisition_id=acq_id,
            committed_rev=completion.new_rev,
            tx_id=_TX_1,
            request_id=_REQ_1,
            executor_epoch=completion.executor_epoch,
            registry_revision=completion.registry_revision,
            binding_key=bkey,
            op_id=completion.op_id,
            owner_instance_id=completion.owner_instance_id,
        )
        current_authority = AuthoritySnapshot(
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_2,
            registry_revision=Revision(5),
            binding_key=bkey,
            binding_enabled=True,
        )
        claim_request = PortRequest(
            request_id=_REQ_1,
            tx_id=_TX_1,
            operation_kind=OperationKind.COMMIT_CLAIM,
            binding_key=bkey,
            canonical_shared_root=str(_SHARED_A),
            registry_revision=Revision(5),
            delegator_principal=PrincipalKind.LIVE_AGENT,
            actor_capabilities=effective_capabilities(PrincipalKind.WORKER, delegator=PrincipalKind.LIVE_AGENT),
            binding_enabled=True,
            source_revisions=MappingProxyType({}),
            payload=CommitClaimRequestPayload(
                task_id=_TASK_1,
                acquisition_id=acq_id,
                machine_name=_NODE_A,
                lane="gpu",
                expected_task_rev=ExpectedRevision(Revision(1)),
                claim_digest=_DIGEST_1,
                gpu_ids=(0,),
            ),
        )
        decision = CommitSendGate().verify_and_admit(ticket, current_authority, claim_request)
        assert isinstance(decision, StaleGateCompletion)
        assert decision.must_reconcile_tx is True
    finally:
        release.set()
        assert lane.stop(join_timeout_s=1.0) is True


def test_telemetry_writer_coalesces_monotonic_seq_and_drops_stale(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = MachinePaths.resolve(tmp_path / "rt", allow_volatile_for_test=True)
    paths.ensure_layout()
    real_replace = local_lanes_mod.atomic_replace_json
    seq10_started = threading.Event()
    seq10_release = threading.Event()
    written_seqs: list[int] = []
    written_lock = threading.Lock()

    def _wrapped_replace(path: Path, value: Any, **kwargs: Any) -> Any:
        seq = value.get("sample_seq")
        if seq == 10:
            seq10_started.set()
            seq10_release.wait(timeout=5.0)
        res = real_replace(path, value, **kwargs)
        with written_lock:
            written_seqs.append(seq)
        return res

    monkeypatch.setattr(local_lanes_mod, "atomic_replace_json", _wrapped_replace)
    writer = TelemetryWriter(paths)
    try:
        writer.publish_coalesced("health", 10, {"sample_seq": 10, "marker": "old"})
        assert seq10_started.wait(timeout=2.0)

        # While seq=10 is blocked in flight, seq=11 is replaced by seq=12.
        writer.publish_coalesced("health", 11, {"sample_seq": 11, "marker": "dropped"})
        writer.publish_coalesced("health", 12, {"sample_seq": 12, "marker": "latest"})
        loss_count, loss_channels = writer.coverage_loss_snapshot()
        assert loss_count >= 1
        assert "health" in loss_channels

        seq10_release.set()
        _wait_until(lambda: 12 in written_seqs)
        assert 11 not in written_seqs

        # Subsequent stale seq=9 and duplicate seq=12 must be dropped silently.
        writer.publish_coalesced("health", 9, {"sample_seq": 9, "marker": "stale"})
        writer.publish_coalesced("health", 12, {"sample_seq": 12, "marker": "dup"})
        time.sleep(0.05)

        on_disk = read_json_limited(
            paths.diagnostics_health_file,
            max_bytes=HEALTH_MAX_BYTES,
            record_type="control_plane_health",
        )
        assert on_disk["sample_seq"] == 12
        assert on_disk["marker"] == "latest"
        assert written_seqs == [10, 12]
    finally:
        seq10_release.set()
        assert writer.close(timeout_s=1.0) is True


def test_telemetry_writer_error_tracking_log_rotation_and_bounded_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = MachinePaths.resolve(tmp_path / "rt", allow_volatile_for_test=True)
    paths.ensure_layout()
    log_path = tmp_path / "logs" / "agent.log"
    woke = threading.Event()
    blocked_entered = threading.Event()
    blocked_release = threading.Event()

    def _failing_then_blocking(path: Path, value: Any, **kwargs: Any) -> Any:
        if value.get("mode") == "fail":
            raise OSError("disk full")
        blocked_entered.set()
        blocked_release.wait(timeout=10.0)
        return None

    monkeypatch.setattr(local_lanes_mod, "atomic_replace_json", _failing_then_blocking)
    writer = TelemetryWriter(paths, log_path=log_path, log_max_bytes=32, wake_callback=woke.set)
    try:
        writer.publish_coalesced("faults", 1, {"sample_seq": 1, "mode": "fail"})
        assert woke.wait(timeout=2.0)
        loss_count, loss_channels = writer.coverage_loss_snapshot()
        assert loss_count >= 1
        assert "faults" in loss_channels

        writer.append_log("0123456789abcdef0123")
        writer.append_log("ABCDEFGHIJKLMNOPQRST")
        _wait_until(lambda: log_path.with_name("agent.log.1").is_file() and log_path.is_file())
        assert log_path.stat().st_size <= 32
        assert log_path.with_name("agent.log.1").stat().st_size <= 32

        writer.publish_coalesced("instance", 2, {"sample_seq": 2, "mode": "block"})
        assert blocked_entered.wait(timeout=2.0)

        t0 = time.monotonic()
        closed = writer.close(timeout_s=0.2)
        elapsed = time.monotonic() - t0
        assert closed is False
        assert elapsed < 0.5
    finally:
        blocked_release.set()


def test_telemetry_writer_handoff_blocks_late_stale_replace_on_real_fsync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = MachinePaths.resolve(tmp_path / "rt-handoff", allow_volatile_for_test=True)
    paths.ensure_layout()
    real_fsync = os.fsync
    hook_lock = threading.Lock()
    first_fsync_claimed = False
    fsync_entered = threading.Event()
    fsync_release = threading.Event()

    def _hold_first_writer_fsync(fd: int) -> None:
        nonlocal first_fsync_claimed
        should_hold = False
        if threading.current_thread().name == "qexp-telemetry-writer" and stat.S_ISREG(os.fstat(fd).st_mode):
            with hook_lock:
                if not first_fsync_claimed:
                    first_fsync_claimed = True
                    should_hold = True
        if should_hold:
            fsync_entered.set()
            fsync_release.wait(timeout=5.0)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", _hold_first_writer_fsync)
    writer_1 = TelemetryWriter(paths)
    writer_1_thread = writer_1._thread
    writer_2: TelemetryWriter | None = None
    try:
        writer_1.publish_coalesced("health", 10, {"sample_seq": 10, "marker": "stale-10"})
        assert fsync_entered.wait(timeout=2.0)

        t0 = time.monotonic()
        closed_1 = writer_1.close(timeout_s=0.02)
        assert closed_1 is False
        assert time.monotonic() - t0 < 0.5

        writer_2 = TelemetryWriter(paths)
        writer_2.publish_coalesced("health", 12, {"marker": "fresh-12"})

        def _has_seq_12() -> bool:
            if not paths.diagnostics_health_file.is_file():
                return False
            data = read_json_limited(
                paths.diagnostics_health_file,
                max_bytes=HEALTH_MAX_BYTES,
                record_type="control_plane_health",
            )
            return data.get("sample_seq") == 12

        _wait_until(_has_seq_12)

        fsync_release.set()
        writer_1_thread.join(timeout=5.0)
        assert not writer_1_thread.is_alive()

        on_disk = read_json_limited(
            paths.diagnostics_health_file,
            max_bytes=HEALTH_MAX_BYTES,
            record_type="control_plane_health",
        )
        assert on_disk["sample_seq"] == 12
        assert on_disk["marker"] == "fresh-12"
        assert sorted(p.name for p in paths.diagnostics_dir.iterdir()) == [paths.diagnostics_health_file.name]
    finally:
        fsync_release.set()
        if writer_2 is not None:
            assert writer_2.close(timeout_s=1.0) is True
        writer_1_thread.join(timeout=5.0)


def test_telemetry_writer_enforces_authoritative_sample_seq(tmp_path: Path) -> None:
    paths = MachinePaths.resolve(tmp_path / "rt-seq-auth", allow_volatile_for_test=True)
    paths.ensure_layout()
    writer = TelemetryWriter(paths)
    try:
        # Omitted sample_seq is stamped from the authoritative argument.
        writer.publish_coalesced("health", 10, {"marker": "seq-10"})
        _wait_until(lambda: paths.diagnostics_health_file.is_file())
        first = read_json_limited(
            paths.diagnostics_health_file,
            max_bytes=HEALTH_MAX_BYTES,
            record_type="control_plane_health",
        )
        assert first["sample_seq"] == 10
        assert first["marker"] == "seq-10"

        # Mismatched snapshot sample_seq raises ValueError and leaves disk untouched.
        with pytest.raises(ValueError, match="snapshot sample_seq disagrees with publish sample_seq"):
            writer.publish_coalesced("health", 11, {"sample_seq": 9, "marker": "regress-9"})

        with pytest.raises(ValueError):
            writer.publish_coalesced("health", 11, {"sample_seq": True, "marker": "bool"})

        with pytest.raises(ValueError):
            writer.publish_coalesced("health", 0, {"marker": "zero"})

        time.sleep(0.05)
        after = read_json_limited(
            paths.diagnostics_health_file,
            max_bytes=HEALTH_MAX_BYTES,
            record_type="control_plane_health",
        )
        assert after["sample_seq"] == 10
        assert after["marker"] == "seq-10"
    finally:
        assert writer.close(timeout_s=1.0) is True


def test_fresh_python_lazy_agent_import_preserves_isolation() -> None:
    src_root = Path(__file__).resolve().parents[4] / "src"
    code = (
        f"import sys\nsys.path.insert(0, {str(src_root)!r})\n"
        "from qqtools.plugins.qexp import agent\n"
        "_ = agent.telemetry\n"
        "_ = agent.TelemetryReader\n"
        "_ = agent.FaultStore\n"
        "_ = agent.classify_lane_health\n"
        "loaded = sorted(sys.modules)\n"
        "forbidden_prefixes = (\n"
        "    'qqtools.plugins.qexp.machine',\n"
        "    'qqtools.plugins.qexp.isolation',\n"
        "    'qqtools.plugins.qexp.execution',\n"
        "    'qqtools.plugins.qexp.project',\n"
        "    'qqtools.plugins.qexp.projections',\n"
        "    'qqtools.plugins.qexp.app',\n"
        "    'qqtools.plugins.qexp.entry',\n"
        "    'qqtools.plugins.qexp.agent.state',\n"
        "    'qqtools.plugins.qexp.agent.local_lanes',\n"
        "    'qqtools.plugins.qexp.agent.reactor',\n"
        "    'qqtools.plugins.qexp.agent.daemon',\n"
        "    'qqtools.plugins.qexp_v2.',\n"
        ")\n"
        "bad = [m for m in loaded if any(m == p.rstrip('.') or m.startswith(p) for p in forbidden_prefixes)]\n"
        "assert not bad, f'forbidden modules loaded: {bad}'\n"
    )
    proc = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout!r} stderr={proc.stderr!r}"


def _open_fd_count() -> int:
    return len(os.listdir("/proc/self/fd"))


def _spawn_go_child(
    sentinel: Path,
    *,
    hold_alive: bool = False,
    new_session: bool = False,
) -> tuple[subprocess.Popen[bytes], int, int, int | None]:
    r_fd, w_fd = os.pipe()
    os.set_inheritable(r_fd, True)
    os.set_inheritable(w_fd, False)
    hold_r_fd: int | None = None
    hold_w_fd: int | None = None
    pass_fds: list[int] = [r_fd]
    if hold_alive:
        hold_r_fd, hold_w_fd = os.pipe()
        os.set_inheritable(hold_r_fd, True)
        os.set_inheritable(hold_w_fd, False)
        pass_fds.append(hold_r_fd)
    child_code = (
        "import os, sys; from pathlib import Path; "
        "fd = int(sys.argv[1]); sentinel = Path(sys.argv[2]); "
        "hold_fd = int(sys.argv[3]) if len(sys.argv) > 3 else None; "
        "b = os.read(fd, 1); os.close(fd); "
        "sentinel.write_text('GO', encoding='utf-8') if b == b'G' else None; "
        "os.read(hold_fd, 1) if (b == b'G' and hold_fd is not None) else None; "
        "os.close(hold_fd) if hold_fd is not None else None"
    )
    args = [sys.executable, "-c", child_code, str(r_fd), str(sentinel)]
    if hold_r_fd is not None:
        args.append(str(hold_r_fd))
    proc = subprocess.Popen(
        args,
        pass_fds=tuple(pass_fds),
        close_fds=True,
        start_new_session=new_session,
    )
    os.close(r_fd)
    if hold_r_fd is not None:
        os.close(hold_r_fd)
    return proc, r_fd, w_fd, hold_w_fd


def _make_signed_retry_receipt(
    idle_instance_id: IdleInstanceId,
    exit_receipt: dict[str, object],
    *,
    boot_id: BootId,
    failure_count: int = 0,
    exited_at: str | None = None,
) -> PreemptibleRetryReceipt:
    kind = exit_receipt["kind"]
    exit_code: int | None = None
    if kind == "exited":
        raw_code = exit_receipt["exit_code"]
        assert type(raw_code) is int
        exit_code = raw_code
        outcome = "succeeded" if exit_code == 0 else "failed"
    elif kind == "unstarted_sealed":
        outcome = "unstarted_sealed"
    else:
        outcome = "unknown"
    return PreemptibleRetryReceipt(
        idle_instance_id=idle_instance_id,
        outcome=outcome,
        exit_code=exit_code,
        exited_at=exited_at,
        failure_count=failure_count,
        next_retry_at=None,
        boot_id=boot_id,
        terminal_receipt_digest=Digest(canonical_json_digest(exit_receipt)),
    )


def _prepare_and_wait(
    lane: LocalCommitLane,
    *,
    idle_instance_id: IdleInstanceId,
    owner: LeaseOwnerIdentity,
    gpu_fp: Digest,
    cfg_digest: Digest,
    expected_demand_revision: Revision,
    visible_gpu_ids: tuple[int, ...] = (0, 1),
    op_id: str,
) -> PreemptiblePrepareCommitted:
    prep_req = PreemptiblePrepareRequest(
        idle_instance_id=idle_instance_id,
        owner_instance_id=_AGENT_INST,
        owner_identity=owner,
        runtime_generation=1,
        resolved_gpu_ids=(0,),
        idle_config_revision=Revision(1),
        agent_config_revision=Revision(1),
        gpu_policy_revision=Revision(1),
        gpu_policy_fingerprint=gpu_fp,
        expected_demand_revision=expected_demand_revision,
        handoff_membership_rev=0,
        config_digest=cfg_digest,
        stop_timeout_seconds=10.0,
    )
    handoff_ok = lambda: HandoffFenceSnapshot(membership_rev=0, pending_count=0)  # noqa: E731
    assert lane.submit(
        IdleCommitKey(idle_instance_id),
        None,
        op_id=OperationId(op_id),
        owner_instance_id=_AGENT_INST,
        executor_epoch=_EPOCH_1,
        registry_revision=Revision(1),
        binding_key=None,
        op=LocalCommitOp.begin_preemptible_lease(
            prep_req,
            capabilities=_CAPS,
            handoff_check=handoff_ok,
            visible_gpu_ids=visible_gpu_ids,
        ),
    )
    c_prep = _wait_for_completion(lane)
    assert c_prep.outcome == "committed" and isinstance(c_prep.payload, PreemptiblePrepareCommitted)
    return c_prep.payload


def test_option_c_revocation_before_go_forbids_child_sentinel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deterministic barrier proofs: post-ARMED revoke, true PREPARING reserve, degraded cutoff, queued cutoff."""
    owner = _current_owner_identity()
    guard_pi = _guardian_identity(owner)
    handoff_ok = lambda: HandoffFenceSnapshot(membership_rev=0, pending_count=0)  # noqa: E731
    visible = (0, 1)

    # Case 1: Post-ARMED-sync volatile gate.try_revoke() prevents b'G' and sentinel.
    paths_1, rid_1, ledger_1 = _make_ledger(tmp_path / "case1")
    gpu_fp_1, cfg_digest_1 = _write_idle_configs(paths_1, visible_gpu_ids=visible)
    real_persist_1 = ledger_1._persist_slot
    armed_synced_1 = threading.Event()
    resume_1 = threading.Event()

    def _pause_after_armed_1(slot: Any) -> Any:
        res = real_persist_1(slot)
        if slot.lease is not None and slot.lease.phase == "ARMED":
            armed_synced_1.set()
            resume_1.wait(timeout=5.0)
        return res

    monkeypatch.setattr(ledger_1, "_persist_slot", _pause_after_armed_1)
    lane_1 = LocalCommitLane(ledger_1, slow_threshold_s=5.0)
    try:
        iid_1 = IdleInstanceId("idle-rev-1")
        prep_1 = _prepare_and_wait(
            lane_1,
            idle_instance_id=iid_1,
            owner=owner,
            gpu_fp=gpu_fp_1,
            cfg_digest=cfg_digest_1,
            expected_demand_revision=Revision(0),
            visible_gpu_ids=visible,
            op_id="op-prep-1",
        )
        sentinel_1 = tmp_path / "sentinel-1.txt"
        child_1, _, w_fd_1, _ = _spawn_go_child(sentinel_1)
        gate_1 = PreemptibleGoGate(w_fd_1)
        act_req_1 = PreemptibleActivateRequest(
            idle_instance_id=iid_1,
            owner_instance_id=_AGENT_INST,
            runtime_id=rid_1,
            runtime_generation=1,
            expected_record_rev=ExpectedRevision(prep_1.slot.record_rev),
            owner_identity=owner,
            process_identity=guard_pi,
            resolved_gpu_ids=(0,),
            idle_config_revision=Revision(1),
            agent_config_revision=Revision(1),
            gpu_policy_revision=Revision(1),
            gpu_policy_fingerprint=gpu_fp_1,
            handoff_membership_rev=0,
            config_digest=cfg_digest_1,
            expires_mono=time.monotonic() + 30.0,
            expected_demand_revision=Revision(0),
        )
        dec_1 = lane_1.admit_new_work(
            IdleCommitKey(iid_1),
            ExpectedRevision(prep_1.slot.record_rev),
            op_id=OperationId("op-act-1"),
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(1),
            binding_key=None,
            op=LocalCommitOp.activate_preemptible_lease_and_send(
                act_req_1,
                capabilities=_CAPS,
                handoff_check=handoff_ok,
                send_go=gate_1.send_go,
                visible_gpu_ids=visible,
            ),
        )
        assert dec_1.admitted is True and dec_1.enqueued is True
        assert armed_synced_1.wait(timeout=2.0)
        assert gate_1.try_revoke() == "definitely_unsent"
        resume_1.set()
        c_act_1 = _wait_for_completion(lane_1)
        assert c_act_1.outcome == "rejected"
        assert isinstance(c_act_1.payload, PreemptibleActivateRejected)
        assert c_act_1.payload.armed_written is True
        assert c_act_1.payload.send_status == "definitely_unsent"
        assert child_1.wait(timeout=5.0) == 0
        assert not sentinel_1.exists()
    finally:
        resume_1.set()
        assert lane_1.stop(join_timeout_s=1.0) is True

    # Case 2: Training reserve_provisional against ACTUAL PREPARING lease records origin_phase == "PREPARING".
    paths_2, rid_2, ledger_2 = _make_ledger(tmp_path / "case2")
    gpu_fp_2, cfg_digest_2 = _write_idle_configs(paths_2, visible_gpu_ids=visible)
    lane_2 = LocalCommitLane(ledger_2)
    try:
        iid_2 = IdleInstanceId("idle-rev-2")
        prep_2 = _prepare_and_wait(
            lane_2,
            idle_instance_id=iid_2,
            owner=owner,
            gpu_fp=gpu_fp_2,
            cfg_digest=cfg_digest_2,
            expected_demand_revision=Revision(0),
            visible_gpu_ids=visible,
            op_id="op-prep-2",
        )
        assert prep_2.slot.lease is not None and prep_2.slot.lease.phase == "PREPARING"
        wait_res = ledger_2.reserve_provisional(_make_reserve_req(AcquisitionId("acq-race-2")), capabilities=_CAPS)
        assert isinstance(wait_res, WaitingForIdleExit)
        assert wait_res.demand_revision == Revision(1)
        obs_2 = ledger_2.observe_preemptible_lease_readonly()
        assert obs_2.slot is not None and obs_2.slot.lease is not None
        assert obs_2.slot.lease.phase == "STOPPING"
        assert obs_2.slot.lease.stop is not None
        assert obs_2.slot.lease.stop.origin_phase == "PREPARING"

        exit_receipt_2 = {
            "schema_version": 2,
            "idle_instance_id": iid_2.value,
            "runtime_id": rid_2.value,
            "kind": "unstarted_sealed",
            "pgid_absent_verified": True,
            "sender_sealed": True,
            "reason": "revoked_before_go",
            "observed_at": "2026-12-21T00:00:01Z",
        }
        rel_2 = ledger_2.release_preemptible_lease(
            iid_2,
            expected_record_rev=ExpectedRevision(obs_2.slot.record_rev),
            exit_receipt=exit_receipt_2,
            retry_receipt=_make_signed_retry_receipt(iid_2, exit_receipt_2, boot_id=owner.boot_id),
            capabilities=_CAPS,
        )
        assert isinstance(rel_2, PreemptibleTransitionCommitted) and rel_2.operation == "release"
    finally:
        assert lane_2.stop(join_timeout_s=1.0) is True

    # Case 3 (P1 #6): Degraded admission cutoff after ARMED sync rejects GO even with 30s req.expires_mono.
    paths_3, rid_3, ledger_3 = _make_ledger(tmp_path / "case3")
    gpu_fp_3, cfg_digest_3 = _write_idle_configs(paths_3, visible_gpu_ids=visible)
    real_persist_3 = ledger_3._persist_slot
    armed_synced_3 = threading.Event()
    resume_3 = threading.Event()

    def _pause_after_armed_3(slot: Any) -> Any:
        res = real_persist_3(slot)
        if slot.lease is not None and slot.lease.phase == "ARMED":
            armed_synced_3.set()
            resume_3.wait(timeout=5.0)
        return res

    monkeypatch.setattr(ledger_3, "_persist_slot", _pause_after_armed_3)
    lane_3 = LocalCommitLane(ledger_3, slow_threshold_s=0.15)
    try:
        iid_3 = IdleInstanceId("idle-rev-3")
        prep_3 = _prepare_and_wait(
            lane_3,
            idle_instance_id=iid_3,
            owner=owner,
            gpu_fp=gpu_fp_3,
            cfg_digest=cfg_digest_3,
            expected_demand_revision=Revision(0),
            visible_gpu_ids=visible,
            op_id="op-prep-3",
        )
        sentinel_3 = tmp_path / "sentinel-3.txt"
        child_3, _, w_fd_3, _ = _spawn_go_child(sentinel_3)
        gate_3 = PreemptibleGoGate(w_fd_3)
        act_req_3 = PreemptibleActivateRequest(
            idle_instance_id=iid_3,
            owner_instance_id=_AGENT_INST,
            runtime_id=rid_3,
            runtime_generation=1,
            expected_record_rev=ExpectedRevision(prep_3.slot.record_rev),
            owner_identity=owner,
            process_identity=guard_pi,
            resolved_gpu_ids=(0,),
            idle_config_revision=Revision(1),
            agent_config_revision=Revision(1),
            gpu_policy_revision=Revision(1),
            gpu_policy_fingerprint=gpu_fp_3,
            handoff_membership_rev=0,
            config_digest=cfg_digest_3,
            expires_mono=time.monotonic() + 30.0,
            expected_demand_revision=Revision(0),
        )
        dec_3 = lane_3.admit_new_work(
            IdleCommitKey(iid_3),
            ExpectedRevision(prep_3.slot.record_rev),
            op_id=OperationId("op-act-3"),
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(1),
            binding_key=None,
            op=LocalCommitOp.activate_preemptible_lease_and_send(
                act_req_3,
                capabilities=_CAPS,
                handoff_check=handoff_ok,
                send_go=gate_3.send_go,
                visible_gpu_ids=visible,
            ),
        )
        assert dec_3.admitted is True and dec_3.enqueued is True
        assert armed_synced_3.wait(timeout=2.0)
        _wait_until(lambda: lane_3.evaluate_degraded_state().active is True)
        resume_3.set()
        c_act_3 = _wait_for_completion(lane_3)
        assert c_act_3.outcome == "rejected"
        assert isinstance(c_act_3.payload, PreemptibleActivateRejected)
        assert c_act_3.payload.armed_written is True
        assert c_act_3.payload.send_status == "definitely_unsent"
        obs_3 = ledger_3.observe_preemptible_lease_readonly()
        assert obs_3.slot is not None and obs_3.slot.lease is not None
        assert obs_3.slot.lease.phase == "ARMED"
        assert child_3.wait(timeout=5.0) == 0
        assert not sentinel_3.exists()
    finally:
        resume_3.set()
        assert lane_3.stop(join_timeout_s=1.0) is True

    # Case 4 (P1 #6): Queued admission behind a slow op is rejected at cutoff while submit() still runs.
    paths_4, rid_4, ledger_4 = _make_ledger(tmp_path / "case4")
    gpu_fp_4, cfg_digest_4 = _write_idle_configs(paths_4, visible_gpu_ids=visible)
    lane_4 = LocalCommitLane(ledger_4, slow_threshold_s=0.15)
    slow_entered = threading.Event()
    slow_release = threading.Event()
    non_admission_ran = threading.Event()
    try:
        iid_4 = IdleInstanceId("idle-rev-4")
        prep_4 = _prepare_and_wait(
            lane_4,
            idle_instance_id=iid_4,
            owner=owner,
            gpu_fp=gpu_fp_4,
            cfg_digest=cfg_digest_4,
            expected_demand_revision=Revision(0),
            visible_gpu_ids=visible,
            op_id="op-prep-4",
        )
        assert lane_4.submit(
            AcquisitionId("acq-slow-holder"),
            None,
            op_id=OperationId("op-slow-holder"),
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(1),
            binding_key=None,
            op=LocalCommitOp(
                kind=LocalCommitKind.APPLY_TRANSITION,
                fn=lambda _lg: (slow_entered.set(), slow_release.wait(timeout=5.0), False)[2],
            ),
        )
        assert slow_entered.wait(timeout=2.0)

        sentinel_4 = tmp_path / "sentinel-4.txt"
        child_4, _, w_fd_4, _ = _spawn_go_child(sentinel_4)
        gate_4 = PreemptibleGoGate(w_fd_4)
        act_req_4 = PreemptibleActivateRequest(
            idle_instance_id=iid_4,
            owner_instance_id=_AGENT_INST,
            runtime_id=rid_4,
            runtime_generation=1,
            expected_record_rev=ExpectedRevision(prep_4.slot.record_rev),
            owner_identity=owner,
            process_identity=guard_pi,
            resolved_gpu_ids=(0,),
            idle_config_revision=Revision(1),
            agent_config_revision=Revision(1),
            gpu_policy_revision=Revision(1),
            gpu_policy_fingerprint=gpu_fp_4,
            handoff_membership_rev=0,
            config_digest=cfg_digest_4,
            expires_mono=time.monotonic() + 30.0,
            expected_demand_revision=Revision(0),
        )
        dec_4 = lane_4.admit_new_work(
            IdleCommitKey(iid_4),
            ExpectedRevision(prep_4.slot.record_rev),
            op_id=OperationId("op-act-4"),
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(1),
            binding_key=None,
            op=LocalCommitOp.activate_preemptible_lease_and_send(
                act_req_4,
                capabilities=_CAPS,
                handoff_check=handoff_ok,
                send_go=gate_4.send_go,
                visible_gpu_ids=visible,
            ),
        )
        assert dec_4.admitted is True and dec_4.enqueued is True
        assert lane_4.submit(
            AcquisitionId("acq-safety-progress"),
            None,
            op_id=OperationId("op-safety-progress"),
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(1),
            binding_key=None,
            op=LocalCommitOp(
                kind=LocalCommitKind.RELEASE_UNPREPARED_OFFER,
                fn=lambda _lg: (non_admission_ran.set(), True)[1],
            ),
        )
        _wait_until(lambda: lane_4.evaluate_degraded_state().active is True)
        slow_release.set()
        _wait_until(lambda: lane_4.in_flight_oldest_age() == 0.0)
        completions = lane_4.drain_completions()
        by_op = {c.op_id.value: c for c in completions}
        assert by_op["op-act-4"].outcome == "rejected"
        assert by_op["op-act-4"].reason == agent_reason(AgentReasonCode.LOCAL_COMMIT_LANE_STALLED)
        assert by_op["op-safety-progress"].outcome == "committed"
        assert non_admission_ran.is_set()
        assert child_4.wait(timeout=5.0) == 0
        assert not sentinel_4.exists()
        obs_4 = ledger_4.observe_preemptible_lease_readonly()
        assert obs_4.slot is not None and obs_4.slot.lease is not None
        assert obs_4.slot.lease.phase == "PREPARING"
    finally:
        slow_release.set()
        assert lane_4.stop(join_timeout_s=1.0) is True


def test_option_c_winning_go_blocks_training_until_verified_release(tmp_path: Path) -> None:
    """Winning b'G' runs live session-leader child; training waits until exit and verified release."""
    paths, runtime_id, ledger = _make_ledger(tmp_path)
    visible = (0, 1)
    gpu_fp, cfg_digest = _write_idle_configs(paths, visible_gpu_ids=visible)
    owner = _current_owner_identity()
    handoff_ok = lambda: HandoffFenceSnapshot(membership_rev=0, pending_count=0)  # noqa: E731
    iid = IdleInstanceId("idle-win-1")
    lane = LocalCommitLane(ledger)
    sentinel = tmp_path / "sentinel-win.txt"
    child, _, w_fd, hold_w_fd = _spawn_go_child(sentinel, hold_alive=True, new_session=True)
    assert hold_w_fd is not None
    try:
        child_obs = os_env.observe_exact_process(child.pid, 0, expected_boot_id=owner.boot_id.value)
        assert child_obs.stat is not None
        child_pgid = os.getpgid(child.pid)
        assert child_pgid == child.pid
        child_pg_ticks = child_obs.stat.start_time_ticks
        guard_pi = _guardian_identity(owner, pgid=child_pgid, pg_ticks=child_pg_ticks)

        prep = _prepare_and_wait(
            lane,
            idle_instance_id=iid,
            owner=owner,
            gpu_fp=gpu_fp,
            cfg_digest=cfg_digest,
            expected_demand_revision=Revision(0),
            visible_gpu_ids=visible,
            op_id="op-win-prep",
        )
        gate = PreemptibleGoGate(w_fd)
        assert lane.submit(
            IdleCommitKey(iid),
            ExpectedRevision(prep.slot.record_rev),
            op_id=OperationId("op-win-act"),
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(1),
            binding_key=None,
            op=LocalCommitOp.activate_preemptible_lease_and_send(
                PreemptibleActivateRequest(
                    idle_instance_id=iid,
                    owner_instance_id=_AGENT_INST,
                    runtime_id=runtime_id,
                    runtime_generation=1,
                    expected_record_rev=ExpectedRevision(prep.slot.record_rev),
                    owner_identity=owner,
                    process_identity=guard_pi,
                    resolved_gpu_ids=(0,),
                    idle_config_revision=Revision(1),
                    agent_config_revision=Revision(1),
                    gpu_policy_revision=Revision(1),
                    gpu_policy_fingerprint=gpu_fp,
                    handoff_membership_rev=0,
                    config_digest=cfg_digest,
                    expires_mono=time.monotonic() + 30.0,
                    expected_demand_revision=Revision(0),
                ),
                capabilities=_CAPS,
                handoff_check=handoff_ok,
                send_go=gate.send_go,
                visible_gpu_ids=visible,
            ),
        )
        c_act = _wait_for_completion(lane)
        assert c_act.outcome == "committed" and isinstance(c_act.payload, PreemptibleActivated)
        _wait_until(lambda: sentinel.is_file() and sentinel.read_text(encoding="utf-8") == "GO")
        assert child.poll() is None

        # While winning child is STILL ALIVE, training reserve yields WaitingForIdleExit & STOPPING.
        wait = ledger.reserve_provisional(_make_reserve_req(AcquisitionId("acq-after-go")), capabilities=_CAPS)
        assert isinstance(wait, WaitingForIdleExit)
        obs = ledger.observe_preemptible_lease_readonly()
        assert obs.slot is not None and obs.slot.lease is not None and obs.slot.lease.phase == "STOPPING"
        assert child.poll() is None

        # Release the hold pipe so the child exits cleanly.
        os.write(hold_w_fd, b"X")
        os.close(hold_w_fd)
        hold_w_fd = None
        assert child.wait(timeout=5.0) == 0

        exit_receipt = {
            "schema_version": 2,
            "idle_instance_id": iid.value,
            "runtime_id": runtime_id.value,
            "kind": "exited",
            "pgid_absent_verified": True,
            "process_group_id": child_pgid,
            "process_group_start_ticks": child_pg_ticks,
            "exit_code": 0,
            "observed_at": "2026-12-21T00:00:02Z",
        }
        rel = ledger.release_preemptible_lease(
            iid,
            expected_record_rev=ExpectedRevision(obs.slot.record_rev),
            exit_receipt=exit_receipt,
            retry_receipt=_make_signed_retry_receipt(
                iid,
                exit_receipt,
                boot_id=owner.boot_id,
                exited_at="2026-12-21T00:00:02Z",
            ),
            capabilities=_CAPS,
        )
        assert isinstance(rel, PreemptibleTransitionCommitted) and rel.operation == "release"
        res = ledger.reserve_provisional(_make_reserve_req(AcquisitionId("acq-after-rel")), capabilities=_CAPS)
        assert isinstance(res, ReservedProvisional)
    finally:
        if hold_w_fd is not None:
            try:
                os.close(hold_w_fd)
            except OSError:
                pass
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5.0)
        assert lane.stop(join_timeout_s=1.0) is True


def test_preemptible_go_gate_try_revoke_nonblocking_under_contention() -> None:
    baseline_fds = _open_fd_count()
    for _ in range(5):
        r_fd, w_fd = os.pipe()
        gate = PreemptibleGoGate(w_fd)
        try:
            assert os.get_blocking(w_fd) is False
            assert gate._lock.acquire(blocking=False)
            try:
                t0 = time.monotonic()
                res = gate.try_revoke()
                elapsed = time.monotonic() - t0
                assert res == "potentially_sent"
                assert elapsed < 0.05
            finally:
                gate._lock.release()
            assert gate.try_revoke() == "definitely_unsent"
            assert gate.send_go().status == "definitely_unsent"
        finally:
            gate.close()
            os.close(r_fd)

    # Finding 3: send_go() under lock contention must ALSO be non-blocking and fail closed as 'uncertain'.
    for _ in range(5):
        r_fd, w_fd = os.pipe()
        gate = PreemptibleGoGate(w_fd)
        try:
            assert gate._lock.acquire(blocking=False)
            try:
                t0 = time.monotonic()
                send_res = gate.send_go()
                elapsed = time.monotonic() - t0
                assert send_res.status == "uncertain"
                assert send_res.detail == "gate_lock_contended"
                assert elapsed < 0.05
            finally:
                gate._lock.release()
            # No byte was written to the pipe while contended.
            os.set_blocking(r_fd, False)
            with pytest.raises(BlockingIOError):
                os.read(r_fd, 1)
        finally:
            gate.close()
            os.close(r_fd)
    assert _open_fd_count() == baseline_fds


def test_r2_f5_busy_lock_yield_preserves_preemptible_go_gate_for_retry(tmp_path: Path) -> None:
    """Finding 5: BusyLockYield before activation checks must keep PreemptibleGoGate open for retry."""
    baseline_fds = _open_fd_count()
    owner = _current_owner_identity()
    guard_pi = _guardian_identity(owner)
    visible = (0, 1)
    paths, rid, ledger = _make_ledger(tmp_path / "rt-r2-f5-busy")
    gpu_fp, cfg_digest = _write_idle_configs(paths, visible_gpu_ids=visible)
    lane = LocalCommitLane(ledger, slow_threshold_s=1.0)
    r_fd, w_fd = os.pipe()
    gate = PreemptibleGoGate(w_fd)
    iid = IdleInstanceId("idle-r2-f5")
    handoff_ok = lambda: HandoffFenceSnapshot(membership_rev=0, pending_count=0)  # noqa: E731
    try:
        prep = _prepare_and_wait(
            lane,
            idle_instance_id=iid,
            owner=owner,
            gpu_fp=gpu_fp,
            cfg_digest=cfg_digest,
            expected_demand_revision=Revision(0),
            visible_gpu_ids=visible,
            op_id="op-r2-f5-prep",
        )
        act_req = PreemptibleActivateRequest(
            idle_instance_id=iid,
            owner_instance_id=_AGENT_INST,
            runtime_id=rid,
            runtime_generation=1,
            expected_record_rev=ExpectedRevision(prep.slot.record_rev),
            owner_identity=owner,
            process_identity=guard_pi,
            resolved_gpu_ids=(0,),
            idle_config_revision=Revision(1),
            agent_config_revision=Revision(1),
            gpu_policy_revision=Revision(1),
            gpu_policy_fingerprint=gpu_fp,
            handoff_membership_rev=0,
            config_digest=cfg_digest,
            expires_mono=time.monotonic() + 30.0,
            expected_demand_revision=prep.slot.demand_revision,
        )

        # Hold local_admission.lock from test thread so first lane attempt gets BusyLockYield.
        ext_lh = LockHierarchy()
        adm_key = LockKey("local", 40, paths.local_admission_lock)
        with ext_lh.exclusive(adm_key, blocking=True, create=True):
            op_busy = LocalCommitOp.activate_preemptible_lease_and_send(
                act_req,
                capabilities=_CAPS,
                handoff_check=handoff_ok,
                send_go=gate.send_go,
                visible_gpu_ids=visible,
            )
            dec_1 = lane.admit_new_work(
                IdleCommitKey(iid),
                ExpectedRevision(prep.slot.record_rev),
                op_id=_OP_1,
                owner_instance_id=_AGENT_INST,
                executor_epoch=_EPOCH_1,
                registry_revision=Revision(1),
                binding_key=None,
                op=op_busy,
            )
            assert dec_1.admitted is True
            done_1 = _wait_for_completion(lane)
            assert done_1.outcome == "busy_yield"

        # Retry with the SAME gate after releasing the lock -> must succeed and deliver b"G".
        op_retry = LocalCommitOp.activate_preemptible_lease_and_send(
            act_req,
            capabilities=_CAPS,
            handoff_check=handoff_ok,
            send_go=gate.send_go,
            visible_gpu_ids=visible,
        )
        dec_2 = lane.admit_new_work(
            IdleCommitKey(iid),
            ExpectedRevision(prep.slot.record_rev),
            op_id=_OP_2,
            owner_instance_id=_AGENT_INST,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(1),
            binding_key=None,
            op=op_retry,
        )
        assert dec_2.admitted is True
        done_2 = _wait_for_completion(lane)
        assert done_2.outcome == "committed"
        assert isinstance(done_2.payload, PreemptibleActivated)
        assert os.read(r_fd, 1) == b"G"
    finally:
        gate.close()
        os.close(r_fd)
        assert lane.stop(join_timeout_s=1.0) is True
    assert _open_fd_count() == baseline_fds


def test_preemptible_go_gate_edges_saturated_epipe_eio_and_concurrency(monkeypatch: pytest.MonkeyPatch) -> None:
    baseline_fds = _open_fd_count()

    # 1. Saturated pipe returns definitely_unsent without blocking.
    r_fd, w_fd = os.pipe()
    gate = PreemptibleGoGate(w_fd)
    try:
        assert os.get_blocking(w_fd) is False
        fcntl.fcntl(w_fd, fcntl.F_SETPIPE_SZ, 4096) if hasattr(fcntl, "F_SETPIPE_SZ") else None
        chunk = b"x" * 4096
        while True:
            try:
                os.write(w_fd, chunk)
            except BlockingIOError:
                break
        res = gate.send_go()
        assert res.status == "definitely_unsent"
        assert gate.try_revoke() == "definitely_unsent"
    finally:
        gate.close()
        os.close(r_fd)

    # 2. EPIPE (read end closed) returns definitely_unsent.
    r_fd, w_fd = os.pipe()
    os.close(r_fd)
    gate = PreemptibleGoGate(w_fd)
    try:
        res = gate.send_go()
        assert res.status == "definitely_unsent"
        assert gate.try_revoke() == "definitely_unsent"
    finally:
        gate.close()

    # 3. Injected EIO returns uncertain, try_revoke preserves potentially_sent, duplicate send never writes again.
    r_fd, w_fd = os.pipe()
    gate = PreemptibleGoGate(w_fd)
    write_calls = 0
    real_write = os.write

    def _inject_eio(fd: int, data: bytes) -> int:
        nonlocal write_calls
        if fd == w_fd:
            write_calls += 1
            raise OSError(errno.EIO, "injected io error")
        return real_write(fd, data)

    monkeypatch.setattr(os, "write", _inject_eio)
    try:
        first = gate.send_go()
        assert first.status == "uncertain"
        assert gate.try_revoke() == "potentially_sent"
        gate.close()
        assert gate.try_revoke() == "potentially_sent"
        second = gate.send_go()
        assert second.status == "uncertain"
        assert write_calls == 1
    finally:
        monkeypatch.setattr(os, "write", real_write)
        gate.close()
        os.close(r_fd)

    # 4. Two concurrent revokers + close-vs-send serialize cleanly without exception.
    r_fd, w_fd = os.pipe()
    gate = PreemptibleGoGate(w_fd)
    barrier = threading.Barrier(4)
    results: list[object] = []
    res_lock = threading.Lock()

    def _revoker() -> None:
        barrier.wait(timeout=2.0)
        r = gate.try_revoke()
        with res_lock:
            results.append(("revoke", r))

    def _closer() -> None:
        barrier.wait(timeout=2.0)
        gate.close()
        with res_lock:
            results.append(("close", None))

    def _sender() -> None:
        barrier.wait(timeout=2.0)
        r = gate.send_go()
        with res_lock:
            results.append(("send", r.status))

    threads = [
        threading.Thread(target=_revoker),
        threading.Thread(target=_revoker),
        threading.Thread(target=_closer),
        threading.Thread(target=_sender),
    ]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=2.0)
        assert len(results) == 4
        data = os.read(r_fd, 4)
        assert data in (b"", b"G")
        send_status = [val for kind, val in results if kind == "send"][0]
        if data == b"G":
            assert send_status == "sent"
            assert gate.try_revoke() == "potentially_sent"
        else:
            assert send_status == "definitely_unsent"
    finally:
        gate.close()
        os.close(r_fd)

    assert _open_fd_count() == baseline_fds


def test_telemetry_writer_idle_status_channel_and_cross_restart_seq(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = MachinePaths.resolve(tmp_path / "rt-idle-status", allow_volatile_for_test=True)
    paths.ensure_layout()
    writer_1 = TelemetryWriter(paths)
    writer_2: TelemetryWriter | None = None
    try:
        # Reject bare payload missing idle_job_status envelope.
        with pytest.raises(ValidationError, match="idle_job_status"):
            writer_1.publish_coalesced("idle_status", 1, {"state": "waiting"})

        # Reject writer metadata injected inside inner idle_job_status member.
        with pytest.raises(ValidationError, match="sample_seq"):
            writer_1.publish_coalesced("idle_status", 10, {"idle_job_status": {"sample_seq": 10, "state": "waiting"}})

        seq_1 = compose_monotonic_status_seq(startup_sequence=1, local_seq=42)
        inner = {"state": "waiting", "configured_gpus": [0]}
        writer_1.publish_coalesced("idle_status", seq_1, {"schema_version": 1, "idle_job_status": inner})
        writer_1.publish_coalesced("faults", 1, {"marker": "f"})
        writer_1.publish_coalesced("health", 1, {"marker": "h"})
        writer_1.publish_coalesced("instance", 1, {"marker": "i"})
        _wait_until(
            lambda: (
                paths.idle_job_status_file.is_file()
                and paths.diagnostics_faults_file.is_file()
                and paths.diagnostics_health_file.is_file()
                and paths.diagnostics_instance_file.is_file()
            )
        )
        assert sorted(p.name for p in paths.diagnostics_dir.iterdir()) == [
            "control-plane-health.json",
            "faults.json",
            "instance.json",
        ]
        on_disk = read_json_limited(
            paths.idle_job_status_file,
            max_bytes=IDLE_STATUS_MAX_BYTES,
            record_type="idle_job_status",
        )
        assert on_disk["sample_seq"] == seq_1
        assert on_disk["idle_job_status"] == inner
        assert "sample_seq" not in on_disk["idle_job_status"]

        # Exact 65,536-byte payload succeeds; 65,537-byte fails with coverage loss and preserves prior file.
        seq_exact = seq_1 + 1
        base_exact = {"sample_seq": seq_exact, "idle_job_status": {"state": "waiting", "pad": ""}}
        pad_len = IDLE_STATUS_MAX_BYTES - encoded_json_size(base_exact)
        exact_payload = {"idle_job_status": {"state": "waiting", "pad": "a" * pad_len}}
        assert encoded_json_size({"sample_seq": seq_exact, **exact_payload}) == IDLE_STATUS_MAX_BYTES
        writer_1.publish_coalesced("idle_status", seq_exact, exact_payload)
        _wait_until(
            lambda: (
                read_json_limited(
                    paths.idle_job_status_file,
                    max_bytes=IDLE_STATUS_MAX_BYTES,
                    record_type="idle_job_status",
                ).get("sample_seq")
                == seq_exact
            )
        )

        seq_over = seq_exact + 1
        over_payload = {"idle_job_status": {"state": "waiting", "pad": "b" * (pad_len + 1)}}
        assert encoded_json_size({"sample_seq": seq_over, **over_payload}) == IDLE_STATUS_MAX_BYTES + 1
        writer_1.publish_coalesced("idle_status", seq_over, over_payload)
        _wait_until(lambda: "idle_status" in writer_1.coverage_loss_snapshot()[1])
        preserved = read_json_limited(
            paths.idle_job_status_file,
            max_bytes=IDLE_STATUS_MAX_BYTES,
            record_type="idle_job_status",
        )
        assert preserved["sample_seq"] == seq_exact
        assert writer_1.close(timeout_s=1.0) is True

        # Post-enqueue inner dict mutation while worker is paused cannot inject sample_seq or corrupt disk JSON.
        real_replace = local_lanes_mod.atomic_replace_json
        paused_entered = threading.Event()
        paused_release = threading.Event()

        def _pause_health(path: Path, value: Any, **kwargs: Any) -> Any:
            if path == paths.diagnostics_health_file:
                paused_entered.set()
                paused_release.wait(timeout=5.0)
            return real_replace(path, value, **kwargs)

        monkeypatch.setattr(local_lanes_mod, "atomic_replace_json", _pause_health)
        writer_2 = TelemetryWriter(paths)
        writer_2.publish_coalesced("health", 5, {"marker": "pause"})
        assert paused_entered.wait(timeout=2.0)
        seq_2 = compose_monotonic_status_seq(startup_sequence=2, local_seq=1)
        mutable_inner: dict[str, Any] = {"state": "running", "note": "clean"}
        writer_2.publish_coalesced("idle_status", seq_2, {"schema_version": 1, "idle_job_status": mutable_inner})
        mutable_inner["sample_seq"] = 999
        mutable_inner["note"] = "mutated"
        paused_release.set()
        _wait_until(
            lambda: (
                read_json_limited(
                    paths.idle_job_status_file,
                    max_bytes=IDLE_STATUS_MAX_BYTES,
                    record_type="idle_job_status",
                ).get("sample_seq")
                == seq_2
            )
        )
        after_mut = read_json_limited(
            paths.idle_job_status_file,
            max_bytes=IDLE_STATUS_MAX_BYTES,
            record_type="idle_job_status",
        )
        assert "sample_seq" not in after_mut["idle_job_status"]
        assert after_mut["idle_job_status"]["note"] == "clean"
        monkeypatch.setattr(local_lanes_mod, "atomic_replace_json", real_replace)
        assert writer_2.close(timeout_s=1.0) is True

        # Cross-restart fresh writer: reset-to-1 fails against on-disk seq_2 and records coverage loss under "idle_status".
        writer_2 = TelemetryWriter(paths)
        writer_2.publish_coalesced("idle_status", 1, {"schema_version": 1, "idle_job_status": {"state": "stale"}})
        _wait_until(lambda: "idle_status" in writer_2.coverage_loss_snapshot()[1])
    finally:
        if writer_2 is not None:
            assert writer_2.close(timeout_s=1.0) is True


def test_telemetry_writer_sustained_snapshot_log_fairness_and_retired_mkdir_fence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Sustained snapshot replenishment cannot starve pending log lines.
    paths_1 = MachinePaths.resolve(tmp_path / "rt-sustained", allow_volatile_for_test=True)
    paths_1.ensure_layout()
    log_path = tmp_path / "sustained.log"
    real_replace = local_lanes_mod.atomic_replace_json
    writer_1 = TelemetryWriter(paths_1, log_path=log_path)
    seq_counter = 1

    def _replenish(path: Path, value: Any, **kwargs: Any) -> Any:
        nonlocal seq_counter
        res = real_replace(path, value, **kwargs)
        if seq_counter <= 20:
            seq_counter += 1
            writer_1.publish_coalesced("idle_status", seq_counter, {"idle_job_status": {"i": seq_counter}})
            writer_1.publish_coalesced("faults", seq_counter, {"i": seq_counter})
            writer_1.publish_coalesced("health", seq_counter, {"i": seq_counter})
            writer_1.publish_coalesced("instance", seq_counter, {"i": seq_counter})
        return res

    monkeypatch.setattr(local_lanes_mod, "atomic_replace_json", _replenish)
    try:
        writer_1.publish_coalesced("idle_status", 1, {"idle_job_status": {"i": 1}})
        writer_1.publish_coalesced("faults", 1, {"i": 1})
        writer_1.publish_coalesced("health", 1, {"i": 1})
        writer_1.publish_coalesced("instance", 1, {"i": 1})
        writer_1.append_log("bounded-fairness-line")
        _wait_until(lambda: log_path.is_file() and "bounded-fairness-line" in log_path.read_text(encoding="utf-8"))
    finally:
        monkeypatch.setattr(local_lanes_mod, "atomic_replace_json", real_replace)
        assert writer_1.close(timeout_s=1.0) is True

    # 2. Retired writer paused before mkdir does not create idle-job/ (directory starts absent).
    paths_2 = MachinePaths.resolve(tmp_path / "rt-retired-mkdir", allow_volatile_for_test=True)
    paths_2.ensure_layout()
    shutil.rmtree(paths_2.idle_job_dir)
    assert not paths_2.idle_job_dir.exists()
    real_ensure_dir = local_lanes_mod.ensure_directory
    before_mkdir = threading.Event()
    resume_mkdir = threading.Event()

    def _pause_mkdir(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path == paths_2.idle_job_dir:
            before_mkdir.set()
            resume_mkdir.wait(timeout=5.0)
        return real_ensure_dir(path, *args, **kwargs)

    monkeypatch.setattr(local_lanes_mod, "ensure_directory", _pause_mkdir)
    writer_2 = TelemetryWriter(paths_2)
    writer_2_thread = writer_2._thread
    try:
        writer_2.publish_coalesced("idle_status", 1, {"idle_job_status": {"state": "waiting"}})
        assert before_mkdir.wait(timeout=2.0)
        # Retire writer_2 before ensure_directory runs its fenced mkdir -> fence must block directory creation.
        assert writer_2.close(timeout_s=0.05) is False
        resume_mkdir.set()
        writer_2_thread.join(timeout=2.0)
        assert not writer_2_thread.is_alive()
        assert not paths_2.idle_job_dir.exists()
        assert not paths_2.idle_job_status_file.exists()
    finally:
        resume_mkdir.set()
        monkeypatch.setattr(local_lanes_mod, "ensure_directory", real_ensure_dir)

    # 3. Symlinked idle-job/ fails safely without writing into foreign target.
    paths_3 = MachinePaths.resolve(tmp_path / "rt-symlink-idle", allow_volatile_for_test=True)
    paths_3.ensure_layout()
    foreign_dir = tmp_path / "foreign-target"
    foreign_dir.mkdir(parents=True, exist_ok=True)
    if paths_3.idle_job_dir.exists():
        shutil.rmtree(paths_3.idle_job_dir)
    paths_3.idle_job_dir.symlink_to(foreign_dir)
    writer_3 = TelemetryWriter(paths_3)
    try:
        writer_3.publish_coalesced("idle_status", 1, {"idle_job_status": {"state": "waiting"}})
        _wait_until(lambda: "idle_status" in writer_3.coverage_loss_snapshot()[1])
        assert not (foreign_dir / "status.json").exists()
    finally:
        assert writer_3.close(timeout_s=1.0) is True
