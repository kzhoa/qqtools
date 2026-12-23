"""Integration tests for ``qexp_v2.agent.state`` and ``qexp_v2.agent.local_probes`` (Card G2-AG01)."""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent.local_probes import (
    GPU_PROBE_THREAD_NAME,
    IDLE_READ_DEFAULT_TIMEOUT_S,
    IDLE_READ_THREAD_NAME,
    GpuProbeRequest,
    GpuProbeSlot,
    GpuProbeSnapshot,
    IdleReadSlot,
    IdleReadSnapshot,
)
from qqtools.plugins.qexp.agent.state import (
    BindingRuntimeState,
    BorrowGrant,
    CommitKey,
    DegradedAdmissionState,
    IdleCommitKey,
    InFlightLocalCommit,
    LaneQuiescence,
    LocalCleanupKey,
    LocalCommitKind,
    MachineTimer,
    PendingLocalCleanup,
    PrimaryEmptinessProof,
    QuiescenceLane,
    ReactorState,
    RetainedCandidate,
)
from qqtools.plugins.qexp.isolation import BindingKey, LocalCleanupAckEvidence, LocalCleanupIntent
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AdmissionRole,
    AttemptId,
    BootId,
    Digest,
    Epoch,
    ExpectedRevision,
    HostId,
    Incarnation,
    InstanceId,
    Lane,
    MachineName,
    OperationId,
    ProcessIdentity,
    ProjectId,
    ReasonRef,
    RequestId,
    Revision,
    RuntimeId,
    TaskId,
    TxId,
    ValidationError,
)
from qqtools.plugins.qexp.machine import BorrowGrant as MachineBorrowGrant
from qqtools.plugins.qexp.machine import (
    CapacityLedger,
    ExternalVramObserver,
    GpuDiscovery,
    GpuPolicyStore,
    IdleInstanceId,
    LeaseOwnerIdentity,
    MachineConfigStore,
    MachinePaths,
    NvmlGpuSample,
    NvmlProcessMemory,
    PreemptibleLease,
    PreemptibleLeaseSlot,
    ProjectBinding,
)
from qqtools.plugins.qexp.storage import atomic_replace_json, os_env

_RUNTIME_ID = RuntimeId("a" * 64)
_INSTANCE_ID = InstanceId("b" * 32)
_IDLE_ID = IdleInstanceId("idle-ag01")
_DIGEST = Digest("c" * 64)
_OTHER_DIGEST = Digest("d" * 64)
_HOST_ID = HostId("host-ag01")
_BOOT_ID = BootId("550e8400-e29b-41d4-a716-446655440000")
_MACHINE = MachineName("m1")
_PROJECT = ProjectId("proj-ag01")
_TASK_ID = TaskId("0123456789ab")
_ATTEMPT_ID = AttemptId(_TASK_ID, 1)
_OP_ID = OperationId("op-ag01")
_GEN_1 = Incarnation("gen-1")
_TS = "2026-12-21T19:00:00Z"


def _binding_key(project: str = "proj-ag01", gen: str = "gen-1") -> BindingKey:
    return BindingKey(runtime_id=_RUNTIME_ID, project_id=ProjectId(project), binding_gen=Incarnation(gen))


def _project_binding(tmp_path: Path) -> ProjectBinding:
    return ProjectBinding(
        project_id=_PROJECT,
        shared_root="/mnt/shared/proj-ag01/.qexp",
        machine_name=_MACHINE,
        enabled=True,
        binding_generation=_GEN_1,
        runtime_id=_RUNTIME_ID,
        runtime_root=os.fspath(tmp_path),
    )


def _reactor_state(**overrides: object) -> ReactorState:
    kwargs: dict[str, object] = {
        "runtime_id": _RUNTIME_ID,
        "instance_id": _INSTANCE_ID,
        "startup_sequence": 1,
        "host_id": _HOST_ID,
        "boot_id": _BOOT_ID,
        "pid": os.getpid(),
        "start_ticks": 42,
        "executor_epoch": Epoch(1),
    }
    kwargs.update(overrides)
    return ReactorState(**kwargs)  # type: ignore[arg-type]


def _wait_for(predicate, *, timeout_s: float = 3.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError(f"condition did not become true within {timeout_s}s")


def _active_thread_names() -> set[str]:
    return {t.name for t in threading.enumerate()}


class _FakeNvmlProvider:
    def __init__(self, samples: Mapping[int, NvmlGpuSample]) -> None:
        self._samples = samples
        self.calls: list[tuple[int, ...]] = []

    def sample_gpus(self, gpu_ids: Sequence[int]) -> Mapping[int, NvmlGpuSample] | None:
        self.calls.append(tuple(gpu_ids))
        return self._samples


def _spawn_idle_pg_with_child() -> tuple[subprocess.Popen[bytes], int, int, int]:
    script = (
        "import subprocess, sys, time; "
        "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        "print(c.pid, flush=True); time.sleep(60)"
    )
    leader = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, start_new_session=True)
    assert leader.stdout is not None
    child_pid = int(leader.stdout.readline().decode("ascii").strip())
    leader_stat = os_env.observe_process_identity(leader.pid)
    assert leader_stat.stat is not None
    return leader, leader.pid, leader_stat.stat.start_time_ticks, child_pid


def _write_armed_idle_lease(paths: MachinePaths, *, pgid: int, pg_ticks: int, gpu_ids: tuple[int, ...]) -> None:
    scope = os_env.current_process_scope()
    owner = LeaseOwnerIdentity(
        host_id=scope.host_id,
        boot_id=BootId(scope.boot_id),
        pid_ns=scope.pid_ns_inode,
        pid=os.getpid(),
        start_ticks=100,
    )
    proc_id = ProcessIdentity(
        host_id=HostId(scope.host_id),
        boot_id=BootId(scope.boot_id),
        pid_ns=scope.pid_ns_inode,
        wrapper_pid=None,
        wrapper_start_ticks=None,
        process_group_id=pgid,
        process_group_start_ticks=pg_ticks,
    )
    lease = PreemptibleLease(
        lease_kind="idle_job",
        idle_instance_id=_IDLE_ID,
        owner_instance_id=_INSTANCE_ID,
        owner_identity=owner,
        phase="ARMED",
        created_at=_TS,
        updated_at=_TS,
        resolved_gpu_ids=gpu_ids,
        idle_config_revision=Revision(1),
        agent_config_revision=Revision(1),
        gpu_policy_revision=Revision(1),
        gpu_policy_fingerprint=_DIGEST,
        demand_revision_at_prepare=Revision(0),
        handoff_membership_rev=0,
        config_digest=_DIGEST,
        stop_timeout_seconds=10.0,
        process_identity=proc_id,
    )
    slot = PreemptibleLeaseSlot(
        schema_version=2,
        runtime_id=_RUNTIME_ID,
        runtime_generation=1,
        record_rev=Revision(2),
        demand_revision=Revision(0),
        lease=lease,
        retry_receipt=None,
    )
    atomic_replace_json(paths.preemptible_lease_file, slot.to_dict(), max_bytes=16_384, mode=0o644)


# ---------------------------------------------------------------------------
# agent/state.py validation, backwards-compatibility & invariants
# ---------------------------------------------------------------------------


def test_state_preserves_existing_five_types_and_borrow_grant_identity() -> None:
    idle_key = IdleCommitKey(idle_instance_id=_IDLE_ID)
    assert isinstance(idle_key, IdleCommitKey)
    assert CommitKey == (AcquisitionId | IdleCommitKey)
    assert BorrowGrant is MachineBorrowGrant

    degraded = DegradedAdmissionState(
        active=True,
        reason=ReasonRef("agent", "local_commit_lane_stalled"),
        since_mono=1.5,
        stalled_op_id=_OP_ID,
        stale_completion_count=2,
    )
    assert degraded.active is True
    assert degraded.stale_completion_count == 2

    in_flight = InFlightLocalCommit(
        commit_key=AcquisitionId("acq-1"),
        expected_rev=ExpectedRevision(Revision(1)),
        op_id=_OP_ID,
        owner_instance_id=_INSTANCE_ID,
        executor_epoch=Epoch(2),
        registry_revision=Revision(5),
        binding_key=_binding_key(),
        kind=LocalCommitKind.COMMIT_SEND_GATE,
        submitted_mono=3.0,
        tx_id=TxId("tx-1"),
        request_id=RequestId("req-1"),
    )
    assert in_flight.kind is LocalCommitKind.COMMIT_SEND_GATE
    with pytest.raises(dataclasses.FrozenInstanceError):
        in_flight.submitted_mono = 4.0  # type: ignore[misc]
    with pytest.raises(ValidationError):
        IdleCommitKey(idle_instance_id=_INSTANCE_ID)  # type: ignore[arg-type]


def test_state_new_types_and_reactor_invariants(tmp_path: Path) -> None:
    # Exact 4 quiescence lanes
    assert [lane.value for lane in QuiescenceLane] == ["scheduler", "authority", "obligations", "publication"]
    assert len(QuiescenceLane) == 4

    # No pending_launches duplicate mirror on ReactorState
    field_names = {f.name for f in dataclasses.fields(ReactorState)}
    assert "pending_launches" not in field_names

    # startup_sequence must be strict int >= 1
    with pytest.raises(ValidationError):
        _reactor_state(startup_sequence=0)
    with pytest.raises(ValidationError):
        _reactor_state(startup_sequence=-3)
    with pytest.raises(ValidationError):
        _reactor_state(startup_sequence=True)

    # LocalCleanupKey + PendingLocalCleanup validation and mismatch rejection
    bk = _binding_key()
    cleanup_key = LocalCleanupKey(bk, _OP_ID, _TASK_ID, Revision(3))
    assert cleanup_key.project_id == _PROJECT
    intent = LocalCleanupIntent(
        obligation_id=_OP_ID,
        task_id=_TASK_ID,
        cleanup_revision=Revision(3),
        required_local_machine=_MACHINE,
        expected_attempt_ids=(_ATTEMPT_ID,),
        shared_proof_kind="task_cleaned_tombstone",
        shared_proof_ref="ref-1",
        shared_proof_digest=_DIGEST,
    )
    ack = LocalCleanupAckEvidence(
        proof_kind="cleanup_receipt",
        receipt_id="rcpt-1",
        receipt_digest=_OTHER_DIGEST,
        cleaned_acquisition_ids=(AcquisitionId("acq-1"),),
        verified_attempt_ids=(_ATTEMPT_ID,),
        completed_at=_TS,
    )
    pending = PendingLocalCleanup(cleanup_key, intent, stage="ack_in_flight", ack_evidence=ack, defer_until_mono=10.0)
    assert pending.retry_count == 0
    with pytest.raises(ValidationError, match="must match"):
        PendingLocalCleanup(LocalCleanupKey(bk, OperationId("other-op"), _TASK_ID, Revision(3)), intent)
    with pytest.raises(ValidationError):
        PendingLocalCleanup(cleanup_key, intent, stage="bogus")  # type: ignore[arg-type]

    # LaneQuiescence, RetainedCandidate, PrimaryEmptinessProof, MachineTimer
    lq = LaneQuiescence("quiescent", updated_mono=1.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        lq.state = "active"  # type: ignore[misc]
    cand = RetainedCandidate(_TASK_ID, Lane.GPU, AdmissionRole.PRIMARY, _OP_ID, 2.0, _DIGEST)
    proof = PrimaryEmptinessProof(bk, Revision(4), 7, _DIGEST, 2.5, lane=Lane.GPU)
    assert proof.binding_gen == _GEN_1
    timer = MachineTimer("maintenance", due_mono=12.0, idle_blocking=True)
    assert timer.idle_blocking is True
    with pytest.raises(ValidationError):
        MachineTimer("", due_mono=1.0)

    # BindingRuntimeState & ReactorState wiring
    brs = BindingRuntimeState(
        binding=_project_binding(tmp_path),
        residency="dormant",
        lane_states={QuiescenceLane.SCHEDULER: lq},
        retained_candidates={(Lane.GPU, AdmissionRole.PRIMARY): cand},
        primary_emptiness_proof=proof,
        last_cold_probe_mono=1.25,
        snapshot_overdue=True,
    )
    assert brs.binding_key == bk
    assert brs.binding_gen == _GEN_1
    assert brs.dormant is True
    assert brs.primary_emptiness == proof

    rs = _reactor_state(
        startup_sequence=5,
        cold_census_complete=True,
        bindings={bk: brs},
        pending_local_cleanups={cleanup_key: pending},
        machine_timers={"maintenance": timer},
        sample_seq=9,
    )
    assert rs.startup_sequence == 5
    assert rs.cold_census_complete is True
    assert rs.bindings[bk] is brs


# ---------------------------------------------------------------------------
# agent/local_probes.py physical isolation, busy drop, unknown, VRAM exclusion
# ---------------------------------------------------------------------------


def test_probe_slots_have_distinct_thread_names_and_never_block_each_other() -> None:
    gate = threading.Event()
    entered = threading.Event()

    def _stalled_gpu_probe(req: GpuProbeRequest) -> GpuProbeSnapshot:
        entered.set()
        gate.wait(timeout=5.0)
        return GpuProbeSnapshot.unknown(observed_mono=time.monotonic(), reason=ReasonRef("agent", "released"))

    gpu_slot = GpuProbeSlot(probe_fn=_stalled_gpu_probe)
    idle_slot = IdleReadSlot()
    try:
        names = _active_thread_names()
        assert GPU_PROBE_THREAD_NAME in names
        assert IDLE_READ_THREAD_NAME in names
        assert GPU_PROBE_THREAD_NAME != IDLE_READ_THREAD_NAME

        assert gpu_slot.submit(GpuProbeRequest(runtime_id=_RUNTIME_ID)) is True
        assert entered.wait(timeout=2.0)
        assert gpu_slot.is_busy() is True
        # Busy drop: second submit returns False instead of queuing.
        assert gpu_slot.submit(GpuProbeRequest(runtime_id=_RUNTIME_ID)) is False

        # While GpuProbeSlot is completely stalled, IdleReadSlot responds immediately.
        t0 = time.monotonic()
        val = idle_slot.read_before(lambda: "idle-ok", timeout_s=IDLE_READ_DEFAULT_TIMEOUT_S)
        elapsed = time.monotonic() - t0
        assert val == "idle-ok"
        assert elapsed < 0.045

        gate.set()
        _wait_for(lambda: not gpu_slot.is_busy())
        drained = gpu_slot.drain_latest(now_mono=time.monotonic(), max_age_s=5.0)
        assert drained is not None and drained.is_unknown
    finally:
        gate.set()
        assert gpu_slot.close(timeout_s=1.0) is True
        assert idle_slot.close(timeout_s=1.0) is True
        # Idempotent second close
        assert gpu_slot.close(timeout_s=0.2) is True
        assert idle_slot.close(timeout_s=0.2) is True
    after_names = _active_thread_names()
    assert GPU_PROBE_THREAD_NAME not in after_names
    assert IDLE_READ_THREAD_NAME not in after_names


def test_gpu_probe_exception_and_stale_result_produce_unknown() -> None:
    def _boom(req: GpuProbeRequest) -> GpuProbeSnapshot:
        raise RuntimeError("nvml_exploded")

    gpu_slot = GpuProbeSlot(probe_fn=_boom)
    try:
        assert gpu_slot.trigger(GpuProbeRequest(runtime_id=_RUNTIME_ID)) is True
        _wait_for(lambda: not gpu_slot.is_busy())
        snap = gpu_slot.drain_latest(now_mono=time.monotonic(), max_age_s=5.0)
        assert snap is not None
        assert snap.is_unknown is True
        assert snap.reason == ReasonRef("agent", "gpu_probe_runtimeerror")

        # Past deadline returns unknown
        late_slot = GpuProbeSlot(
            probe_fn=lambda req: GpuProbeSnapshot(
                status="available",
                observed_mono=time.monotonic(),
                observed_at=_TS,
                visible_gpu_ids=(0,),
                draining_gpu_ids=(),
                external_busy_gpu_ids=(),
                idle_excluded_gpu_ids=(),
                external_vram_policy="prefer-clean",
                policy_revision=Revision(1),
            )
        )
        try:
            assert late_slot.submit(GpuProbeRequest(runtime_id=_RUNTIME_ID, deadline_mono=0.0)) is True
            _wait_for(lambda: not late_slot.is_busy())
            timed_out = late_slot.drain_latest(now_mono=time.monotonic(), max_age_s=5.0)
            assert timed_out is not None and timed_out.is_unknown
            assert timed_out.reason == ReasonRef("agent", "gpu_probe_timeout")
        finally:
            assert late_slot.close(timeout_s=1.0) is True
    finally:
        assert gpu_slot.close(timeout_s=1.0) is True


def test_gpu_probe_excludes_verified_armed_idle_pids_and_preserves_other_external_vram(tmp_path: Path) -> None:
    paths = MachinePaths.resolve(tmp_path / "rt", allow_volatile_for_test=True)
    paths.ensure_layout()
    cfg = MachineConfigStore(paths)
    ledger = CapacityLedger(paths, runtime_id=_RUNTIME_ID, runtime_generation=1)
    gpu_store = GpuPolicyStore(paths, discover_fn=lambda: GpuDiscovery((0, 3), "available"), env={})

    leader, l_pid, l_ticks, idle_child_pid = _spawn_idle_pg_with_child()
    gpu_slot: GpuProbeSlot | None = None
    try:
        _write_armed_idle_lease(paths, pgid=l_pid, pg_ticks=l_ticks, gpu_ids=(3,))
        ext_pid = 987654
        idle_mib = 16_000
        other_mib = 4_096
        provider = _FakeNvmlProvider(
            {
                0: NvmlGpuSample(0, 0, ()),
                3: NvmlGpuSample(
                    3,
                    idle_mib + other_mib,
                    (
                        NvmlProcessMemory(idle_child_pid, idle_mib, "compute"),
                        NvmlProcessMemory(ext_pid, other_mib, "compute"),
                    ),
                ),
            }
        )
        observer = ExternalVramObserver(paths, cfg, ledger, nvml_provider=provider)
        gpu_slot = GpuProbeSlot(gpu_store, observer)
        assert gpu_slot.submit(GpuProbeRequest(runtime_id=_RUNTIME_ID, external_vram_threshold_mib=1024)) is True
        _wait_for(lambda: not gpu_slot.is_busy())
        snap = gpu_slot.drain_latest(now_mono=time.monotonic(), max_age_s=5.0)
        assert snap is not None
        assert snap.status == "available"
        assert snap.is_unknown is False
        assert snap.gpu_context is not None
        assert snap.gpu_view is not None
        assert snap.external_vram is not None
        assert snap.visible_gpu_ids == (0, 3)
        assert snap.idle_excluded_gpu_ids == (3,)
        # Only verified Idle child PID is subtracted; unrelated external process stays counted.
        assert snap.external_vram.per_gpu_external_mib == {0: 0, 3: other_mib}
        assert snap.external_busy_gpu_ids == (3,)
    finally:
        if gpu_slot is not None:
            assert gpu_slot.close(timeout_s=1.0) is True
        try:
            os.killpg(leader.pid, 9)
        except ProcessLookupError:
            pass
        leader.wait(timeout=5.0)


def test_idle_read_slot_50ms_timeout_discards_late_result_and_prevents_stale_leak() -> None:
    release = threading.Event()
    finished = threading.Event()
    idle_slot = IdleReadSlot()
    try:

        def _slow_read() -> str:
            release.wait(timeout=2.0)
            finished.set()
            return "stale-late-payload"

        t0 = time.monotonic()
        timed_out_res = idle_slot.read_before(_slow_read, timeout_s=IDLE_READ_DEFAULT_TIMEOUT_S)
        elapsed = time.monotonic() - t0
        assert timed_out_res is None
        assert 0.04 <= elapsed < 0.25
        # While slow read is still running, subsequent submit drops cleanly.
        assert idle_slot.is_busy() is True
        assert idle_slot.submit(lambda: "dropped") is False

        release.set()
        assert finished.wait(timeout=2.0)
        _wait_for(lambda: not idle_slot.is_busy())
        # Late payload MUST be discarded and never appear in drain_latest().
        assert idle_slot.drain_latest() is None

        # Next fresh read returns only its own payload.
        fresh = idle_slot.read_before(lambda: "fresh-payload", timeout_s=IDLE_READ_DEFAULT_TIMEOUT_S)
        assert fresh == "fresh-payload"
        assert idle_slot.drain_latest() is None

        # Snapshot validation check
        snap = IdleReadSnapshot.unknown(seq=1, observed_mono=1.0, timed_out=True)
        assert snap.timed_out is True and snap.config is None
    finally:
        release.set()
        assert idle_slot.close(timeout_s=1.0) is True
