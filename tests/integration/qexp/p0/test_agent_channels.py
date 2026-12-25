"""P0 fault-injection invariants for agent async channels, D-state SLA, telemetry budgets, and I/O guards.

Covers ``08-agent.md`` §6.1-§6.5 and §7 veto slices (``P0-C1``, ``P0-C2``, ``P0-C4``, ``P0-C6``):
1. ``P0-C1``: Real 20s-stalled ``LocalCommitLane`` and ``TelemetryWriter`` isolation,
   ``degraded / no-new-admission`` latching (rejecting ``reserve_provisional``,
   ``CommitSendGate``, and ``PreemptibleLease`` activation), ``< 1.0s`` Phase 0 consumption
   and Rank ``60`` ``LOCK_NB`` ``SIGTERM -> SIGKILL`` delivery, ``AuthoritySnapshot``
   ``stale_completion`` rejection (epoch bump and ``binding_enabled=False``) preserving
   new-epoch capacity and active ``stop_intent``, monotonic ``TelemetryWriter`` coalescing
   and out-of-order rejection, and ``<= 3.0s`` monotonic ``AgentDaemon`` ``SIGTERM`` shutdown
   with zero ``fence_epoch()`` calls.
2. ``P0-C2``: Real ``PooledWorkerPort`` 2-hung (``SIGSTOP``) workers + healthy project B
   completing renewal (``SyncRunningAttempt``) and Primary Claim (``ObserveCandidates`` ->
   ``CommitClaim``) end-to-end in ``< 15.0s``; 4-hung cross-restart slot preservation
   (``free_slot_count == 0``, ``envelope == "exceeded"``, zero 5th worker, local safety path,
   local capacity release, ``SIGTERM`` shutdown, plus dedicated assertion for
   ``executor_hang_limit_exceeded``); 65+ enabled binding fair rotation without cursor pinning
   plus single-source exception isolation.
3. ``P0-C4``: Single-project ``PublishMachineSnapshot`` overdue keeping global
   ``heartbeat.state == "healthy"``, late-old ``publication_sequence`` rejection vs strictly
   newer resolution, 5,000-binding O(1) ``roster_cursor`` + 129th fault overflow strictly
   ``<= 131,072`` bytes, cross-file ``sample_seq`` / ``instance_id`` ``partial`` coverage,
   and read-only ``SIGSTOP`` ``progress_evidence_stale`` detection without killing the child.
4. ``P0-C6``: ``forbid_root_io_guard(..., process_wide=True)`` zero-``lstat`` install covering
   main + all 4 named local I/O isolation threads (strict thread-name whitelist),
   ``LockHierarchy`` partial order (ascending, inversions, cross-domain, cross-thread release,
   zero Rank 18), and ``python -I`` module / PEP 562 lazy import isolation probes.
"""

from __future__ import annotations

import ast
import os
import select
import signal
import subprocess
import sys
import textwrap
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.agent import local_lanes as local_lanes_mod
from qqtools.plugins.qexp.agent.daemon import (
    AgentDaemon,
    AgentDaemonConfig,
    AgentRunResult,
    LocalSchedulerAuthorityLockRank,
)
from qqtools.plugins.qexp.agent.dispatch import ClaimProposal, DispatchCoordinator
from qqtools.plugins.qexp.agent.idle_controller import IdleController
from qqtools.plugins.qexp.agent.local_lanes import (
    LocalCommitCompletion,
    LocalCommitLane,
    LocalCommitOp,
    TelemetryWriter,
)
from qqtools.plugins.qexp.agent.local_probes import (
    GPU_PROBE_THREAD_NAME,
    IDLE_READ_THREAD_NAME,
    GpuProbeRequest,
    GpuProbeSlot,
    GpuProbeSnapshot,
    IdleReadSlot,
)
from qqtools.plugins.qexp.agent.reactor import AgentReactor
from qqtools.plugins.qexp.agent.state import BindingRuntimeState, IdleCommitKey, LocalCommitKind, ReactorState
from qqtools.plugins.qexp.agent.sync_adapter import AgentExecutionSyncSink, AgentResponsibilitySink, BindingContext
from qqtools.plugins.qexp.agent.telemetry import (
    DIAGNOSTICS_DIR_NAME,
    FAULTS_FILENAME,
    FAULTS_MAX_BYTES,
    HEALTH_FILENAME,
    HEALTH_MAX_BYTES,
    INSTANCE_FILENAME,
    INSTANCE_MAX_BYTES,
    AgentReasonCode,
    FaultStore,
    RosterCursor,
    TelemetryReader,
    VerifiedProcessIdentity,
    agent_reason,
    build_instance_payload,
    classify_lane_health,
)
from qqtools.plugins.qexp.agent.telemetry.faults import ROSTER_CURSOR_MAX_BYTES
from qqtools.plugins.qexp.agent.working_set import WorkingSetManager
from qqtools.plugins.qexp.execution import (
    AttemptSupervisor,
    EvidenceBundle,
    ExitRecord,
    ProbeVerdict,
    SharedAttemptObservation,
    SubmitSharedSync,
    create_or_load_termination_decision,
    delete_attempt_evidence_slice,
    mark_termination_shared_committed,
    mark_termination_superseded,
    plan_attempt_reconciliation,
    probe_process_group,
    read_termination_decision,
    step_termination_signal,
    verify_attempt_evidence_absent_and_attest,
    write_exit,
)
from qqtools.plugins.qexp.execution import ports as exec_ports
from qqtools.plugins.qexp.execution.termination import TerminationState
from qqtools.plugins.qexp.isolation import (
    OPERATION_CONTRACTS,
    PROTOCOL_VERSION,
    WORKER_SLOT_CAPACITY,
    AdmitSend,
    BindingKey,
    CommitClaimRequestPayload,
    CommitClaimResponsePayload,
    ContractViolationError,
    IsolationReasonCode,
    ObserveCandidatesRequestPayload,
    ObserveCandidatesResponsePayload,
    ObserveScopeStateRequestPayload,
    ObserveScopeStateResponsePayload,
    OperationKind,
    PooledWorkerPort,
    PoolHealthSnapshot,
    PortEvent,
    PortRequest,
    PublishMachineSnapshotRequestPayload,
    PublishMachineSnapshotResponsePayload,
    SlotLockTable,
    SlotOwnerTag,
    StopEpochSummary,
    SubmitReceipt,
    SyncRunningAttemptResponsePayload,
    ValidateAndRenewRegistrationRequestPayload,
    ValidateAndRenewRegistrationResponsePayload,
    encode_slot_tag,
    validate_port_request,
)
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    AuthorityMode,
    AuthorityStatus,
    BootId,
    ClockObservation,
    ClockProviderKind,
    Digest,
    EffectStatus,
    Epoch,
    ExpectedRevision,
    FencingToken,
    GroupName,
    HostId,
    Incarnation,
    InstanceId,
    Lane,
    LaunchClaimant,
    LaunchId,
    LeasePolicy,
    MachineName,
    Nonce,
    OperationId,
    PrincipalCapabilities,
    PrincipalKind,
    ProcessIdentity,
    ProjectId,
    ProofVerdict,
    ReasonRef,
    RequestId,
    Revision,
    RuntimeId,
    TaskId,
    TxDecisionStatus,
    TxId,
    ValidationError,
    VerifiedActor,
    WorkBudget,
    WorkBudgetPolicy,
    effective_capabilities,
    parse_utc_strict,
)
from qqtools.plugins.qexp.machine import (
    AgentConfig,
    AgentLifecycleStore,
    CapacityLedger,
    ExternalVramObserver,
    GpuPolicyRecord,
    GpuPolicyStore,
    HandoffFenceSnapshot,
    IdleInstanceId,
    LeaseOwnerIdentity,
    MachineConfigStore,
    MachineIdentity,
    MachinePaths,
    MarkClaimCommitted,
    MarkLaunchAuthorized,
    MarkLaunchPending,
    MarkLive,
    MarkTerminating,
    PreemptibleActivated,
    PreemptibleActivateRequest,
    PreemptiblePrepareCommitted,
    PreemptiblePrepareRequest,
    PreemptibleSendResult,
    PreemptibleTransitionCommitted,
    ProjectBinding,
    ProjectRegistry,
    ProvisionalReserveRequest,
    ReservedProvisional,
    compute_gpu_policy_fingerprint,
)
from qqtools.plugins.qexp.project import (
    AuthorizeLaunchRequest,
    CommitClaimRequest,
    ProjectStore,
    RegisterMachineRequest,
    RenewLeaseRequest,
    SubmissionItemInput,
    SubmissionRequest,
)
from qqtools.plugins.qexp.storage import (
    DurableStore,
    IoBoundaryViolationError,
    LockHierarchy,
    LockKey,
    LockOrderViolationError,
    atomic_replace_json,
    canonical_json_bytes,
    canonical_json_digest,
    check_io_boundary,
    forbid_root_io_guard,
    open_directory_nofollow,
    os_env,
    probe_lock_held,
    read_bytes_limited,
    read_json_limited,
    read_only_guard,
)
from qqtools.plugins.qexp.storage.locks import assert_lock_stack_empty

REPO_ROOT = Path(os.path.abspath(__file__)).parents[4]
SRC_ROOT = REPO_ROOT / "src"

_INST_1 = InstanceId("a1b2c3d4e5f60718293a4b5c6d7e8f90")
_INST_2 = InstanceId("b1b2c3d4e5f60718293a4b5c6d7e8f90")
_MACH = MachineName("gpu-p0-c1")
_NOW_UTC = "2026-12-22T03:00:00Z"
_DIG_1 = Digest("a" * 64)
_DIG_2 = Digest("b" * 64)
_STALL_SECONDS = 20.0
_LOCAL_CAPS: PrincipalCapabilities = (
    PrincipalCapabilities.MUTATE_CAPACITY
    | PrincipalCapabilities.SPAWN_RUNNER
    | PrincipalCapabilities.SEND_SIGNAL
    | PrincipalCapabilities.CLEANUP_RECEIPT
    | PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
    | PrincipalCapabilities.PUBLISH_EXECUTION_STATE
)
_SHARED_CAPS: PrincipalCapabilities = effective_capabilities(
    PrincipalKind.WORKER,
    delegator=PrincipalKind.LIVE_AGENT,
)


def _gen(idx: int) -> Incarnation:
    return Incarnation(f"{idx:032x}")


def _task_id(idx: int) -> TaskId:
    return TaskId(f"{idx:012x}")


def _budget(*, items: int = 64, ops: int = 256, ms: int = 500) -> WorkBudget:
    return WorkBudget(WorkBudgetPolicy(items, ops, ms), clock_ns=time.monotonic_ns)


def _child_env() -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_ROOT}{os.pathsep}{existing}" if existing else str(SRC_ROOT)
    return env


def _write_script(tmp_path: Path, name: str, body: str) -> Path:
    script = tmp_path / name
    script.write_text(textwrap.dedent(body), encoding="utf-8")
    return script


def _wait_until(predicate: Callable[[], bool], *, timeout_s: float = 10.0, interval_s: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval_s)
    return bool(predicate())


def _is_stopped_state(pid: int) -> bool:
    obs = os_env.observe_process_identity(pid)
    return obs.state == "present" and obs.stat is not None and obs.stat.state_char == "T"


def _stop_and_reap_pid(pid: int, *, send_cont: bool = True) -> None:
    if send_cont:
        try:
            os.kill(pid, signal.SIGCONT)
        except OSError:
            pass
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass
    try:
        os.waitpid(pid, 0)
    except ChildProcessError:
        pass
    except OSError:
        pass


def _close_popen(proc: subprocess.Popen[Any], *, sigcont_first: bool = False) -> None:
    if proc.poll() is None:
        if sigcont_first:
            try:
                os.killpg(proc.pid, signal.SIGCONT)
            except OSError:
                pass
            try:
                os.kill(proc.pid, signal.SIGCONT)
            except OSError:
                pass
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        pass
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None:
            stream.close()


def _spawn_sigterm_ignoring_child() -> tuple[subprocess.Popen[bytes], ProcessIdentity]:
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import signal, sys, time; "
                "signal.signal(signal.SIGTERM, lambda *_: None); "
                "sys.stdout.write('READY\\n'); sys.stdout.flush(); "
                "time.sleep(60)"
            ),
        ],
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdout is not None
    try:
        ready_line = proc.stdout.readline()
    finally:
        proc.stdout.close()
    assert ready_line == b"READY\n", f"SIGTERM-ignoring child failed to signal readiness: {ready_line!r}"
    obs = os_env.observe_process_identity(proc.pid)
    assert obs.state == "present" and obs.stat is not None
    scope = os_env.current_process_scope()
    pi = ProcessIdentity(
        host_id=HostId(scope.host_id),
        boot_id=BootId(scope.boot_id),
        pid_ns=scope.pid_ns_inode,
        wrapper_pid=None,
        wrapper_start_ticks=None,
        process_group_id=proc.pid,
        process_group_start_ticks=obs.stat.start_time_ticks,
    )
    return proc, pi


def _make_runtime(
    base_dir: Path,
    *,
    name: str = "runtime",
    agent_mode: str = "daemon",
    loop_interval_s: float = 5.0,
    with_lease: bool = False,
    gpu_ids: tuple[int, ...] = (0, 1, 2, 3),
) -> dict[str, Any]:
    paths = MachinePaths(base_dir / name, allow_volatile_for_test=True)
    paths.ensure_layout()
    ident = MachineIdentity(paths)
    ident_rec = ident.load_or_initialize(seed="p0-c1-seed", now_iso=_NOW_UTC)
    rid = ident_rec.runtime_id
    lifecycle = AgentLifecycleStore(paths)
    lifecycle.initialize_fresh(runtime_id=rid, registry_revision=Revision(0), now_iso=_NOW_UTC)
    cfg_store = MachineConfigStore(paths)
    cfg_store.save_config(
        AgentConfig(
            schema_version=2,
            revision=Revision(1),
            machine_name=_MACH,
            agent_mode=agent_mode,  # type: ignore[arg-type]
            loop_interval_s=loop_interval_s,
            updated_at=_NOW_UTC,
        ),
        expected_revision=None,
    )
    gpu_rec = GpuPolicyRecord(2, Revision(1), "explicit", gpu_ids, _NOW_UTC)
    atomic_replace_json(paths.gpu_policy_file, gpu_rec.to_dict(), max_bytes=65_536, mode=0o644)
    registry = ProjectRegistry(paths)
    capacity = CapacityLedger(paths, runtime_id=rid, runtime_generation=1)
    assert capacity.run_cold_start_census(blocking=True).census_complete
    if with_lease:
        capacity.initialize_preemptible_lease_slot(runtime_generation=1, capabilities=_LOCAL_CAPS, blocking=True)
    gpu_store = GpuPolicyStore(paths)
    ext_vram = ExternalVramObserver(paths, cfg_store, capacity)
    return {
        "paths": paths,
        "identity": ident,
        "runtime_id": rid,
        "config_store": cfg_store,
        "registry": registry,
        "lifecycle": lifecycle,
        "capacity": capacity,
        "gpu_store": gpu_store,
        "ext_vram": ext_vram,
        "gpu_rec": gpu_rec,
    }


def _binding(
    runtime_id: RuntimeId, idx: int, root: Path, *, enabled: bool = True, name: str | None = None
) -> ProjectBinding:
    pid = ProjectId(name or f"proj-{idx:03d}")
    shared = str(root / "shared" / pid.value / ".qexp")
    return ProjectBinding(pid, shared, _MACH, enabled, _gen(idx), runtime_id, str(root / "runtime"))


def _make_state(
    runtime_id: RuntimeId,
    bindings: Sequence[ProjectBinding],
    *,
    instance_id: InstanceId = _INST_1,
    agent_mode: str = "daemon",
    loop_interval_s: float = 5.0,
    rev: int = 1,
    census: bool = True,
) -> ReactorState:
    scope = os_env.current_process_scope()
    obs = os_env.observe_process_identity(os.getpid())
    ticks = obs.stat.start_time_ticks if obs.stat is not None else 1
    st = ReactorState(
        runtime_id=runtime_id,
        instance_id=instance_id,
        startup_sequence=2,
        host_id=HostId(scope.host_id),
        boot_id=BootId(scope.boot_id),
        pid=os.getpid(),
        start_ticks=ticks,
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


def _make_claim_proposal(
    bk: BindingKey,
    shared_root: Path,
    *,
    acq_id: AcquisitionId,
    task_idx: int,
    gpu_ids: tuple[int, ...] = (0,),
    expected_reg_rev: int = 1,
) -> ClaimProposal:
    req = ProvisionalReserveRequest(
        project_id=bk.project_id,
        shared_root=shared_root,
        machine_name=_MACH,
        binding_generation=bk.binding_gen,
        task_id=_task_id(task_idx),
        group_name=None,
        lane="gpu",
        gpu_ids=gpu_ids,
        cpu_slots=None,
        admission_role="primary",
        admitted_as_borrow=False,
        gpu_limit_gpus=None,
        group_worker_set_epoch=None,
        worker_state_epoch=None,
        expected_registry_revision=Revision(expected_reg_rev),
        acquisition_id=acq_id,
    )
    return ClaimProposal(bk, req, ExpectedRevision(Revision(1)), _DIG_1)


def _seed_responsibility(
    ledger: CapacityLedger,
    binding: ProjectBinding,
    acq: AcquisitionId,
    task_id: TaskId,
    *,
    gpu_ids: tuple[int, ...] = (0,),
    expected_reg_rev: int = 1,
    transitions: Sequence[Any] = (),
) -> int:
    out = ledger.reserve_provisional(
        ProvisionalReserveRequest(
            project_id=binding.project_id,
            shared_root=Path(binding.shared_root),
            machine_name=_MACH,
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
            expected_registry_revision=Revision(expected_reg_rev),
            acquisition_id=acq,
        ),
        capabilities=_LOCAL_CAPS,
        blocking=True,
    )
    assert isinstance(out, ReservedProvisional)
    rev = out.record.rev
    if transitions:
        gated = ledger.commit_send_gate(
            acq,
            ExpectedRevision(Revision(rev)),
            capabilities=_LOCAL_CAPS,
            tx_id=TxId(f"{1:032x}"),
            epoch=Epoch(1),
            request_id=RequestId(f"{2:032x}"),
            blocking=True,
        )
        assert hasattr(gated, "record")
        rev = gated.record.rev
        for tr in transitions:
            cur = ledger.get_responsibility(acq)
            assert cur is not None
            applied = ledger.apply_transition(
                acq,
                ExpectedRevision(Revision(cur.rev)),
                tr,
                capabilities=_LOCAL_CAPS,
                blocking=True,
            )
            assert hasattr(applied, "record"), f"unexpected transition outcome for {tr!r}: {applied!r}"
            rev = applied.record.rev
    return rev


def _arm_stopping_preemptible_lease(
    paths: MachinePaths,
    ledger: CapacityLedger,
    gpu_rec: GpuPolicyRecord,
    *,
    owner_instance_id: InstanceId = _INST_1,
    gpu_id: int = 4,
    runtime_id: RuntimeId | None = None,
    process_identity: ProcessIdentity | None = None,
) -> ReasonRef:
    idle_cfg = {
        "schema_version": 2,
        "enabled": True,
        "revision": 1,
        "gpu_ids": [gpu_id],
        "command_argv": [sys.executable, "-c", "pass"],
    }
    atomic_replace_json(paths.idle_job_config_file, idle_cfg, max_bytes=65_536, mode=0o644)
    gpu_fp = compute_gpu_policy_fingerprint(gpu_rec)
    cfg_dig = Digest(canonical_json_digest(idle_cfg))
    scope = os_env.current_process_scope()
    obs = os_env.observe_process_identity(os.getpid())
    assert obs.stat is not None
    lease_obs = ledger.observe_preemptible_lease_readonly()
    assert lease_obs.slot is not None
    idle_id = IdleInstanceId("idle-p0c1-01")
    owner_id = LeaseOwnerIdentity(
        scope.host_id,
        BootId(scope.boot_id),
        scope.pid_ns_inode,
        obs.stat.pid,
        obs.stat.start_time_ticks,
    )
    prep = PreemptiblePrepareRequest(
        idle_instance_id=idle_id,
        owner_instance_id=owner_instance_id,
        owner_identity=owner_id,
        runtime_generation=1,
        resolved_gpu_ids=(gpu_id,),
        idle_config_revision=Revision(1),
        agent_config_revision=Revision(1),
        gpu_policy_revision=Revision(1),
        gpu_policy_fingerprint=gpu_fp,
        expected_demand_revision=lease_obs.slot.demand_revision,
        handoff_membership_rev=0,
        config_digest=cfg_dig,
        stop_timeout_seconds=10.0,
    )
    prepared = ledger.begin_preemptible_lease(
        prep,
        capabilities=_LOCAL_CAPS,
        handoff_check=lambda: HandoffFenceSnapshot(0, 0),
        visible_gpu_ids=gpu_rec.configured_gpu_ids,
        blocking=True,
    )
    assert isinstance(prepared, PreemptiblePrepareCommitted)
    if process_identity is not None:
        assert runtime_id is not None
        activated = ledger.activate_preemptible_lease_and_send(
            PreemptibleActivateRequest(
                idle_instance_id=idle_id,
                owner_instance_id=owner_instance_id,
                runtime_id=runtime_id,
                runtime_generation=1,
                expected_record_rev=ExpectedRevision(prepared.slot.record_rev),
                owner_identity=owner_id,
                process_identity=process_identity,
                resolved_gpu_ids=(gpu_id,),
                idle_config_revision=Revision(1),
                agent_config_revision=Revision(1),
                gpu_policy_revision=Revision(1),
                gpu_policy_fingerprint=gpu_fp,
                handoff_membership_rev=0,
                config_digest=cfg_dig,
                expires_mono=time.monotonic() + 30.0,
                expected_demand_revision=prepared.slot.demand_revision,
            ),
            capabilities=_LOCAL_CAPS,
            handoff_check=lambda: HandoffFenceSnapshot(0, 0),
            send_go=lambda: PreemptibleSendResult("sent", "go_sent"),
            visible_gpu_ids=gpu_rec.configured_gpu_ids,
            blocking=True,
        )
        assert isinstance(activated, PreemptibleActivated), f"unexpected activate result: {activated!r}"
    stop_reason = ReasonRef("agent", "training_demand_preempt")
    stopped = ledger.request_preemptible_stop(
        idle_id,
        reason=stop_reason,
        requester="p0_c1_test",
        grace_deadline_mono=time.monotonic() + 30.0,
        grace_deadline_boot_id=BootId(scope.boot_id),
        capabilities=_LOCAL_CAPS,
        blocking=True,
    )
    assert isinstance(stopped, PreemptibleTransitionCommitted) and stopped.operation == "stop"
    return stop_reason


def _make_health_doc(
    runtime_id: RuntimeId,
    instance_id: InstanceId,
    *,
    sample_seq: int,
    boot_id: BootId,
    pid: int,
    start_ticks: int,
    state: str = "healthy",
    interval_seconds: float = 5.0,
    last_completed_mono: float = 100.0,
) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "kind": "control_plane_health",
        "runtime_id": runtime_id.value,
        "instance_id": instance_id.value,
        "sample_seq": sample_seq,
        "process": {
            "boot_id": boot_id.value,
            "pid": pid,
            "start_ticks": start_ticks,
            "clock_domain": "CLOCK_MONOTONIC",
        },
        "state": state,
        "interval_seconds": interval_seconds,
        "effective_stale_after_seconds": 3.0 * interval_seconds,
        "heartbeat": {"state": "healthy", "cycle_sequence": 1, "consecutive_failures": 0},
        "authority": {"state": "healthy", "cycle_sequence": 1, "consecutive_failures": 0},
        "reactor": {"state": "healthy", "tick_sequence": 1, "last_completed_mono": last_completed_mono},
        "persisted_at": _NOW_UTC,
    }


def _make_instance_doc(
    runtime_id: RuntimeId,
    instance_id: InstanceId,
    *,
    sample_seq: int,
    boot_id: BootId,
    pid: int,
    start_ticks: int,
) -> dict[str, Any]:
    return build_instance_payload(
        runtime_id=runtime_id,
        instance_id=instance_id,
        sample_seq=sample_seq,
        startup_sequence=1,
        agent_version="2.0.0",
        boot_id=boot_id,
        pid=pid,
        start_ticks=start_ticks,
        started_at=_NOW_UTC,
        phase="active",
        admitted=True,
        configured_agent_mode="daemon",
        observed_agent_mode="daemon",
        policy_revision_requested=1,
        policy_revision_acknowledged=1,
        registry_revision=1,
        ready=True,
        waiting_for_first_registration=False,
        persisted_at=_NOW_UTC,
    )


class _RecordingLockHierarchy(LockHierarchy):
    def __init__(self) -> None:
        super().__init__()
        self._mu = threading.Lock()
        self.acquisitions: list[tuple[str, int, bool]] = []

    def exclusive(self, key: LockKey, *, blocking: bool = True, create: bool = False) -> Any:
        with self._mu:
            self.acquisitions.append((key.domain, key.rank, blocking))
        return super().exclusive(key, blocking=blocking, create=create)

    def shared(self, key: LockKey, *, blocking: bool = True, create: bool = False) -> Any:
        with self._mu:
            self.acquisitions.append((key.domain, key.rank, blocking))
        return super().shared(key, blocking=blocking, create=create)


class _FakePort:
    """Deterministic fake ``ProjectPort`` implementing full ``poll()`` / shutdown recording."""

    def __init__(
        self,
        *,
        epoch: Epoch = Epoch(1),
        free_slots: int = 4,
        record_lock_path: Path | None = None,
        on_drain: Callable[[], None] | None = None,
    ) -> None:
        self._epoch = epoch
        self.capacity = free_slots
        self._record_lock_path = record_lock_path
        self._on_drain = on_drain
        self.calls: list[str] = []
        self.lock_states: list[tuple[str, str]] = []
        self.submitted: list[tuple[PortRequest[Any], AdmitSend | None]] = []
        self.in_flight: dict[BindingKey, PortRequest[Any]] = {}
        self.pending_events: list[PortEvent[Any]] = []
        self.fail_on: Callable[[PortRequest[Any]], Exception | None] | None = None
        self._r_fd, self._w_fd = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)

    def _rec(self, name: str) -> None:
        self.calls.append(name)
        if self._record_lock_path is not None:
            self.lock_states.append((name, probe_lock_held(self._record_lock_path)))

    @property
    def current_epoch(self) -> Epoch:
        return self._epoch

    def begin_epoch(self) -> Epoch:
        self._epoch = Epoch(self._epoch.value + 1)
        self._rec("begin_epoch")
        return self._epoch

    def fence_epoch(self) -> tuple[PortEvent[Any], ...]:
        self._rec("fence_epoch")
        return ()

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
            request.request_id,
            request.tx_id,
            request.operation_kind,
            request.binding_key,
            self._epoch,
            0,
            time.monotonic(),
        )

    def queue_event(
        self,
        req: PortRequest[Any],
        *,
        effect: EffectStatus,
        payload: Any,
        authority: AuthorityStatus = AuthorityStatus.CURRENT,
        reason: ReasonRef | None = None,
    ) -> PortEvent[Any]:
        self.in_flight.pop(req.binding_key, None)
        ev = PortEvent(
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
        self.pending_events.append(ev)
        try:
            os.write(self._w_fd, b"\x01")
        except (BlockingIOError, OSError):
            pass
        return ev

    def poll(self, *, now_mono: float | None = None, max_events: int = 64) -> tuple[PortEvent[Any], ...]:
        while True:
            try:
                if not os.read(self._r_fd, 4_096):
                    break
            except BlockingIOError:
                break
        batch = tuple(self.pending_events[:max_events])
        del self.pending_events[:max_events]
        return batch

    def poll_interests(self) -> tuple[tuple[int, int], ...]:
        return ((self._r_fd, select.POLLIN),)

    def in_flight_bindings(self) -> frozenset[BindingKey]:
        return frozenset(self.in_flight)

    def has_unfinished_work(self) -> bool:
        return bool(self.in_flight or self.pending_events)

    def health_snapshot(self, *, now_mono: float | None = None) -> PoolHealthSnapshot:
        free = max(0, self.capacity - len(self.in_flight))
        return PoolHealthSnapshot(
            protocol_version=PROTOCOL_VERSION,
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

    def drain_normal_epoch(self, *, grace_seconds: float = 0.5) -> tuple[PortEvent[Any], ...]:
        self._rec("drain_normal_epoch")
        if self._on_drain is not None:
            self._on_drain()
        return ()

    def begin_stop_epoch(self, *, budget_seconds: float = 2.0) -> Epoch:
        self._rec("begin_stop_epoch")
        self._epoch = Epoch(self._epoch.value + 1)
        return self._epoch

    def end_stop_epoch(self) -> StopEpochSummary:
        self._rec("end_stop_epoch")
        return StopEpochSummary(self._epoch, 2.0, 0.01, (), (), (), False)

    def close(self) -> PoolHealthSnapshot:
        self._rec("close")
        for fd in (self._r_fd, self._w_fd):
            try:
                os.close(fd)
            except OSError:
                pass
        return self.health_snapshot()


def _spawn_unverified_slot_holder(
    table: SlotLockTable,
    slot_index: int,
    holder_script: Path,
    release_file: Path,
    *,
    binding_key: BindingKey | None = None,
) -> subprocess.Popen[bytes]:
    tag = SlotOwnerTag(
        protocol_version=PROTOCOL_VERSION,
        phase="spawning",
        slot_index=slot_index,
        executor_epoch=Epoch(1),
        owner_instance_id=_INST_1,
        binding_key=binding_key,
    )
    slot_fd = table.try_acquire_free_slot(slot_index, initial_tag=encode_slot_tag(tag))
    assert slot_fd is not None
    os.set_inheritable(slot_fd, True)
    try:
        return subprocess.Popen(
            [sys.executable, str(holder_script), str(slot_fd), str(release_file)],
            pass_fds=(slot_fd,),
            close_fds=True,
            env=_child_env(),
        )
    finally:
        os.close(slot_fd)


_REAL_WORKER_BODY = """
    import os, socket, sys, time
    from datetime import datetime, timedelta, timezone
    from pathlib import Path
    from qqtools.plugins.qexp.isolation.contracts import (
        AdvanceObligationStepResponsePayload,
        CommitClaimResponsePayload,
        ObserveCandidatesResponsePayload,
        ObserveScopeStateResponsePayload,
        OperationKind,
        PublishMachineSnapshotResponsePayload,
        SyncRunningAttemptResponsePayload,
        ValidateAndRenewRegistrationResponsePayload,
    )
    from qqtools.plugins.qexp.isolation.worker import (
        HandlerRegistry,
        HandlerResult,
        WorkerRuntime,
    )
    from qqtools.plugins.qexp.kernel import (
        AttemptId,
        BootId,
        ClockObservation,
        ClockProviderKind,
        Digest,
        EffectStatus,
        FencingToken,
        MachineName,
        ProgressScope,
        ProofVerdict,
        Revision,
        TaskId,
        TxDecisionStatus,
        WaitScope,
        format_utc_seconds,
        parse_utc_strict,
    )
    from qqtools.plugins.qexp.project import ProjectStore, RenewLeaseRequest
    from qqtools.plugins.qexp.storage import DurableStore, os_env

    mode = sys.argv[1]
    runtime_root = Path(sys.argv[2])
    channel_fd = int(sys.argv[3])
    slot_fd = int(sys.argv[4])
    slot_index = int(sys.argv[5])
    marker_dir = Path(sys.argv[6])
    hang_projects = set(sys.argv[7].split(",")) if len(sys.argv) > 7 and sys.argv[7] else set()

    def _maybe_hang(env):
        proj = env.binding_key.project_id.value
        if proj in hang_projects:
            marker_dir.mkdir(parents=True, exist_ok=True)
            (marker_dir / f"{proj}.ready").write_text(str(os.getpid()), encoding="utf-8")
            time.sleep(60.0)

    def _open_store(env):
        return ProjectStore(
            Path(env.canonical_shared_root),
            storage=DurableStore(),
            require_class_a_for_multiwriter=False,
        )

    def handle_observe(env, actor, fence, budget):
        _maybe_hang(env)
        if env.payload.scope_kind == "attempt":
            if env.binding_key.project_id.value == "proj-b":
                store = _open_store(env)
                task = store.reader.read_task(env.payload.task_id)
                if task is None or task.active_claim is None or task.current_attempt is None:
                    return HandlerResult(
                        effect_status=EffectStatus.COMMITTED,
                        payload=ObserveScopeStateResponsePayload(
                            scope_kind="attempt",
                            verdict=ProofVerdict.VERIFIED,
                            summary_entries={
                                "attempt_status": "claimed",
                                "authority_mode": "holder_bound",
                                "launch_consumed": "false",
                                "shared_settled": "false",
                                "terminate_running": "false",
                            },
                        ),
                    )
                lease = store.reader.read_task_lease(task.task_id, task.active_claim.fencing_token)
                entries = {
                    "attempt_status": task.current_attempt.phase,
                    "authority_mode": task.active_claim.authority_mode.value,
                    "launch_consumed": str(task.current_attempt.launch_consumed).lower(),
                    "shared_settled": "false",
                    "terminate_running": "false",
                }
                if lease is not None:
                    policy = store.reader.read_lease_policy()
                    renewed_dt = parse_utc_strict(lease.renewed_at)
                    entries["lease_expires_at"] = lease.lease_expires_at
                    entries["lease_renew_at"] = format_utc_seconds(
                        renewed_dt + timedelta(seconds=policy.renew_interval_seconds)
                    )
                return HandlerResult(
                    effect_status=EffectStatus.COMMITTED,
                    payload=ObserveScopeStateResponsePayload(
                        scope_kind="attempt",
                        verdict=ProofVerdict.VERIFIED,
                        summary_entries=entries,
                    ),
                )
            return HandlerResult(
                effect_status=EffectStatus.COMMITTED,
                payload=ObserveScopeStateResponsePayload(
                    scope_kind="attempt",
                    verdict=ProofVerdict.VERIFIED,
                    summary_entries={
                        "attempt_status": "running",
                        "authority_mode": "holder_bound",
                        "launch_consumed": "true",
                        "shared_settled": "false",
                        "terminate_running": "false",
                    },
                ),
            )
        return HandlerResult(
            effect_status=EffectStatus.COMMITTED,
            payload=ObserveScopeStateResponsePayload(
                scope_kind=env.payload.scope_kind,
                verdict=ProofVerdict.VERIFIED,
                scope_vector_digest=Digest("c" * 64),
                quiescent=True,
            ),
        )

    def handle_advance_obligation(env, actor, fence, budget):
        _maybe_hang(env)
        return HandlerResult(
            effect_status=EffectStatus.PROVEN_NO_EFFECT,
            payload=AdvanceObligationStepResponsePayload(
                obligation_id=None,
                progress_scope=ProgressScope.OUTBOX_DRAINED,
                wait_scope=WaitScope.NONE,
                next_cursor=None,
                more=False,
                idle_blocking=False,
                local_cleanup_intent=None,
            ),
        )

    def handle_candidates(env, actor, fence, budget):
        _maybe_hang(env)
        return HandlerResult(
            effect_status=EffectStatus.PROVEN_NO_EFFECT,
            payload=ObserveCandidatesResponsePayload(
                round_id=env.payload.round_id,
                verdict=ProofVerdict.VERIFIED,
                candidate_task_ids=(TaskId("000000000b01"),),
                more=False,
            ),
        )

    def handle_claim(env, actor, fence, budget):
        _maybe_hang(env)
        return HandlerResult(
            effect_status=EffectStatus.COMMITTED,
            payload=CommitClaimResponsePayload(
                task_id=env.payload.task_id,
                acquisition_id=env.payload.acquisition_id,
                decision=TxDecisionStatus.COMMITTED,
                attempt_id=AttemptId(env.payload.task_id, 1),
                fencing_token=FencingToken(1),
                task_rev=Revision(2),
            ),
        )

    def handle_sync_running(env, actor, fence, budget):
        _maybe_hang(env)
        if env.payload.sync_kind == "renew_lease":
            store = _open_store(env)
            task = store.reader.read_task(env.payload.task_id)
            assert task is not None and task.active_claim is not None
            now_dt = datetime.now(timezone.utc)
            clock_obs = ClockObservation(
                observation_id=f"obs-renew-{int(now_dt.timestamp() * 1000)}",
                provider=ClockProviderKind.CHRONY,
                observed_at=now_dt,
                monotonic_observed_at=time.monotonic(),
                boot_id=BootId(os_env.read_boot_id()),
                lower_error_seconds=-0.005,
                upper_error_seconds=0.005,
                max_drift_rate=0.0005,
                provider_margin_seconds=0.002,
            )
            outcome = store.renew_attempt_lease(
                RenewLeaseRequest(
                    task_id=env.payload.task_id,
                    attempt_id=env.payload.attempt_id,
                    fencing_token=env.payload.fencing_token,
                    machine_name=actor.machine_name,
                    acquisition_id=task.active_claim.acquisition_id,
                    clock_observation=clock_obs,
                    lease_expires_at=env.payload.lease_expires_at,
                    renewed_at=format_utc_seconds(now_dt),
                ),
                actor=actor,
            )
            ok = outcome.status == "renewed"
            return HandlerResult(
                effect_status=EffectStatus.COMMITTED if ok else EffectStatus.PROVEN_NO_EFFECT,
                payload=SyncRunningAttemptResponsePayload(
                    sync_kind=env.payload.sync_kind,
                    task_id=env.payload.task_id,
                    attempt_id=env.payload.attempt_id,
                    fencing_token=env.payload.fencing_token,
                    accepted=ok,
                    lease_expires_at=(outcome.lease.lease_expires_at if outcome.lease is not None else None),
                    task_rev=(outcome.task_rev or Revision(1)),
                ),
            )
        return HandlerResult(
            effect_status=EffectStatus.COMMITTED,
            payload=SyncRunningAttemptResponsePayload(
                sync_kind=env.payload.sync_kind,
                task_id=env.payload.task_id,
                attempt_id=env.payload.attempt_id,
                fencing_token=env.payload.fencing_token,
                accepted=True,
                lease_expires_at=None,
                task_rev=Revision(3),
            ),
        )

    def handle_renew(env, actor, fence, budget):
        _maybe_hang(env)
        return HandlerResult(
            effect_status=EffectStatus.COMMITTED,
            payload=ValidateAndRenewRegistrationResponsePayload(
                action=env.payload.action,
                machine_name=env.payload.machine_name,
                registration_gen=env.binding_key.binding_gen,
                registration_revision=Revision(1),
                eligible=True,
                lease_expires_at="2026-12-22T04:00:00Z",
            ),
        )

    def handle_snapshot(env, actor, fence, budget):
        _maybe_hang(env)
        return HandlerResult(
            effect_status=EffectStatus.COMMITTED,
            payload=PublishMachineSnapshotResponsePayload(
                machine_name=env.payload.machine_name,
                accepted_snapshot_seq=env.payload.snapshot_seq,
                superseded=False,
                published_at="2026-12-22T03:00:01Z",
            ),
        )

    def handle_noop(env, actor, fence, budget):
        _maybe_hang(env)
        return HandlerResult(effect_status=EffectStatus.PROVEN_NO_EFFECT)

    reg = HandlerRegistry()
    reg.register(OperationKind.OBSERVE_SCOPE_STATE, handle_observe)
    reg.register(OperationKind.ADVANCE_OBLIGATION_STEP, handle_advance_obligation)
    reg.register(OperationKind.OBSERVE_CANDIDATES, handle_candidates)
    reg.register(OperationKind.COMMIT_CLAIM, handle_claim)
    reg.register(OperationKind.SYNC_RUNNING_ATTEMPT, handle_sync_running)
    reg.register(OperationKind.VALIDATE_AND_RENEW_REGISTRATION, handle_renew)
    reg.register(OperationKind.PUBLISH_MACHINE_SNAPSHOT, handle_snapshot)
    for kind in OperationKind:
        if kind not in (
            OperationKind.OBSERVE_SCOPE_STATE,
            OperationKind.ADVANCE_OBLIGATION_STEP,
            OperationKind.OBSERVE_CANDIDATES,
            OperationKind.COMMIT_CLAIM,
            OperationKind.SYNC_RUNNING_ATTEMPT,
            OperationKind.VALIDATE_AND_RENEW_REGISTRATION,
            OperationKind.PUBLISH_MACHINE_SNAPSHOT,
        ):
            reg.register(kind, handle_noop)

    runtime = WorkerRuntime(runtime_root, reg.freeze(), machine_name=MachineName("gpu-p0-c1"))
    sock = socket.socket(fileno=channel_fd)
    raise SystemExit(runtime.serve_pool(sock, slot_fd=slot_fd, slot_index=slot_index))
"""


# ---------------------------------------------------------------------------
# P0-C1: Slow local writes, degraded admission, stale completion, <= 3.0s shutdown
# ---------------------------------------------------------------------------


def test_p0_c1_slow_local_commit_and_telemetry_isolation_and_stale_completion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt = _make_runtime(tmp_path, loop_interval_s=5.0, with_lease=True, gpu_ids=(0, 1, 2, 3, 4))
    paths: MachinePaths = rt["paths"]
    rid: RuntimeId = rt["runtime_id"]
    ledger: CapacityLedger = rt["capacity"]

    b_a = _binding(rid, 1, tmp_path, name="proj-a")
    b_b = _binding(rid, 2, tmp_path, name="proj-b")
    st = _make_state(rid, [b_a, b_b], loop_interval_s=5.0)
    bk_a = BindingKey(rid, b_a.project_id, b_a.binding_generation)
    bk_b = BindingKey(rid, b_b.project_id, b_b.binding_generation)

    # Seed project A's RESERVED_UNSENT records (GPUs 0 and 2) on the single runtime ledger.
    acq_stale_epoch = AcquisitionId("acq-c1-stale-ep")
    stale_rev = _seed_responsibility(ledger, b_a, acq_stale_epoch, _task_id(0xA01), gpu_ids=(0,))
    acq_stale_disabled = AcquisitionId("acq-c1-stale-dis")
    dis_rev = _seed_responsibility(ledger, b_a, acq_stale_disabled, _task_id(0xA02), gpu_ids=(2,))

    term_proc, term_pi = _spawn_sigterm_ignoring_child()
    live_proc, live_pi = _spawn_sigterm_ignoring_child()
    locks = _RecordingLockHierarchy()
    storage = DurableStore()
    commit_entered = threading.Event()
    commit_exited = threading.Event()
    commit_release = threading.Event()
    telem_entered = threading.Event()
    telem_exited = threading.Event()
    telem_release = threading.Event()
    telem_stalled_once = [False]
    commit_stalled_once = [False]
    rank40_state_in_fsync: list[str] = []
    commit_stall_duration: list[float] = []
    telem_stall_duration: list[float] = []
    stall_tl = threading.local()

    # Inject a real 20s wall-clock stall INSIDE os.fsync while Rank 40 is held by commit_send_gate.
    real_fsync = os.fsync

    def _stalled_fsync(fd: int) -> None:
        tname = threading.current_thread().name
        if getattr(stall_tl, "commit_stall", False) and tname == "qexp-local-commit-lane":
            stall_tl.commit_stall = False
            rank40_state_in_fsync.append(probe_lock_held(paths.local_admission_lock))
            t0 = time.monotonic()
            commit_entered.set()
            try:
                commit_release.wait(timeout=_STALL_SECONDS)
            finally:
                commit_stall_duration.append(time.monotonic() - t0)
                commit_exited.set()
        elif getattr(stall_tl, "telem_stall", False) and tname == "qexp-telemetry-writer":
            stall_tl.telem_stall = False
            t0 = time.monotonic()
            telem_entered.set()
            try:
                telem_release.wait(timeout=_STALL_SECONDS)
            finally:
                telem_stall_duration.append(time.monotonic() - t0)
                telem_exited.set()
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", _stalled_fsync)

    orig_commit_send_gate = ledger.commit_send_gate

    def _flagged_commit_send_gate(acq_id: AcquisitionId, *args: Any, **kwargs: Any) -> Any:
        if acq_id == acq_stale_epoch and not commit_stalled_once[0]:
            commit_stalled_once[0] = True
            stall_tl.commit_stall = True
            try:
                return orig_commit_send_gate(acq_id, *args, **kwargs)
            finally:
                stall_tl.commit_stall = False
        return orig_commit_send_gate(acq_id, *args, **kwargs)

    monkeypatch.setattr(ledger, "commit_send_gate", _flagged_commit_send_gate)

    orig_replace_json = local_lanes_mod.atomic_replace_json

    def _flagged_replace_json(target_path: Path, payload: Any, *args: Any, **kwargs: Any) -> Any:
        if target_path == paths.diagnostics_health_file and not telem_stalled_once[0]:
            telem_stalled_once[0] = True
            stall_tl.telem_stall = True
            try:
                return orig_replace_json(target_path, payload, *args, **kwargs)
            finally:
                stall_tl.telem_stall = False
        return orig_replace_json(target_path, payload, *args, **kwargs)

    monkeypatch.setattr(local_lanes_mod, "atomic_replace_json", _flagged_replace_json)

    port = _FakePort()
    lane = LocalCommitLane(ledger, slow_threshold_s=1.0)
    writer = TelemetryWriter(paths)
    faults = FaultStore()
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, fault_store=faults, machine_name=_MACH)
    sync_sink = AgentExecutionSyncSink(
        port,
        binding_resolver=lambda pid: (
            BindingContext(bk_b, b_b.shared_root, Revision(1), True)
            if pid == b_b.project_id
            else BindingContext(bk_a, b_a.shared_root, Revision(1), st.bindings[bk_a].binding.enabled)
        ),
    )
    resp_sink = AgentResponsibilitySink(
        ledger, lane, owner_instance_id=st.instance_id, executor_epoch=st.executor_epoch, registry_revision=Revision(1)
    )
    sup = AttemptSupervisor(
        machine_root=paths.root,
        instance_id=st.instance_id,
        capabilities=_LOCAL_CAPS,
        responsibilities=resp_sink,
        sync_sink=sync_sink,
        locks=locks,
        storage=storage,
    )
    reactor = AgentReactor(
        st,
        port,
        lane,
        dispatch,
        supervisor=sup,
        execution_sync_sink=sync_sink,
        responsibility_sink=resp_sink,
        fault_store=faults,
        telemetry_writer=writer,
    )
    try:
        # Seed a real TERMINATING attempt (GPU 3) and a real LIVE new-epoch attempt (GPU 1).
        tid_term = _task_id(0xC101)
        aid_term = AttemptId(tid_term, 1)
        acq_term = AcquisitionId("acq-c1-term")
        clm_term = LaunchClaimant(
            rid,
            b_a.project_id,
            b_a.binding_generation,
            acq_term,
            aid_term,
            FencingToken(1),
            LaunchId("1" * 32),
            Nonce("2" * 32),
            term_pi.host_id,
            term_pi.boot_id,
            term_pi.pid_ns,
            term_proc.pid,
            int(term_pi.wrapper_start_ticks or 1),
        )
        term_pi_wrapped = replace(
            term_pi, wrapper_pid=term_proc.pid, wrapper_start_ticks=term_pi.process_group_start_ticks
        )
        dec, created = create_or_load_termination_decision(
            paths.root,
            project_id=b_a.project_id,
            binding_gen=b_a.binding_generation,
            acquisition_id=acq_term,
            task_id=tid_term,
            attempt_id=aid_term,
            fencing_token=FencingToken(1),
            cause="cancel_requested",
            process_identity=term_pi_wrapped,
            grace_seconds=0.15,
            now_utc=_NOW_UTC,
            locks=locks,
            storage=storage,
            blocking=True,
        )
        assert created and dec is not None
        mark_termination_shared_committed(
            paths.root,
            project_id=b_a.project_id,
            attempt_id=aid_term,
            decision_id=dec.decision_id,
            committed_at=_NOW_UTC,
            locks=locks,
            storage=storage,
            blocking=True,
        )
        _seed_responsibility(
            ledger,
            b_a,
            acq_term,
            tid_term,
            gpu_ids=(3,),
            transitions=(
                MarkClaimCommitted(aid_term, 1, FencingToken(1), TxId(f"{1:032x}")),
                MarkLaunchAuthorized(LaunchId("1" * 32), True),
                MarkLaunchPending(clm_term),
                MarkLive(term_pi, _NOW_UTC),
                MarkTerminating(dec.decision_id, "cancel_requested"),
            ),
        )
        cur_term = ledger.get_responsibility(acq_term)
        assert cur_term is not None
        tid_live = _task_id(0xC102)
        aid_live = AttemptId(tid_live, 1)
        acq_live = AcquisitionId("acq-c1-live-ep2")
        clm_live = LaunchClaimant(
            rid,
            b_b.project_id,
            b_b.binding_generation,
            acq_live,
            aid_live,
            FencingToken(2),
            LaunchId("3" * 32),
            Nonce("4" * 32),
            live_pi.host_id,
            live_pi.boot_id,
            live_pi.pid_ns,
            live_proc.pid,
            int(live_pi.wrapper_start_ticks or 1),
        )
        _seed_responsibility(
            ledger,
            b_b,
            acq_live,
            tid_live,
            gpu_ids=(1,),
            transitions=(
                MarkClaimCommitted(aid_live, 1, FencingToken(2), TxId(f"{1:032x}")),
                MarkLaunchAuthorized(LaunchId("3" * 32), True),
                MarkLaunchPending(clm_live),
                MarkLive(live_pi, _NOW_UTC),
            ),
        )
        assert sup.cold_start_census(_budget()).census_complete

        # Block TelemetryWriter inside os.fsync on sample_seq=10, then coalesce 11 -> 12 and drop 11 and 9.
        writer.publish_coalesced(
            "health",
            10,
            _make_health_doc(rid, _INST_1, sample_seq=10, boot_id=st.boot_id, pid=st.pid, start_ticks=st.start_ticks),
        )
        assert telem_entered.wait(timeout=5.0)
        writer.publish_coalesced(
            "health",
            11,
            _make_health_doc(rid, _INST_1, sample_seq=11, boot_id=st.boot_id, pid=st.pid, start_ticks=st.start_ticks),
        )
        writer.publish_coalesced(
            "health",
            12,
            _make_health_doc(rid, _INST_1, sample_seq=12, boot_id=st.boot_id, pid=st.pid, start_ticks=st.start_ticks),
        )
        writer.publish_coalesced(
            "health",
            11,
            _make_health_doc(rid, _INST_1, sample_seq=11, boot_id=st.boot_id, pid=st.pid, start_ticks=st.start_ticks),
        )
        writer.publish_coalesced(
            "health",
            9,
            _make_health_doc(rid, _INST_1, sample_seq=9, boot_id=st.boot_id, pid=st.pid, start_ticks=st.start_ticks),
        )
        cov_count, cov_channels = writer.coverage_loss_snapshot()
        assert cov_count >= 1 and "health" in cov_channels

        # Submit real CommitSendGate for acq_stale_epoch so LocalCommitLane stalls 20s inside os.fsync holding Rank 40.
        claim_req_ep = dispatch._mk_req(
            bk_a,
            OperationKind.COMMIT_CLAIM,
            CommitClaimRequestPayload(
                _task_id(0xA01), acq_stale_epoch, _MACH, "gpu", ExpectedRevision(Revision(1)), _DIG_1, (0,), 0
            ),
        )
        gate_op_ep = dispatch.prepare_and_submit_send_gate(
            claim_req_ep,
            acquisition_id=acq_stale_epoch,
            expected_rev=ExpectedRevision(Revision(stale_rev)),
        )
        assert gate_op_ep is not None
        assert commit_entered.wait(timeout=5.0)
        assert rank40_state_in_fsync == ["held"]
        assert probe_lock_held(paths.local_admission_lock) == "held"

        # While BOTH LocalCommitLane (holding Rank 40) and TelemetryWriter are blocked in os.fsync:
        # 1) Unrelated project B renewal + observation events are consumed in < 1.0s via Phase 0.
        # 2) /proc supervision + Rank 60 LOCK_NB SIGTERM -> SIGKILL completes in < 1.0s with zero Rank 40 access.
        ren_req_b = dispatch._mk_req(
            bk_b,
            OperationKind.VALIDATE_AND_RENEW_REGISTRATION,
            ValidateAndRenewRegistrationRequestPayload("renew", _MACH, bk_b.binding_gen),
        )
        obs_req_b = dispatch._mk_req(
            bk_b,
            OperationKind.OBSERVE_SCOPE_STATE,
            ObserveScopeStateRequestPayload("scope_fence"),
        )
        dispatch._inflight[ren_req_b.request_id] = type(
            "_M", (), {"req": ren_req_b, "ack_key": None, "claim_ref": None}
        )()  # type: ignore[assignment]
        dispatch._inflight[obs_req_b.request_id] = type(
            "_M", (), {"req": obs_req_b, "ack_key": None, "claim_ref": None}
        )()  # type: ignore[assignment]
        port.queue_event(
            ren_req_b,
            effect=EffectStatus.COMMITTED,
            payload=ValidateAndRenewRegistrationResponsePayload(
                "renew", _MACH, bk_b.binding_gen, Revision(1), True, _NOW_UTC
            ),
        )
        port.queue_event(
            obs_req_b,
            effect=EffectStatus.COMMITTED,
            payload=ObserveScopeStateResponsePayload("scope_fence", ProofVerdict.VERIFIED, _DIG_2, quiescent=True),
        )

        dec_path = (
            paths.root / "evidence" / b_a.project_id.value / aid_term.value / "termination" / f"{dec.decision_id}.json"
        )
        locks.acquisitions.clear()
        t_fast = time.monotonic()
        tick1 = reactor.run_once(now_mono=t_fast, now_wall=time.time())
        assert tick1.port_events_consumed == 2
        assert (
            dispatch.renewal_health(bk_b) is not None
            and dispatch.renewal_health(bk_b).last_renewed_mono is not None  # type: ignore[union-attr]
            and dispatch.renewal_health(bk_b).last_renewed_mono >= t_fast  # type: ignore[union-attr,operator]
        )
        assert read_termination_decision(dec_path, storage=storage).state is TerminationState.SIGTERM_SENT

        time.sleep(0.2)
        reactor.run_once(now_mono=time.monotonic(), now_wall=time.time())
        assert read_termination_decision(dec_path, storage=storage).state in (
            TerminationState.SIGKILL_SENT,
            TerminationState.CONFIRMED,
        )
        term_proc.wait(timeout=2.0)
        reactor.run_once(now_mono=time.monotonic(), now_wall=time.time())
        fast_elapsed = time.monotonic() - t_fast
        assert read_termination_decision(dec_path, storage=storage).state is TerminationState.CONFIRMED
        assert fast_elapsed < 1.0, f"Phase 0 fast path exceeded 1.0s under 20s stall: {fast_elapsed:.3f}s"
        assert ("local", 60, False) in locks.acquisitions
        assert all(not (dom == "local" and rank == 40) for dom, rank, _blk in locks.acquisitions)
        assert probe_process_group(live_pi).verdict is ProbeVerdict.ALIVE

        # Wait for real wall-clock in_flight_oldest_age >= 1.0s -> degraded / no-new-admission latched.
        assert _wait_until(lambda: lane.in_flight_oldest_age() >= 1.05, timeout_s=3.0)
        deg_tick = reactor.run_once(now_mono=time.monotonic(), now_wall=time.time())
        assert deg_tick.degraded_admission_active is True
        assert st.admission_degraded.active is True
        assert any(f.code == AgentReasonCode.LOCAL_COMMIT_LANE_STALLED.value for f in faults.active)

        # Reject ALL 3 new-admission paths during degraded state.
        acq_sup = AcquisitionId("acq-c1-suppressed")
        d_res = lane.admit_new_work(
            acq_sup,
            None,
            op_id=OperationId("op-sup-res"),
            owner_instance_id=st.instance_id,
            executor_epoch=st.executor_epoch,
            registry_revision=Revision(1),
            binding_key=bk_b,
            op=LocalCommitOp.reserve_provisional(
                _make_claim_proposal(
                    bk_b, Path(b_b.shared_root), acq_id=acq_sup, task_idx=0xD01, gpu_ids=(2,)
                ).reserve_request,
                capabilities=_LOCAL_CAPS,
            ),
        )
        d_gate = lane.admit_new_work(
            acq_stale_disabled,
            ExpectedRevision(Revision(dis_rev)),
            op_id=OperationId("op-sup-gate"),
            owner_instance_id=st.instance_id,
            executor_epoch=st.executor_epoch,
            registry_revision=Revision(1),
            binding_key=bk_a,
            tx_id=TxId(f"{9:032x}"),
            request_id=RequestId(f"{9:032x}"),
            op=LocalCommitOp.commit_send_gate(
                acq_stale_disabled,
                ExpectedRevision(Revision(dis_rev)),
                capabilities=_LOCAL_CAPS,
                tx_id=TxId(f"{9:032x}"),
                epoch=Epoch(1),
                request_id=RequestId(f"{9:032x}"),
            ),
        )
        scope = os_env.current_process_scope()
        me_obs = os_env.observe_process_identity(os.getpid())
        assert me_obs.stat is not None
        owner_id = LeaseOwnerIdentity(
            scope.host_id, BootId(scope.boot_id), scope.pid_ns_inode, os.getpid(), me_obs.stat.start_time_ticks
        )
        d_idle = lane.admit_new_work(
            AcquisitionId("acq-sup-idle"),
            ExpectedRevision(Revision(1)),
            op_id=OperationId("op-sup-idle"),
            owner_instance_id=st.instance_id,
            executor_epoch=st.executor_epoch,
            registry_revision=Revision(1),
            binding_key=None,
            op=LocalCommitOp.activate_preemptible_lease_and_send(
                PreemptibleActivateRequest(
                    idle_instance_id=IdleInstanceId("idle-sup-01"),
                    owner_instance_id=st.instance_id,
                    runtime_id=rid,
                    runtime_generation=1,
                    expected_record_rev=ExpectedRevision(Revision(1)),
                    owner_identity=owner_id,
                    process_identity=live_pi,
                    resolved_gpu_ids=(0,),
                    idle_config_revision=Revision(1),
                    agent_config_revision=Revision(1),
                    gpu_policy_revision=Revision(1),
                    gpu_policy_fingerprint=_DIG_1,
                    handoff_membership_rev=0,
                    config_digest=_DIG_1,
                    expires_mono=time.monotonic() + 60.0,
                    expected_demand_revision=Revision(1),
                ),
                capabilities=_LOCAL_CAPS,
                handoff_check=lambda: HandoffFenceSnapshot(0, 0),
                send_go=lambda: (_ for _ in ()).throw(AssertionError("send_go must not run while degraded")),
            ),
        )
        assert d_res.admitted is False and d_res.enqueued is False
        assert d_gate.admitted is False and d_gate.enqueued is False
        assert d_idle.admitted is False and d_idle.enqueued is False
        assert ledger.get_responsibility(acq_sup) is None

        # Advance executor_epoch (1 -> 2) while stalled; let the FULL 20s os.fsync stall finish naturally!
        st.executor_epoch = Epoch(2)
        submitted_claims_before = sum(1 for r, _ in port.submitted if r.operation_kind is OperationKind.COMMIT_CLAIM)
        assert telem_exited.wait(timeout=_STALL_SECONDS + 5.0)
        assert commit_exited.wait(timeout=_STALL_SECONDS + 5.0)
        assert commit_stall_duration[0] >= _STALL_SECONDS - 0.5
        assert telem_stall_duration[0] >= _STALL_SECONDS - 0.5

        # Verify sample_seq=12 won and older 11/12/1 never overwrite 12.
        assert _wait_until(
            lambda: (
                paths.diagnostics_health_file.is_file()
                and read_json_limited(
                    paths.diagnostics_health_file, max_bytes=HEALTH_MAX_BYTES, record_type="control_plane_health"
                ).get("sample_seq")
                == 12
            ),
            timeout_s=5.0,
        )
        for stale_seq in (11, 12, 1):
            writer.publish_coalesced(
                "health",
                stale_seq,
                _make_health_doc(
                    rid, _INST_1, sample_seq=stale_seq, boot_id=st.boot_id, pid=st.pid, start_ticks=st.start_ticks
                ),
            )
        time.sleep(0.1)
        disk_health = read_json_limited(
            paths.diagnostics_health_file, max_bytes=HEALTH_MAX_BYTES, record_type="control_plane_health"
        )
        assert disk_health["sample_seq"] == 12

        # Consume late CommitSendGate completion through AgentReactor Phase 0.
        assert _wait_until(lambda: lane.in_flight_oldest_age() == 0.0, timeout_s=5.0)
        reactor.run_once(now_mono=time.monotonic(), now_wall=time.time())
        assert st.admission_degraded.stale_completion_count >= 1
        assert any(s.acquisition_id == acq_stale_epoch and s.must_reconcile_tx for s in dispatch.stale_gate_completions)
        assert any(f.code == AgentReasonCode.LOCAL_COMMIT_STALE_COMPLETION.value for f in faults.active)

        # Also test binding_enabled=False late completion rejection!
        claim_req_dis = dispatch._mk_req(
            bk_a,
            OperationKind.COMMIT_CLAIM,
            CommitClaimRequestPayload(
                _task_id(0xA02), acq_stale_disabled, _MACH, "gpu", ExpectedRevision(Revision(1)), _DIG_1, (2,), 0
            ),
        )
        gate_op_dis = dispatch.prepare_and_submit_send_gate(
            claim_req_dis,
            acquisition_id=acq_stale_disabled,
            expected_rev=ExpectedRevision(Revision(dis_rev)),
        )
        assert gate_op_dis is not None
        st.bindings[bk_a].binding = _binding(rid, 1, tmp_path, enabled=False, name="proj-a")
        assert _wait_until(lambda: lane.in_flight_oldest_age() == 0.0, timeout_s=5.0)
        prev_stale_count = st.admission_degraded.stale_completion_count
        reactor.run_once(now_mono=time.monotonic(), now_wall=time.time())
        assert st.admission_degraded.stale_completion_count == prev_stale_count + 1
        assert any(
            s.acquisition_id == acq_stale_disabled and "disabled" in s.detail for s in dispatch.stale_gate_completions
        )

        # Original CommitClaim packet was NEVER sent and new-epoch capacity stays intact.
        submitted_claims_after = sum(1 for r, _ in port.submitted if r.operation_kind is OperationKind.COMMIT_CLAIM)
        assert submitted_claims_after == submitted_claims_before == 0
        live_rec = ledger.get_responsibility(acq_live)
        assert live_rec is not None and live_rec.state.value == "LIVE" and live_rec.capacity_held is True
    finally:
        commit_release.set()
        telem_release.set()
        reactor.close()
        writer.close(timeout_s=2.0)
        lane.stop(join_timeout_s=2.0)
        port.close()
        _close_popen(term_proc)
        _close_popen(live_proc)
    assert_lock_stack_empty()


def test_p0_c1_stale_idle_completion_preserves_stopping_stop_intent(tmp_path: Path) -> None:
    """Single runtime/coordinator: late stale IdleCommitKey and epoch-1 completions never clear STOPPING stop_intent."""
    rt = _make_runtime(tmp_path, loop_interval_s=5.0, with_lease=True, gpu_ids=(0,))
    paths: MachinePaths = rt["paths"]
    rid: RuntimeId = rt["runtime_id"]
    ledger: CapacityLedger = rt["capacity"]
    idle_proc, idle_pi = _spawn_sigterm_ignoring_child()
    try:
        active_stop_reason = _arm_stopping_preemptible_lease(
            paths,
            ledger,
            rt["gpu_rec"],
            owner_instance_id=_INST_1,
            gpu_id=0,
            runtime_id=rid,
            process_identity=idle_pi,
        )
        b_a = _binding(rid, 1, tmp_path, name="proj-a")
        st = _make_state(rid, [b_a], loop_interval_s=5.0)
        scope = os_env.current_process_scope()
        port = _FakePort()
        lane = LocalCommitLane(ledger, slow_threshold_s=1.0)
        faults = FaultStore()
        dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, fault_store=faults, machine_name=_MACH)
        idle_ctrl = IdleController(
            paths,
            ledger,
            lane,
            runtime_id=rid,
            instance_id=st.instance_id,
            executor_epoch=st.executor_epoch,
            registry_revision=st.registry_revision,
            host_id=st.host_id,
            boot_id=st.boot_id,
            pid_ns=scope.pid_ns_inode,
            pid=st.pid,
            start_ticks=st.start_ticks,
            startup_sequence=st.startup_sequence,
            handoff_check=lambda: HandoffFenceSnapshot(0, 0),
            capabilities=_LOCAL_CAPS,
        )
        reactor = AgentReactor(st, port, lane, dispatch, idle_controller=idle_ctrl, fault_store=faults)
        try:
            # Adopt the active STOPPING lease (live guardian process still exiting) on this runtime, then bump epoch.
            reactor.run_once(now_mono=time.monotonic(), now_wall=time.time())
            obs_before = ledger.observe_preemptible_lease_readonly()
            assert obs_before.slot is not None and obs_before.slot.lease is not None
            assert obs_before.slot.lease.phase == "STOPPING"
            st.executor_epoch = Epoch(2)

            # Submit a stale IdleCommitKey confirmation (old idle_instance_id + old epoch=1) via the same lane/reactor.
            lane.submit(
                IdleCommitKey(IdleInstanceId("idle-old-stale")),
                ExpectedRevision(Revision(1)),
                op_id=OperationId("op-idle-stale"),
                owner_instance_id=st.instance_id,
                executor_epoch=Epoch(1),
                registry_revision=st.registry_revision,
                binding_key=None,
                op=LocalCommitOp.confirm_preemptible_lease_running(
                    IdleInstanceId("idle-old-stale"),
                    expected_record_rev=ExpectedRevision(Revision(1)),
                    command_started_at=_NOW_UTC,
                    command_witness_digest=_DIG_1,
                    capabilities=_LOCAL_CAPS,
                ),
            )
            assert _wait_until(lambda: lane.in_flight_oldest_age() == 0.0, timeout_s=5.0)
            tick = reactor.run_once(now_mono=time.monotonic(), now_wall=time.time())
            assert tick.local_completions_consumed >= 1
            lease_obs = ledger.observe_preemptible_lease_readonly()
            assert lease_obs.slot is not None and lease_obs.slot.lease is not None
            assert lease_obs.slot.lease.phase == "STOPPING"
            assert lease_obs.slot.lease.stop is not None
            assert lease_obs.slot.lease.stop.reason == f"{active_stop_reason.namespace}:{active_stop_reason.code}"
            assert idle_ctrl.state().phase == "stopping"
        finally:
            reactor.close()
            lane.stop(join_timeout_s=2.0)
            port.close()
    finally:
        _close_popen(idle_proc)
    assert_lock_stack_empty()


def test_p0_c1_daemon_sigterm_while_local_commit_and_telemetry_stalled_under_3s(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt = _make_runtime(tmp_path, agent_mode="daemon", loop_interval_s=0.1, with_lease=True)
    paths: MachinePaths = rt["paths"]
    rid: RuntimeId = rt["runtime_id"]
    ledger: CapacityLedger = rt["capacity"]
    b_a = _binding(rid, 1, tmp_path, name="proj-daemon-stall")
    acq_stall = AcquisitionId("acq-c1-daemon-stall")
    stall_rev = _seed_responsibility(ledger, b_a, acq_stall, _task_id(0xD501), gpu_ids=(0,))

    commit_entered = threading.Event()
    commit_release = threading.Event()
    telem_entered = threading.Event()
    telem_release = threading.Event()
    telem_blocked_once = [False]
    commit_blocked_once = [False]
    rank40_state_in_fsync: list[str] = []
    stall_tl = threading.local()

    real_fsync = os.fsync

    def _stalled_fsync(fd: int) -> None:
        tname = threading.current_thread().name
        if getattr(stall_tl, "commit_stall", False) and tname == "qexp-local-commit-lane":
            stall_tl.commit_stall = False
            rank40_state_in_fsync.append(probe_lock_held(paths.local_admission_lock))
            commit_entered.set()
            commit_release.wait(timeout=_STALL_SECONDS)
        elif getattr(stall_tl, "telem_stall", False) and tname == "qexp-telemetry-writer":
            stall_tl.telem_stall = False
            telem_entered.set()
            telem_release.wait(timeout=_STALL_SECONDS)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", _stalled_fsync)

    orig_commit_send_gate = ledger.commit_send_gate

    def _flagged_commit_send_gate(acq_id: AcquisitionId, *args: Any, **kwargs: Any) -> Any:
        if acq_id == acq_stall and not commit_blocked_once[0]:
            commit_blocked_once[0] = True
            stall_tl.commit_stall = True
            try:
                return orig_commit_send_gate(acq_id, *args, **kwargs)
            finally:
                stall_tl.commit_stall = False
        return orig_commit_send_gate(acq_id, *args, **kwargs)

    monkeypatch.setattr(ledger, "commit_send_gate", _flagged_commit_send_gate)

    orig_replace = local_lanes_mod.atomic_replace_json

    def _flagged_health(target_path: Path, payload: Any, *args: Any, **kwargs: Any) -> Any:
        if target_path == paths.diagnostics_health_file and not telem_blocked_once[0]:
            telem_blocked_once[0] = True
            stall_tl.telem_stall = True
            try:
                return orig_replace(target_path, payload, *args, **kwargs)
            finally:
                stall_tl.telem_stall = False
        return orig_replace(target_path, payload, *args, **kwargs)

    monkeypatch.setattr(local_lanes_mod, "atomic_replace_json", _flagged_health)

    lane = LocalCommitLane(ledger, slow_threshold_s=0.1)
    writer = TelemetryWriter(paths)

    commit_submitted = [False]
    sig_sent = [False]
    t_sig = [0.0]
    t_drain_started = [0.0]
    hook_errors: list[BaseException] = []
    hook_deadline = time.monotonic() + 5.0
    port = _FakePort(
        record_lock_path=paths.scheduler_lock, on_drain=lambda: t_drain_started.__setitem__(0, time.monotonic())
    )

    def _trigger_sigterm(_now: float) -> None:
        try:
            if not commit_submitted[0]:
                commit_submitted[0] = True
                lane.submit(
                    acq_stall,
                    ExpectedRevision(Revision(stall_rev)),
                    op_id=OperationId("op-c1-daemon-stall"),
                    owner_instance_id=_INST_1,
                    executor_epoch=Epoch(1),
                    registry_revision=Revision(0),
                    binding_key=BindingKey(rid, b_a.project_id, b_a.binding_generation),
                    tx_id=TxId(f"{1:032x}"),
                    request_id=RequestId(f"{2:032x}"),
                    op=LocalCommitOp.commit_send_gate(
                        acq_stall,
                        ExpectedRevision(Revision(stall_rev)),
                        capabilities=_LOCAL_CAPS,
                        tx_id=TxId(f"{1:032x}"),
                        epoch=Epoch(1),
                        request_id=RequestId(f"{2:032x}"),
                    ),
                )
                assert commit_entered.wait(timeout=5.0)
                return
            if not sig_sent[0]:
                if commit_entered.is_set() and telem_entered.is_set():
                    sig_sent[0] = True
                    t_sig[0] = time.monotonic()
                    os.kill(os.getpid(), signal.SIGTERM)
                elif time.monotonic() >= hook_deadline:
                    hook_errors.append(
                        TimeoutError(
                            f"Timed out waiting for both fsync stalls: "
                            f"commit={commit_entered.is_set()}, telem={telem_entered.is_set()}"
                        )
                    )
                    sig_sent[0] = True
                    t_sig[0] = time.monotonic()
                    os.kill(os.getpid(), signal.SIGTERM)
        except BaseException as exc:  # noqa: BLE001 — surface periodic hook failures to test thread.
            hook_errors.append(exc)
            if not sig_sent[0]:
                sig_sent[0] = True
                t_sig[0] = time.monotonic()
                os.kill(os.getpid(), signal.SIGTERM)

    cfg = AgentDaemonConfig(
        runtime_root=paths.root,
        loop_interval_s=0.1,
        instance_id=_INST_1,
        shutdown_port_budget_s=3.0,
        normal_drain_budget_s=0.5,
        stop_epoch_budget_s=2.0,
        local_commit_stop_timeout_s=0.5,
        telemetry_close_timeout_s=0.5,
        install_signal_handlers=True,
        periodic_hooks=(_trigger_sigterm,),
    )
    daemon = AgentDaemon(
        cfg,
        paths=paths,
        identity=rt["identity"],
        config_store=rt["config_store"],
        registry=rt["registry"],
        lifecycle_store=rt["lifecycle"],
        capacity=ledger,
        gpu_policy_store=rt["gpu_store"],
        external_vram=rt["ext_vram"],
        port=port,
        commit_lane=lane,
        telemetry_writer=writer,
    )
    try:
        result: AgentRunResult = daemon.run()
        stop_elapsed = time.monotonic() - t_sig[0]
        assert not hook_errors, f"Periodic hook failed: {hook_errors!r}"
        assert commit_entered.is_set() and telem_entered.is_set()
        assert rank40_state_in_fsync == ["held"]
        assert sig_sent[0] is True
        assert t_drain_started[0] > 0.0
        wake_latency = t_drain_started[0] - t_sig[0]
        assert wake_latency < 1.0, f"SIGTERM wake/accept latency exceeded 1.0s: {wake_latency:.3f}s"
        assert result.admitted is True
        assert result.handled_signal == int(signal.SIGTERM)
        assert result.stop_reason == "signal_term"
        assert result.shutdown_duration_seconds <= 3.0
        assert stop_elapsed <= 3.0, f"Daemon SIGTERM shutdown exceeded 3.0s while stalled: {stop_elapsed:.3f}s"
        # Both worker threads MUST still be blocked in their 20s os.fsync when daemon.run() returns!
        assert lane._thread.is_alive() is True  # noqa: SLF001
        assert writer._thread.is_alive() is True  # noqa: SLF001
        assert result.cleanup_steps["commit_lane_stop"] == "detached_timeout"
        assert result.cleanup_steps["telemetry_close"] == "detached_timeout"
        assert port.calls == ["begin_epoch", "drain_normal_epoch", "begin_stop_epoch", "end_stop_epoch", "close"]
        assert "fence_epoch" not in port.calls
        assert all(state == "held" for _, state in port.lock_states)
        assert probe_lock_held(paths.scheduler_lock) == "free"
        lc = rt["lifecycle"].read_lifecycle_readonly()
        assert lc.state == "STOPPED" and lc.owner_exited is True
    finally:
        commit_release.set()
        telem_release.set()
        lane.stop(join_timeout_s=2.0)
        writer.close(timeout_s=2.0)
        if lane._thread.is_alive():  # noqa: SLF001
            lane._thread.join(timeout=2.0)  # noqa: SLF001
        if writer._thread.is_alive():  # noqa: SLF001
            writer._thread.join(timeout=2.0)  # noqa: SLF001
    assert_lock_stack_empty()


# ---------------------------------------------------------------------------
# P0-C2: 2-hung < 15s SLA, 4-hung cross-restart, 65+ binding fair rotation
# ---------------------------------------------------------------------------


def test_p0_c2_two_hung_workers_healthy_b_renewal_and_primary_claim_under_15s(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path, loop_interval_s=5.0, with_lease=True)
    paths: MachinePaths = rt["paths"]
    rid: RuntimeId = rt["runtime_id"]
    ledger: CapacityLedger = rt["capacity"]

    marker_dir = tmp_path / "markers-2hung"
    worker_script = _write_script(tmp_path, "p0_c2_worker.py", _REAL_WORKER_BODY)

    def _build_cmd(runtime_root: Path, channel_fd: int, slot_fd: int, slot_index: int) -> tuple[str, ...]:
        return (
            sys.executable,
            str(worker_script),
            "pool",
            str(runtime_root),
            str(channel_fd),
            str(slot_fd),
            str(slot_index),
            str(marker_dir),
            "proj-h1,proj-h2",
        )

    b_h1 = _binding(rid, 1, tmp_path, name="proj-h1")
    b_h2 = _binding(rid, 2, tmp_path, name="proj-h2")
    b_b = _binding(rid, 3, tmp_path, name="proj-b")
    bk_h1 = BindingKey(rid, b_h1.project_id, b_h1.binding_generation)
    bk_h2 = BindingKey(rid, b_h2.project_id, b_h2.binding_generation)
    bk_b = BindingKey(rid, b_b.project_id, b_b.binding_generation)

    port = PooledWorkerPort(
        paths.root,
        runtime_id=rid,
        owner_instance_id=_INST_1,
        worker_command_builder=_build_cmd,
        overdue_seconds=2.0,
        worker_env=_child_env(),
    )
    lane = LocalCommitLane(ledger, slow_threshold_s=1.0)
    st = _make_state(rid, [b_h1, b_h2, b_b], loop_interval_s=5.0)
    faults = FaultStore()
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, fault_store=faults, machine_name=_MACH)
    sync_sink = AgentExecutionSyncSink(
        port,
        binding_resolver=lambda pid: BindingContext(bk_b, b_b.shared_root, Revision(1), True),
    )
    resp_sink = AgentResponsibilitySink(
        ledger, lane, owner_instance_id=st.instance_id, executor_epoch=st.executor_epoch, registry_revision=Revision(1)
    )
    sup = AttemptSupervisor(
        machine_root=paths.root,
        instance_id=st.instance_id,
        capabilities=(
            _LOCAL_CAPS
            | PrincipalCapabilities.OBSERVE
            | PrincipalCapabilities.PUBLISH_EXECUTION_STATE
            | PrincipalCapabilities.CLAIM_AND_RENEW
        ),
        responsibilities=resp_sink,
        sync_sink=sync_sink,
        locks=LockHierarchy(),
        storage=DurableStore(),
    )
    submitted_sync_kinds: list[tuple[str, TaskId, str | None]] = []
    orig_submit_sync_running = sync_sink.submit_sync_running

    def _spy_submit_sync_running(req: Any) -> Any:
        submitted_sync_kinds.append((req.sync_kind, req.task_id, req.lease_expires_at))
        return orig_submit_sync_running(req)

    sync_sink.submit_sync_running = _spy_submit_sync_running  # type: ignore[method-assign]
    reactor = AgentReactor(
        st,
        port,
        lane,
        dispatch,
        supervisor=sup,
        execution_sync_sink=sync_sink,
        responsibility_sink=resp_sink,
        fault_store=faults,
    )
    hung_pids: list[int] = []
    run_proc, run_pi = _spawn_sigterm_ignoring_child()
    try:
        epoch = port.begin_epoch()
        st.executor_epoch = epoch

        # Initialize a REAL ProjectStore on proj-b with custom LeasePolicy(ttl_seconds=45, renew_interval_seconds=5.0).
        b_shared = Path(b_b.shared_root)
        proj_store = ProjectStore(b_shared, storage=DurableStore(), require_class_a_for_multiwriter=False)
        cli_actor = VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=_MACH)
        agent_actor = VerifiedActor.for_principal(
            PrincipalKind.LIVE_AGENT,
            machine_name=_MACH,
            runtime_id=rid,
            executor_epoch=epoch,
            registration_generation=bk_b.binding_gen,
        )
        now_dt = datetime.now(timezone.utc).replace(microsecond=0)
        proj_store.initialize_project(actor=cli_actor, project_id=b_b.project_id, updated_at=now_dt)
        proj_store.save_lease_policy(LeasePolicy(ttl_seconds=45, renew_interval_seconds=2.0), actor=cli_actor)
        proj_store.register_machine(
            RegisterMachineRequest(
                machine_name=_MACH,
                runtime_id=rid,
                shared_root=b_shared,
                host_id=HostId(os_env.current_process_scope().host_id),
                registration_generation=bk_b.binding_gen,
                now_utc=now_dt,
            ),
            actor=agent_actor,
        )
        prepared = proj_store.prepare_submission(
            SubmissionRequest(
                items=(
                    SubmissionItemInput(
                        command=(sys.executable, "-c", "pass"),
                        working_directory="/tmp",
                        lane=Lane.GPU,
                        requested_gpus=1,
                        name="lease-task",
                    ),
                    SubmissionItemInput(
                        command=(sys.executable, "-c", "pass"),
                        working_directory="/tmp",
                        lane=Lane.GPU,
                        requested_gpus=1,
                        name="live-task",
                    ),
                ),
                target_group=GroupName("exp-p0c2"),
                create_group=True,
                worker_delta={_MACH.value: {"scheduling_role": "primary"}},
                idempotency_key="idem-p0c2-b",
            ),
            actor=cli_actor,
            updated_at=now_dt,
        )
        sub_res = proj_store.continue_submission(
            prepared.operation_id, ExpectedRevision(prepared.prepared_rev), actor=cli_actor, updated_at=now_dt
        )
        assert len(sub_res.task_ids) == 2
        b_lease_tid, b_live_tid = sub_res.task_ids

        # Task A (AUTH_PENDING, GPU 1): BOUNDED_LEASE, current_attempt.phase == "claimed", policy TTL=45s.
        claim_dt = now_dt - timedelta(seconds=3)
        clock_obs = ClockObservation(
            observation_id="obs-p0c2-claim",
            provider=ClockProviderKind.CHRONY,
            observed_at=claim_dt,
            monotonic_observed_at=time.monotonic(),
            boot_id=BootId(os_env.read_boot_id()),
            lower_error_seconds=-0.005,
            upper_error_seconds=0.005,
            max_drift_rate=0.0005,
            provider_margin_seconds=0.002,
        )
        b_lease_acq = AcquisitionId("acq-b-lease-01")
        claim_lease = proj_store.commit_claim(
            CommitClaimRequest(
                task_id=b_lease_tid,
                tx_id=TxId("tx-claim-b-lease"),
                machine_name=_MACH,
                acquisition_id=b_lease_acq,
                assigned_gpus=(1,),
                authority_mode=AuthorityMode.BOUNDED_LEASE,
                clock_observation=clock_obs,
                lease_ttl_seconds=None,
                updated_at=claim_dt,
            ),
            actor=agent_actor,
        )
        assert claim_lease.status in {"committed", "won"}
        t_lease_init = proj_store.reader.read_task(b_lease_tid)
        assert t_lease_init is not None and t_lease_init.active_claim is not None
        assert t_lease_init.current_attempt is not None
        assert t_lease_init.active_claim.authority_mode is AuthorityMode.BOUNDED_LEASE
        assert t_lease_init.current_attempt.phase == "claimed"
        lease_aid = t_lease_init.current_attempt.attempt_id
        lease_tok = t_lease_init.active_claim.fencing_token
        init_lease_rec = proj_store.reader.read_task_lease(b_lease_tid, lease_tok)
        assert init_lease_rec is not None and init_lease_rec.lease_seq == 1
        _seed_responsibility(
            ledger,
            b_b,
            b_lease_acq,
            b_lease_tid,
            gpu_ids=(1,),
            transitions=(MarkClaimCommitted(lease_aid, lease_aid.attempt_number, lease_tok, TxId(f"{1:032x}")),),
        )

        # Task B (LIVE, GPU 2): authorized -> HOLDER_BOUND, current_attempt.phase == "starting", real live child proc.
        b_live_acq = AcquisitionId("acq-b-live-01")
        claim_live = proj_store.commit_claim(
            CommitClaimRequest(
                task_id=b_live_tid,
                tx_id=TxId("tx-claim-b-live"),
                machine_name=_MACH,
                acquisition_id=b_live_acq,
                assigned_gpus=(2,),
                authority_mode=AuthorityMode.BOUNDED_LEASE,
                clock_observation=clock_obs,
                lease_ttl_seconds=60.0,
                updated_at=now_dt,
            ),
            actor=agent_actor,
        )
        assert claim_live.status in {"committed", "won"}
        t_live_claimed = proj_store.reader.read_task(b_live_tid)
        assert t_live_claimed is not None and t_live_claimed.active_claim is not None
        assert t_live_claimed.current_attempt is not None
        live_aid = t_live_claimed.current_attempt.attempt_id
        live_tok = t_live_claimed.active_claim.fencing_token
        auth_live = proj_store.authorize_launch(
            AuthorizeLaunchRequest(
                task_id=b_live_tid,
                tx_id=TxId("tx-auth-b-live"),
                attempt_id=live_aid,
                fencing_token=live_tok,
                machine_name=_MACH,
                acquisition_id=b_live_acq,
                launch_id=LaunchId("5" * 32),
                caller_clock=clock_obs,
                updated_at=now_dt,
            ),
            actor=agent_actor,
        )
        assert auth_live.status == "authorized"
        t_live_init = proj_store.reader.read_task(b_live_tid)
        assert t_live_init is not None and t_live_init.active_claim is not None
        assert t_live_init.current_attempt is not None
        assert t_live_init.active_claim.authority_mode is AuthorityMode.HOLDER_BOUND
        assert t_live_init.current_attempt.phase == "starting"
        clm_run = LaunchClaimant(
            rid,
            b_b.project_id,
            b_b.binding_generation,
            b_live_acq,
            live_aid,
            live_tok,
            LaunchId("5" * 32),
            Nonce("6" * 32),
            run_pi.host_id,
            run_pi.boot_id,
            run_pi.pid_ns,
            run_proc.pid,
            int(run_pi.wrapper_start_ticks or 1),
        )
        _seed_responsibility(
            ledger,
            b_b,
            b_live_acq,
            b_live_tid,
            gpu_ids=(2,),
            transitions=(
                MarkClaimCommitted(live_aid, live_aid.attempt_number, live_tok, TxId(f"{1:032x}")),
                MarkLaunchAuthorized(LaunchId("5" * 32), True),
                MarkLaunchPending(clm_run),
                MarkLive(run_pi, _NOW_UTC),
            ),
        )
        assert sup.cold_start_census(_budget()).census_complete

        # Occupy slots 0 and 1 with H1 and H2, then SIGSTOP both worker PIDs to simulate D-state hangs.
        for idx, (bk, b) in enumerate(((bk_h1, b_h1), (bk_h2, b_h2)), start=1):
            req = PortRequest(
                request_id=RequestId(f"req-hang-{idx}"),
                tx_id=TxId(f"tx-hang-{idx}"),
                operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
                binding_key=bk,
                canonical_shared_root=b.shared_root,
                registry_revision=Revision(1),
                delegator_principal=PrincipalKind.LIVE_AGENT,
                actor_capabilities=_SHARED_CAPS,
                binding_enabled=True,
                source_revisions={},
                payload=ObserveScopeStateRequestPayload(scope_kind="quiescence"),
            )
            receipt = port.submit(req)
            assert receipt.worker_slot in (0, 1)

        assert _wait_until(
            lambda: (marker_dir / "proj-h1.ready").exists() and (marker_dir / "proj-h2.ready").exists(),
            timeout_s=10.0,
        )
        for name in ("proj-h1.ready", "proj-h2.ready"):
            pid = int((marker_dir / name).read_text(encoding="utf-8").strip())
            hung_pids.append(pid)
            os.kill(pid, signal.SIGSTOP)
        assert all(_wait_until(lambda _p=p: _is_stopped_state(_p), timeout_s=2.0) for p in hung_pids)

        assert _wait_until(
            lambda: (port.poll(), port.health_snapshot().overdue_worker_count == 2)[1],
            timeout_s=5.0,
        )
        snap = port.health_snapshot()
        assert snap.free_slot_count == 2
        assert snap.supported_hang_limit == 2
        assert snap.envelope == "degraded"

        # Healthy project B: submit ALL competing workloads simultaneously from t=0 and drive real run_loop():
        # 1) Background ObserveScopeState (bg_req)
        # 2) Pre-launch BOUNDED_LEASE renewal for b_lease_acq (AUTH_PENDING)
        # 3) HOLDER_BOUND LIVE attempt b_live_acq
        # 4) Primary Claim (ObserveCandidates -> LocalCommitLane -> AdmitSend -> CommitClaim -> AUTH_PENDING)
        b_cand_tid = _task_id(0xB01)
        b_claim_acq = AcquisitionId("acq-b-primary-01")
        bg_done = False
        sync_applied = False
        claim_proposed = False
        claim_committed = False
        auth_pending_persisted = False
        stop_ev = threading.Event()
        hook_errors: list[BaseException] = []

        bg_req = PortRequest(
            request_id=RequestId("req-b-bg"),
            tx_id=TxId("tx-b-bg"),
            operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
            binding_key=bk_b,
            canonical_shared_root=b_b.shared_root,
            registry_revision=Revision(1),
            delegator_principal=PrincipalKind.LIVE_AGENT,
            actor_capabilities=_SHARED_CAPS,
            binding_enabled=True,
            source_revisions={},
            payload=ObserveScopeStateRequestPayload(scope_kind="quiescence"),
        )
        cand_req = dispatch._mk_req(
            bk_b,
            OperationKind.OBSERVE_CANDIDATES,
            ObserveCandidatesRequestPayload("gpu", "primary", OperationId("round-b-1")),
        )
        cand_req_id = cand_req.request_id

        orig_ingest = dispatch.ingest_port_event

        def _track_event(ev: PortEvent[Any], *, now_mono: float | None = None) -> bool:
            nonlocal bg_done, claim_proposed, claim_committed
            if ev.request_id == bg_req.request_id:
                bg_done = True
                return True
            if ev.request_id == cand_req_id:
                assert isinstance(ev.payload, ObserveCandidatesResponsePayload)
                assert b_cand_tid in ev.payload.candidate_task_ids
                dispatch.queue_claim_proposal(
                    _make_claim_proposal(bk_b, Path(b_b.shared_root), acq_id=b_claim_acq, task_idx=0xB01, gpu_ids=(0,))
                )
                claim_proposed = True
                return orig_ingest(ev, now_mono=now_mono)
            if ev.operation_kind is OperationKind.COMMIT_CLAIM and ev.binding_key == bk_b:
                assert ev.effect_status is EffectStatus.COMMITTED
                assert isinstance(ev.payload, CommitClaimResponsePayload)
                assert ev.payload.decision is TxDecisionStatus.COMMITTED
                claim_committed = True
            return orig_ingest(ev, now_mono=now_mono)

        applied_expiries: list[str] = []

        def _check_sla_done(_now: float) -> None:
            nonlocal sync_applied, auth_pending_persisted
            try:
                # Track >= 2 successive pre-expiry renew_lease applications purely via in-memory supervisor state
                # (ZERO shared filesystem I/O inside the reactor loop!).
                lease_rec = ledger.get_responsibility(b_lease_acq)
                lease_renew_count = sum(
                    1 for kind, tid, _exp in submitted_sync_kinds if kind == "renew_lease" and tid == b_lease_tid
                )
                if lease_rec is not None and (entry := sup._lookup_obs(lease_rec)) is not None:  # noqa: SLF001
                    obs, _stamp = entry
                    if (
                        obs.observed is True
                        and obs.authority_mode == AuthorityMode.BOUNDED_LEASE.value
                        and obs.lease_expires_at is not None
                        and obs.lease_expires_at != init_lease_rec.lease_expires_at
                        and obs.lease_renew_at is not None
                        and parse_utc_strict(obs.lease_renew_at) < parse_utc_strict(obs.lease_expires_at)
                    ):
                        if not applied_expiries or applied_expiries[-1] != obs.lease_expires_at:
                            applied_expiries.append(obs.lease_expires_at)
                        if len(applied_expiries) >= 2 and lease_renew_count >= 2:
                            sync_applied = True
                rec = ledger.get_responsibility(b_claim_acq)
                if rec is not None and rec.state.value == "AUTH_PENDING":
                    auth_pending_persisted = True
                if (sync_applied and auth_pending_persisted) or (time.monotonic() - t_sla >= 15.0):
                    stop_ev.set()
            except BaseException as exc:  # noqa: BLE001 — surface periodic hook failures to test thread.
                hook_errors.append(exc)
                stop_ev.set()

        dispatch.ingest_port_event = _track_event  # type: ignore[method-assign]
        reactor._periodic_hooks = (_check_sla_done,)  # noqa: SLF001

        t_sla = time.monotonic()
        bg_receipt = port.submit(bg_req)
        assert bg_receipt.worker_slot in (2, 3)
        dispatch.queue_port_request(cand_req)

        # Normal event-driven AgentReactor.run_loop() with real loop_interval_s=5.0 and _compute_next_timeout_s().
        reactor.run_loop(stop_event=stop_ev)
        elapsed = time.monotonic() - t_sla
        assert not hook_errors, f"Periodic hook failed: {hook_errors!r}"
        assert bg_done and sync_applied and claim_proposed and claim_committed and auth_pending_persisted, (
            f"bg_done={bg_done}, sync_applied={sync_applied}, "
            f"claim_proposed={claim_proposed}, claim_committed={claim_committed}, "
            f"auth_pending_persisted={auth_pending_persisted}, "
            f"submitted_sync_kinds={submitted_sync_kinds}, "
            f"lease_obs={sup._lookup_obs(ledger.get_responsibility(b_lease_acq)) if ledger.get_responsibility(b_lease_acq) else None}, "  # noqa: SLF001
            f"in_flight={port.in_flight_bindings()}, health={port.health_snapshot()}, "
            f"res_rec={ledger.get_responsibility(b_claim_acq)}, sync_inflight={sync_sink.inflight_keys()}"
        )
        # renew_lease MUST run >=2 times ONLY for BOUNDED_LEASE b_lease_tid with lease_expires_at=None, NEVER HOLDER_BOUND.
        renew_lease_calls = [x for x in submitted_sync_kinds if x[0] == "renew_lease" and x[1] == b_lease_tid]
        renew_live_calls = [x for x in submitted_sync_kinds if x[0] == "renew_lease" and x[1] == b_live_tid]
        assert len(renew_lease_calls) >= 2 and all(exp is None for _, _, exp in renew_lease_calls)
        assert renew_live_calls == []
        # Persisted ProjectStore lease honors exact custom LeasePolicy(ttl_seconds=45) relative to renewed_at
        # and completed >=2 successive renewals strictly BEFORE initial lease expiry.
        persisted_lease = proj_store.reader.read_task_lease(b_lease_tid, lease_tok)
        assert persisted_lease is not None and persisted_lease.lease_seq >= 3
        ttl_actual = (
            parse_utc_strict(persisted_lease.lease_expires_at) - parse_utc_strict(persisted_lease.renewed_at)
        ).total_seconds()
        assert ttl_actual == 45.0, f"Expected exact custom 45s LeasePolicy TTL, got {ttl_actual:.2f}s"
        assert parse_utc_strict(persisted_lease.renewed_at) < parse_utc_strict(init_lease_rec.lease_expires_at)
        final_lease_rec = ledger.get_responsibility(b_lease_acq)
        assert final_lease_rec is not None
        final_obs_entry = sup._lookup_obs(final_lease_rec)  # noqa: SLF001
        assert final_obs_entry is not None
        assert final_obs_entry[0].lease_expires_at == persisted_lease.lease_expires_at
        assert final_obs_entry[0].lease_renew_at is not None
        assert parse_utc_strict(final_obs_entry[0].lease_renew_at) < parse_utc_strict(persisted_lease.lease_expires_at)
        # Direct negative check: ProjectStore rejects renew_attempt_lease on HOLDER_BOUND task.
        rej_live = proj_store.renew_attempt_lease(
            RenewLeaseRequest(
                task_id=b_live_tid,
                attempt_id=live_aid,
                fencing_token=live_tok,
                machine_name=_MACH,
                acquisition_id=b_live_acq,
                lease_expires_at=None,
                renewed_at=datetime.now(timezone.utc),
            ),
            actor=agent_actor,
        )
        assert rej_live.status == "rejected"
        assert elapsed < 15.0, f"Healthy project B SLA exceeded 15.0s under 2 hung workers: {elapsed:.3f}s"
        # Confirm both hung workers remained SIGSTOPped throughout B's SLA completion.
        assert all(_is_stopped_state(p) for p in hung_pids)
    finally:
        for pid in hung_pids:
            _stop_and_reap_pid(pid, send_cont=True)
        _close_popen(run_proc)
        reactor.close()
        lane.stop(join_timeout_s=2.0)
        port.close()
    assert_lock_stack_empty()


def test_p0_c2_renew_lease_authority_invariants_and_unsuccessful_merge(tmp_path: Path) -> None:
    """R4 P1-01 & P1-02: renew_lease planner authority invariants and fail-closed supervisor merge."""
    rt = _make_runtime(tmp_path, loop_interval_s=5.0, with_lease=True)
    paths: MachinePaths = rt["paths"]
    rid: RuntimeId = rt["runtime_id"]
    ledger: CapacityLedger = rt["capacity"]
    b1 = _binding(rid, 1, tmp_path, name="proj-inv")
    tid_auth = _task_id(0xE101)
    aid_auth = AttemptId(tid_auth, 1)
    acq_auth = AcquisitionId("acq-inv-auth")
    _seed_responsibility(
        ledger,
        b1,
        acq_auth,
        tid_auth,
        gpu_ids=(0,),
        transitions=(MarkClaimCommitted(aid_auth, 1, FencingToken(1), TxId(f"{1:032x}")),),
    )
    rec_auth = ledger.get_responsibility(acq_auth)
    assert rec_auth is not None

    live_proc, live_pi = _spawn_sigterm_ignoring_child()
    try:
        tid_live = _task_id(0xE102)
        aid_live = AttemptId(tid_live, 1)
        acq_live = AcquisitionId("acq-inv-live")
        clm_live = LaunchClaimant(
            rid,
            b1.project_id,
            b1.binding_generation,
            acq_live,
            aid_live,
            FencingToken(2),
            LaunchId("7" * 32),
            Nonce("8" * 32),
            live_pi.host_id,
            live_pi.boot_id,
            live_pi.pid_ns,
            live_proc.pid,
            int(live_pi.wrapper_start_ticks or 1),
        )
        _seed_responsibility(
            ledger,
            b1,
            acq_live,
            tid_live,
            gpu_ids=(1,),
            transitions=(
                MarkClaimCommitted(aid_live, 1, FencingToken(2), TxId(f"{1:032x}")),
                MarkLaunchAuthorized(LaunchId("7" * 32), True),
                MarkLaunchPending(clm_live),
                MarkLive(live_pi, _NOW_UTC),
            ),
        )
        rec_live = ledger.get_responsibility(acq_live)
        assert rec_live is not None

        now_utc = "2026-12-22T05:00:00Z"
        past_utc = "2026-12-22T04:00:00Z"
        empty_ev = EvidenceBundle()
        full_caps = _LOCAL_CAPS | PrincipalCapabilities.OBSERVE | PrincipalCapabilities.CLAIM_AND_RENEW

        def _has_renew(plan: Any) -> bool:
            return any(
                isinstance(a, SubmitSharedSync)
                and isinstance(a.request, exec_ports.SyncRunningRequest)
                and a.request.sync_kind == "renew_lease"
                for a in plan.actions
            )

        # 1) LIVE with authority_mode="holder_bound" (even past lease_expires_at) -> ZERO renew_lease.
        plan_live = plan_attempt_reconciliation(
            rec_live,
            evidence=empty_ev,
            wrapper_probe=None,
            pgid_probe=probe_process_group(live_pi),
            shared_obs=SharedAttemptObservation(
                observed=True,
                task_phase="running",
                attempt_status="running",
                authority_mode=AuthorityMode.HOLDER_BOUND.value,
                launch_consumed=True,
                lease_expires_at=past_utc,
            ),
            handoff_active=False,
            capabilities=full_caps,
            now_utc=now_utc,
        )
        assert not _has_renew(plan_live)

        # 2) AUTH_PENDING with authority_mode="holder_bound" -> ZERO renew_lease.
        plan_hb_auth = plan_attempt_reconciliation(
            rec_auth,
            evidence=empty_ev,
            wrapper_probe=None,
            pgid_probe=None,
            shared_obs=SharedAttemptObservation(
                observed=True,
                task_phase="running",
                attempt_status="claimed",
                authority_mode=AuthorityMode.HOLDER_BOUND.value,
                launch_consumed=False,
                lease_expires_at=past_utc,
            ),
            handoff_active=False,
            capabilities=full_caps,
            now_utc=now_utc,
        )
        assert not _has_renew(plan_hb_auth)

        # 3) AUTH_PENDING with bounded_lease + launch_consumed=True -> ZERO renew_lease.
        plan_consumed = plan_attempt_reconciliation(
            rec_auth,
            evidence=empty_ev,
            wrapper_probe=None,
            pgid_probe=None,
            shared_obs=SharedAttemptObservation(
                observed=True,
                task_phase="running",
                attempt_status="claimed",
                authority_mode=AuthorityMode.BOUNDED_LEASE.value,
                launch_consumed=True,
                lease_expires_at=past_utc,
            ),
            handoff_active=False,
            capabilities=full_caps,
            now_utc=now_utc,
        )
        assert not _has_renew(plan_consumed)

        # 4) Eligible AUTH_PENDING bounded_lease with CLAIM_AND_RENEW -> renew_lease with lease_expires_at=None.
        due_obs = SharedAttemptObservation(
            observed=True,
            task_phase="running",
            attempt_status="claimed",
            authority_mode=AuthorityMode.BOUNDED_LEASE.value,
            launch_consumed=False,
            lease_expires_at="2026-12-22T05:05:00Z",
            lease_renew_at=past_utc,
        )
        plan_ok = plan_attempt_reconciliation(
            rec_auth,
            evidence=empty_ev,
            wrapper_probe=None,
            pgid_probe=None,
            shared_obs=due_obs,
            handoff_active=False,
            capabilities=full_caps,
            now_utc=now_utc,
        )
        renew_actions = [
            a
            for a in plan_ok.actions
            if isinstance(a, SubmitSharedSync)
            and isinstance(a.request, exec_ports.SyncRunningRequest)
            and a.request.sync_kind == "renew_lease"
        ]
        assert len(renew_actions) == 1 and renew_actions[0].request.lease_expires_at is None

        # 5) Missing CLAIM_AND_RENEW -> capability_denied (blocked_by_capability=True), ZERO renew_lease.
        plan_no_cap = plan_attempt_reconciliation(
            rec_auth,
            evidence=empty_ev,
            wrapper_probe=None,
            pgid_probe=None,
            shared_obs=due_obs,
            handoff_active=False,
            capabilities=_LOCAL_CAPS | PrincipalCapabilities.OBSERVE,
            now_utc=now_utc,
        )
        assert not _has_renew(plan_no_cap)
        assert plan_no_cap.blocked_by_capability is True
        assert plan_no_cap.reason is not None and plan_no_cap.reason.code == "capability_denied"

        # 6) Supervisor _merge_sync_result negative outcomes preserve cached lease_expires_at and invalidate observed.
        port = _FakePort()
        lane = LocalCommitLane(ledger)
        try:
            bk1 = BindingKey(rid, b1.project_id, b1.binding_generation)
            sync_sink = AgentExecutionSyncSink(
                port, binding_resolver=lambda _pid: BindingContext(bk1, b1.shared_root, Revision(1), True)
            )
            resp_sink = AgentResponsibilitySink(
                ledger, lane, owner_instance_id=_INST_1, executor_epoch=Epoch(1), registry_revision=Revision(1)
            )
            sup = AttemptSupervisor(
                machine_root=paths.root,
                instance_id=_INST_1,
                capabilities=full_caps,
                responsibilities=resp_sink,
                sync_sink=sync_sink,
                locks=LockHierarchy(),
                storage=DurableStore(),
            )
            cached_exp = "2026-12-22T05:00:00Z"
            cases: list[tuple[str, AuthorityStatus, EffectStatus, bool, str | None]] = [
                (
                    "proven_no_effect",
                    AuthorityStatus.CURRENT,
                    EffectStatus.PROVEN_NO_EFFECT,
                    True,
                    "2099-01-01T00:00:00Z",
                ),
                ("unknown", AuthorityStatus.CURRENT, EffectStatus.UNKNOWN, True, "2099-01-01T00:00:00Z"),
                ("accepted_false", AuthorityStatus.CURRENT, EffectStatus.COMMITTED, False, "2099-01-01T00:00:00Z"),
                ("missing_ts", AuthorityStatus.CURRENT, EffectStatus.COMMITTED, True, None),
                ("invalid_ts", AuthorityStatus.CURRENT, EffectStatus.COMMITTED, True, "not-a-utc"),
                ("stale", AuthorityStatus.STALE_FENCED, EffectStatus.COMMITTED, True, "2099-01-01T00:00:00Z"),
            ]
            for idx, (label, auth_st, eff_st, accepted, exp_val) in enumerate(cases, start=1):
                sup._store_obs(  # noqa: SLF001
                    acq_auth,
                    b1.project_id,
                    aid_auth,
                    SharedAttemptObservation(
                        observed=True,
                        task_phase="running",
                        attempt_status="claimed",
                        authority_mode=AuthorityMode.BOUNDED_LEASE.value,
                        launch_consumed=False,
                        lease_expires_at=cached_exp,
                    ),
                    10.0,
                )
                req_id = RequestId(f"{idx:032x}")
                sup._pending_sync[req_id] = (acq_auth, b1.project_id, aid_auth, "renew_lease", None)  # noqa: SLF001
                sup._merge_sync_result(  # noqa: SLF001
                    exec_ports.ExecutionSyncResult(
                        req_id,
                        auth_st,
                        eff_st,
                        None,
                        None,
                        None,
                        {"accepted": accepted, "lease_expires_at": exp_val},
                    ),
                    _budget(),
                )
                entry = sup._lookup_obs(rec_auth)  # noqa: SLF001
                assert entry is not None, f"missing obs after {label}"
                assert entry[0].lease_expires_at == cached_exp, f"{label} overwrote cached lease_expires_at"
                assert entry[0].observed is False, f"{label} did not invalidate observed=False"

            # 7) Differing initial TTL (120s, renew_interval=2s -> margin=118s) vs shorter renewed policy TTL (45s):
            # derived renew_at would be in the past (-73s), so supervisor MUST invalidate observed=False and clear
            # lease_renew_at so next reconcile runs ObserveAttempt instead of a continuous renew_lease loop!
            now_fixed = "2026-12-22T05:00:00Z"
            sup_fixed = AttemptSupervisor(
                machine_root=paths.root,
                instance_id=_INST_1,
                capabilities=full_caps,
                responsibilities=resp_sink,
                sync_sink=sync_sink,
                locks=LockHierarchy(),
                storage=DurableStore(),
                now_utc_fn=lambda: now_fixed,
            )
            sup_fixed._store_obs(  # noqa: SLF001
                acq_auth,
                b1.project_id,
                aid_auth,
                SharedAttemptObservation(
                    observed=True,
                    task_phase="running",
                    attempt_status="claimed",
                    authority_mode=AuthorityMode.BOUNDED_LEASE.value,
                    launch_consumed=False,
                    lease_expires_at="2026-12-22T05:01:58Z",  # initial 120s TTL from 04:59:58
                    lease_renew_at="2026-12-22T05:00:00Z",  # 2s renew interval -> 118s margin
                ),
                10.0,
            )
            diff_req_id = RequestId("d" * 32)
            sup_fixed._pending_sync[diff_req_id] = (acq_auth, b1.project_id, aid_auth, "renew_lease", None)  # noqa: SLF001
            renewed_45s = "2026-12-22T05:00:45Z"
            sup_fixed._merge_sync_result(  # noqa: SLF001
                exec_ports.ExecutionSyncResult(
                    diff_req_id,
                    AuthorityStatus.CURRENT,
                    EffectStatus.COMMITTED,
                    None,
                    None,
                    None,
                    {"accepted": True, "lease_expires_at": renewed_45s},
                ),
                _budget(),
            )
            diff_entry = sup_fixed._lookup_obs(rec_auth)  # noqa: SLF001
            assert diff_entry is not None
            assert diff_entry[0].lease_expires_at == renewed_45s
            assert diff_entry[0].lease_renew_at is None
            assert diff_entry[0].observed is False
            # Planner must NOT immediately emit another renew_lease when observed=False!
            plan_after_diff = plan_attempt_reconciliation(
                rec_auth,
                evidence=empty_ev,
                wrapper_probe=None,
                pgid_probe=None,
                shared_obs=diff_entry[0],
                handoff_active=False,
                capabilities=full_caps,
                now_utc=now_fixed,
            )
            assert not _has_renew(plan_after_diff)
        finally:
            lane.stop(join_timeout_s=2.0)
            port.close()
    finally:
        _close_popen(live_proc)
    assert_lock_stack_empty()


def test_p0_c2_four_hung_workers_cross_restart_local_safety_and_shutdown(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path, agent_mode="daemon", loop_interval_s=0.2, with_lease=True)
    paths: MachinePaths = rt["paths"]
    rid: RuntimeId = rt["runtime_id"]
    ledger: CapacityLedger = rt["capacity"]

    release_dir = tmp_path / "rel-4hang"
    release_dir.mkdir()
    holder_script = _write_script(
        tmp_path,
        "slot_holder_c2.py",
        """
        import os, sys, time
        from pathlib import Path

        slot_fd = int(sys.argv[1])
        release_file = Path(sys.argv[2])
        os.set_inheritable(slot_fd, False)
        while not release_file.exists():
            time.sleep(0.01)
        os.close(slot_fd)
        """,
    )
    table = SlotLockTable(paths.root)
    release_files = [release_dir / f"rel-{i}" for i in range(WORKER_SLOT_CAPACITY)]
    holders: list[subprocess.Popen[bytes]] = []
    spawn_calls = [0]

    def _counting_builder(runtime_root: Path, channel_fd: int, slot_fd: int, slot_index: int) -> tuple[str, ...]:
        spawn_calls[0] += 1
        raise AssertionError("Must NEVER spawn a 5th worker when all 4 slots are occupied")

    b1 = _binding(rid, 1, tmp_path, name="proj-4hang")
    rt["registry"].upsert_binding(b1)
    bk1 = BindingKey(rid, b1.project_id, b1.binding_generation)

    term_proc, term_pi = _spawn_sigterm_ignoring_child()
    locks = _RecordingLockHierarchy()
    storage = DurableStore()
    port: PooledWorkerPort | None = None
    lane = LocalCommitLane(ledger, slow_threshold_s=1.0)
    try:
        # Hold all 4 worker-slot-{0..3}.lock across a fresh PooledWorkerPort / AgentDaemon restart.
        for i in range(WORKER_SLOT_CAPACITY):
            holders.append(_spawn_unverified_slot_holder(table, i, holder_script, release_files[i], binding_key=bk1))

        # Seed a real TERMINATING subprocess (GPU 0) and an exited LIVE process (GPU 1) for local capacity release.
        tid_term = _task_id(0x4001)
        aid_term = AttemptId(tid_term, 1)
        acq_term = AcquisitionId("acq-4h-term")
        clm_term = LaunchClaimant(
            rid,
            b1.project_id,
            b1.binding_generation,
            acq_term,
            aid_term,
            FencingToken(1),
            LaunchId("a" * 32),
            Nonce("b" * 32),
            term_pi.host_id,
            term_pi.boot_id,
            term_pi.pid_ns,
            term_proc.pid,
            int(term_pi.wrapper_start_ticks or 1),
        )
        term_pi_wrapped = replace(
            term_pi, wrapper_pid=term_proc.pid, wrapper_start_ticks=term_pi.process_group_start_ticks
        )
        dec, created = create_or_load_termination_decision(
            paths.root,
            project_id=b1.project_id,
            binding_gen=b1.binding_generation,
            acquisition_id=acq_term,
            task_id=tid_term,
            attempt_id=aid_term,
            fencing_token=FencingToken(1),
            cause="cancel_requested",
            process_identity=term_pi_wrapped,
            grace_seconds=0.15,
            now_utc=_NOW_UTC,
            locks=locks,
            storage=storage,
            blocking=True,
        )
        assert created and dec is not None
        mark_termination_shared_committed(
            paths.root,
            project_id=b1.project_id,
            attempt_id=aid_term,
            decision_id=dec.decision_id,
            committed_at=_NOW_UTC,
            locks=locks,
            storage=storage,
            blocking=True,
        )
        _seed_responsibility(
            ledger,
            b1,
            acq_term,
            tid_term,
            gpu_ids=(0,),
            transitions=(
                MarkClaimCommitted(aid_term, 1, FencingToken(1), TxId(f"{1:032x}")),
                MarkLaunchAuthorized(LaunchId("a" * 32), True),
                MarkLaunchPending(clm_term),
                MarkLive(term_pi, _NOW_UTC),
                MarkTerminating(dec.decision_id, "cancel_requested"),
            ),
        )

        # Spawn and let a short-lived process exit cleanly so local cleanup/capacity release runs with 0 free slots.
        dead_proc = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
        dead_obs = os_env.observe_process_identity(dead_proc.pid)
        dead_ticks = dead_obs.stat.start_time_ticks if dead_obs.stat is not None else 1
        dead_proc.wait(timeout=5.0)
        scope = os_env.current_process_scope()
        dead_pi = ProcessIdentity(
            HostId(scope.host_id),
            BootId(scope.boot_id),
            scope.pid_ns_inode,
            None,
            None,
            dead_proc.pid,
            dead_ticks,
        )
        tid_dead = _task_id(0x4002)
        aid_dead = AttemptId(tid_dead, 1)
        acq_dead = AcquisitionId("acq-4h-dead")
        clm_dead = LaunchClaimant(
            rid,
            b1.project_id,
            b1.binding_generation,
            acq_dead,
            aid_dead,
            FencingToken(2),
            LaunchId("c" * 32),
            Nonce("d" * 32),
            dead_pi.host_id,
            dead_pi.boot_id,
            dead_pi.pid_ns,
            dead_proc.pid,
            dead_ticks,
        )
        _seed_responsibility(
            ledger,
            b1,
            acq_dead,
            tid_dead,
            gpu_ids=(1,),
            transitions=(
                MarkClaimCommitted(aid_dead, 1, FencingToken(2), TxId(f"{1:032x}")),
                MarkLaunchAuthorized(LaunchId("c" * 32), True),
                MarkLaunchPending(clm_dead),
                MarkLive(dead_pi, _NOW_UTC),
            ),
        )
        write_exit(
            paths.root,
            ExitRecord(
                b1.project_id,
                tid_dead,
                aid_dead,
                1,
                acq_dead,
                FencingToken(2),
                LaunchId("c" * 32),
                Nonce("d" * 32),
                dead_pi,
                0,
                None,
                _NOW_UTC,
            ),
        )

        port = PooledWorkerPort(
            paths.root,
            runtime_id=rid,
            owner_instance_id=_INST_2,
            worker_command_builder=_counting_builder,
            worker_env=_child_env(),
        )
        resp_sink = AgentResponsibilitySink(
            ledger, lane, owner_instance_id=_INST_2, executor_epoch=Epoch(1), registry_revision=Revision(1)
        )
        sync_sink = AgentExecutionSyncSink(
            port, binding_resolver=lambda _pid: BindingContext(bk1, b1.shared_root, Revision(1), True)
        )
        sup = AttemptSupervisor(
            machine_root=paths.root,
            instance_id=_INST_2,
            capabilities=_LOCAL_CAPS,
            responsibilities=resp_sink,
            sync_sink=sync_sink,
            locks=locks,
            storage=storage,
        )
        assert sup.cold_start_census(_budget()).census_complete

        checked_sat = [False]
        released_dead = [False]
        sigterm_sent = [False]
        hook_errors: list[BaseException] = []
        daemon_deadline = time.monotonic() + 8.0

        def _verify_during_daemon(_now: float) -> None:
            try:
                assert port is not None
                snap = port.health_snapshot()
                assert snap.free_slot_count == 0
                assert snap.foreign_occupied_slot_count == 4
                assert snap.envelope == "exceeded"
                if not checked_sat[0]:
                    with pytest.raises(ContractViolationError) as exc_sat:
                        port.submit(
                            PortRequest(
                                request_id=RequestId("req-5th-worker"),
                                tx_id=TxId("tx-5th-worker"),
                                operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
                                binding_key=bk1,
                                canonical_shared_root=b1.shared_root,
                                registry_revision=Revision(1),
                                delegator_principal=PrincipalKind.LIVE_AGENT,
                                actor_capabilities=_SHARED_CAPS,
                                binding_enabled=True,
                                source_revisions={},
                                payload=ObserveScopeStateRequestPayload(scope_kind="quiescence"),
                            )
                        )
                    assert exc_sat.value.reason == IsolationReasonCode.POOL_SATURATED.to_ref()
                    checked_sat[0] = True
                sup.step_sync_and_reconcile(_budget(), emit_shared=False, allow_local_commits=True)
                dead_rec = ledger.get_responsibility(acq_dead)
                if dead_rec is not None and dead_rec.state.value == "EXIT_AWAITING_SHARED":
                    assert dead_rec.capacity_held is False
                    released_dead[0] = True
                if not sigterm_sent[0] and (
                    (released_dead[0] and term_proc.poll() is not None) or time.monotonic() >= daemon_deadline
                ):
                    sigterm_sent[0] = True
                    os.kill(os.getpid(), signal.SIGTERM)
            except BaseException as exc:  # noqa: BLE001 — surface periodic hook failures to test thread.
                hook_errors.append(exc)
                if not sigterm_sent[0]:
                    sigterm_sent[0] = True
                    os.kill(os.getpid(), signal.SIGTERM)

        cfg = AgentDaemonConfig(
            runtime_root=paths.root,
            loop_interval_s=0.1,
            instance_id=_INST_2,
            shutdown_port_budget_s=3.0,
            install_signal_handlers=True,
            periodic_hooks=(_verify_during_daemon,),
        )
        daemon = AgentDaemon(
            cfg,
            paths=paths,
            identity=rt["identity"],
            config_store=rt["config_store"],
            registry=rt["registry"],
            lifecycle_store=rt["lifecycle"],
            capacity=ledger,
            gpu_policy_store=rt["gpu_store"],
            external_vram=rt["ext_vram"],
            port=port,
            supervisor=sup,
            commit_lane=lane,
        )
        res = daemon.run()
        assert not hook_errors, f"Periodic hook failed: {hook_errors!r}"
        assert checked_sat[0] is True
        assert spawn_calls[0] == 0
        assert released_dead[0] is True
        assert term_proc.poll() is not None
        assert res.handled_signal == int(signal.SIGTERM)
        assert res.shutdown_duration_seconds <= 3.0
        assert probe_lock_held(paths.scheduler_lock) == "free"
    finally:
        for rf in release_files:
            rf.write_text("go", encoding="utf-8")
        for proc in holders:
            _close_popen(proc)
        if port is not None:
            port.close()
        lane.stop(join_timeout_s=2.0)
        _close_popen(term_proc)
    assert_lock_stack_empty()


def test_p0_c2_four_hang_surfaces_executor_hang_limit_exceeded(tmp_path: Path) -> None:
    """Strict veto check: 4 occupied slots (``envelope == 'exceeded'``) must surface ``executor_hang_limit_exceeded``."""
    rt = _make_runtime(tmp_path, loop_interval_s=0.1)
    paths: MachinePaths = rt["paths"]
    rid: RuntimeId = rt["runtime_id"]
    ledger: CapacityLedger = rt["capacity"]

    release_dir = tmp_path / "rel-4hang-fault"
    release_dir.mkdir()
    holder_script = _write_script(
        tmp_path,
        "slot_holder_fault.py",
        """
        import os, sys, time
        from pathlib import Path

        slot_fd = int(sys.argv[1])
        release_file = Path(sys.argv[2])
        os.set_inheritable(slot_fd, False)
        while not release_file.exists():
            time.sleep(0.01)
        os.close(slot_fd)
        """,
    )
    table = SlotLockTable(paths.root)
    release_files = [release_dir / f"rel-{i}" for i in range(WORKER_SLOT_CAPACITY)]
    holders: list[subprocess.Popen[bytes]] = []
    b1 = _binding(rid, 1, tmp_path, name="proj-4hang-fault")
    bk1 = BindingKey(rid, b1.project_id, b1.binding_generation)
    port: PooledWorkerPort | None = None
    lane = LocalCommitLane(ledger)
    writer = TelemetryWriter(paths)
    faults = FaultStore()
    st = _make_state(rid, [b1], loop_interval_s=0.1)
    try:
        for i in range(WORKER_SLOT_CAPACITY):
            holders.append(_spawn_unverified_slot_holder(table, i, holder_script, release_files[i], binding_key=bk1))
        port = PooledWorkerPort(
            paths.root,
            runtime_id=rid,
            owner_instance_id=_INST_1,
            worker_env=_child_env(),
        )
        st.executor_epoch = port.begin_epoch()
        assert port.health_snapshot().envelope == "exceeded"
        dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, fault_store=faults, machine_name=_MACH)
        reactor = AgentReactor(st, port, lane, dispatch, fault_store=faults, telemetry_writer=writer)
        try:
            out1 = reactor.run_once(now_mono=time.monotonic(), now_wall=time.time())
            active_eps = [f for f in faults.active if f.code == AgentReasonCode.EXECUTOR_HANG_LIMIT_EXCEEDED.value]
            assert len(active_eps) == 1, (
                f"PoolHealthSnapshot.envelope == 'exceeded' did not surface executor_hang_limit_exceeded; "
                f"active faults={sorted(f.code for f in faults.active)}"
            )
            ep_id = active_eps[0].episode_id
            assert _wait_until(
                lambda: (
                    paths.diagnostics_faults_file.is_file()
                    and read_json_limited(
                        paths.diagnostics_faults_file, max_bytes=FAULTS_MAX_BYTES, record_type="agent_faults"
                    ).get("sample_seq")
                    == out1.sample_seq
                ),
                timeout_s=5.0,
            )
            persisted = read_json_limited(
                paths.diagnostics_faults_file, max_bytes=FAULTS_MAX_BYTES, record_type="agent_faults"
            )
            assert any(
                f["episode_id"] == ep_id and f["code"] == AgentReasonCode.EXECUTOR_HANG_LIMIT_EXCEEDED.value
                for f in persisted["active"]
            )
            # Releasing the 4 slot holders resolves the exceeded envelope and closes the fault cleanly.
            for rf in release_files:
                rf.write_text("go", encoding="utf-8")
            for proc in holders:
                _close_popen(proc)
            holders.clear()
            reactor.run_once(now_mono=time.monotonic(), now_wall=time.time())
            assert port.health_snapshot().envelope != "exceeded"
            assert AgentReasonCode.EXECUTOR_HANG_LIMIT_EXCEEDED.value not in {f.code for f in faults.active}
            assert any(h.episode_id == ep_id for h in faults.history_ring)
        finally:
            reactor.close()
    finally:
        for rf in release_files:
            rf.write_text("go", encoding="utf-8")
        for proc in holders:
            _close_popen(proc)
        if port is not None:
            port.close()
        writer.close(timeout_s=2.0)
        lane.stop(join_timeout_s=2.0)
    assert_lock_stack_empty()


def test_p0_c2_pool_hang_fault_transitions_and_health_error_isolation(tmp_path: Path) -> None:
    """P1-01 & P2-02: exceeded -> unknown -> exceeded -> healthy, higher source_revision, and health_snapshot errors."""
    rt = _make_runtime(tmp_path, loop_interval_s=0.1)
    rid: RuntimeId = rt["runtime_id"]
    ledger: CapacityLedger = rt["capacity"]
    b1 = _binding(rid, 1, tmp_path, name="proj-hang-sm")
    st = _make_state(rid, [b1], loop_interval_s=0.1)

    class _StubHealthPort(_FakePort):
        def __init__(self) -> None:
            super().__init__(free_slots=4)
            self.envelope = "exceeded"
            self.fail_health = False

        def health_snapshot(self, *, now_mono: float | None = None) -> PoolHealthSnapshot:
            if self.fail_health:
                raise RuntimeError("pool_health_boom")
            free = 0 if self.envelope == "exceeded" else 4
            overdue = 4 if self.envelope == "exceeded" else 0
            return PoolHealthSnapshot(
                protocol_version=PROTOCOL_VERSION,
                executor_epoch=self._epoch,
                epoch_active=True,
                epoch_mode="normal",
                capacity=4,
                supported_hang_limit=2,
                active_worker_count=overdue,
                idle_worker_count=free,
                overdue_worker_count=overdue,
                foreign_occupied_slot_count=0,
                unreaped_worker_count=0,
                buffered_event_count=0,
                free_slot_count=free,
                envelope=self.envelope,  # type: ignore[arg-type]
                oldest_overdue_mono=None,
                blocking_project_ids=(),
                slot_states=(),
            )

    port = _StubHealthPort()
    lane = LocalCommitLane(ledger)
    faults = FaultStore()
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, fault_store=faults, machine_name=_MACH)
    try:
        # 1) exceeded records EXECUTOR_HANG_LIMIT_EXCEEDED with stable episode_id.
        dispatch.run_tick(now_mono=1.0, enable_renewals=False, enable_snapshots=False)
        eps_1 = [f for f in faults.active if f.code == AgentReasonCode.EXECUTOR_HANG_LIMIT_EXCEEDED.value]
        assert len(eps_1) == 1
        ep_id_1 = eps_1[0].episode_id

        # 2) unknown MUST NOT resolve or archive the episode.
        port.envelope = "unknown"
        dispatch.run_tick(now_mono=2.0, enable_renewals=False, enable_snapshots=False)
        eps_u = [f for f in faults.active if f.code == AgentReasonCode.EXECUTOR_HANG_LIMIT_EXCEEDED.value]
        assert len(eps_u) == 1 and eps_u[0].episode_id == ep_id_1
        assert all(h.resolution_reason != "later_success_observed" for h in faults.history_ring)

        # 3) Returning to exceeded preserves the exact same episode_id with zero duplicates.
        port.envelope = "exceeded"
        dispatch.run_tick(now_mono=3.0, enable_renewals=False, enable_snapshots=False)
        eps_2 = [f for f in faults.active if f.code == AgentReasonCode.EXECUTOR_HANG_LIMIT_EXCEEDED.value]
        assert len(eps_2) == 1 and eps_2[0].episode_id == ep_id_1

        # 4) Recovering to healthy resolves that exact episode_id into history_ring.
        port.envelope = "healthy"
        dispatch.run_tick(now_mono=4.0, enable_renewals=False, enable_snapshots=False)
        assert not any(f.code == AgentReasonCode.EXECUTOR_HANG_LIMIT_EXCEEDED.value for f in faults.active)
        assert any(h.episode_id == ep_id_1 for h in faults.history_ring)

        # 5) Pre-existing higher source_revision on worker_pool resolves cleanly on healthy with a fresh coordinator.
        seeded = faults.record(
            code=AgentReasonCode.EXECUTOR_HANG_LIMIT_EXCEEDED,
            subject_key="worker_pool",
            source_revision=50,
            observed_at=_NOW_UTC,
            details={"free_slot_count": 0},
        )
        assert seeded is not None
        fresh_dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, fault_store=faults, machine_name=_MACH)
        port.envelope = "healthy"
        fresh_dispatch.run_tick(now_mono=5.0, enable_renewals=False, enable_snapshots=False)
        assert not any(f.episode_id == seeded.episode_id for f in faults.active)
        assert any(h.episode_id == seeded.episode_id and h.covered_source_revision == 51 for h in faults.history_ring)

        # 6) Failing health_snapshot() stub records port_health error without crashing or dropping active hang fault.
        seeded_err = faults.record(
            code=AgentReasonCode.EXECUTOR_HANG_LIMIT_EXCEEDED,
            subject_key="worker_pool",
            source_revision=60,
            observed_at=_NOW_UTC,
            details={"free_slot_count": 0},
        )
        assert seeded_err is not None
        port.fail_health = True
        summary = fresh_dispatch.run_tick(now_mono=6.0, enable_renewals=False, enable_snapshots=False)
        assert any(e.startswith("port_health:RuntimeError") for e in summary.errors)
        assert any(f.episode_id == seeded_err.episode_id for f in faults.active)
    finally:
        port.fail_health = False
        lane.stop(join_timeout_s=2.0)
        port.close()
    assert_lock_stack_empty()


def test_p0_c2_65_plus_binding_fair_rotation_and_single_source_isolation(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path, loop_interval_s=5.0)
    rid: RuntimeId = rt["runtime_id"]
    ledger: CapacityLedger = rt["capacity"]
    lane = LocalCommitLane(ledger)
    port = _FakePort(free_slots=4)
    try:
        bindings = [_binding(rid, i, tmp_path) for i in range(1, 69)]
        st = _make_state(rid, bindings, loop_interval_s=5.0)
        keys = list(st.bindings)
        bk1, bk2, bk65 = keys[0], keys[1], keys[64]

        ws = WorkingSetManager(state=st)
        ws.sync_registry_bindings(bindings, registry_revision=Revision(1), now_mono=1.0)
        # Mix of Resident and Dormant bindings (mark #3..#30 dormant).
        for entry_bk in keys[2:30]:
            st.bindings[entry_bk].residency = "dormant"

        faults = FaultStore()
        dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, fault_store=faults, machine_name=_MACH)
        # Pin #1 as occupied in-flight on CommitClaim, mark #2 as UNKNOWN.
        hung_claim_req = dispatch._mk_req(
            bk1,
            OperationKind.COMMIT_CLAIM,
            CommitClaimRequestPayload(
                _task_id(1), AcquisitionId("acq-pin-1"), _MACH, "gpu", ExpectedRevision(Revision(1)), _DIG_1, (0,), 0
            ),
        )
        port.in_flight[bk1] = hung_claim_req
        dispatch.mark_renewal_unknown(bk2, now_mono=1.0, reason="timeout")

        # Single-source exception isolation: throwing hook + throwing live_attempts_loader never stall healthy renewals.
        safety_ticks = [0]

        class _CountingSafetySupervisor:
            @property
            def is_startup_complete(self) -> bool:
                return True

            @property
            def admission_backpressure(self) -> bool:
                return False

            def step_local_safety_path(self, _budget: WorkBudget) -> exec_ports.SafetyStepResult:
                safety_ticks[0] += 1
                return exec_ports.SafetyStepResult(probed_count=1, signals_advanced=0)

            def step_sync_and_reconcile(self, _budget: WorkBudget, **_: Any) -> exec_ports.ReconcileStepResult:
                return exec_ports.ReconcileStepResult()

            def quiescence_summary(self, project_id: ProjectId | None = None) -> exec_ports.ExecutionQuiescenceSummary:
                return exec_ports.ExecutionQuiescenceSummary(True, 0, 0, 0, 0, 0, 0)

        def _boom_hook(_now: float) -> None:
            raise RuntimeError("single_source_hook_failure")

        def _boom_attempts() -> Sequence[Any]:
            raise RuntimeError("single_source_progress_failure")

        reactor = AgentReactor(
            st,
            port,
            lane,
            dispatch,
            working_set=ws,
            supervisor=_CountingSafetySupervisor(),  # type: ignore[arg-type]
            fault_store=faults,
            periodic_hooks=(_boom_hook,),
            live_attempts_loader=_boom_attempts,
        )
        try:
            seen_renewals: set[BindingKey] = set()
            ever_renewed: set[BindingKey] = set()
            healthy_keys = set(keys[2:])
            ticks_run = 0
            # Drive enough ticks for ceil(68/64)=2 rotation passes (plus snapshots/cold probes) across 4 slots.
            for tick in range(100):
                now = 1.0 + tick * 0.01
                out = reactor.run_once(now_mono=now, now_wall=1_766_365_200.0 + now)
                ticks_run += 1
                assert "phase2_hook_0:RuntimeError" in out.errors
                assert "phase2_live_attempts:RuntimeError" in out.errors
                ever_renewed.update(dispatch.renewed_binding_keys())
                for req in list(port.in_flight.values()):
                    if req.binding_key == bk1:
                        continue
                    if req.operation_kind is OperationKind.VALIDATE_AND_RENEW_REGISTRATION:
                        seen_renewals.add(req.binding_key)
                        if req.binding_key == bk2:
                            port.queue_event(req, effect=EffectStatus.UNKNOWN, payload=None)
                        else:
                            port.queue_event(
                                req,
                                effect=EffectStatus.COMMITTED,
                                payload=ValidateAndRenewRegistrationResponsePayload(
                                    "renew", _MACH, req.binding_key.binding_gen, Revision(1), True, _NOW_UTC
                                ),
                            )
                    elif req.operation_kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT:
                        port.queue_event(
                            req,
                            effect=EffectStatus.COMMITTED,
                            payload=PublishMachineSnapshotResponsePayload(
                                _MACH, req.payload.snapshot_seq, False, _NOW_UTC
                            ),
                        )
                    else:
                        port.queue_event(
                            req,
                            effect=EffectStatus.COMMITTED,
                            payload=ObserveScopeStateResponsePayload(
                                "scope_fence", ProofVerdict.VERIFIED, _DIG_1, quiescent=True
                            ),
                        )
                if healthy_keys.issubset(ever_renewed):
                    break

            assert safety_ticks[0] == ticks_run
            ever_renewed.update(dispatch.renewed_binding_keys())
            assert bk1 not in ever_renewed
            assert bk2 not in ever_renewed
            assert bk2 in dispatch._roster  # noqa: SLF001
            assert dispatch.renewal_health(bk1).blocking_reason == "owner_occupied"  # type: ignore[union-attr]
            # bk2 may be temporarily marked owner_occupied if an unrelated snapshot is in-flight;
            # confirm it is NOT renewed and stays skipped with unknown status when idle.
            assert dispatch.renewal_health(bk2).status in ("unknown", "owner_occupied")  # type: ignore[union-attr]
            assert bk65 in seen_renewals and bk65 in ever_renewed
            assert healthy_keys.issubset(ever_renewed)
            port.in_flight.pop(bk2, None)
            dispatch.mark_renewal_unknown(bk2, now_mono=now + 1.0, reason="timeout")
            window = dispatch.select_renewal_window(now + 1.0, in_flight=frozenset({bk1}))
            assert bk1 not in window and bk2 not in window
            assert dispatch.renewal_health(bk2).status == "unknown"  # type: ignore[union-attr]
        finally:
            reactor.close()
    finally:
        lane.stop(join_timeout_s=2.0)
        port.close()
    assert_lock_stack_empty()


# ---------------------------------------------------------------------------
# P0-C4: 3-file telemetry <= 128 KiB, 5,000-binding cursor, overdue, partial, SIGSTOP
# ---------------------------------------------------------------------------


def test_p0_c4_single_project_snapshot_overdue_and_late_old_seq_rejection(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path, loop_interval_s=5.0)
    paths: MachinePaths = rt["paths"]
    rid: RuntimeId = rt["runtime_id"]
    ledger: CapacityLedger = rt["capacity"]

    b_a = _binding(rid, 1, tmp_path, name="proj-a")
    b_b = _binding(rid, 2, tmp_path, name="proj-b")
    bk_a = BindingKey(rid, b_a.project_id, b_a.binding_generation)
    bk_b = BindingKey(rid, b_b.project_id, b_b.binding_generation)
    st = _make_state(rid, [b_a, b_b], loop_interval_s=5.0)

    port = _FakePort()
    lane = LocalCommitLane(ledger)
    writer = TelemetryWriter(paths)
    faults = FaultStore()
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, fault_store=faults, machine_name=_MACH)
    reactor = AgentReactor(st, port, lane, dispatch, fault_store=faults, telemetry_writer=writer)
    try:
        # Start snapshot seq=5 on project A and hold it in-flight beyond 3 * loop_interval (15.0s).
        req_a5 = dispatch._mk_req(
            bk_a,
            OperationKind.PUBLISH_MACHINE_SNAPSHOT,
            PublishMachineSnapshotRequestPayload(_MACH, _INST_1, Revision(5), False, _NOW_UTC),
        )
        req_a4_late = dispatch._mk_req(
            bk_a,
            OperationKind.PUBLISH_MACHINE_SNAPSHOT,
            PublishMachineSnapshotRequestPayload(_MACH, _INST_1, Revision(4), False, _NOW_UTC),
        )
        dispatch._sync_roster()
        tr_a = dispatch._snaps[bk_a]
        tr_a.seq = 5
        tr_a.act_seq = 5
        tr_a.act_req = req_a5.request_id
        tr_a.act_mono = 10.0
        dispatch._inflight[req_a5.request_id] = type(
            "_M", (), {"req": req_a5, "ack_key": None, "claim_ref": None, "snap_seq": 5}
        )()  # type: ignore[assignment]
        dispatch._inflight[req_a4_late.request_id] = type(
            "_M", (), {"req": req_a4_late, "ack_key": None, "claim_ref": None, "snap_seq": 4}
        )()  # type: ignore[assignment]
        port.in_flight[bk_a] = req_a5

        # Keep project B healthy and completing snapshots.
        out = reactor.run_once(now_mono=30.0, now_wall=1_766_365_230.0)
        assert out.errors == ()
        for req, _ in list(port.submitted):
            if req.binding_key == bk_b and req.operation_kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT:
                port.queue_event(
                    req,
                    effect=EffectStatus.COMMITTED,
                    payload=PublishMachineSnapshotResponsePayload(_MACH, req.payload.snapshot_seq, False, _NOW_UTC),
                )
        out2 = reactor.run_once(now_mono=31.0, now_wall=1_766_365_231.0)
        assert _wait_until(
            lambda: (
                paths.diagnostics_health_file.is_file()
                and read_json_limited(
                    paths.diagnostics_health_file, max_bytes=HEALTH_MAX_BYTES, record_type="control_plane_health"
                ).get("sample_seq")
                == out2.sample_seq
            ),
            timeout_s=5.0,
        )
        health_doc = read_json_limited(
            paths.diagnostics_health_file, max_bytes=HEALTH_MAX_BYTES, record_type="control_plane_health"
        )
        faults_doc = read_json_limited(
            paths.diagnostics_faults_file, max_bytes=FAULTS_MAX_BYTES, record_type="agent_faults"
        )
        assert health_doc["heartbeat"]["state"] == "healthy"
        assert health_doc["state"] == "degraded"
        top_items = health_doc["snapshot_progression"]["items"]
        assert len(top_items) <= 8 and top_items[0]["project_id"] == "proj-a" and top_items[0]["overdue"] is True
        overdue_eps = [f for f in faults_doc["active"] if f["code"] == AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE.value]
        assert len(overdue_eps) == 1 and overdue_eps[0]["source_revision"] == 5
        orig_ep_id = overdue_eps[0]["episode_id"]
        orig_obs_rev = overdue_eps[0]["observation_rev"]
        assert tr_a.ep_id == orig_ep_id and tr_a.ep_rev == orig_obs_rev

        # Late old publication_sequence (4 <= 5) MUST NOT close or mutate the newer active episode!
        port.queue_event(
            req_a4_late,
            effect=EffectStatus.COMMITTED,
            payload=PublishMachineSnapshotResponsePayload(_MACH, Revision(4), False, _NOW_UTC),
        )
        reactor.run_once(now_mono=32.0, now_wall=1_766_365_232.0)
        active_overdue = [f for f in faults.active if f.code == AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE.value]
        assert len(active_overdue) == 1
        assert active_overdue[0].episode_id == orig_ep_id
        assert active_overdue[0].observation_rev == orig_obs_rev
        assert all(h.episode_id != orig_ep_id for h in faults.history_ring)
        assert tr_a.overdue is True and tr_a.ep_id == orig_ep_id and tr_a.ep_rev == orig_obs_rev

        # Strictly newer publication_sequence (6 > 5) resolves that exact episode and archives to history_ring!
        port.queue_event(
            req_a5,
            effect=EffectStatus.COMMITTED,
            payload=PublishMachineSnapshotResponsePayload(_MACH, Revision(6), False, _NOW_UTC),
        )
        reactor.run_once(now_mono=33.0, now_wall=1_766_365_233.0)
        assert not any(f.code == AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE.value for f in faults.active)
        assert all(f.episode_id != orig_ep_id for f in faults.active)
        assert tr_a.overdue is False
        assert any(
            h.episode_id == orig_ep_id
            and h.code == AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE.value
            and h.covered_source_revision == 6
            for h in faults.history_ring
        )
    finally:
        reactor.close()
        writer.close(timeout_s=2.0)
        lane.stop(join_timeout_s=2.0)
        port.close()
    assert_lock_stack_empty()


def test_p0_c4_5000_bindings_129th_fault_overflow_byte_cap_and_cross_file_partial(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path)
    paths: MachinePaths = rt["paths"]
    rid: RuntimeId = rt["runtime_id"]

    # 5,000 real ProjectBinding objects fed through WorkingSetManager -> O(1) RosterCursor.
    bindings_5000 = [_binding(rid, i, tmp_path, name=f"proj-{i:04d}") for i in range(1, 5_001)]
    st_5000 = _make_state(rid, ())
    ws_5000 = WorkingSetManager(state=st_5000)
    ws_5000.sync_registry_bindings(bindings_5000, registry_revision=Revision(29), now_mono=1.0)
    total_enabled = sum(1 for e in st_5000.bindings.values() if e.binding.enabled)
    assert total_enabled == 5_000
    cursor = RosterCursor(
        registry_revision=29,
        next_project_id_cursor="proj-0065",
        scanned_in_pass=64,
        total_enabled=total_enabled,
    )
    cursor_bytes = len(canonical_json_bytes(cursor.to_dict(), record_type="roster_cursor"))
    assert cursor_bytes <= ROSTER_CURSOR_MAX_BYTES

    store = FaultStore(roster_cursor=cursor)
    # Fill history_ring first and then inject 129 faults, verifying the byte cap immediately at the 129th fault
    # and again after the 140th oversized-details fault.
    for i in range(40):
        rec = store.record(
            code=AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE,
            subject_key=f"proj-hist-{i:04d}:gen",
            source_revision=1,
            observed_at=_NOW_UTC,
            severity="fault",
        )
        assert rec is not None
        assert store.resolve(
            episode_id=rec.episode_id,
            code=AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE,
            subject_key=f"proj-hist-{i:04d}:gen",
            expected_observation_rev=rec.observation_rev,
            source_revision=2,
            resolved_at=_NOW_UTC,
        )

    huge_details = {"blob": "x" * 2_048, "note": "oversized_detail_entry"}
    for i in range(129):
        store.record(
            code=AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE,
            subject_key=f"proj-{i:04d}:gen",
            source_revision=i + 1,
            observed_at=_NOW_UTC,
            severity="wait" if i < 20 else "fault",
            details=huge_details,
        )

    payload_129 = store.to_payload(runtime_id=rid, instance_id=_INST_1, sample_seq=87, persisted_at=_NOW_UTC)
    encoded_129 = canonical_json_bytes(payload_129, record_type="agent_faults")
    assert len(encoded_129) <= FAULTS_MAX_BYTES == 131_072
    assert payload_129["overflow_count"] > 0
    assert payload_129["coverage"] != "complete"
    assert payload_129["roster_cursor"]["total_enabled"] == 5_000
    atomic_replace_json(paths.diagnostics_faults_file, payload_129, max_bytes=FAULTS_MAX_BYTES)
    assert paths.diagnostics_faults_file.stat().st_size <= FAULTS_MAX_BYTES

    for i in range(129, 140):
        store.record(
            code=AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE,
            subject_key=f"proj-{i:04d}:gen",
            source_revision=i + 1,
            observed_at=_NOW_UTC,
            severity="fault",
            details=huge_details,
        )

    payload = store.to_payload(runtime_id=rid, instance_id=_INST_1, sample_seq=88, persisted_at=_NOW_UTC)
    encoded = canonical_json_bytes(payload, record_type="agent_faults")
    assert len(encoded) <= FAULTS_MAX_BYTES == 131_072
    assert payload["overflow_count"] > 0
    assert payload["coverage"] != "complete"
    assert payload["roster_cursor"]["total_enabled"] == 5_000

    # Persist all 3 atomic telemetry files via TelemetryWriter and confirm diagnostics/ holds exactly 3 files.
    scope = os_env.current_process_scope()
    obs = os_env.observe_process_identity(os.getpid())
    ticks = obs.stat.start_time_ticks if obs.stat is not None else 1
    boot_id = BootId(scope.boot_id)
    health_doc = _make_health_doc(
        rid, _INST_1, sample_seq=88, boot_id=boot_id, pid=os.getpid(), start_ticks=ticks, state="healthy"
    )
    inst_doc = _make_instance_doc(rid, _INST_1, sample_seq=88, boot_id=boot_id, pid=os.getpid(), start_ticks=ticks)

    writer = TelemetryWriter(paths)
    try:
        writer.publish_coalesced("faults", 88, payload)
        writer.publish_coalesced("health", 88, health_doc)
        writer.publish_coalesced("instance", 88, inst_doc)
        assert _wait_until(
            lambda: (
                (paths.diagnostics_dir / FAULTS_FILENAME).is_file()
                and (paths.diagnostics_dir / HEALTH_FILENAME).is_file()
                and (paths.diagnostics_dir / INSTANCE_FILENAME).is_file()
            ),
            timeout_s=5.0,
        )
    finally:
        writer.close(timeout_s=2.0)

    diag_files = sorted(p.name for p in paths.diagnostics_dir.iterdir())
    assert diag_files == sorted([FAULTS_FILENAME, HEALTH_FILENAME, INSTANCE_FILENAME])
    assert (paths.diagnostics_dir / FAULTS_FILENAME).stat().st_size <= FAULTS_MAX_BYTES

    reader = TelemetryReader(paths.root)
    verified = VerifiedProcessIdentity(boot_id, os.getpid(), ticks)
    snap = reader.read_snapshot(verified_process=verified, expected_instance_id=_INST_1, now_mono=105.0)
    assert snap.telemetry_coverage == "complete"
    assert snap.summary_health_state != "healthy"
    assert (
        classify_lane_health(
            cycle_sequence=5,
            consecutive_failures=1,
            now_mono=105.0,
            stale_after_seconds=15.0,
            last_completed_mono=104.0,
            last_success_mono=100.0,
            failure_started_mono=104.0,
        )
        != "healthy"
    )

    # Cross-file torn read: sample_seq mismatch (88 vs 87) -> partial.
    faults_87 = dict(payload, sample_seq=87)
    atomic_replace_json(paths.diagnostics_faults_file, faults_87, max_bytes=FAULTS_MAX_BYTES)
    snap_seq_mismatch = reader.read_snapshot(verified_process=verified, expected_instance_id=_INST_1, now_mono=105.0)
    assert snap_seq_mismatch.telemetry_coverage == "partial"

    # Cross-file torn read: instance_id mismatch -> partial.
    faults_other_inst = dict(payload, sample_seq=88, instance_id=_INST_2.value)
    atomic_replace_json(paths.diagnostics_faults_file, faults_other_inst, max_bytes=FAULTS_MAX_BYTES)
    snap_inst_mismatch = reader.read_snapshot(verified_process=verified, expected_instance_id=_INST_1, now_mono=105.0)
    assert snap_inst_mismatch.telemetry_coverage == "partial"
    assert_lock_stack_empty()


def test_p0_c4_sigstop_process_reports_progress_evidence_stale_readonly(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path)
    paths: MachinePaths = rt["paths"]
    rid: RuntimeId = rt["runtime_id"]

    frozen = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        obs = os_env.observe_process_identity(frozen.pid)
        assert obs.state == "present" and obs.stat is not None
        frozen_ticks = obs.stat.start_time_ticks
        boot_id = BootId(os_env.read_boot_id())
        os.kill(frozen.pid, signal.SIGSTOP)
        assert _wait_until(lambda: _is_stopped_state(frozen.pid), timeout_s=2.0)

        now_mono = time.monotonic()
        stale_last_mono = max(0.0, now_mono - 25.0)
        # Ensure (now_mono - stale_last_mono) > 15.0 even on hosts with tiny uptime.
        eval_now = stale_last_mono + 25.0

        diag = paths.diagnostics_dir
        diag.mkdir(parents=True, exist_ok=True)
        atomic_replace_json(
            diag / INSTANCE_FILENAME,
            _make_instance_doc(rid, _INST_1, sample_seq=7, boot_id=boot_id, pid=frozen.pid, start_ticks=frozen_ticks),
            max_bytes=INSTANCE_MAX_BYTES,
        )
        atomic_replace_json(
            diag / HEALTH_FILENAME,
            _make_health_doc(
                rid,
                _INST_1,
                sample_seq=7,
                boot_id=boot_id,
                pid=frozen.pid,
                start_ticks=frozen_ticks,
                state="healthy",
                interval_seconds=5.0,
                last_completed_mono=stale_last_mono,
            ),
            max_bytes=HEALTH_MAX_BYTES,
        )
        atomic_replace_json(
            diag / FAULTS_FILENAME,
            FaultStore().to_payload(runtime_id=rid, instance_id=_INST_1, sample_seq=7, persisted_at=_NOW_UTC),
            max_bytes=FAULTS_MAX_BYTES,
        )

        reader = TelemetryReader(paths.root)
        verified = VerifiedProcessIdentity(boot_id, frozen.pid, frozen_ticks)
        with read_only_guard("p0_c4_readonly_probe"):
            snap = reader.read_snapshot(
                verified_process=verified,
                expected_instance_id=_INST_1,
                now_mono=eval_now,
            )

        assert snap.telemetry_coverage == "complete"
        assert snap.progress_evidence_stale is True
        assert agent_reason(AgentReasonCode.PROGRESS_EVIDENCE_STALE) in snap.reasons
        assert snap.summary_health_state == "degraded"
        # Purely read-only: frozen process MUST remain alive and untouched (still SIGSTOPped, same PID).
        assert frozen.poll() is None
        assert _is_stopped_state(frozen.pid)
    finally:
        _close_popen(frozen, sigcont_first=True)
    assert_lock_stack_empty()


# ---------------------------------------------------------------------------
# P0-C6: forbid_root_io_guard(0-lstat, 4 threads), LockHierarchy, python -I
# ---------------------------------------------------------------------------


def test_p0_c6_forbid_root_io_guard_zero_lstat_four_threads_and_lock_hierarchy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt = _make_runtime(tmp_path, agent_mode="daemon", loop_interval_s=0.1)
    paths: MachinePaths = rt["paths"]
    rid: RuntimeId = rt["runtime_id"]
    shared_root = tmp_path / "shared" / "proj-guard" / ".qexp"
    shared_root.mkdir(parents=True)
    canonical_shared = Path(os.path.realpath(shared_root))
    other_qexp_file = tmp_path / "other" / "nested" / ".qexp" / "truth.json"

    # Verify ZERO os.lstat calls during guard installation (both prefix list and .qexp fallback predicate).
    lstat_calls = [0]
    real_lstat = os.lstat

    def _spy_lstat(*args: Any, **kwargs: Any) -> Any:
        lstat_calls[0] += 1
        return real_lstat(*args, **kwargs)

    monkeypatch.setattr(os, "lstat", _spy_lstat)
    guard_prefix = forbid_root_io_guard([canonical_shared], reason="forbid_shared_root_io", process_wide=True)
    guard_pred = forbid_root_io_guard(
        lambda p: ".qexp" in p.parts,
        reason="forbid_qexp_component_io",
        process_wide=True,
    )

    guard_prefix.__enter__()
    try:
        guard_pred.__enter__()
        try:
            assert lstat_calls[0] == 0, f"forbid_root_io_guard performed {lstat_calls[0]} lstat calls during install"
            monkeypatch.setattr(os, "lstat", real_lstat)

            # Main thread blocked on canonical_shared and predicate-matched .qexp paths.
            for target in (canonical_shared / "state.json", other_qexp_file):
                with pytest.raises(IoBoundaryViolationError):
                    check_io_boundary(target)
                with pytest.raises(IoBoundaryViolationError):
                    read_bytes_limited(target, max_bytes=1024, record_type="probe")
                with pytest.raises(IoBoundaryViolationError):
                    atomic_replace_json(target, {"x": 1}, max_bytes=1024)
                with pytest.raises(IoBoundaryViolationError):
                    with open_directory_nofollow(target.parent):
                        pass
                with pytest.raises(IoBoundaryViolationError):
                    probe_lock_held(target)

            # Run real AgentDaemon with all 4 named local I/O isolation threads active.
            observed_delta: Counter[str] = Counter()
            worker_violations: dict[str, str] = {}
            hook_errors: list[BaseException] = []
            telem_probe_done = threading.Event()
            hook_ran = [False]
            stop_ev = threading.Event()
            port = _FakePort(record_lock_path=paths.scheduler_lock)

            orig_telem_replace = local_lanes_mod.atomic_replace_json

            def _probe_in_telemetry_writer(target_path: Path, payload: Any, *args: Any, **kwargs: Any) -> Any:
                if (
                    threading.current_thread().name == "qexp-telemetry-writer"
                    and "telemetry_writer" not in worker_violations
                ):
                    try:
                        check_io_boundary(canonical_shared / "from_telemetry_writer.json")
                        worker_violations["telemetry_writer"] = "allowed"
                    except IoBoundaryViolationError:
                        worker_violations["telemetry_writer"] = "blocked"
                    finally:
                        telem_probe_done.set()
                return orig_telem_replace(target_path, payload, *args, **kwargs)

            monkeypatch.setattr(local_lanes_mod, "atomic_replace_json", _probe_in_telemetry_writer)
            expected_delta = Counter(
                {
                    GPU_PROBE_THREAD_NAME: 1,
                    IDLE_READ_THREAD_NAME: 1,
                    "qexp-telemetry-writer": 1,
                    "qexp-local-commit-lane": 1,
                }
            )
            threads_before = Counter(t.name for t in threading.enumerate())

            def _inspect_threads_and_guards(_now: float) -> None:
                if hook_ran[0]:
                    return
                try:
                    threads_after = Counter(t.name for t in threading.enumerate())
                    delta = threads_after - threads_before
                    observed_delta.update(delta)
                    assert delta == expected_delta, (
                        f"Unexpected thread multiset delta: got={dict(delta)} expected={dict(expected_delta)}"
                    )

                    # Probe forbidden shared-root I/O from LocalCommitLane thread AND TelemetryWriter thread.
                    lane_done = threading.Event()
                    lane = daemon._handles.commit_lane  # noqa: SLF001
                    assert lane is not None

                    def _lane_probe(_lg: CapacityLedger) -> bool:
                        try:
                            check_io_boundary(canonical_shared / "from_lane.json")
                            worker_violations["local_commit_lane"] = "allowed"
                        except IoBoundaryViolationError:
                            worker_violations["local_commit_lane"] = "blocked"
                        finally:
                            lane_done.set()
                        return True

                    lane.submit(
                        AcquisitionId("acq-c6-guard"),
                        None,
                        op_id=OperationId("op-c6-guard"),
                        owner_instance_id=_INST_1,
                        executor_epoch=Epoch(1),
                        registry_revision=Revision(0),
                        binding_key=None,
                        op=LocalCommitOp(LocalCommitKind.APPLY_TRANSITION, _lane_probe),
                    )
                    assert lane_done.wait(timeout=5.0)
                    writer = daemon._handles.telemetry_writer  # noqa: SLF001
                    assert writer is not None
                    writer.publish_coalesced(
                        "health",
                        9_999,
                        _make_health_doc(
                            rid,
                            _INST_1,
                            sample_seq=9_999,
                            boot_id=BootId(os_env.read_boot_id()),
                            pid=os.getpid(),
                            start_ticks=1,
                        ),
                    )
                    assert telem_probe_done.wait(timeout=5.0)
                    hook_ran[0] = True
                except BaseException as exc:  # noqa: BLE001 — surface periodic hook failures to test thread.
                    hook_errors.append(exc)
                finally:
                    stop_ev.set()

            cfg = AgentDaemonConfig(
                runtime_root=paths.root,
                loop_interval_s=0.1,
                instance_id=_INST_1,
                install_signal_handlers=False,
                periodic_hooks=(_inspect_threads_and_guards,),
            )
            daemon = AgentDaemon(
                cfg,
                paths=paths,
                identity=rt["identity"],
                config_store=rt["config_store"],
                registry=rt["registry"],
                lifecycle_store=rt["lifecycle"],
                capacity=rt["capacity"],
                gpu_policy_store=rt["gpu_store"],
                external_vram=rt["ext_vram"],
                port=port,
            )
            res = daemon.run(stop_event=stop_ev)
            assert not hook_errors, f"Periodic hook failed: {hook_errors!r}"
            assert res.admitted is True and res.primary_exception is None
            assert hook_ran[0] is True
            assert observed_delta == expected_delta
            assert worker_violations.get("local_commit_lane") == "blocked"
            assert worker_violations.get("telemetry_writer") == "blocked"

            # Also verify GpuProbeSlot and IdleReadSlot threads are blocked by process_wide=True.
            gpu_slot = GpuProbeSlot(probe_fn=lambda _r: _raise_guard_probe(canonical_shared, worker_violations, "gpu"))
            idle_slot = IdleReadSlot()
            try:
                gpu_slot.submit(GpuProbeRequest(rid))
                assert _wait_until(lambda: "gpu" in worker_violations, timeout_s=5.0)
                assert idle_slot.read_before(lambda: _check_guard_worker(canonical_shared)) == "blocked"
            finally:
                gpu_slot.close(timeout_s=2.0)
                idle_slot.close(timeout_s=2.0)
            assert worker_violations["gpu"] == "blocked"
        finally:
            guard_pred.__exit__(None, None, None)
    finally:
        guard_prefix.__exit__(None, None, None)

    # LockHierarchy partial order checks (10 < 15 < 20 < 30 < 40, 50 < 60, 40 <-> {50, 60}, cross-domain, cross-thread).
    locks = LockHierarchy()
    k10 = LockKey("local", 10, paths.locks_dir / "scheduler.lock")
    k15 = LockKey("local", 15, paths.locks_dir / "agent_lifecycle.lock")
    k20 = LockKey("local", 20, paths.locks_dir / "config.lock")
    k30 = LockKey("local", 30, paths.locks_dir / "registry.lock")
    k40 = LockKey("local", 40, paths.locks_dir / "local_admission.lock")
    k50 = LockKey("local", 50, paths.locks_dir / "launch-p-a.lock")
    k60 = LockKey("local", 60, paths.locks_dir / "attempt-control-p-a.lock")
    ks10 = LockKey("shared", 10, shared_root / "schema.lock")

    with locks.exclusive(k10, blocking=True, create=True):
        with locks.exclusive(k15, blocking=True, create=True):
            with locks.exclusive(k20, blocking=True, create=True):
                with locks.exclusive(k30, blocking=True, create=True):
                    with locks.exclusive(k40, blocking=True, create=True):
                        with pytest.raises(LockOrderViolationError):
                            with locks.exclusive(k30, blocking=False, create=True):
                                pass
                    with pytest.raises(LockOrderViolationError):
                        with locks.shared(ks10, blocking=False, create=True):
                            pass
        with pytest.raises(LockOrderViolationError):
            with locks.exclusive(k10, blocking=False, create=True):
                pass

    with locks.exclusive(k50, blocking=True, create=True):
        with locks.exclusive(k60, blocking=True, create=True):
            with pytest.raises(LockOrderViolationError):
                with locks.exclusive(k40, blocking=False, create=True):
                    pass
            with pytest.raises(LockOrderViolationError):
                with locks.exclusive(k50, blocking=False, create=True):
                    pass
    with locks.exclusive(k50, blocking=True, create=True):
        with pytest.raises(LockOrderViolationError):
            with locks.exclusive(k40, blocking=False, create=True):
                pass
    with locks.shared(ks10, blocking=True, create=True):
        with pytest.raises(LockOrderViolationError):
            with locks.exclusive(k10, blocking=False, create=True):
                pass

    # Explicit ascending 40 -> 50 and 40 -> 60 runtime guards (execution/cleanup.py & execution/termination.py).
    term_proc, term_pi = _spawn_sigterm_ignoring_child()
    storage = DurableStore()
    try:
        proj_id = ProjectId("proj-lock-40")
        tid = _task_id(0xC601)
        aid = AttemptId(tid, 1)
        term_pi_wrapped = replace(
            term_pi, wrapper_pid=term_proc.pid, wrapper_start_ticks=term_pi.process_group_start_ticks
        )
        dec, created = create_or_load_termination_decision(
            paths.root,
            project_id=proj_id,
            binding_gen=_gen(1),
            acquisition_id=AcquisitionId("acq-c6-lock"),
            task_id=tid,
            attempt_id=aid,
            fencing_token=FencingToken(1),
            cause="cancel_requested",
            process_identity=term_pi_wrapped,
            grace_seconds=0.1,
            now_utc=_NOW_UTC,
            locks=locks,
            storage=storage,
            blocking=True,
        )
        assert created and dec is not None
        with locks.exclusive(k40, blocking=True, create=True) as acq40:
            assert acq40.acquired
            with pytest.raises(LockOrderViolationError, match=r"40 -> \{50, 60\}"):
                delete_attempt_evidence_slice(paths.root, proj_id, aid, locks=locks, storage=storage)
            with pytest.raises(LockOrderViolationError, match=r"40 -> \{50, 60\}"):
                verify_attempt_evidence_absent_and_attest(
                    paths.root,
                    runtime_id=rid,
                    binding_generation=_gen(1),
                    project_id=proj_id,
                    task_id=tid,
                    expected_attempt_ids=(aid,),
                    cold_census_complete=True,
                    receipt_id="c6-rank40",
                    locks=locks,
                    storage=storage,
                )
            with pytest.raises(LockOrderViolationError, match="40 -> 60"):
                create_or_load_termination_decision(
                    paths.root,
                    project_id=proj_id,
                    binding_gen=_gen(1),
                    acquisition_id=AcquisitionId("acq-c6-lock"),
                    task_id=tid,
                    attempt_id=aid,
                    fencing_token=FencingToken(1),
                    cause="other_cause",
                    process_identity=term_pi_wrapped,
                    grace_seconds=0.1,
                    now_utc=_NOW_UTC,
                    locks=locks,
                    storage=storage,
                    blocking=True,
                )
            with pytest.raises(LockOrderViolationError, match="40 -> 60"):
                mark_termination_shared_committed(
                    paths.root,
                    project_id=proj_id,
                    attempt_id=aid,
                    decision_id=dec.decision_id,
                    committed_at=_NOW_UTC,
                    locks=locks,
                    storage=storage,
                    blocking=True,
                )
            with pytest.raises(LockOrderViolationError, match="40 -> 60"):
                mark_termination_superseded(
                    paths.root,
                    project_id=proj_id,
                    attempt_id=aid,
                    decision_id=dec.decision_id,
                    superseded_at=_NOW_UTC,
                    locks=locks,
                    storage=storage,
                    blocking=True,
                )
            with pytest.raises(LockOrderViolationError, match="40 -> 60"):
                step_termination_signal(
                    paths.root,
                    project_id=proj_id,
                    attempt_id=aid,
                    decision_id=dec.decision_id,
                    now_utc=_NOW_UTC,
                    locks=locks,
                    storage=storage,
                    blocking=True,
                )
    finally:
        _close_popen(term_proc)

    # Cross-thread release rejected.
    ctx = locks.exclusive(k10, blocking=True, create=True)
    assert ctx.__enter__().acquired
    cross_err: list[Exception] = []
    try:

        def _cross_exit() -> None:
            try:
                ctx.__exit__(None, None, None)
            except Exception as exc:  # noqa: BLE001
                cross_err.append(exc)

        th = threading.Thread(target=_cross_exit)
        th.start()
        th.join(timeout=5.0)
        assert len(cross_err) == 1 and isinstance(cross_err[0], LockOrderViolationError)
    finally:
        ctx.__exit__(None, None, None)

    # Static §7 C6 architecture checks across all 15 files under src/qqtools/plugins/qexp/agent/.
    agent_root = SRC_ROOT / "qqtools" / "plugins" / "qexp" / "agent"
    agent_files = sorted(agent_root.rglob("*.py"))
    assert len(agent_files) == 15, f"Expected 15 agent python files, got {len(agent_files)}: {agent_files}"

    def _mod_name_for(py_file: Path) -> str:
        rel = py_file.relative_to(agent_root).with_suffix("")
        parts = rel.parts[:-1] if rel.parts[-1] == "__init__" else rel.parts
        return ".".join(("qqtools", "plugins", "qexp", "agent", *parts))

    agent_mods = {_mod_name_for(f) for f in agent_files}
    graph: dict[str, set[str]] = {m: set() for m in agent_mods}
    forbidden_agent_roots = {
        "qqtools.plugins.qexp.project",
        "qqtools.plugins.qexp.projections",
        "qqtools.plugins.qexp.app",
        "qqtools.plugins.qexp.entry",
    }
    forbidden_telemetry_roots = {
        "qqtools.plugins.qexp.agent.reactor",
        "qqtools.plugins.qexp.agent.daemon",
        "qqtools.plugins.qexp.agent.dispatch",
        "qqtools.plugins.qexp.agent.idle_controller",
        "qqtools.plugins.qexp.agent.progress_mailbox",
        "qqtools.plugins.qexp.agent.working_set",
        "qqtools.plugins.qexp.agent.sync_adapter",
        "qqtools.plugins.qexp.agent.local_probes",
        "qqtools.plugins.qexp.agent.local_lanes",
        "qqtools.plugins.qexp.machine",
        "qqtools.plugins.qexp.isolation",
        "qqtools.plugins.qexp.execution",
    }

    def _resolve_import(src_mod: str, is_pkg: bool, node: ast.ImportFrom) -> list[str]:
        base = node.module or ""
        if node.level > 0:
            pkg_parts = src_mod.split(".") if is_pkg else src_mod.split(".")[:-1]
            up = node.level - 1
            anchor = pkg_parts[: len(pkg_parts) - up] if up > 0 else pkg_parts
            full_base = ".".join((*anchor, *([base] if base else [])))
        else:
            full_base = base
        resolved = [full_base] if base else []
        for alias in node.names:
            if alias.name != "*":
                resolved.append(f"{full_base}.{alias.name}" if full_base else alias.name)
        return resolved

    for py_file in agent_files:
        src_mod = _mod_name_for(py_file)
        is_pkg = py_file.name == "__init__.py"
        is_telemetry = src_mod == "qqtools.plugins.qexp.agent.telemetry" or src_mod.startswith(
            "qqtools.plugins.qexp.agent.telemetry."
        )
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        banned_direct_names: set[str] = set()
        banned_mod_aliases: set[str] = set()
        for node in ast.walk(tree):
            targets: list[str] = []
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
                for alias in node.names:
                    if alias.name in ("json", "hashlib"):
                        banned_mod_aliases.add(alias.asname or alias.name)
            elif isinstance(node, ast.ImportFrom):
                targets = _resolve_import(src_mod, is_pkg, node)
                if node.level == 0 and node.module in ("json", "hashlib"):
                    for alias in node.names:
                        if alias.name in ("dumps", "loads", "sha256"):
                            banned_direct_names.add(alias.asname or alias.name)
                            raise AssertionError(
                                f"Direct forbidden codec import 'from {node.module} import {alias.name}' "
                                f"in {py_file}:{node.lineno}"
                            )
            for tgt in targets:
                for forb in forbidden_agent_roots:
                    assert tgt != forb and not tgt.startswith(forb + "."), f"{src_mod} imports forbidden {tgt}"
                if is_telemetry:
                    for forb in forbidden_telemetry_roots:
                        assert tgt != forb and not tgt.startswith(forb + "."), (
                            f"telemetry module {src_mod} imports forbidden {tgt}"
                        )
                if tgt in agent_mods and tgt != src_mod:
                    graph[src_mod].add(tgt)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute):
                    assert node.func.attr not in ("dumps", "loads", "sha256"), (
                        f"Custom JSON/digest helper .{node.func.attr} in {py_file}:{node.lineno}"
                    )
                    if isinstance(node.func.value, ast.Name) and node.func.value.id in banned_mod_aliases:
                        assert node.func.attr not in ("dumps", "loads", "sha256"), (
                            f"Forbidden codec call {node.func.value.id}.{node.func.attr} in {py_file}:{node.lineno}"
                        )
                elif isinstance(node.func, ast.Name):
                    assert node.func.id not in banned_direct_names, (
                        f"Forbidden direct codec call {node.func.id}() in {py_file}:{node.lineno}"
                    )

    # Tarjan SCC check: zero non-trivial SCCs in agent/**.
    index_ctr = [0]
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[list[str]] = []

    def _strongconnect(v: str) -> None:
        indices[v] = lowlink[v] = index_ctr[0]
        index_ctr[0] += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(graph[v]):
            if w not in indices:
                _strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.discard(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1:
                sccs.append(sorted(comp))

    for mod in sorted(agent_mods):
        if mod not in indices:
            _strongconnect(mod)
    assert not sccs, f"Non-trivial SCCs detected in agent/**: {sccs}"

    # InstanceId vs IdleInstanceId strong-ID type distinction.
    assert IdleInstanceId is not InstanceId
    assert not issubclass(IdleInstanceId, InstanceId)
    assert not issubclass(InstanceId, IdleInstanceId)
    assert IdleCommitKey(IdleInstanceId("idle-strong-01")).idle_instance_id == IdleInstanceId("idle-strong-01")
    with pytest.raises(ValidationError):
        IdleCommitKey(_INST_1)  # type: ignore[arg-type]

    # Zero Rank 18 lock rank + single-owner symbol checks across src/qqtools/plugins/qexp/.
    assert int(LocalSchedulerAuthorityLockRank.SCHEDULER_AUTHORITY) == 10
    v2_root = SRC_ROOT / "qqtools" / "plugins" / "qexp"
    symbol_owners: dict[str, set[str]] = {
        "classify_lane_health": set(),
        "QuiescenceProof": set(),
        "IdleExitProof": set(),
        "PrimaryEmptinessProof": set(),
        "AgentReasonCode": set(),
        "agent_reason": set(),
        "AGENT_REASON_NAMESPACE": set(),
    }
    for py_file in v2_root.rglob("*.py"):
        rel = py_file.relative_to(v2_root).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                if node.name in symbol_owners:
                    symbol_owners[node.name].add(rel)
                if node.name.endswith("LockRank"):
                    for item in node.body:
                        if isinstance(item, ast.Assign) and isinstance(item.value, ast.Constant):
                            assert item.value.value != 18, f"Forbidden Rank 18 found in {py_file}:{item.lineno}"
            elif isinstance(node, ast.FunctionDef) and node.name in symbol_owners:
                symbol_owners[node.name].add(rel)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                if node.target.id in symbol_owners:
                    symbol_owners[node.target.id].add(rel)
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id in symbol_owners:
                        symbol_owners[tgt.id].add(rel)
    assert symbol_owners["classify_lane_health"] == {"agent/telemetry/health.py"}
    assert symbol_owners["QuiescenceProof"] == {"agent/working_set.py"}
    assert symbol_owners["IdleExitProof"] == {"agent/working_set.py"}
    assert symbol_owners["PrimaryEmptinessProof"] == {"agent/state.py"}
    assert symbol_owners["AgentReasonCode"] == {"agent/telemetry/faults.py"}
    assert symbol_owners["agent_reason"] == {"agent/telemetry/faults.py"}
    assert symbol_owners["AGENT_REASON_NAMESPACE"] == {"agent/telemetry/faults.py"}
    assert_lock_stack_empty()


def _check_guard_worker(shared_root: Path) -> str:
    try:
        check_io_boundary(shared_root / "from_idle_read.json")
    except IoBoundaryViolationError:
        return "blocked"
    return "allowed"


def _raise_guard_probe(shared_root: Path, sink: dict[str, str], key: str) -> GpuProbeSnapshot:
    try:
        check_io_boundary(shared_root / f"from_{key}.json")
        sink[key] = "allowed"
    except IoBoundaryViolationError:
        sink[key] = "blocked"
    return GpuProbeSnapshot.unknown(observed_mono=time.monotonic())


def test_p0_c6_python_i_module_and_pep562_lazy_isolation() -> None:
    env = _child_env()

    code_telemetry = (
        f"import sys; sys.path.insert(0, {str(SRC_ROOT)!r}); "
        "from qqtools.plugins.qexp.agent import TelemetryReader, classify_lane_health; "
        "assert TelemetryReader is not None and classify_lane_health is not None; "
        "forbidden = ("
        "'qqtools.plugins.qexp.agent.daemon', "
        "'qqtools.plugins.qexp.agent.reactor', "
        "'qqtools.plugins.qexp.agent.dispatch', "
        "'qqtools.plugins.qexp.agent.idle_controller', "
        "'qqtools.plugins.qexp.agent.progress_mailbox', "
        "'qqtools.plugins.qexp.agent.working_set', "
        "'qqtools.plugins.qexp.agent.sync_adapter', "
        "'qqtools.plugins.qexp.agent.local_probes', "
        "'qqtools.plugins.qexp.agent.local_lanes', "
        "'qqtools.plugins.qexp.machine', "
        "'qqtools.plugins.qexp.isolation', "
        "'qqtools.plugins.qexp.execution', "
        "'qqtools.plugins.qexp.project', "
        "'qqtools.plugins.qexp.app'"
        "); "
        "leaked = sorted(m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in forbidden)); "
        "assert not leaked, f'leaked modules into lazy telemetry import: {leaked}'; "
        "print('TELEMETRY_LAZY_OK')"
    )
    proc_tel = subprocess.run([sys.executable, "-I", "-c", code_telemetry], env=env, capture_output=True, text=True)
    assert proc_tel.returncode == 0, f"stdout={proc_tel.stdout!r} stderr={proc_tel.stderr!r}"
    assert proc_tel.stdout.strip() == "TELEMETRY_LAZY_OK"

    code_runtime = (
        f"import sys; sys.path.insert(0, {str(SRC_ROOT)!r}); "
        "import qqtools.plugins.qexp.agent.daemon; "
        "import qqtools.plugins.qexp.agent.reactor; "
        "import qqtools.plugins.qexp.agent.progress_mailbox; "
        "forbidden = ("
        "'qqtools.plugins.qexp.app', "
        "'qqtools.plugins.qexp.app.progress', "
        "'qqtools.plugins.qexp.project', "
        "'qqtools.plugins.qexp.projections'"
        "); "
        "leaked = sorted(m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in forbidden)); "
        "assert not leaked, f'leaked modules into agent runtime import: {leaked}'; "
        "print('RUNTIME_ISOLATION_OK')"
    )
    proc_rt = subprocess.run([sys.executable, "-I", "-c", code_runtime], env=env, capture_output=True, text=True)
    assert proc_rt.returncode == 0, f"stdout={proc_rt.stdout!r} stderr={proc_rt.stderr!r}"
    assert proc_rt.stdout.strip() == "RUNTIME_ISOLATION_OK"
