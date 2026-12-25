"""P0 fault-injection invariants for agent idle revocation, on-demand exit, cleanup acks, and progress mailbox.

Covers:
- ``P0-C3``: Option C Idle deterministic revocation barrier across all 8 checkpoints
  (``prepare``, ``ready``, ``sync``, ``just-before-G``, ``just-after-G``, ``witness``,
  ``stop``, ``release``), all 7 critical-section ``b"G"`` checks, phase/corrupt blocking,
  CPU & cross-GPU atomic ``D+1 + STOPPING``, explicit ``ARMED -> RUNNING`` witness,
  unleased ``reserve -> release`` ABA defense, ``HandoffFenceSnapshot`` pulse, isolated
  50 ms ``IdleReadSlot``, ``ARMED`` external VRAM PGID exclusion, ``exit-receipt.json``
  backoff + cross-restart monotonic ``idle-job/status.json`` + 3-file ``diagnostics/``
  invariant, and ``BorrowGrant`` single-round clear & rejections.
- ``P0-C5``: ``on_demand`` Rank 15 ``locks/agent_lifecycle.lock`` dual-order race
  (CLI wins, Daemon wins + dual-CLI attachment + dead first-CLI handover takeover),
  all 5 hidden exit blockers, and lost-``hints/activity.json`` 4/cycle cold rescan.
- ``P0-C7``: ``#11 LOCAL_BLOCKER`` C1-C5 end-to-end (``AD-02``), pinned ``10 <-> 6``
  field mapping into real ``ProjectStore.record_cleanup_ack``, post-receipt crash replay,
  historical ``verified_no_local_residue`` & orphan Fail-Closed, duplicate intent dedup &
  5 s anti-spin deferral, and ``on_demand`` exit gate coupling.
- ``P0-C8``: ``progress_mailbox`` P1-P6 (``AD-03``), wire v3 read & ``#12 PublishProgress``
  dispatch, cross-restart monotonicity via ``AgentLifecycleStore.startup_sequence``,
  bounded fair rotation ``limit=4``, Fail-Closed isolation (symlink / oversize / corrupt /
  unreadable), signed-64-bit overflow latch + ``progress_seq_overflow`` fault, and
  ``python -I`` module & PEP 562 lazy import isolation probes.
"""

from __future__ import annotations

import os
import select
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from qqtools.plugins.qexp import isolation, kernel, project, storage
from qqtools.plugins.qexp.agent.daemon import AgentDaemon, AgentDaemonConfig, LocalSchedulerAuthorityLockRank
from qqtools.plugins.qexp.agent.dispatch import ClaimProposal, DispatchCoordinator, RegistrationRenewalHealth
from qqtools.plugins.qexp.agent.idle_controller import IdleController
from qqtools.plugins.qexp.agent.local_lanes import (
    LocalCommitCompletion,
    LocalCommitLane,
    LocalCommitOp,
    PreemptibleGoGate,
    TelemetryWriter,
)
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
from qqtools.plugins.qexp.agent.progress_mailbox import (
    MAX_SIGNED_INT64,
    PROGRESS_BATCH_LIMIT,
    PROGRESS_MAILBOX_READ_MAX_BYTES,
    PROGRESS_MAILBOX_SDK_MAX_BYTES,
    PROGRESS_SEQ_STRIDE,
    LiveAttemptRef,
    ProgressMailboxReader,
    compute_progress_seq,
)
from qqtools.plugins.qexp.agent.reactor import LOCAL_CLEANUP_DEFERRAL_SECONDS, AgentReactor
from qqtools.plugins.qexp.agent.state import (
    BindingRuntimeState,
    IdleCommitKey,
    LocalCommitKind,
    PrimaryEmptinessProof,
    QuiescenceLane,
    ReactorState,
)
from qqtools.plugins.qexp.agent.sync_adapter import (
    AgentExecutionSyncSink,
    AgentResponsibilitySink,
    BindingContext,
    extract_pinned_cleanup_ack_evidence,
)
from qqtools.plugins.qexp.agent.telemetry import AgentReasonCode, FaultStore
from qqtools.plugins.qexp.agent.working_set import (
    ALL_QUIESCENCE_LANES,
    DAEMON_COLD_RESCAN_SECONDS,
    DORMANT_COLD_PROBES_PER_CYCLE,
    IdleExitProof,
    WorkingSetManager,
)
from qqtools.plugins.qexp.execution import (
    AttemptSupervisor,
    BlockedOrphanEvidence,
    DetachedRunnerLauncher,
    LocalAbsenceAttestation,
    ProbeVerdict,
    probe_process_group,
    verify_attempt_evidence_absent_and_attest,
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
    PooledWorkerPort,
    PoolHealthSnapshot,
    PortEvent,
    PortRequest,
    PublishMachineSnapshotResponsePayload,
    PublishProgressRequestPayload,
    SlotState,
    StopEpochSummary,
    SubmitReceipt,
    ValidateAndRenewRegistrationResponsePayload,
    validate_port_request,
)
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AdmissionRole,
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
    Lane,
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
    TxId,
    ValidationError,
    WaitScope,
    WorkBudget,
    WorkBudgetPolicy,
    format_utc_seconds,
)
from qqtools.plugins.qexp.machine import (
    AgentConfig,
    AgentLifecycleStore,
    BorrowGrant,
    CapacityLedger,
    CleanupReceipt,
    ExternalVramObserver,
    GpuDiscovery,
    GpuPolicyRecord,
    GpuPolicyStore,
    GpuPolicyView,
    HandoffFenceSnapshot,
    IdleInstanceId,
    IdleJobConfig,
    IssueCleanupReceipt,
    LeaseOwnerIdentity,
    LifecycleHandoffRecord,
    LifecycleHandover,
    LifecycleOwner,
    LocalAdmissionLockRank,
    LocalConfigLockRank,
    MachineConfigStore,
    MachineIdentity,
    MachinePaths,
    MachineReasonCode,
    MarkClaimCommitted,
    MarkLaunchAuthorized,
    MarkLive,
    MarkLocalExited,
    MarkSharedSettled,
    NvmlGpuSample,
    NvmlProcessMemory,
    OfferReleased,
    PreemptibleActivated,
    PreemptibleActivateRejected,
    PreemptibleActivateRequest,
    PreemptibleLease,
    PreemptibleLeaseObservation,
    PreemptibleLeaseSlot,
    PreemptiblePrepareCommitted,
    PreemptiblePrepareRequest,
    PreemptibleSendResult,
    PreemptibleTransitionCommitted,
    ProjectBinding,
    ProjectRegistry,
    ProvisionalReserveRequest,
    RegistrySnapshot,
    ReservationMatch,
    ReservedProvisional,
    ReserveRejected,
    SendGateCommitted,
    WaitingForIdleExit,
    WritersQuiescentProof,
    compute_gpu_policy_fingerprint,
    read_idle_job_status_readonly,
)
from qqtools.plugins.qexp.project.task_cell import (
    TaskActor,
    TaskAggregate,
    TaskCellStore,
    TaskSchedulingState,
    TaskSpecRef,
)
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.projections import dependencies as proj_deps
from qqtools.plugins.qexp.projections import runner as proj_runner
from qqtools.plugins.qexp.storage import (
    DurableStore,
    LockHierarchy,
    LockKey,
    atomic_replace_json,
    canonical_json_bytes,
    canonical_json_digest,
    forbid_root_io_guard,
    os_env,
    probe_lock_held,
    read_json_limited,
)

_T0 = datetime(2026, 12, 22, 4, 0, 0, tzinfo=timezone.utc)
_T0_STR = "2026-12-22T04:00:00Z"
_MACH = MachineName("node-p0-c2")
_INST_1 = InstanceId("1" * 32)
_INST_2 = InstanceId("2" * 32)
_DIG_1 = Digest("a" * 64)
_DIG_2 = Digest("b" * 64)
_LOCAL_CAPS = (
    PrincipalCapabilities.MUTATE_CAPACITY
    | PrincipalCapabilities.SPAWN_RUNNER
    | PrincipalCapabilities.SEND_SIGNAL
    | PrincipalCapabilities.CLEANUP_RECEIPT
    | PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
)
_CLI_ACTOR = kernel.VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=_MACH)
_DIAGNOSTICS_ALLOWED_FILES = frozenset({"instance.json", "control-plane-health.json", "faults.json"})
_REPO_SRC = str(Path(os.path.abspath(__file__)).parents[4] / "src")


def _budget(items: int = 64, ops: int = 256, deadline_ms: int = 5_000) -> WorkBudget:
    return WorkBudget(
        WorkBudgetPolicy(items_limit=items, operations_limit=ops, soft_deadline_ms=deadline_ms),
        clock_ns=time.monotonic_ns,
    )


def _gen(idx: int) -> Incarnation:
    return Incarnation(f"{idx:032x}")


def _binding(runtime_id: RuntimeId, idx: int, root: Path, *, enabled: bool = True) -> ProjectBinding:
    pid = ProjectId(f"proj-c2-{idx:03d}")
    shared = str(root / "shared" / pid.value / ".qexp")
    return ProjectBinding(pid, shared, _MACH, enabled, _gen(idx), runtime_id, str(root / "runtime"))


def _self_identity() -> tuple[HostId, BootId, int, int, int]:
    scope = os_env.current_process_scope()
    obs = os_env.observe_process_identity(os.getpid())
    assert obs.stat is not None
    return HostId(scope.host_id), BootId(scope.boot_id), scope.pid_ns_inode, os.getpid(), obs.stat.start_time_ticks


def _wait_until(
    pred: Callable[[], bool], *, timeout_s: float = 20.0, sleep_s: float = 0.02, desc: str = "cond"
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pred():
            return
        time.sleep(sleep_s)
    raise AssertionError(f"Timed out after {timeout_s}s waiting for: {desc}")


def _readline_with_timeout(pipe: Any, *, timeout_s: float = 15.0) -> str:
    """Read a single LF-terminated line from a subprocess pipe with bounded ``select.poll()`` timeout."""
    fd = pipe.fileno()
    buf = bytearray()
    deadline = time.monotonic() + timeout_s
    poller = select.poll()
    poller.register(fd, select.POLLIN | select.POLLHUP | select.POLLERR)
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise TimeoutError(f"Timed out after {timeout_s}s reading line from fd={fd}")
        events = poller.poll(max(1, int(remaining * 1000.0)))
        if not events:
            continue
        chunk = os.read(fd, 1)
        if not chunk:
            break
        buf.extend(chunk)
        if chunk == b"\n":
            break
    return buf.decode("utf-8", errors="replace").strip()


def _spawn_sleeper_pg(*, with_child: bool = False) -> tuple[subprocess.Popen[bytes], int, int, int | None]:
    if with_child:
        code = (
            "import subprocess, sys, time; "
            "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']); "
            "print(c.pid, flush=True); time.sleep(120)"
        )
    else:
        code = "import time; time.sleep(120)"
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE if with_child else subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    child_pid: int | None = None
    if with_child:
        assert proc.stdout is not None
        try:
            child_pid = int(_readline_with_timeout(proc.stdout, timeout_s=15.0))
        except Exception:
            _kill_pg_and_wait(proc)
            raise
    obs = os_env.observe_process_identity(proc.pid)
    assert obs.stat is not None
    return proc, proc.pid, obs.stat.start_time_ticks, child_pid


def _kill_pg_and_wait(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)


def _write_idle_and_gpu_policy(
    paths: MachinePaths,
    cfg_store: MachineConfigStore,
    cmd: str,
    *,
    gpu_ids: tuple[int, ...] = (0,),
    visible_gpu_ids: tuple[int, ...] = (0,),
    delay: int = 0,
    stop_timeout: int = 2,
    idle_rev: int = 1,
    gpu_rev: int = 1,
) -> tuple[IdleJobConfig, GpuPolicyRecord, GpuPolicyView, GpuProbeSnapshot]:
    gpu_rec = GpuPolicyRecord(2, Revision(gpu_rev), "explicit", visible_gpu_ids, _T0_STR)
    atomic_replace_json(paths.gpu_policy_file, gpu_rec.to_dict(), max_bytes=65_536, mode=0o644)
    gpu_fp = compute_gpu_policy_fingerprint(gpu_rec)
    gpu_view = GpuPolicyView(
        mode="explicit",
        revision=Revision(gpu_rev),
        source="persisted",
        policy_fingerprint=gpu_fp,
        configured_gpu_ids=visible_gpu_ids,
        discovered_gpu_ids=visible_gpu_ids,
        visible_gpu_ids=visible_gpu_ids,
        undiscovered_configured_gpu_ids=(),
        reserved_gpu_ids=(),
        unreserved_gpu_ids=visible_gpu_ids,
        draining_gpu_ids=(),
        visible_status="available",
        visible_reason=None,
    )
    gpu_probe = GpuProbeSnapshot(
        status="available",
        observed_mono=time.monotonic(),
        observed_at=_T0_STR,
        visible_gpu_ids=visible_gpu_ids,
        draining_gpu_ids=(),
        external_busy_gpu_ids=(),
        idle_excluded_gpu_ids=(),
        external_vram_policy="prefer-clean",
        policy_revision=Revision(gpu_rev),
        gpu_view=gpu_view,
    )
    cur_cfg = cfg_store.load_idle_job_config_readonly()
    exp_rev = None if cur_cfg is None else ExpectedRevision(cur_cfg.revision)
    idle_cfg = IdleJobConfig(
        schema_version=2,
        revision=Revision(idle_rev),
        enabled=True,
        command=cmd,
        gpu_ids=gpu_ids,
        idle_delay_seconds=delay,
        stop_timeout_seconds=stop_timeout,
    )
    saved = cfg_store.set_idle_job_config(idle_cfg, expected_revision=exp_rev)
    assert isinstance(saved, IdleJobConfig)
    return saved, gpu_rec, gpu_view, gpu_probe


@dataclass
class _IdleHarness:
    paths: MachinePaths
    runtime_id: RuntimeId
    host_id: HostId
    boot_id: BootId
    pid_ns: int
    pid: int
    start_ticks: int
    identity: MachineIdentity
    cfg_store: MachineConfigStore
    agent_cfg: AgentConfig
    lifecycle: AgentLifecycleStore
    ledger: CapacityLedger
    lane: LocalCommitLane
    writer: TelemetryWriter
    controller: IdleController
    seen_seqs: list[int]

    def drain_and_tick(
        self,
        *,
        training_signal: str = "quiet",
        config: IdleJobConfig | None = None,
        gpu_probe: GpuProbeSnapshot | None = None,
        now_mono: float | None = None,
        now_wall: float | None = None,
        admission_allowed: bool = True,
    ):
        for comp in self.lane.drain_completions():
            self.controller.ingest_completion(comp)
        st = self.controller.tick(
            training_signal=training_signal,  # type: ignore[arg-type]
            config=config,
            gpu_probe=gpu_probe,
            agent_config_revision=self.agent_cfg.revision,
            agent_mode=self.agent_cfg.agent_mode,
            admission_allowed=admission_allowed,
            now_mono=now_mono,
            now_wall=now_wall,
        )
        if st.last_status_seq and (not self.seen_seqs or self.seen_seqs[-1] != st.last_status_seq):
            self.seen_seqs.append(st.last_status_seq)
        return st

    def wait_state(
        self,
        predicate: Callable[[Any], bool],
        *,
        config: IdleJobConfig | None,
        gpu_probe: GpuProbeSnapshot | None,
        training_signal: str = "quiet",
        timeout_s: float = 20.0,
        now_mono: float | None = None,
    ):
        deadline = time.monotonic() + timeout_s
        last = None
        while time.monotonic() < deadline:
            last = self.drain_and_tick(
                training_signal=training_signal,
                config=config,
                gpu_probe=gpu_probe,
                now_mono=now_mono,
            )
            if predicate(last):
                return last
            time.sleep(0.02)
        raise AssertionError(f"IdleController state timed out after {timeout_s}s; last={last!r}")

    def close(self) -> None:
        self.controller.close()
        self.lane.stop(join_timeout_s=2.0)
        self.writer.close(timeout_s=2.0)


def _build_idle_harness(
    tmp_path: Path,
    *,
    startup_sequence: int = 1,
    go_permit_ttl_s: float = 15.0,
    backoff_base_s: float = 5.0,
    handoff_check: Callable[[], HandoffFenceSnapshot | None] | None = None,
    guardian_command_prefix: tuple[str, ...] | None = None,
    agent_mode: str = "daemon",
    instance_id: InstanceId = _INST_1,
) -> _IdleHarness:
    paths = MachinePaths.resolve(tmp_path / "runtime", allow_volatile_for_test=True)
    paths.ensure_layout()
    ident = MachineIdentity(paths)
    ident_rec = ident.load_or_initialize(seed="p0-c2-idle", now_iso=_T0_STR)
    host_id, boot_id, pid_ns, pid, start_ticks = _self_identity()
    lifecycle = AgentLifecycleStore(paths)
    if not paths.agent_lifecycle_file.exists():
        lifecycle.initialize_fresh(runtime_id=ident_rec.runtime_id, registry_revision=Revision(0), now_iso=_T0_STR)
    cfg_store = MachineConfigStore(paths)
    cur_agent = cfg_store.load_readonly()
    agent_cfg = cur_agent or cfg_store.save_config(
        AgentConfig(
            schema_version=2,
            revision=Revision(1),
            machine_name=_MACH,
            agent_mode=agent_mode,  # type: ignore[arg-type]
            loop_interval_s=5.0,
            updated_at=_T0_STR,
        ),
        expected_revision=None,
    )
    assert isinstance(agent_cfg, AgentConfig)
    ledger = CapacityLedger(paths, runtime_id=ident_rec.runtime_id, runtime_generation=1)
    ledger.initialize_preemptible_lease_slot(runtime_generation=1, capabilities=_LOCAL_CAPS, blocking=True)
    ledger.run_cold_start_census(blocking=True)
    lane = LocalCommitLane(ledger, slow_threshold_s=5.0)
    writer = TelemetryWriter(paths)
    ctrl = IdleController(
        paths,
        ledger,
        lane,
        runtime_id=ident_rec.runtime_id,
        instance_id=instance_id,
        executor_epoch=Epoch(1),
        registry_revision=Revision(1),
        host_id=host_id,
        boot_id=boot_id,
        pid_ns=pid_ns,
        pid=pid,
        start_ticks=start_ticks,
        startup_sequence=startup_sequence,
        agent_mode=agent_mode,
        agent_config_revision=agent_cfg.revision,
        capabilities=_LOCAL_CAPS,
        handoff_check=handoff_check or (lambda: HandoffFenceSnapshot(membership_rev=0, pending_count=0)),
        telemetry_writer=writer,
        guardian_command_prefix=guardian_command_prefix,
        go_permit_ttl_s=go_permit_ttl_s,
        backoff_base_s=backoff_base_s,
    )
    return _IdleHarness(
        paths=paths,
        runtime_id=ident_rec.runtime_id,
        host_id=host_id,
        boot_id=boot_id,
        pid_ns=pid_ns,
        pid=pid,
        start_ticks=start_ticks,
        identity=ident,
        cfg_store=cfg_store,
        agent_cfg=agent_cfg,
        lifecycle=lifecycle,
        ledger=ledger,
        lane=lane,
        writer=writer,
        controller=ctrl,
        seen_seqs=[],
    )


def _make_owner(h: _IdleHarness) -> LeaseOwnerIdentity:
    return LeaseOwnerIdentity(h.host_id.value, h.boot_id, h.pid_ns, h.pid, h.start_ticks)


def _make_prepare_req(
    h: _IdleHarness,
    idle_id: IdleInstanceId,
    idle_cfg: IdleJobConfig,
    gpu_view: GpuPolicyView,
    *,
    demand_rev: Revision = Revision(0),
    handoff_rev: int = 0,
    resolved_gpu_ids: tuple[int, ...] = (0,),
) -> PreemptiblePrepareRequest:
    assert gpu_view.revision is not None and gpu_view.policy_fingerprint is not None
    return PreemptiblePrepareRequest(
        idle_instance_id=idle_id,
        owner_instance_id=_INST_1,
        owner_identity=_make_owner(h),
        runtime_generation=1,
        resolved_gpu_ids=resolved_gpu_ids,
        idle_config_revision=idle_cfg.revision,
        agent_config_revision=h.agent_cfg.revision,
        gpu_policy_revision=gpu_view.revision,
        gpu_policy_fingerprint=gpu_view.policy_fingerprint,
        expected_demand_revision=demand_rev,
        handoff_membership_rev=handoff_rev,
        config_digest=idle_cfg.config_digest,
        stop_timeout_seconds=2.0,
    )


def _make_activate_req(
    h: _IdleHarness,
    prep: PreemptiblePrepareRequest,
    *,
    expected_record_rev: Revision,
    guardian_pi: ProcessIdentity,
    expires_mono: float,
    demand_rev: Revision,
    owner_instance_id: InstanceId = _INST_1,
    handoff_rev: int | None = None,
) -> PreemptibleActivateRequest:
    return PreemptibleActivateRequest(
        idle_instance_id=prep.idle_instance_id,
        owner_instance_id=owner_instance_id,
        runtime_id=h.runtime_id,
        runtime_generation=1,
        expected_record_rev=ExpectedRevision(expected_record_rev),
        owner_identity=prep.owner_identity,
        process_identity=guardian_pi,
        resolved_gpu_ids=prep.resolved_gpu_ids,
        idle_config_revision=prep.idle_config_revision,
        agent_config_revision=prep.agent_config_revision,
        gpu_policy_revision=prep.gpu_policy_revision,
        gpu_policy_fingerprint=prep.gpu_policy_fingerprint,
        config_digest=prep.config_digest,
        handoff_membership_rev=prep.handoff_membership_rev if handoff_rev is None else handoff_rev,
        expires_mono=expires_mono,
        expected_demand_revision=demand_rev,
    )


def _reserve_req(
    binding: ProjectBinding,
    task_id: TaskId,
    *,
    acq_id: AcquisitionId | None = None,
    lane: str = "gpu",
    gpu_ids: tuple[int, ...] | None = (0,),
    cpu_slots: int | None = None,
    role: str = "primary",
    reg_rev: Revision = Revision(1),
) -> ProvisionalReserveRequest:
    return ProvisionalReserveRequest(
        project_id=binding.project_id,
        shared_root=Path(binding.shared_root),
        machine_name=_MACH,
        binding_generation=binding.binding_generation,
        task_id=task_id,
        group_name=None,
        lane=lane,
        gpu_ids=gpu_ids,
        cpu_slots=cpu_slots,
        admission_role=role,  # type: ignore[arg-type]
        admitted_as_borrow=role == "borrow",
        gpu_limit_gpus=None,
        group_worker_set_epoch=None,
        worker_state_epoch=None,
        expected_registry_revision=reg_rev,
        acquisition_id=acq_id,
    )


def _seed_responsibility(
    ledger: CapacityLedger,
    binding: ProjectBinding,
    acq: AcquisitionId,
    task_id: TaskId,
    transitions: Sequence[Any],
    *,
    gpu_ids: tuple[int, ...] = (0,),
    reg_rev: Revision = Revision(1),
) -> None:
    out = ledger.reserve_provisional(
        _reserve_req(binding, task_id, acq_id=acq, gpu_ids=gpu_ids, reg_rev=reg_rev),
        capabilities=_LOCAL_CAPS,
        blocking=True,
    )
    assert isinstance(out, ReservedProvisional)
    gate = ledger.commit_send_gate(
        acq,
        ExpectedRevision(Revision(out.record.rev)),
        capabilities=_LOCAL_CAPS,
        tx_id=TxId(f"{1:032x}"),
        epoch=Epoch(1),
        request_id=RequestId(f"{2:032x}"),
        blocking=True,
    )
    assert isinstance(gate, SendGateCommitted)
    for tr in transitions:
        cur = ledger.get_responsibility(acq)
        assert cur is not None
        res = ledger.apply_transition(acq, ExpectedRevision(Revision(cur.rev)), tr, capabilities=_LOCAL_CAPS)
        assert hasattr(res, "record"), f"Transition {tr!r} failed: {res!r}"


def _make_state(
    runtime_id: RuntimeId,
    bindings: Sequence[ProjectBinding],
    *,
    startup_sequence: int = 2,
    agent_mode: str = "daemon",
    loop_interval_s: float = 5.0,
    rev: int = 1,
    census: bool = True,
    instance_id: InstanceId = _INST_1,
) -> ReactorState:
    host_id, boot_id, _pid_ns, pid, start_ticks = _self_identity()
    st = ReactorState(
        runtime_id=runtime_id,
        instance_id=instance_id,
        startup_sequence=startup_sequence,
        host_id=host_id,
        boot_id=boot_id,
        pid=pid,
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


class _FakePort:
    """Deterministic ``ProjectPort`` validating all requests against frozen 12-family contracts."""

    def __init__(self, *, epoch: Epoch = Epoch(1), capacity: int = 4) -> None:
        self._epoch = epoch
        self.capacity = capacity
        self.submitted: list[tuple[PortRequest[Any], AdmitSend | None]] = []
        self.in_flight: dict[BindingKey, PortRequest[Any]] = {}
        self.pending_events: list[PortEvent[Any]] = []
        self.unfinished_work = False
        self.calls: list[str] = []
        self._r_fd, self._w_fd = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)

    @property
    def current_epoch(self) -> Epoch:
        return self._epoch

    def begin_epoch(self) -> Epoch:
        self._epoch = Epoch(self._epoch.value + 1)
        self.calls.append("begin_epoch")
        return self._epoch

    def fence_epoch(self) -> tuple[PortEvent[Any], ...]:
        self.calls.append("fence_epoch")
        return ()

    def poll_interests(self) -> tuple[tuple[int, int], ...]:
        return ((self._r_fd, select.POLLIN),)

    def has_unfinished_work(self) -> bool:
        return self.unfinished_work or bool(self.in_flight) or bool(self.pending_events)

    def in_flight_bindings(self) -> frozenset[BindingKey]:
        return frozenset(self.in_flight)

    def submit(self, request: PortRequest[Any], *, gate_token: AdmitSend | None = None) -> SubmitReceipt:
        validate_port_request(request, contract=OPERATION_CONTRACTS[request.operation_kind])
        if OPERATION_CONTRACTS[request.operation_kind].requires_send_gate:
            assert gate_token is not None
            gate_token.consume(request_id=request.request_id, tx_id=request.tx_id, executor_epoch=self._epoch)
        self.submitted.append((request, gate_token))
        self.in_flight[request.binding_key] = request
        return SubmitReceipt(
            request.request_id, request.tx_id, request.operation_kind, request.binding_key, self._epoch, 0, 0.0
        )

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

    def drain_normal_epoch(self, *, grace_seconds: float = 0.5) -> tuple[PortEvent[Any], ...]:
        self.calls.append("drain_normal_epoch")
        return ()

    def begin_stop_epoch(self, *, budget_seconds: float = 2.0) -> Epoch:
        self.calls.append("begin_stop_epoch")
        self._epoch = Epoch(self._epoch.value + 1)
        return self._epoch

    def end_stop_epoch(self) -> StopEpochSummary:
        self.calls.append("end_stop_epoch")
        return StopEpochSummary(self._epoch, 2.0, 0.01, (), (), (), False)

    def close(self) -> PoolHealthSnapshot:
        self.calls.append("close")
        r_fd, w_fd = self._r_fd, self._w_fd
        self._r_fd = self._w_fd = -1
        for fd in (r_fd, w_fd):
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
        return self.health_snapshot()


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


def _complete_normal_quiescence(reactor: AgentReactor, port: _FakePort, b: ProjectBinding, *, start_t: float) -> None:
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
        payload=PublishMachineSnapshotResponsePayload(_MACH, Revision(1), False, _T0_STR),
    )

    reactor.run_once(now_mono=start_t + 0.5, now_wall=1_766_365_200.5 + start_t)
    rens = [r for r, _ in port.submitted if r.operation_kind is OperationKind.VALIDATE_AND_RENEW_REGISTRATION]
    assert len(rens) == seen_ren + 1
    port.queue_event(
        rens[-1],
        effect=EffectStatus.COMMITTED,
        payload=ValidateAndRenewRegistrationResponsePayload(
            "renew", _MACH, b.binding_generation, Revision(1), True, _T0_STR
        ),
    )

    reactor.run_once(now_mono=start_t + 1.0, now_wall=1_766_365_201.0 + start_t)
    obs = [r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE]
    assert len(obs) == seen_obs + 1
    port.queue_event(
        obs[-1],
        effect=EffectStatus.COMMITTED,
        payload=ObserveScopeStateResponsePayload(
            scope_kind="scope_fence", verdict=ProofVerdict.VERIFIED, scope_vector_digest=_DIG_1, quiescent=True
        ),
    )

    reactor.run_once(now_mono=start_t + 1.5, now_wall=1_766_365_201.5 + start_t)
    advs = [r for r, _ in port.submitted if r.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP]
    assert len(advs) == seen_adv + 1
    port.queue_event(
        advs[-1],
        effect=EffectStatus.COMMITTED,
        payload=AdvanceObligationStepResponsePayload(None, ProgressScope.LOCAL, WaitScope.NONE, None, False, False),
    )


def _make_runtime_dict(
    tmp_path: Path, *, agent_mode: str = "on_demand", loop_interval_s: float = 0.1
) -> dict[str, Any]:
    paths = MachinePaths.resolve(tmp_path / "runtime", allow_volatile_for_test=True)
    paths.ensure_layout()
    ident = MachineIdentity(paths)
    ident_rec = ident.load_or_initialize(seed="p0-c2-daemon", now_iso=_T0_STR)
    lifecycle = AgentLifecycleStore(paths)
    lifecycle.initialize_fresh(runtime_id=ident_rec.runtime_id, registry_revision=Revision(0), now_iso=_T0_STR)
    cfg_store = MachineConfigStore(paths)
    cfg_store.save_config(
        AgentConfig(
            schema_version=2,
            revision=Revision(1),
            machine_name=_MACH,
            agent_mode=agent_mode,  # type: ignore[arg-type]
            loop_interval_s=loop_interval_s,
            updated_at=_T0_STR,
        ),
        expected_revision=None,
    )
    registry = ProjectRegistry(paths)
    capacity = CapacityLedger(paths)
    return {
        "paths": paths,
        "identity": ident,
        "runtime_id": ident_rec.runtime_id,
        "config_store": cfg_store,
        "registry": registry,
        "lifecycle": lifecycle,
        "capacity": capacity,
        "gpu_store": GpuPolicyStore(paths),
        "ext_vram": ExternalVramObserver(paths, cfg_store, capacity),
    }


def _make_daemon(rt: dict[str, Any], *, instance_id: InstanceId, port: _FakePort) -> AgentDaemon:
    cfg = AgentDaemonConfig(
        runtime_root=rt["paths"].root,
        loop_interval_s=0.1,
        instance_id=instance_id,
        install_signal_handlers=False,
    )
    return AgentDaemon(
        cfg,
        paths=rt["paths"],
        identity=rt["identity"],
        config_store=rt["config_store"],
        registry=rt["registry"],
        lifecycle_store=rt["lifecycle"],
        capacity=rt["capacity"],
        gpu_policy_store=rt["gpu_store"],
        external_vram=rt["ext_vram"],
        port=port,
    )


def _exit_proof(
    *, instance_id: InstanceId, registry_revision: Revision, local_wake_turn: int, executor_epoch: Epoch
) -> IdleExitProof:
    return IdleExitProof(
        cold_census_complete=True,
        no_pending_local_cleanups=True,
        no_handoff_in_flight=True,
        no_in_flight_local_commits=True,
        no_unfinished_port_work=True,
        no_active_preemptible_lease=True,
        all_enabled_bindings_quiescent=True,
        no_pending_wake_or_registry_drift=True,
        can_exit=True,
        registry_revision=registry_revision,
        local_wake_turn=local_wake_turn,
        instance_id=instance_id,
        executor_epoch=executor_epoch,
        proven_at_mono=1.0,
    )


def _make_project_env(tmp_path: Path) -> tuple[project.ProjectStore, proj_runner.RunnerContext, storage.DurableStore]:
    root = tmp_path / "shared" / "proj-c2-001" / ".qexp"
    durable = storage.DurableStore()
    store = project.ProjectStore(root, storage=durable, require_class_a_for_multiwriter=False)
    store.initialize_project(actor=_CLI_ACTOR, project_id=ProjectId("proj-c2-001"), updated_at=_T0)
    store.register_machine(
        project.RegisterMachineRequest(
            machine_name=_MACH,
            runtime_id=RuntimeId("a" * 64),
            shared_root=root,
            host_id=HostId("host-c2"),
            registration_generation=_gen(1),
            now_utc=_T0,
        ),
        actor=_CLI_ACTOR,
    )
    ctx = proj_runner.RunnerContext(
        project_id=ProjectId("proj-c2-001"),
        layout=store.layout,
        local_machine_name=_MACH,
        store=store,
        reader=store.reader,
        now_utc=lambda: _T0,
        locks=store.locks.hierarchy,
    )
    return store, ctx, durable


def _put_succeeded_task(store: project.ProjectStore, durable: storage.DurableStore, task_id: TaskId) -> None:
    fences = project.ScopeFenceStore(
        store.layout, project_id=ProjectId("proj-c2-001"), storage=durable, locks=store.locks
    )
    task_store = TaskCellStore(store.layout, storage=durable, locks=store.locks)
    ptx = ProjectTx(
        store.layout,
        project_id=ProjectId("proj-c2-001"),
        storage=durable,
        locks=store.locks,
        scope_fences=fences,
        require_class_a_for_multiwriter=False,
    )
    agg = TaskAggregate(
        task_id=task_id,
        name=f"t-{task_id.value}",
        group_name=None,
        phase="succeeded",
        placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACH,)),
        spec_ref=TaskSpecRef(
            lane=Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/tmp/work",
            spec_digest=_DIG_1,
            inline_spec={"cmd": ["echo", task_id.value]},
        ),
        actor=TaskActor(principal=PrincipalKind.CLI, machine_name=_MACH),
        scheduling=TaskSchedulingState(ready_generation=1, queue_rank=10),
        depends_on_task_ids=(),
        phase_changed_at=_T0_STR,
        created_at=_T0_STR,
        updated_at=_T0_STR,
    )
    res = task_store.publish_task_via_tx(
        ptx,
        task_id,
        expected_rev=ExpectedRevision(Revision(0)),
        tx_id=TxId(f"tx-{task_id.value}-done"),
        build_update=lambda _cur: (agg, lambda: None, ()),
        actor=_CLI_ACTOR,
        updated_at=_T0_STR,
    )
    assert res.outcome == "won"


def _write_progress(path: Path, payload: Mapping[str, Any] | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, bytes):
        path.write_bytes(payload)
    else:
        path.write_bytes(canonical_json_bytes(dict(payload), record_type="progress_mailbox_v3"))


# ===========================================================================
# P0-C3: Option C Idle deterministic barrier, 7 checks, VRAM, backoff, BorrowGrant
# ===========================================================================


@pytest.mark.parametrize(
    "checkpoint",
    ["prepare", "ready", "sync", "just-before-G", "just-after-G", "witness", "stop", "release"],
)
def test_p0_c3_deterministic_revocation_barrier_all_8_checkpoints(tmp_path: Path, checkpoint: str) -> None:
    h = _build_idle_harness(tmp_path, go_permit_ttl_s=20.0)
    sentinel = tmp_path / f"sentinel-{checkpoint}"
    cmd = (
        f"{sys.executable} -c "
        f"\"from pathlib import Path; import time; Path({str(sentinel)!r}).write_text('ran'); time.sleep(60)\""
    )
    cfg, _grec, _gview, gpu_probe = _write_idle_and_gpu_policy(h.paths, h.cfg_store, cmd, delay=0, stop_timeout=3)
    locks = LockHierarchy()
    cfg_key = LockKey("local", int(LocalConfigLockRank.CONFIG), h.paths.config_lock)
    pi_seen: ProcessIdentity | None = None
    try:
        if checkpoint == "prepare":
            st = h.controller.tick(training_signal="quiet", config=cfg, gpu_probe=gpu_probe, now_mono=100.0)
            assert st.phase == "preparing"
            h.controller.request_preemption("agent:training_demand", now_mono=100.05)
            h.wait_state(
                lambda s: not h.controller.has_active_lease(),
                config=cfg,
                gpu_probe=gpu_probe,
                training_signal="busy",
                now_mono=100.1,
            )
            assert not sentinel.exists()
            obs = h.ledger.observe_preemptible_lease_readonly()
            assert obs.valid and obs.slot is not None and obs.slot.lease is None
            return

        if checkpoint == "ready":
            h.wait_state(lambda s: s.phase == "spawning", config=cfg, gpu_probe=gpu_probe, now_mono=100.0)
            r = h.controller._run  # noqa: SLF001
            assert r is not None and r.ready_pi is None
            h.controller.request_preemption("agent:training_demand", now_mono=100.05)
            h.wait_state(
                lambda s: not h.controller.has_active_lease(),
                config=cfg,
                gpu_probe=gpu_probe,
                training_signal="busy",
                now_mono=100.1,
            )
            assert not sentinel.exists()
            obs = h.ledger.observe_preemptible_lease_readonly()
            assert obs.valid and obs.slot is not None and obs.slot.lease is None
            assert obs.slot.retry_receipt is not None and obs.slot.retry_receipt.outcome == "unstarted_sealed"
            return

        if checkpoint == "sync":
            h.wait_state(lambda s: s.phase == "spawning", config=cfg, gpu_probe=gpu_probe, now_mono=100.0)
            with locks.exclusive(cfg_key, blocking=True, create=True) as acq:
                assert acq.acquired
                deadline = time.monotonic() + 20.0
                while time.monotonic() < deadline:
                    st = h.drain_and_tick(training_signal="quiet", config=cfg, gpu_probe=gpu_probe, now_mono=100.0)
                    if st.reason == "awaiting_go_commit":
                        break
                    time.sleep(0.01)
                assert st.reason == "awaiting_go_commit"
                h.controller.request_preemption("agent:training_demand", now_mono=100.1)
            h.wait_state(
                lambda s: not h.controller.has_active_lease(),
                config=cfg,
                gpu_probe=gpu_probe,
                training_signal="busy",
                now_mono=100.2,
            )
            assert not sentinel.exists()
            obs = h.ledger.observe_preemptible_lease_readonly()
            assert obs.slot is not None and obs.slot.lease is None
            assert obs.slot.retry_receipt is not None and obs.slot.retry_receipt.outcome == "unstarted_sealed"
            return

        if checkpoint == "just-before-G":
            entered = threading.Event()
            release = threading.Event()
            orig_send_go = PreemptibleGoGate.send_go

            def _pause_before_g(self: PreemptibleGoGate, *, deadline_mono: float | None = None):
                entered.set()
                release.wait(timeout=15.0)
                return orig_send_go(self, deadline_mono=deadline_mono)

            with patch.object(PreemptibleGoGate, "send_go", _pause_before_g):
                h.wait_state(lambda s: s.phase == "spawning", config=cfg, gpu_probe=gpu_probe, now_mono=100.0)
                deadline = time.monotonic() + 20.0
                while not entered.is_set() and time.monotonic() < deadline:
                    h.drain_and_tick(training_signal="quiet", config=cfg, gpu_probe=gpu_probe, now_mono=100.0)
                    time.sleep(0.01)
                assert entered.is_set(), "send_go was never reached"
                h.controller.request_preemption("agent:training_demand", now_mono=100.1)
                release.set()
            h.wait_state(
                lambda s: not h.controller.has_active_lease(),
                config=cfg,
                gpu_probe=gpu_probe,
                training_signal="busy",
                now_mono=100.2,
            )
            assert not sentinel.exists()
            obs = h.ledger.observe_preemptible_lease_readonly()
            assert obs.slot is not None and obs.slot.lease is None
            assert obs.slot.retry_receipt is not None and obs.slot.retry_receipt.outcome == "unstarted_sealed"
            return

        if checkpoint == "just-after-G":
            sent_event = threading.Event()
            orig_send_go = PreemptibleGoGate.send_go

            def _notify_after_g(self: PreemptibleGoGate, *, deadline_mono: float | None = None):
                res = orig_send_go(self, deadline_mono=deadline_mono)
                if res.status == "sent":
                    sent_event.set()
                return res

            with patch.object(PreemptibleGoGate, "send_go", _notify_after_g):
                h.wait_state(lambda s: s.phase == "spawning", config=cfg, gpu_probe=gpu_probe, now_mono=100.0)
                deadline = time.monotonic() + 20.0
                while not sent_event.is_set() and time.monotonic() < deadline:
                    h.drain_and_tick(training_signal="quiet", config=cfg, gpu_probe=gpu_probe, now_mono=100.0)
                    time.sleep(0.01)
                assert sent_event.is_set(), "b'G' was never sent"
                r = h.controller._run  # noqa: SLF001
                pi_seen = r.ready_pi if r is not None else None
                h.controller.request_preemption("agent:training_demand", now_mono=100.1)
            h.wait_state(
                lambda s: not h.controller.has_active_lease(),
                config=cfg,
                gpu_probe=gpu_probe,
                training_signal="busy",
                now_mono=100.2,
            )
            assert pi_seen is not None and probe_process_group(pi_seen).verdict is ProbeVerdict.ABSENT
            obs = h.ledger.observe_preemptible_lease_readonly()
            assert obs.slot is not None and obs.slot.lease is None
            return

        if checkpoint == "witness":
            # Stop right after command_started witness arrives on ready pipe, before RUNNING commits.
            h.wait_state(lambda s: s.phase == "spawning", config=cfg, gpu_probe=gpu_probe, now_mono=100.0)
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline:
                for comp in h.lane.drain_completions():
                    h.controller.ingest_completion(comp)
                r = h.controller._run  # noqa: SLF001
                if r is not None and r.lease is not None and r.lease.phase == "ARMED":
                    h.controller._drain_pipe(r)  # noqa: SLF001
                    if r.pend_started is not None:
                        pi_seen = r.lease.process_identity
                        break
                h.controller.tick(training_signal="quiet", config=cfg, gpu_probe=gpu_probe, now_mono=100.0)
                time.sleep(0.01)
            assert pi_seen is not None
            h.controller.request_preemption("agent:training_demand", now_mono=100.1)
            h.wait_state(
                lambda s: not h.controller.has_active_lease(),
                config=cfg,
                gpu_probe=gpu_probe,
                training_signal="busy",
                now_mono=100.2,
            )
            assert probe_process_group(pi_seen).verdict is ProbeVerdict.ABSENT
            obs = h.ledger.observe_preemptible_lease_readonly()
            assert obs.slot is not None and obs.slot.lease is None
            return

        # stop / release: reach RUNNING with sentinel written on disk, then preempt and verify ABSENT.
        st_run = h.wait_state(lambda s: s.phase == "running", config=cfg, gpu_probe=gpu_probe, now_mono=100.0)
        pi_seen = st_run.active_process_identity
        assert pi_seen is not None
        _wait_until(sentinel.exists, timeout_s=10.0, desc="idle sentinel")
        h.controller.request_preemption("agent:training_demand", now_mono=101.0)
        if checkpoint == "stop":
            st_stop = h.wait_state(
                lambda s: s.phase == "stopping" or not h.controller.has_active_lease(),
                config=cfg,
                gpu_probe=gpu_probe,
                training_signal="busy",
                now_mono=101.1,
            )
            assert st_stop.phase in ("stopping", "waiting")
        h.wait_state(
            lambda s: not h.controller.has_active_lease(),
            config=cfg,
            gpu_probe=gpu_probe,
            training_signal="busy",
            now_mono=101.2,
        )
        assert probe_process_group(pi_seen).verdict is ProbeVerdict.ABSENT
        obs = h.ledger.observe_preemptible_lease_readonly()
        assert obs.slot is not None and obs.slot.lease is None
        assert obs.slot.retry_receipt is not None and obs.slot.retry_receipt.failure_count == 0
        if checkpoint == "release":
            rev_before = obs.slot.record_rev
            h.controller.request_preemption("agent:training_demand", now_mono=101.5)
            h.drain_and_tick(training_signal="busy", config=cfg, gpu_probe=gpu_probe, now_mono=101.6)
            assert h.ledger.observe_preemptible_lease_readonly().slot.record_rev == rev_before  # type: ignore[union-attr]
    finally:
        h.close()
        if pi_seen is not None and probe_process_group(pi_seen).verdict is ProbeVerdict.ALIVE:
            try:
                os.killpg(pi_seen.process_group_id, signal.SIGKILL)
            except ProcessLookupError:
                pass


@pytest.mark.parametrize("failing_check", [1, 2, 3, 4, 5, 6, 7])
def test_p0_c3_seven_critical_section_go_checks_refuse_byte_g(tmp_path: Path, failing_check: int) -> None:
    h = _build_idle_harness(tmp_path, go_permit_ttl_s=20.0)
    b1 = _binding(h.runtime_id, 1, tmp_path)
    cfg, _grec, gpu_view, _gpu_probe = _write_idle_and_gpu_policy(
        h.paths, h.cfg_store, f"{sys.executable} -c pass", gpu_ids=(0,), visible_gpu_ids=(0, 1)
    )
    sleeper, l_pid, l_ticks, _ = _spawn_sleeper_pg()
    send_calls = 0

    def _send_go() -> PreemptibleSendResult:
        nonlocal send_calls
        send_calls += 1
        return PreemptibleSendResult("sent")

    try:
        guardian_pi = ProcessIdentity(h.host_id, h.boot_id, h.pid_ns, None, None, l_pid, l_ticks)
        idle_id = IdleInstanceId(f"idle-chk-{failing_check}")
        prep = _make_prepare_req(h, idle_id, cfg, gpu_view, demand_rev=Revision(0), handoff_rev=0)
        begun = h.ledger.begin_preemptible_lease(
            prep,
            capabilities=_LOCAL_CAPS,
            handoff_check=lambda: HandoffFenceSnapshot(membership_rev=0, pending_count=0),
            visible_gpu_ids=(0, 1),
            blocking=True,
        )
        assert isinstance(begun, PreemptiblePrepareCommitted)
        rec_rev = begun.slot.record_rev
        demand_rev = begun.slot.demand_revision
        handoff_fn: Callable[[], HandoffFenceSnapshot | None] = lambda: HandoffFenceSnapshot(0, 0)
        visible_gpus: tuple[int, ...] = (0, 1)
        expires = time.monotonic() + 30.0
        owner_inst = _INST_1
        pi_arg = guardian_pi

        if failing_check == 1:
            owner_inst = _INST_2
        elif failing_check == 2:
            _write_idle_and_gpu_policy(
                h.paths, h.cfg_store, f"{sys.executable} -c pass", gpu_ids=(0,), visible_gpu_ids=(0, 1), idle_rev=2
            )
        elif failing_check == 3:
            handoff_fn = lambda: HandoffFenceSnapshot(membership_rev=1, pending_count=1)
        elif failing_check == 4:
            expires = max(0.0, time.monotonic() - 1.0)
        elif failing_check == 5:
            demand_rev = Revision(demand_rev.value + 1)
        elif failing_check == 6:
            with pytest.raises(ValidationError):
                _make_activate_req(
                    h,
                    prep,
                    expected_record_rev=rec_rev,
                    guardian_pi=ProcessIdentity(h.host_id, h.boot_id, h.pid_ns, l_pid, l_ticks, l_pid, l_ticks),
                    expires_mono=expires,
                    demand_rev=demand_rev,
                    owner_instance_id=owner_inst,
                )
            stopped = h.ledger.request_preemptible_stop(
                idle_id,
                reason=ReasonRef("agent", "stop_pending"),
                requester="idle_controller",
                grace_deadline_mono=None,
                grace_deadline_boot_id=h.boot_id,
                capabilities=_LOCAL_CAPS,
                blocking=True,
            )
            assert isinstance(stopped, PreemptibleTransitionCommitted) and stopped.operation == "stop"
            rec_rev = stopped.slot.record_rev
        elif failing_check == 7:
            visible_gpus = (1,)

        req = _make_activate_req(
            h,
            prep,
            expected_record_rev=rec_rev,
            guardian_pi=pi_arg,
            expires_mono=expires,
            demand_rev=demand_rev,
            owner_instance_id=owner_inst,
        )
        out = h.ledger.activate_preemptible_lease_and_send(
            req,
            capabilities=_LOCAL_CAPS,
            handoff_check=handoff_fn,
            send_go=_send_go,
            visible_gpu_ids=visible_gpus,
            blocking=True,
        )
        assert isinstance(out, PreemptibleActivateRejected)
        assert out.send_status == "definitely_unsent"
        assert send_calls == 0
        assert out.evaluation is not None
        assert failing_check in {f.check_index for f in out.evaluation.failed_checks}
        assert b1.project_id.value == "proj-c2-001"
    finally:
        _kill_pg_and_wait(sleeper)
        h.close()


def test_p0_c3_successful_send_go_holds_rank20_and_rank40_and_uncertain_daemon_shutdown(tmp_path: Path) -> None:
    # Part A: Prove BOTH Rank 20 (CONFIG) and Rank 40 (LOCAL_ADMISSION) are held exclusively
    # on the exact OS thread executing PreemptibleGoGate.send_go() when b"G" is written.
    h = _build_idle_harness(tmp_path / "lock_check", go_permit_ttl_s=20.0)
    cmd_ok = f"{sys.executable} -c 'import time; time.sleep(60)'"
    cfg, _grec, _gview, gpu_probe = _write_idle_and_gpu_policy(h.paths, h.cfg_store, cmd_ok, delay=0, stop_timeout=2)
    cfg_key = LockKey("local", int(LocalConfigLockRank.CONFIG), h.paths.config_lock)
    adm_key = LockKey("local", int(LocalAdmissionLockRank.LOCAL_ADMISSION), h.paths.local_admission_lock)
    observed_locks: list[tuple[tuple[str, int, str], ...]] = []
    send_results: list[str] = []
    orig_send_go = PreemptibleGoGate.send_go

    def _spy_send_go(self: PreemptibleGoGate, *, deadline_mono: float | None = None) -> PreemptibleSendResult:
        hier = LockHierarchy()
        hier.assert_held(cfg_key, min_mode="exclusive")
        hier.assert_held(adm_key, min_mode="exclusive")
        observed_locks.append(tuple((k.domain, k.rank, mode) for k, mode in hier.held_locks()))
        res = orig_send_go(self, deadline_mono=deadline_mono)
        send_results.append(res.status)
        return res

    pi_a: ProcessIdentity | None = None
    try:
        with patch.object(PreemptibleGoGate, "send_go", _spy_send_go):
            st_run = h.wait_state(lambda s: s.phase == "running", config=cfg, gpu_probe=gpu_probe, now_mono=100.0)
            pi_a = st_run.active_process_identity
            assert pi_a is not None
        assert send_results == ["sent"]
        assert len(observed_locks) == 1
        assert ("local", int(LocalConfigLockRank.CONFIG), "exclusive") in observed_locks[0]
        assert ("local", int(LocalAdmissionLockRank.LOCAL_ADMISSION), "exclusive") in observed_locks[0]
        h.wait_state(
            lambda s: not h.controller.has_active_lease(),
            config=cfg,
            gpu_probe=gpu_probe,
            training_signal="busy",
            now_mono=101.0,
        )
        assert probe_process_group(pi_a).verdict is ProbeVerdict.ABSENT
    finally:
        h.close()
        if pi_a is not None and probe_process_group(pi_a).verdict is ProbeVerdict.ALIVE:
            try:
                os.killpg(pi_a.process_group_id, signal.SIGKILL)
            except ProcessLookupError:
                pass

    # Part B: Real AgentDaemon shutdown with SIGTERM-ignoring guardian + stalled LocalCommitLane
    # exceeding stop_timeout_seconds + idle_shutdown_cleanup_allowance_s reports incomplete cleanup.
    rt2 = _make_runtime_dict(tmp_path / "uncertain_sd", agent_mode="daemon", loop_interval_s=0.1)
    paths2: MachinePaths = rt2["paths"]
    host_id, boot_id, pid_ns, pid, ticks = _self_identity()
    ledger2: CapacityLedger = rt2["capacity"]
    ledger2.initialize_preemptible_lease_slot(runtime_generation=1, capabilities=_LOCAL_CAPS, blocking=True)
    ledger2.run_cold_start_census(blocking=True)
    lane2 = LocalCommitLane(ledger2, slow_threshold_s=5.0)
    writer2 = TelemetryWriter(paths2)
    ctrl2 = IdleController(
        paths2,
        ledger2,
        lane2,
        runtime_id=rt2["runtime_id"],
        instance_id=_INST_1,
        executor_epoch=Epoch(1),
        registry_revision=Revision(0),
        host_id=host_id,
        boot_id=boot_id,
        pid_ns=pid_ns,
        pid=pid,
        start_ticks=ticks,
        startup_sequence=1,
        agent_mode="daemon",
        agent_config_revision=Revision(1),
        capabilities=_LOCAL_CAPS,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=0, pending_count=0),
        telemetry_writer=writer2,
        go_permit_ttl_s=20.0,
    )
    cmd_resist = (
        f"{sys.executable} -c 'import signal, time; signal.signal(signal.SIGTERM, lambda *_: None); time.sleep(60)'"
    )
    cfg2, _gr2, _gv2, gp2 = _write_idle_and_gpu_policy(paths2, rt2["config_store"], cmd_resist, delay=0, stop_timeout=1)
    # Use a tight 0.3 s stop_timeout_seconds directly on the running lease to keep the test fast.
    gate_started = threading.Event()
    gate_release = threading.Event()
    guardian_pi2: ProcessIdentity | None = None
    port2 = _FakePort()
    try:
        deadline = time.monotonic() + 20.0
        st2 = None
        while time.monotonic() < deadline:
            for comp in lane2.drain_completions():
                ctrl2.ingest_completion(comp)
            st2 = ctrl2.tick(training_signal="quiet", config=cfg2, gpu_probe=gp2, now_mono=100.0)
            if st2.phase == "running":
                break
            time.sleep(0.02)
        assert st2 is not None and st2.phase == "running" and st2.active_process_identity is not None
        guardian_pi2 = st2.active_process_identity
        assert ctrl2._run is not None and ctrl2._run.lease is not None  # noqa: SLF001
        ctrl2._run.lease = replace(ctrl2._run.lease, stop_timeout_seconds=0.3)  # noqa: SLF001

        def _stall_lane(_lg: CapacityLedger) -> None:
            gate_started.set()
            gate_release.wait(timeout=20.0)

        def _hook_stall(_now: float) -> None:
            if not gate_started.is_set():
                lane2.submit(
                    IdleCommitKey(IdleInstanceId("idle-uncertain-stall")),
                    None,
                    op_id=OperationId("op-idle-uncertain"),
                    owner_instance_id=_INST_1,
                    executor_epoch=Epoch(1),
                    registry_revision=Revision(0),
                    binding_key=None,
                    op=LocalCommitOp(LocalCommitKind.REQUEST_PREEMPTIBLE_STOP, _stall_lane),
                    now_mono=time.monotonic(),
                )
                assert gate_started.wait(timeout=5.0)

        d_cfg = AgentDaemonConfig(
            runtime_root=paths2.root,
            loop_interval_s=0.1,
            instance_id=_INST_1,
            idle_shutdown_cleanup_allowance_s=0.2,
            local_commit_stop_timeout_s=0.15,
            install_signal_handlers=False,
            periodic_hooks=(_hook_stall,),
        )
        daemon2 = AgentDaemon(
            d_cfg,
            paths=paths2,
            identity=rt2["identity"],
            config_store=rt2["config_store"],
            registry=rt2["registry"],
            lifecycle_store=rt2["lifecycle"],
            capacity=ledger2,
            gpu_policy_store=rt2["gpu_store"],
            external_vram=rt2["ext_vram"],
            port=port2,
            commit_lane=lane2,
            idle_controller=ctrl2,
        )
        res2 = daemon2.run(max_ticks=1)
        assert res2.idle_cleanup_complete is False
        assert res2.idle_cleanup_blocked_reason is not None
        assert res2.idle_cleanup_blocked_reason.startswith("idle_cleanup_timeout:")
        inst2 = read_json_limited(paths2.diagnostics_instance_file, max_bytes=32_768, record_type="agent_instance")
        assert inst2["cleanup_outcome"] != "ok"
        assert inst2["cleanup_steps"]["idle_cleanup"].startswith("idle_cleanup_timeout:")
    finally:
        gate_release.set()
        ctrl2.close()
        lane2.stop(join_timeout_s=2.0)
        writer2.close(timeout_s=2.0)
        port2.close()
        if guardian_pi2 is not None:
            if probe_process_group(guardian_pi2).verdict is ProbeVerdict.ALIVE:
                try:
                    os.killpg(guardian_pi2.process_group_id, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            _wait_until(
                lambda: probe_process_group(guardian_pi2).verdict is ProbeVerdict.ABSENT,
                timeout_s=10.0,
                desc="uncertain guardian reaped",
            )


def test_p0_c3_phase_corrupt_blocking_witness_aba_handoff_and_50ms_read_slot(tmp_path: Path) -> None:
    h = _build_idle_harness(tmp_path, go_permit_ttl_s=20.0)
    b1 = _binding(h.runtime_id, 1, tmp_path)
    cfg, _grec, gpu_view, gpu_probe = _write_idle_and_gpu_policy(
        h.paths, h.cfg_store, f"{sys.executable} -c pass", gpu_ids=(3,), visible_gpu_ids=(0, 3)
    )
    try:
        # 1. Unleased reserve_provisional -> release_unprepared_offer advances demand_revision (ABA defense).
        d0 = h.ledger.observe_preemptible_lease_readonly().slot.demand_revision  # type: ignore[union-attr]
        acq_aba = AcquisitionId("acq-aba-0001")
        tid_aba = TaskId("000000000101")
        rv = h.ledger.reserve_provisional(
            _reserve_req(b1, tid_aba, acq_id=acq_aba, gpu_ids=(0,)), capabilities=_LOCAL_CAPS, blocking=True
        )
        assert isinstance(rv, ReservedProvisional)
        rel = h.ledger.release_unprepared_offer(
            acq_aba,
            ExpectedRevision(Revision(rv.record.rev)),
            capabilities=_LOCAL_CAPS,
            expected=ReservationMatch(b1.project_id, b1.binding_generation, tid_aba, "gpu", (0,), None),
            blocking=True,
        )
        assert isinstance(rel, OfferReleased)
        d1 = h.ledger.observe_preemptible_lease_readonly().slot.demand_revision  # type: ignore[union-attr]
        assert d1.value > d0.value

        # 2. PREPARING / ARMED / RUNNING / STOPPING all block training with WaitingForIdleExit;
        #    cross-GPU & CPU-only preemption perform atomic D+1 + STOPPING preserving first stop record.
        prep = _make_prepare_req(h, IdleInstanceId("idle-phases"), cfg, gpu_view, demand_rev=d1, resolved_gpu_ids=(3,))
        begun = h.ledger.begin_preemptible_lease(
            prep,
            capabilities=_LOCAL_CAPS,
            handoff_check=lambda: HandoffFenceSnapshot(0, 0),
            visible_gpu_ids=(0, 3),
            blocking=True,
        )
        assert isinstance(begun, PreemptiblePrepareCommitted)
        for phase in ("PREPARING", "ARMED", "RUNNING"):
            cur = h.ledger.observe_preemptible_lease_readonly().slot
            assert cur is not None and cur.lease is not None
            if phase != "PREPARING":
                pi = ProcessIdentity(h.host_id, h.boot_id, h.pid_ns, None, None, h.pid, h.start_ticks)
                ls = replace(
                    cur.lease,
                    phase=phase,  # type: ignore[arg-type]
                    process_identity=pi,
                    command_started_at=_T0_STR if phase == "RUNNING" else None,
                    command_witness_digest=_DIG_1 if phase == "RUNNING" else None,
                )
                atomic_replace_json(
                    h.paths.preemptible_lease_file, replace(cur, lease=ls).to_dict(), max_bytes=16_384, mode=0o644
                )
            d_before = cur.demand_revision
            # Cross-GPU GPU(0) while Idle holds GPU(3).
            w_gpu = h.ledger.reserve_provisional(
                _reserve_req(b1, TaskId("000000000102"), gpu_ids=(0,)), capabilities=_LOCAL_CAPS, blocking=True
            )
            assert isinstance(w_gpu, WaitingForIdleExit)
            assert w_gpu.idle_state == "STOPPING" and w_gpu.stop_written is True
            assert w_gpu.demand_revision == Revision(d_before.value + 1)
            after = h.ledger.observe_preemptible_lease_readonly().slot
            assert after is not None and after.lease is not None and after.lease.phase == "STOPPING"
            first_stop = after.lease.stop
            # CPU-only demand while STOPPING bumps D+1 and preserves first stop record verbatim.
            w_cpu = h.ledger.reserve_provisional(
                _reserve_req(b1, TaskId("000000000103"), lane="cpu", gpu_ids=None, cpu_slots=1),
                capabilities=_LOCAL_CAPS,
                blocking=True,
            )
            assert isinstance(w_cpu, WaitingForIdleExit)
            assert w_cpu.demand_revision == Revision(w_gpu.demand_revision.value + 1)
            after2 = h.ledger.observe_preemptible_lease_readonly().slot
            assert after2 is not None and after2.lease is not None and after2.lease.stop == first_stop
            # Restore fresh un-stopped slot for next phase check.
            fresh_ls = replace(
                after2.lease,
                phase="PREPARING",
                process_identity=None,
                command_started_at=None,
                command_witness_digest=None,
                stop=None,
            )
            atomic_replace_json(
                h.paths.preemptible_lease_file,
                replace(after2, lease=fresh_ls).to_dict(),
                max_bytes=16_384,
                mode=0o644,
            )

        # 3. Corrupt preemptible-lease.json blocks training reservation Fail-Closed.
        h.paths.preemptible_lease_file.write_text("{corrupt", encoding="utf-8")
        bad = h.ledger.reserve_provisional(
            _reserve_req(b1, TaskId("000000000104"), gpu_ids=(0,)), capabilities=_LOCAL_CAPS, blocking=True
        )
        assert isinstance(bad, ReserveRejected)
        assert bad.reason == MachineReasonCode.CAPACITY_UNCERTAIN.to_reason_ref()
        assert "preemptible_lease_corrupt" in bad.detail
    finally:
        h.close()

    # 4. ARMED -> RUNNING requires explicit command_started witness (real IdleController + helper guardian).
    no_witness_script = tmp_path / "guardian_no_witness.py"
    no_witness_script.write_text(
        "import argparse, os, signal, sys, time\n"
        f"sys.path.insert(0, {_REPO_SRC!r})\n"
        "from qqtools.plugins.qexp.storage import canonical_json_bytes, os_env\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--instance-dir'); p.add_argument('--working-directory')\n"
        "p.add_argument('--expected-parent-pid', type=int); p.add_argument('--ready-fd', type=int)\n"
        "p.add_argument('--go-fd', type=int); p.add_argument('--go-deadline-mono', type=float)\n"
        "p.add_argument('--stop-timeout-seconds', type=float); p.add_argument('cmd', nargs=argparse.REMAINDER)\n"
        "a = p.parse_args()\n"
        "os.setsid()\n"
        "sc = os_env.current_process_scope(); st = os_env.observe_process_identity(os.getpid()).stat\n"
        "pi = {'host_id': sc.host_id, 'boot_id': sc.boot_id, 'pid_ns': sc.pid_ns_inode,\n"
        "      'wrapper_pid': None, 'wrapper_start_ticks': None,\n"
        "      'process_group_id': os.getpid(), 'process_group_start_ticks': st.start_time_ticks}\n"
        "os.write(a.ready_fd, canonical_json_bytes({'kind': 'ready', 'process_identity': pi}) + b'\\n')\n"
        "b = os.read(a.go_fd, 1)\n"
        "assert b == b'G'\n"
        "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    h2 = _build_idle_harness(
        tmp_path / "w",
        go_permit_ttl_s=20.0,
        guardian_command_prefix=(sys.executable, str(no_witness_script)),
    )
    cfg2, _gr2, _gv2, gp2 = _write_idle_and_gpu_policy(
        h2.paths, h2.cfg_store, f"{sys.executable} -c pass", gpu_ids=(0,), visible_gpu_ids=(0,)
    )
    try:
        st_armed = h2.wait_state(lambda s: s.phase == "armed", config=cfg2, gpu_probe=gp2, now_mono=100.0)
        assert st_armed.phase == "armed" and st_armed.command_started_at is None
        for idx in range(5):
            st_still = h2.drain_and_tick(training_signal="quiet", config=cfg2, gpu_probe=gp2, now_mono=100.1 + idx)
            assert st_still.phase == "armed"
        obs2 = h2.ledger.observe_preemptible_lease_readonly()
        assert obs2.slot is not None and obs2.slot.lease is not None and obs2.slot.lease.phase == "ARMED"
        assert obs2.slot.lease.command_witness_digest is None
        h2.wait_state(
            lambda s: not h2.controller.has_active_lease(),
            config=cfg2,
            gpu_probe=gp2,
            training_signal="busy",
            now_mono=110.0,
        )
    finally:
        h2.close()

    # 5. Active HandoffFenceSnapshot(pending_count=1) blocks Idle activation.
    h3 = _build_idle_harness(
        tmp_path / "ho",
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=1, pending_count=1),
    )
    cfg3, _gr3, _gv3, gp3 = _write_idle_and_gpu_policy(
        h3.paths, h3.cfg_store, f"{sys.executable} -c pass", gpu_ids=(0,), visible_gpu_ids=(0,)
    )
    try:
        st_ho = h3.drain_and_tick(training_signal="quiet", config=cfg3, gpu_probe=gp3, now_mono=100.0)
        assert st_ho.phase == "waiting" and not h3.controller.has_active_lease()
        assert h3.ledger.observe_preemptible_lease_readonly().slot.lease is None  # type: ignore[union-attr]
    finally:
        h3.close()

    # 6. Independent 50 ms IdleReadSlot stays isolated from stalled GpuProbeSlot and discards late results.
    gate, entered, release, finished = threading.Event(), threading.Event(), threading.Event(), threading.Event()
    gpu_slot = GpuProbeSlot(
        probe_fn=lambda _r: (
            entered.set(),
            gate.wait(timeout=5.0),
            GpuProbeSnapshot.unknown(observed_mono=time.monotonic(), reason=ReasonRef("agent", "released")),
        )[2]
    )
    idle_slot = IdleReadSlot()
    try:
        assert GPU_PROBE_THREAD_NAME in {t.name for t in threading.enumerate()}
        assert IDLE_READ_THREAD_NAME in {t.name for t in threading.enumerate()}
        assert gpu_slot.submit(GpuProbeRequest(runtime_id=h.runtime_id)) is True
        assert entered.wait(timeout=5.0)
        assert idle_slot.read_before(lambda: "fast-ok", timeout_s=IDLE_READ_DEFAULT_TIMEOUT_S) == "fast-ok"

        def _slow_idle() -> str:
            release.wait(timeout=2.0)
            finished.set()
            return "late-stale"

        assert idle_slot.read_before(_slow_idle, timeout_s=IDLE_READ_DEFAULT_TIMEOUT_S) is None
        release.set()
        assert finished.wait(timeout=2.0)
        _wait_until(lambda: not idle_slot.is_busy(), timeout_s=5.0, desc="idle_slot idle")
        assert idle_slot.drain_latest() is None
    finally:
        gate.set()
        release.set()
        assert gpu_slot.close(timeout_s=2.0) is True
        assert idle_slot.close(timeout_s=2.0) is True


def test_p0_c3_external_vram_excludes_armed_idle_pgid_keeps_other_process(tmp_path: Path) -> None:
    paths = MachinePaths.resolve(tmp_path / "rt", allow_volatile_for_test=True)
    paths.ensure_layout()
    ident = MachineIdentity(paths).load_or_initialize(seed="p0-c2-vram", now_iso=_T0_STR)
    cfg = MachineConfigStore(paths)
    ledger = CapacityLedger(paths, runtime_id=ident.runtime_id, runtime_generation=1)
    gpu_store = GpuPolicyStore(paths, discover_fn=lambda: GpuDiscovery((0, 3), "available"), env={})
    leader, l_pid, l_ticks, idle_child_pid = _spawn_sleeper_pg(with_child=True)
    assert idle_child_pid is not None
    gpu_slot: GpuProbeSlot | None = None
    try:
        ext_pid, idle_mib, other_mib = 987654, 16_000, 4_096

        class _FakeNvml:
            def sample_gpus(self, gpu_ids: Sequence[int]) -> Mapping[int, NvmlGpuSample]:
                del gpu_ids
                return {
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

        observer = ExternalVramObserver(paths, cfg, ledger, nvml_provider=_FakeNvml())
        gpu_slot = GpuProbeSlot(gpu_store, observer)

        # Before ARMED: nothing excluded; both PIDs counted.
        assert gpu_slot.submit(GpuProbeRequest(runtime_id=ident.runtime_id, external_vram_threshold_mib=1024))
        _wait_until(lambda: not gpu_slot.is_busy(), timeout_s=5.0, desc="pre-armed gpu probe")
        pre = gpu_slot.drain_latest(now_mono=time.monotonic(), max_age_s=10.0)
        assert pre is not None and pre.external_vram is not None
        assert pre.idle_excluded_gpu_ids == ()
        assert pre.external_vram.per_gpu_external_mib == {0: 0, 3: idle_mib + other_mib}

        # Once ARMED with verified PGID: Idle child PID excluded, unrelated process on GPU 3 retained!
        host_id, boot_id, pid_ns, pid, ticks = _self_identity()
        owner = LeaseOwnerIdentity(host_id.value, boot_id, pid_ns, pid, ticks)
        pi = ProcessIdentity(host_id, boot_id, pid_ns, None, None, l_pid, l_ticks)
        lease = PreemptibleLease(
            "idle_job",
            IdleInstanceId("idle-vram-armed"),
            _INST_1,
            owner,
            "ARMED",
            _T0_STR,
            _T0_STR,
            (3,),
            Revision(1),
            Revision(1),
            Revision(1),
            _DIG_1,
            Revision(0),
            0,
            _DIG_1,
            10.0,
            process_identity=pi,
        )
        slot = PreemptibleLeaseSlot(2, ident.runtime_id, 1, Revision(2), Revision(0), lease, None)
        atomic_replace_json(paths.preemptible_lease_file, slot.to_dict(), max_bytes=16_384, mode=0o644)

        assert gpu_slot.submit(GpuProbeRequest(runtime_id=ident.runtime_id, external_vram_threshold_mib=1024))
        _wait_until(lambda: not gpu_slot.is_busy(), timeout_s=5.0, desc="armed gpu probe")
        post = gpu_slot.drain_latest(now_mono=time.monotonic(), max_age_s=10.0)
        assert post is not None and post.external_vram is not None
        assert post.idle_excluded_gpu_ids == (3,)
        assert post.external_vram.per_gpu_external_mib == {0: 0, 3: other_mib}
        assert post.external_busy_gpu_ids == (3,)
    finally:
        if gpu_slot is not None:
            assert gpu_slot.close(timeout_s=2.0) is True
        _kill_pg_and_wait(leader)


def test_p0_c3_exit_receipt_backoff_monotonic_status_and_3file_diagnostics(tmp_path: Path) -> None:
    h1 = _build_idle_harness(tmp_path, startup_sequence=1, backoff_base_s=20.0, go_permit_ttl_s=20.0)
    cfg, _gr, _gv, gpu_probe = _write_idle_and_gpu_policy(
        h1.paths, h1.cfg_store, f'{sys.executable} -c "import sys; sys.exit(9)"', delay=0, stop_timeout=2
    )
    h2: _IdleHarness | None = None
    try:
        st1 = h1.wait_state(
            lambda s: s.phase == "backoff" and not h1.controller.has_active_lease(),
            config=cfg,
            gpu_probe=gpu_probe,
            now_mono=100.0,
        )
        assert st1.failure_count == 1
        assert st1.last_exit_reason == "exit_code_9"
        obs1 = h1.ledger.observe_preemptible_lease_readonly()
        assert obs1.valid and obs1.slot is not None and obs1.slot.lease is None
        assert obs1.slot.retry_receipt is not None
        assert obs1.slot.retry_receipt.outcome == "failed" and obs1.slot.retry_receipt.exit_code == 9
        first_idle_id = obs1.slot.retry_receipt.idle_instance_id
        assert h1.paths.idle_job_exit_receipt_file(first_idle_id).is_file()

        # diagnostics/ must never receive idle files.
        assert set(p.name for p in h1.paths.diagnostics_dir.iterdir()) <= _DIAGNOSTICS_ALLOWED_FILES
        status1_max = h1.seen_seqs[-1]
        _wait_until(
            lambda: (
                (o := read_idle_job_status_readonly(h1.paths, agent_instance_id=_INST_1)).valid
                and o.sample_seq == status1_max
            ),
            timeout_s=10.0,
            desc="idle status seq 1",
        )
    finally:
        h1.close()

    # Restart with startup_sequence=2: backoff MUST persist across restart and status seq MUST jump strictly above.
    lane2 = LocalCommitLane(h1.ledger, slow_threshold_s=5.0)
    writer2 = TelemetryWriter(h1.paths)
    ctrl2 = IdleController(
        h1.paths,
        h1.ledger,
        lane2,
        runtime_id=h1.runtime_id,
        instance_id=_INST_2,
        executor_epoch=Epoch(2),
        registry_revision=Revision(2),
        host_id=h1.host_id,
        boot_id=h1.boot_id,
        pid_ns=h1.pid_ns,
        pid=h1.pid,
        start_ticks=h1.start_ticks,
        startup_sequence=2,
        agent_mode="daemon",
        agent_config_revision=h1.agent_cfg.revision,
        capabilities=_LOCAL_CAPS,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=0, pending_count=0),
        telemetry_writer=writer2,
    )
    try:
        st2 = ctrl2.tick(training_signal="quiet", config=cfg, gpu_probe=gpu_probe, now_mono=105.0)
        assert st2.phase == "backoff" and st2.failure_count == 1
        assert not ctrl2.has_active_lease()
        assert st2.last_status_seq > status1_max
        assert st2.last_status_seq >= 2_000_000_001
        _wait_until(
            lambda: (
                (o := read_idle_job_status_readonly(h1.paths, agent_instance_id=_INST_2)).valid
                and o.sample_seq == st2.last_status_seq
            ),
            timeout_s=10.0,
            desc="idle status seq 2",
        )
        # Verify full reactor telemetry writes exactly the 3 diagnostics/ files alongside idle-job/status.json.
        st_rx = _make_state(h1.runtime_id, [], startup_sequence=2, instance_id=_INST_2)
        port = _FakePort()
        dispatch = DispatchCoordinator(st_rx, port, lane2, ledger=h1.ledger, machine_name=_MACH)
        reactor = AgentReactor(
            st_rx,
            port,
            lane2,
            dispatch,
            telemetry_writer=writer2,
            fault_store=FaultStore(),
            idle_controller=ctrl2,
        )
        try:
            reactor.run_once(now_mono=106.0, now_wall=1_766_365_306.0)
            writer2.publish_coalesced("instance", st_rx.sample_seq, {"schema_version": 2, "instance_id": _INST_2.value})
            _wait_until(
                lambda: {p.name for p in h1.paths.diagnostics_dir.iterdir()} == _DIAGNOSTICS_ALLOWED_FILES,
                timeout_s=10.0,
                desc="3-file diagnostics invariant",
            )
            assert {p.name for p in h1.paths.diagnostics_dir.iterdir()} == _DIAGNOSTICS_ALLOWED_FILES
            assert h1.paths.idle_job_status_file.is_file()
        finally:
            reactor.close()
            port.close()
    finally:
        ctrl2.close()
        lane2.stop(join_timeout_s=2.0)
        writer2.close(timeout_s=2.0)
        if h2 is not None:
            h2.close()


def test_p0_c3_borrow_grant_single_round_clear_and_rejections(tmp_path: Path) -> None:
    paths = MachinePaths.resolve(tmp_path / "rt", allow_volatile_for_test=True)
    paths.ensure_layout()
    ident = MachineIdentity(paths).load_or_initialize(seed="p0-c2-borrow", now_iso=_T0_STR)
    AgentLifecycleStore(paths).initialize_fresh(
        runtime_id=ident.runtime_id, registry_revision=Revision(0), now_iso=_T0_STR
    )
    ledger = CapacityLedger(paths, runtime_id=ident.runtime_id, runtime_generation=1)
    ledger.initialize_preemptible_lease_slot(runtime_generation=1, capabilities=_LOCAL_CAPS, blocking=True)
    ledger.run_cold_start_census(blocking=True)
    lane = LocalCommitLane(ledger)
    port = _FakePort()
    try:
        b1, b2 = _binding(ident.runtime_id, 1, tmp_path), _binding(ident.runtime_id, 2, tmp_path)
        st = _make_state(ident.runtime_id, [b1, b2])
        bk1, bk2 = list(st.bindings)
        # Dormant binding missing two-phase PrimaryEmptinessProof MUST block BorrowGrant!
        st.bindings[bk2].residency = "dormant"
        st.bindings[bk1].scope_vector_digest = _DIG_1
        st.bindings[bk1].primary_emptiness_proof = PrimaryEmptinessProof(bk1, Revision(1), 1, _DIG_1, 1.0)
        coord = DispatchCoordinator(st, port, lane, ledger=ledger, machine_name=_MACH)
        assert not coord.can_admit_borrow("gpu")

        # Give b2 valid emptiness proof -> REAL BorrowGrant issued via DispatchCoordinator and cleared in finally!
        st.bindings[bk2].scope_vector_digest = _DIG_2
        st.bindings[bk2].primary_emptiness_proof = PrimaryEmptinessProof(bk2, Revision(1), 1, _DIG_2, 1.0)
        assert coord.can_admit_borrow("gpu")

        captured_grants: list[BorrowGrant] = []
        active_during_submit: list[BorrowGrant | None] = []
        orig_res_op = LocalCommitOp.reserve_provisional

        @classmethod  # type: ignore[misc]
        def _spy_res_op(cls: type[LocalCommitOp], rr: Any, *, capabilities: Any, borrow_grant: Any = None):
            if borrow_grant is not None:
                captured_grants.append(borrow_grant)
                active_during_submit.append(st.active_borrow_grants.get(rr.lane))
            return orig_res_op.__func__(cls, rr, capabilities=capabilities, borrow_grant=borrow_grant)

        t_borrow = TaskId("000000000201")
        req = _reserve_req(b1, t_borrow, acq_id=AcquisitionId("acq-bg-ok"), gpu_ids=(0,), role="borrow")
        coord.queue_claim_proposal(ClaimProposal(bk1, req, ExpectedRevision(Revision(1)), _DIG_1))
        with patch.object(LocalCommitOp, "reserve_provisional", _spy_res_op):
            s1 = coord.run_tick(now_mono=1.0, enable_renewals=False, enable_snapshots=False)
        assert s1.borrow_grants_issued == 1
        assert s1.borrow_grants_cleared == 1
        assert st.active_borrow_grants == {}
        assert len(captured_grants) == 1
        assert active_during_submit == [captured_grants[0]]
        real_grant = captured_grants[0]
        assert isinstance(real_grant, BorrowGrant)

        # Drain round 1 completion so CapacityLedger durably records and consumes real_grant.
        r1_comps: list[LocalCommitCompletion] = []
        _wait_until(
            lambda: (r1_comps.extend(lane.drain_completions()), bool(r1_comps))[1],
            timeout_s=10.0,
            desc="borrow round 1 commit",
        )
        assert len(r1_comps) == 1 and isinstance(r1_comps[0].payload, ReservedProvisional)

        # Re-use of the REAL round-1 BorrowGrant in round 2 MUST be rejected as BORROW_GRANT_CONSUMED!
        req_reuse = _reserve_req(b1, t_borrow, acq_id=AcquisitionId("acq-bg-dup"), gpu_ids=(1,), role="borrow")
        reuse_res = ledger.reserve_provisional(
            req_reuse, capabilities=_LOCAL_CAPS, borrow_grant=replace(real_grant, gpu_ids=(1,)), blocking=True
        )
        assert isinstance(reuse_res, ReserveRejected)
        assert reuse_res.reason == MachineReasonCode.BORROW_GRANT_CONSUMED.to_reason_ref()

        # Exception escaping run_tick AFTER real _issue_borrow populates active_borrow_grants MUST still clear it!
        st_exc = _make_state(ident.runtime_id, [b1, b2])
        for bk_e, dig_e in ((bk1, _DIG_1), (bk2, _DIG_2)):
            st_exc.bindings[bk_e].scope_vector_digest = dig_e
            st_exc.bindings[bk_e].primary_emptiness_proof = PrimaryEmptinessProof(bk_e, Revision(1), 1, dig_e, 1.0)
        port_exc = _FakePort()
        try:
            coord_exc = DispatchCoordinator(st_exc, port_exc, lane, ledger=ledger, machine_name=_MACH)
            t_exc = TaskId("000000000202")
            req_exc = _reserve_req(b2, t_exc, acq_id=AcquisitionId("acq-bg-exc"), gpu_ids=(1,), role="borrow")
            coord_exc.queue_claim_proposal(ClaimProposal(bk2, req_exc, ExpectedRevision(Revision(1)), _DIG_2))
            exc_seen: list[BorrowGrant] = []
            orig_issue = coord_exc._issue_borrow  # noqa: SLF001

            def _issue_then_boom(prop: ClaimProposal, now: float) -> BorrowGrant | None:
                g = orig_issue(prop, now)
                if g is not None:
                    exc_seen.append(g)
                return g

            orig_dispatch = coord_exc._dispatch  # noqa: SLF001
            coord_exc._issue_borrow = _issue_then_boom  # type: ignore[method-assign]  # noqa: SLF001
            coord_exc._dispatch = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("forced_boom"))  # type: ignore[method-assign]  # noqa: SLF001
            try:
                with pytest.raises(RuntimeError, match="forced_boom"):
                    coord_exc.run_tick(now_mono=2.0, enable_renewals=False, enable_snapshots=False)
            finally:
                coord_exc._issue_borrow = orig_issue  # type: ignore[method-assign]  # noqa: SLF001
                coord_exc._dispatch = orig_dispatch  # type: ignore[method-assign]  # noqa: SLF001
            assert len(exc_seen) == 1
            assert st_exc.active_borrow_grants == {}
        finally:
            port_exc.close()

        # Drain exc-round submission cleanly so lane stays empty.
        _wait_until(
            lambda: bool(lane.drain_completions()),
            timeout_s=10.0,
            desc="exc round commit drained",
        )

        # Direct CapacityLedger rejections: expired, capacity_digest drift, registry_revision drift.
        valid_digest = ledger.capacity_digest_readonly()
        t_chk = TaskId("000000000203")
        req_chk = _reserve_req(b1, t_chk, acq_id=AcquisitionId("acq-bg-chk"), gpu_ids=(2,), role="borrow")

        expired = BorrowGrant("g-exp", b1.project_id, t_chk, valid_digest, Revision(1), 0.0, "gpu", (2,), None)
        res_exp = ledger.reserve_provisional(req_chk, capabilities=_LOCAL_CAPS, borrow_grant=expired, blocking=True)
        assert isinstance(res_exp, ReserveRejected)
        assert res_exp.reason == MachineReasonCode.BORROW_GRANT_INVALID.to_reason_ref()

        bad_dig = BorrowGrant(
            "g-dig", b1.project_id, t_chk, _DIG_2, Revision(1), time.monotonic() + 60.0, "gpu", (2,), None
        )
        res_dig = ledger.reserve_provisional(req_chk, capabilities=_LOCAL_CAPS, borrow_grant=bad_dig, blocking=True)
        assert isinstance(res_dig, ReserveRejected)
        assert res_dig.reason == MachineReasonCode.BORROW_GRANT_INVALID.to_reason_ref()

        bad_reg = BorrowGrant(
            "g-reg", b1.project_id, t_chk, valid_digest, Revision(99), time.monotonic() + 60.0, "gpu", (2,), None
        )
        res_reg = ledger.reserve_provisional(req_chk, capabilities=_LOCAL_CAPS, borrow_grant=bad_reg, blocking=True)
        assert isinstance(res_reg, ReserveRejected)
        assert res_reg.reason == MachineReasonCode.BORROW_GRANT_INVALID.to_reason_ref()
    finally:
        port.close()
        lane.stop(join_timeout_s=2.0)


# ===========================================================================
# P0-C5: on_demand lifecycle dual-order race, 5 hidden blockers, lost hints
# ===========================================================================


def test_p0_c5_lifecycle_dual_order_race_dual_cli_and_dead_activator_takeover(tmp_path: Path) -> None:
    rt = _make_runtime_dict(tmp_path)
    proj_id = ProjectId("proj-c5-race")
    shared = tmp_path / "shared" / proj_id.value / ".qexp"
    shared.mkdir(parents=True)
    b1 = ProjectBinding(proj_id, str(shared), _MACH, True, _gen(1), rt["runtime_id"], str(rt["paths"].root))
    reg_snap = rt["registry"].upsert_binding(b1)
    reg_rev = reg_snap.revision
    bk1 = BindingKey(rt["runtime_id"], proj_id, b1.binding_generation)
    _host, boot_id, _pns, pid, ticks = _self_identity()

    port1 = _FakePort()
    daemon1 = _make_daemon(rt, instance_id=_INST_1, port=port1)
    sched_key = LockKey("local", int(LocalSchedulerAuthorityLockRank.SCHEDULER_AUTHORITY), rt["paths"].scheduler_lock)
    cli1_proc: subprocess.Popen[bytes] | None = None
    try:
        with LockHierarchy().exclusive(sched_key, blocking=False, create=True) as acq:
            assert acq.acquired
            active1 = daemon1._advance_lifecycle_to_active(  # noqa: SLF001
                runtime_id=rt["runtime_id"],
                owner=LifecycleOwner(_INST_1, boot_id, pid, ticks),
                registry_revision=reg_rev,
            )
            assert isinstance(active1, LifecycleHandoffRecord) and active1.state == "ACTIVE"
            seq1 = active1.startup_sequence
            daemon1._startup_sequence = seq1  # noqa: SLF001
            daemon1._lifecycle_activated = True  # noqa: SLF001
            reactor = daemon1._assemble_runtime(  # noqa: SLF001
                rt["runtime_id"],
                _host,
                boot_id,
                pid,
                ticks,
                Epoch(1),
                seq1,
                active1.local_wake_turn,
                rt["config_store"].load_readonly(),
                reg_snap,
                daemon1._open_signal_pipe(),  # noqa: SLF001
            )
            assert daemon1.state is not None and daemon1._handles.working_set is not None  # noqa: SLF001
            ws = daemon1._handles.working_set  # noqa: SLF001
            now_m = time.monotonic()
            ws.sync_registry_bindings(reg_snap.bindings, registry_revision=reg_rev, now_mono=now_m)
            entry = ws.get_binding_state(proj_id)
            assert entry is not None
            entry.scope_vector_digest = _DIG_1
            entry.outbox_tail_confirmed = True
            entry.pending_obligations_blocking_idle = False
            entry.initially_reconciled = True
            entry.primary_emptiness_proof = PrimaryEmptinessProof(bk1, reg_rev, 0, _DIG_1, now_m)
            for lane in ALL_QUIESCENCE_LANES:
                ws.mark_lane_state(proj_id, lane, "quiescent", now_mono=now_m)
            assert ws.try_transition_dormant(
                proj_id,
                local_wake_turn=0,
                scope_vector_digest=_DIG_1,
                now_mono=now_m,
                outbox_more=False,
                idle_blocking=False,
                binding_gen=b1.binding_generation,
                registry_revision=reg_rev,
            )

            # ---- Race A: CLI wins (bump_wake_turn under Rank 15 before Daemon Rank 10 -> 15 -> 30) ----
            # Enforce zero shared-root I/O throughout Rank 15 lifecycle races & exit commits.
            with forbid_root_io_guard((shared.parent,), reason="no_shared_io_under_rank15", process_wide=True):
                bumped = rt["lifecycle"].bump_wake_turn(now_iso=_T0_STR, blocking=True)
                assert isinstance(bumped, LifecycleHandoffRecord) and bumped.local_wake_turn == 1
                stale_proof = _exit_proof(
                    instance_id=_INST_1, registry_revision=reg_rev, local_wake_turn=0, executor_epoch=Epoch(1)
                )
                assert daemon1.try_commit_idle_exit(stale_proof) is False
                assert rt["lifecycle"].read_lifecycle_readonly().state == "ACTIVE"
                assert daemon1.state.local_wake_turn == 1
                assert entry.scope_vector_digest is None
                assert entry.outbox_tail_confirmed is False
                assert entry.primary_emptiness_proof is None
                assert all(entry.lane_states[ln].state == "unknown" for ln in ALL_QUIESCENCE_LANES)
                reactor.run_once(now_mono=time.monotonic())
                assert ws.has_valid_proof(proj_id) is False

                # ---- Race B: Daemon wins + dual CLI attachment + dead CLI #1 handover takeover ----
                match_proof = _exit_proof(
                    instance_id=_INST_1, registry_revision=reg_rev, local_wake_turn=1, executor_epoch=Epoch(1)
                )
                assert daemon1.try_commit_idle_exit(match_proof) is True
                exiting = rt["lifecycle"].read_lifecycle_readonly()
                assert exiting is not None and exiting.state == "EXITING"
                assert exiting.owner_exited is False and exiting.handover is None

                # Real CLI #1 subprocess writes handover under Rank 15, RELEASES Rank 15, and waits outside lock.
                cli1_script = (
                    f"import os, sys; sys.path.insert(0, {_REPO_SRC!r}); "
                    "from dataclasses import replace; "
                    "from pathlib import Path; "
                    "from qqtools.plugins.qexp.kernel import BootId, RequestId; "
                    "from qqtools.plugins.qexp.machine import AgentLifecycleStore, LifecycleHandover, MachinePaths; "
                    "from qqtools.plugins.qexp.storage import os_env; "
                    "mp = MachinePaths.resolve(Path(sys.argv[1]), allow_volatile_for_test=True); "
                    "st = AgentLifecycleStore(mp); "
                    "obs = os_env.observe_process_identity(os.getpid()); "
                    "ho = LifecycleHandover('cli:first', RequestId('c' * 32), BootId(os_env.read_boot_id()), "
                    "os.getpid(), obs.stat.start_time_ticks, sys.argv[2]); "
                    "st.locked_update(lambda cur: replace(cur, handover=ho, updated_at=sys.argv[2]), blocking=True); "
                    "print('HANDOVER_WRITTEN', flush=True); "
                    "sys.stdin.readline()"
                )
                cli1_proc = subprocess.Popen(
                    [sys.executable, "-c", cli1_script, str(rt["paths"].root), _T0_STR],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=False,
                    start_new_session=True,
                )
                assert cli1_proc.stdout is not None and cli1_proc.stdin is not None
                line = _readline_with_timeout(cli1_proc.stdout, timeout_s=15.0)
                assert line == "HANDOVER_WRITTEN", f"CLI #1 failed: line={line!r}"

                # CLI #2 conditional takeover predicate refuses while CLI #1 activator is alive.
                cli2_ho = LifecycleHandover("cli:second", RequestId("d" * 32), boot_id, pid, ticks, _T0_STR)

                def _cli2_takeover_locked(cur: LifecycleHandoffRecord | None) -> LifecycleHandoffRecord | None:
                    assert cur is not None
                    if cur.handover is not None and cur.handover.activator_boot_id == boot_id:
                        obs_act = os_env.observe_exact_process(
                            cur.handover.activator_pid,
                            cur.handover.activator_start_ticks,
                            expected_boot_id=boot_id.value,
                        )
                        if obs_act.state not in ("exited_absent", "exited_zombie", "exited_reused"):
                            return None
                    return replace(
                        cur,
                        state="STARTING",
                        startup_sequence=cur.startup_sequence + 1,
                        owner=LifecycleOwner(_INST_2, boot_id, pid, ticks),
                        owner_exited=False,
                        handover=cli2_ho,
                        updated_at=_T0_STR,
                    )

                refused_while_alive = rt["lifecycle"].locked_update(_cli2_takeover_locked, blocking=True)
                assert refused_while_alive is None
                lc_live = rt["lifecycle"].read_lifecycle_readonly()
                assert lc_live is not None and lc_live.handover is not None
                cli1_ho = lc_live.handover
                assert cli1_ho.activator_principal == "cli:first"
                assert cli1_ho.activator_pid == cli1_proc.pid

                # Daemon finishes bounded shutdown and marks STOPPED(owner_exited=True) preserving CLI #1 handover.
                res1 = daemon1._finish_after_shutdown(primary_exc=None, ticks=0, saved_handlers={})  # noqa: SLF001
                assert res1.idle_exit_committed is True

        stopped = rt["lifecycle"].read_lifecycle_readonly()
        assert stopped is not None and stopped.state == "STOPPED"
        assert stopped.owner_exited is True and stopped.handover == cli1_ho
        assert probe_lock_held(rt["paths"].scheduler_lock) == "free"

        # While CLI #1 is alive with handover, a duplicate Daemon #2 MUST be rejected without mutating lifecycle.json.
        port_dup = _FakePort()
        try:
            daemon_dup = _make_daemon(rt, instance_id=_INST_2, port=port_dup)
            dup_res = daemon_dup.run(max_ticks=1)
            assert dup_res.admitted is False and dup_res.stop_reason == "lifecycle_handover_active"
            assert rt["lifecycle"].read_lifecycle_readonly() == stopped
        finally:
            port_dup.close()

        # CLI #1 exits -> provably dead activator -> CLI #2 conditional takeover succeeds & spawns Daemon #2!
        cli1_proc.stdin.write(b"\n")
        cli1_proc.stdin.flush()
        cli1_proc.wait(timeout=10.0)
        cli1_dead = os_env.observe_exact_process(
            cli1_ho.activator_pid, cli1_ho.activator_start_ticks, expected_boot_id=boot_id.value
        )
        assert cli1_dead.state in ("exited_absent", "exited_zombie", "exited_reused")

        with forbid_root_io_guard((shared.parent,), reason="no_shared_io_under_rank15_takeover", process_wide=True):
            taken = rt["lifecycle"].locked_update(_cli2_takeover_locked, blocking=True)
        assert isinstance(taken, LifecycleHandoffRecord)
        assert taken.state == "STARTING" and taken.startup_sequence == seq1 + 1 and taken.handover == cli2_ho

        port2 = _FakePort()
        daemon2 = _make_daemon(rt, instance_id=_INST_2, port=port2)
        res2 = daemon2.run(max_ticks=1)
        assert res2.admitted is True and res2.startup_sequence == seq1 + 1
    finally:
        if cli1_proc is not None and cli1_proc.poll() is None:
            _kill_pg_and_wait(cli1_proc)


def test_p0_c5_five_hidden_exit_blockers(tmp_path: Path) -> None:
    paths = MachinePaths.resolve(tmp_path / "rt", allow_volatile_for_test=True)
    paths.ensure_layout()
    ident = MachineIdentity(paths).load_or_initialize(seed="p0-c2-blockers", now_iso=_T0_STR)
    AgentLifecycleStore(paths).initialize_fresh(
        runtime_id=ident.runtime_id, registry_revision=Revision(0), now_iso=_T0_STR
    )
    ledger = CapacityLedger(paths, runtime_id=ident.runtime_id, runtime_generation=1)
    ledger.initialize_preemptible_lease_slot(runtime_generation=1, capabilities=_LOCAL_CAPS, blocking=True)
    ledger.run_cold_start_census(blocking=True)
    b1 = _binding(ident.runtime_id, 1, tmp_path)
    bk1 = BindingKey(ident.runtime_id, b1.project_id, b1.binding_generation)
    st = _make_state(ident.runtime_id, [], agent_mode="on_demand", loop_interval_s=5.0, census=True)
    port = _FakePort()
    lane = LocalCommitLane(ledger)
    ws = WorkingSetManager(state=st)
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, machine_name=_MACH)
    launcher = DetachedRunnerLauncher()

    exec_sum_box = [exec_ports.ExecutionQuiescenceSummary(True, 0, 0, 0, 0, 0, 0)]

    class _DynSup:
        is_startup_complete = True
        admission_backpressure = False

        def step_local_safety_path(self, _b: WorkBudget) -> exec_ports.SafetyStepResult:
            return exec_ports.SafetyStepResult()

        def step_sync_and_reconcile(self, _b: WorkBudget, **_: Any) -> exec_ports.ReconcileStepResult:
            return exec_ports.ReconcileStepResult()

        def quiescence_summary(self, project_id: ProjectId | None = None) -> exec_ports.ExecutionQuiescenceSummary:
            del project_id
            return exec_sum_box[0]

    reactor = AgentReactor(
        st,
        port,
        lane,
        dispatch,
        working_set=ws,
        supervisor=_DynSup(),  # type: ignore[arg-type]
        launcher=launcher,
        registry_loader=lambda: RegistrySnapshot(Revision(1), (b1,), {}),
        on_idle_exit=lambda _p: True,
    )
    try:
        _complete_normal_quiescence(reactor, port, b1, start_t=10.0)
        ok_out = reactor.run_once(now_mono=12.0, now_wall=1_766_365_212.0)
        assert ok_out.idle_exit_proof is not None and ok_out.idle_exit_proof.can_exit is True

        # Blocker 1: Only EXIT_AWAITING_SHARED D/C responsibility remains (capacity_held=False!).
        exec_sum_box[0] = exec_ports.ExecutionQuiescenceSummary(
            quiescent=False,
            total_records=1,
            hot_count=0,
            exit_awaiting_shared_count=1,
            shared_settled_count=0,
            cleanup_receipt_issued_count=0,
            pending_handoff_count=0,
            launch_unverifiable_count=0,
            state_counts={"EXIT_AWAITING_SHARED": 1},
        )
        p1 = reactor.run_once(now_mono=12.5, now_wall=1_766_365_212.5).idle_exit_proof
        assert p1 is not None and p1.can_exit is False and "exit_awaiting_shared_present" in p1.blocking_reasons
        exec_sum_box[0] = exec_ports.ExecutionQuiescenceSummary(True, 0, 0, 0, 0, 0, 0)

        # Blocker 2: pending_local_cleanups non-empty.
        tid = TaskId("000000000501")
        aid = AttemptId(tid, 1)
        intent = LocalCleanupIntent(
            OperationId("ob-b2"), tid, Revision(1), _MACH, (aid,), "terminal_attempt", "ref-b2", _DIG_1
        )
        dispatch._dedup_cleanup(bk1, intent, 12.6)  # noqa: SLF001
        p2 = reactor.run_once(now_mono=12.6, now_wall=1_766_365_212.6).idle_exit_proof
        assert p2 is not None and p2.can_exit is False and "pending_local_cleanups" in p2.blocking_reasons
        st.pending_local_cleanups.clear()

        # Blocker 3: REAL PooledWorkerPort.has_unfinished_work() BOTH sub-cases:
        # (a) Completed worker result buffered unconsumed (poll(max_events=0)) -> blocks on_demand exit.
        # (b) Retiring worker ignoring SIGTERM still in DRAINING_EXIT (un-reaped) -> blocks on_demand exit.
        stub_script = tmp_path / "p0_c5_worker_stub.py"
        stub_script.write_text(
            "import signal, socket, sys, time\n"
            "from pathlib import Path\n"
            "from qqtools.plugins.qexp.isolation.contracts import (\n"
            "    ObserveScopeStateResponsePayload, OperationKind,\n"
            ")\n"
            "from qqtools.plugins.qexp.isolation.worker import HandlerRegistry, HandlerResult, WorkerRuntime\n"
            "from qqtools.plugins.qexp.kernel import EffectStatus, ProofVerdict\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "runtime_root = Path(sys.argv[1])\n"
            "channel_fd = int(sys.argv[2])\n"
            "slot_fd = int(sys.argv[3])\n"
            "slot_index = int(sys.argv[4])\n"
            "def handle_obs(env, actor, fence, budget):\n"
            "    if env.binding_key.project_id.value == 'proj-hang':\n"
            "        (runtime_root / 'hang-entered.marker').write_text('1', encoding='utf-8')\n"
            "        time.sleep(60.0)\n"
            "    return HandlerResult(\n"
            "        effect_status=EffectStatus.PROVEN_NO_EFFECT,\n"
            "        payload=ObserveScopeStateResponsePayload(\n"
            "            scope_kind=env.payload.scope_kind, verdict=ProofVerdict.VERIFIED, quiescent=True\n"
            "        ),\n"
            "    )\n"
            "reg = HandlerRegistry()\n"
            "for kind in OperationKind:\n"
            "    reg.register(kind, handle_obs if kind is OperationKind.OBSERVE_SCOPE_STATE "
            "else lambda *_: HandlerResult(effect_status=EffectStatus.PROVEN_NO_EFFECT))\n"
            "rt_w = WorkerRuntime(runtime_root, reg.freeze())\n"
            "raise SystemExit(rt_w.serve_pool(socket.socket(fileno=channel_fd), slot_fd=slot_fd, slot_index=slot_index))\n",
            encoding="utf-8",
        )

        def _worker_cmd(rt_root: Path, channel_fd: int, slot_fd: int, slot_index: int) -> tuple[str, ...]:
            return (sys.executable, str(stub_script), str(rt_root), str(channel_fd), str(slot_fd), str(slot_index))

        real_port = PooledWorkerPort(
            paths.root,
            runtime_id=ident.runtime_id,
            owner_instance_id=_INST_1,
            worker_command_builder=_worker_cmd,
            max_idle_workers=1,
            worker_env={"PYTHONPATH": _REPO_SRC},
        )
        real_reactor = AgentReactor(
            st,
            real_port,
            lane,
            dispatch,
            working_set=ws,
            supervisor=_DynSup(),  # type: ignore[arg-type]
            launcher=launcher,
            registry_loader=lambda: RegistrySnapshot(Revision(1), (b1,), {}),
            on_idle_exit=lambda _p: True,
        )
        try:
            real_port.begin_epoch()
            caps_obs = kernel.effective_capabilities(PrincipalKind.WORKER, delegator=PrincipalKind.LIVE_AGENT)
            # Sub-case (a): worker completes and reply sits buffered unconsumed in PooledWorkerPort.
            req_buf = PortRequest(
                request_id=RequestId("req-c5-buf-0001"),
                tx_id=TxId("tx-c5-buf-0001"),
                operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
                binding_key=bk1,
                canonical_shared_root=b1.shared_root,
                registry_revision=Revision(1),
                delegator_principal=PrincipalKind.LIVE_AGENT,
                actor_capabilities=caps_obs,
                binding_enabled=True,
                source_revisions={},
                payload=isolation.ObserveScopeStateRequestPayload("scope_fence"),
            )
            real_port.submit(req_buf)
            _wait_until(
                lambda: (real_port.poll(max_events=0), real_port.health_snapshot().buffered_event_count >= 1)[1],
                timeout_s=15.0,
                desc="PooledWorkerPort buffered unconsumed result",
            )
            assert real_port.has_unfinished_work() is True
            p3a = ws.collect_idle_exit_proof(
                cold_census_complete=True,
                execution_quiescence=exec_sum_box[0],
                handoff_snapshot=HandoffFenceSnapshot(0, 0),
                port_has_unfinished_work=real_port.has_unfinished_work(),
                now_mono=12.7,
            )
            assert p3a.can_exit is False and "port_has_unfinished_work" in p3a.blocking_reasons
            consumed = real_port.poll(max_events=8)
            assert len(consumed) == 1 and consumed[0].request_id == req_buf.request_id

            # Sub-case (b): retiring worker ignoring SIGTERM stays in DRAINING_EXIT (un-reaped).
            hang_bk = BindingKey(ident.runtime_id, ProjectId("proj-hang"), _gen(9))
            req_hang = PortRequest(
                request_id=RequestId("req-c5-hang-001"),
                tx_id=TxId("tx-c5-hang-001"),
                operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
                binding_key=hang_bk,
                canonical_shared_root=b1.shared_root,
                registry_revision=Revision(1),
                delegator_principal=PrincipalKind.LIVE_AGENT,
                actor_capabilities=caps_obs,
                binding_enabled=True,
                source_revisions={},
                payload=isolation.ObserveScopeStateRequestPayload("scope_fence"),
            )
            real_port.submit(req_hang)
            _wait_until(
                lambda: (
                    any(s.in_flight_binding == hang_bk for s in real_port._slots)  # noqa: SLF001
                    and (paths.root / "hang-entered.marker").exists()
                ),
                timeout_s=15.0,
                desc="hanging worker slot occupied and entered sleep handler",
            )
            hang_slot = next(s for s in real_port._slots if s.in_flight_binding == hang_bk)  # noqa: SLF001
            hang_slot.request_drain(
                sig=signal.SIGTERM,
                authority_status=AuthorityStatus.STALE_FENCED,
                reason=ReasonRef("isolation", "test_retiring"),
                now_mono=time.monotonic(),
            )
            # Drain buffered cancel event so ONLY the un-reaped DRAINING_EXIT worker makes has_unfinished_work True!
            real_port.poll(max_events=16)
            assert real_port.health_snapshot().buffered_event_count == 0
            assert hang_slot.state is SlotState.DRAINING_EXIT
            assert real_port.has_unfinished_work() is True
            p3b = real_reactor.run_once(now_mono=12.75, now_wall=1_766_365_212.75).idle_exit_proof
            assert p3b is not None and p3b.can_exit is False and "port_has_unfinished_work" in p3b.blocking_reasons
        finally:
            real_reactor.close()
            real_port.close()

        # Blocker 4: outbox tail lacks explicit (more=False, idle_blocking=False).
        for more, idle_blk in ((True, False), (False, True), (True, True)):
            ws.mark_lane_state(
                b1.project_id,
                QuiescenceLane.OBLIGATIONS,
                "quiescent",
                outbox_more=more,
                idle_blocking=idle_blk,
                now_mono=12.8,
            )
            p4 = ws.collect_idle_exit_proof(
                cold_census_complete=True,
                execution_quiescence=exec_sum_box[0],
                handoff_snapshot=HandoffFenceSnapshot(0, 0),
                now_mono=12.8,
            )
            assert p4.can_exit is False and p4.all_enabled_bindings_quiescent is False
        ws.mark_lane_state(
            b1.project_id,
            QuiescenceLane.OBLIGATIONS,
            "quiescent",
            outbox_more=False,
            idle_blocking=False,
            now_mono=12.9,
        )
        ws.try_transition_dormant(
            b1.project_id,
            local_wake_turn=1,
            scope_vector_digest=_DIG_1,
            outbox_more=False,
            idle_blocking=False,
            now_mono=12.9,
            binding_gen=b1.binding_generation,
            registry_revision=Revision(1),
        )

        # Blocker 5a: Active PreemptibleLease observation.
        host_id, boot_id, pid_ns, pid, ticks = _self_identity()
        owner = LeaseOwnerIdentity(host_id.value, boot_id, pid_ns, pid, ticks)
        active_lease = PreemptibleLease(
            "idle_job",
            IdleInstanceId("idle-b5"),
            _INST_1,
            owner,
            "ARMED",
            _T0_STR,
            _T0_STR,
            (0,),
            Revision(1),
            Revision(1),
            Revision(1),
            _DIG_1,
            Revision(0),
            0,
            _DIG_1,
            5.0,
            process_identity=ProcessIdentity(host_id, boot_id, pid_ns, None, None, pid, ticks),
        )
        slot_obs = PreemptibleLeaseObservation(
            True,
            True,
            PreemptibleLeaseSlot(2, ident.runtime_id, 1, Revision(2), Revision(0), active_lease, None),
            None,
            matches_bound_generation=True,
        )
        p5a = ws.collect_idle_exit_proof(
            cold_census_complete=True,
            execution_quiescence=exec_sum_box[0],
            handoff_snapshot=HandoffFenceSnapshot(0, 0),
            preemptible_lease=slot_obs,
            now_mono=13.0,
        )
        assert p5a.can_exit is False and p5a.no_active_preemptible_lease is False

        # Blocker 5b: Active HandoffFenceSnapshot(pending_count=1).
        p5b = ws.collect_idle_exit_proof(
            cold_census_complete=True,
            execution_quiescence=exec_sum_box[0],
            handoff_snapshot=HandoffFenceSnapshot(membership_rev=2, pending_count=1),
            now_mono=13.0,
        )
        assert p5b.can_exit is False and p5b.no_handoff_in_flight is False
    finally:
        reactor.close()
        launcher.close()
        lane.stop(join_timeout_s=2.0)
        port.close()


def test_p0_c5_lost_hints_dormant_cold_rescan_convergence(tmp_path: Path) -> None:
    paths = MachinePaths.resolve(tmp_path / "rt", allow_volatile_for_test=True)
    paths.ensure_layout()
    ident = MachineIdentity(paths).load_or_initialize(seed="p0-c2-hints", now_iso=_T0_STR)
    AgentLifecycleStore(paths).initialize_fresh(
        runtime_id=ident.runtime_id, registry_revision=Revision(0), now_iso=_T0_STR
    )
    ledger = CapacityLedger(paths, runtime_id=ident.runtime_id, runtime_generation=1)
    ledger.initialize_preemptible_lease_slot(runtime_generation=1, capabilities=_LOCAL_CAPS, blocking=True)
    ledger.run_cold_start_census(blocking=True)

    # Create and then delete hints/activity.json.
    hints_file = paths.root / "hints" / "activity.json"
    atomic_replace_json(hints_file, {"active": True}, max_bytes=4_096, mode=0o644)
    hints_file.unlink()
    assert not hints_file.exists()

    bindings = [_binding(ident.runtime_id, i, tmp_path) for i in range(1, 10)]
    st = _make_state(ident.runtime_id, bindings, agent_mode="daemon", loop_interval_s=5.0)
    ws = WorkingSetManager(state=st)
    port = _FakePort(capacity=4)
    lane = LocalCommitLane(ledger)
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, machine_name=_MACH)
    for b in bindings:
        bk = BindingKey(ident.runtime_id, b.project_id, b.binding_generation)
        entry = st.bindings[bk]
        entry.snapshot_instance_id = st.instance_id
        entry.initially_reconciled = True
        dispatch._rhealth[bk] = RegistrationRenewalHealth(bk, status="renewed", last_renewed_mono=0.0)  # noqa: SLF001
        for ln in ALL_QUIESCENCE_LANES:
            ws.mark_lane_state(b.project_id, ln, "quiescent", scope_vector_digest=_DIG_1, now_mono=0.0)
        assert ws.try_transition_dormant(
            b.project_id,
            local_wake_turn=1,
            scope_vector_digest=_DIG_1,
            outbox_more=False,
            idle_blocking=False,
            now_mono=0.0,
            binding_gen=b.binding_generation,
            registry_revision=Revision(1),
        )
    assert ws.dormant_count == 9 and DORMANT_COLD_PROBES_PER_CYCLE == 4

    # Drive lost-hints cold rescan through REAL AgentReactor + DispatchCoordinator with ordinary
    # scheduling enabled (competing renewals and snapshots serviced alongside ObserveScopeState probes).
    reactor = AgentReactor(st, port, lane, dispatch, working_set=ws, supervisor=_EmptySupervisor())  # type: ignore[arg-type]
    try:
        probed_bks: set[BindingKey] = set()
        target_bk = BindingKey(ident.runtime_id, bindings[-1].project_id, bindings[-1].binding_generation)
        saw_ordinary_traffic = False
        now_t = DAEMON_COLD_RESCAN_SECONDS + 0.5
        for _tick in range(25):
            before_n = len(port.submitted)
            out = reactor.run_once(now_mono=now_t, now_wall=1_766_365_200.0 + now_t)
            assert out.errors == ()
            batch = [r for r, _ in port.submitted[before_n:]]
            obs_reqs = [r for r in batch if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE]
            assert len(obs_reqs) <= DORMANT_COLD_PROBES_PER_CYCLE
            for req in batch:
                if req.operation_kind is OperationKind.OBSERVE_SCOPE_STATE:
                    probed_bks.add(req.binding_key)
                    if req.binding_key == target_bk:
                        port.queue_event(
                            req,
                            effect=EffectStatus.PROVEN_NO_EFFECT,
                            payload=ObserveScopeStateResponsePayload(
                                scope_kind="scope_fence",
                                verdict=ProofVerdict.VERIFIED,
                                scope_vector_digest=_DIG_2,
                                has_demand=True,
                                quiescent=False,
                            ),
                        )
                    else:
                        port.queue_event(
                            req,
                            effect=EffectStatus.PROVEN_NO_EFFECT,
                            payload=ObserveScopeStateResponsePayload(
                                scope_kind="scope_fence",
                                verdict=ProofVerdict.VERIFIED,
                                scope_vector_digest=_DIG_1,
                                quiescent=True,
                            ),
                        )
                elif req.operation_kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT:
                    saw_ordinary_traffic = True
                    port.queue_event(
                        req,
                        effect=EffectStatus.COMMITTED,
                        payload=PublishMachineSnapshotResponsePayload(_MACH, Revision(1), False, _T0_STR),
                    )
                elif req.operation_kind is OperationKind.VALIDATE_AND_RENEW_REGISTRATION:
                    saw_ordinary_traffic = True
                    port.queue_event(
                        req,
                        effect=EffectStatus.COMMITTED,
                        payload=ValidateAndRenewRegistrationResponsePayload(
                            "renew", _MACH, req.binding_key.binding_gen, Revision(1), True, _T0_STR
                        ),
                    )
                elif req.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP:
                    saw_ordinary_traffic = True
                    port.queue_event(
                        req,
                        effect=EffectStatus.COMMITTED,
                        payload=AdvanceObligationStepResponsePayload(
                            req.payload.obligation_id, ProgressScope.LOCAL, WaitScope.NONE, None, False, False
                        ),
                    )
            if len(probed_bks) == 9 and st.bindings[target_bk].residency == "resident":
                break
            now_t += 0.5
        assert len(probed_bks) == 9
        assert saw_ordinary_traffic is True
        assert st.bindings[target_bk].residency == "resident"
        assert ws.has_valid_proof(bindings[-1].project_id) is False
    finally:
        reactor.close()
        lane.stop(join_timeout_s=2.0)
        port.close()


# ===========================================================================
# P0-C7: #11 LOCAL_BLOCKER C1-C5 end-to-end (AD-02, pinned 10 <-> 6 mapping)
# ===========================================================================


def test_p0_c7_c1_c4_full_closed_loop_real_project_store_ack_and_dedup(tmp_path: Path) -> None:
    store, ctx, durable = _make_project_env(tmp_path)
    paths = MachinePaths.resolve(tmp_path / "runtime", allow_volatile_for_test=True)
    paths.ensure_layout()
    ident = MachineIdentity(paths).load_or_initialize(seed="p0-c2-c7", now_iso=_T0_STR)
    AgentLifecycleStore(paths).initialize_fresh(
        runtime_id=ident.runtime_id, registry_revision=Revision(0), now_iso=_T0_STR
    )
    ledger = CapacityLedger(paths, runtime_id=ident.runtime_id, runtime_generation=1)
    ledger.initialize_preemptible_lease_slot(runtime_generation=1, capabilities=_LOCAL_CAPS, blocking=True)
    ledger.run_cold_start_census(blocking=True)

    tid = TaskId("000000000701")
    aid = AttemptId(tid, 1)
    acq = AcquisitionId("acq-c7-0701")
    _put_succeeded_task(store, durable, tid)
    prepared = store.prepare_task_cleanup(
        project.CleanupPrepareRequest(
            task_id=tid,
            participating_machines=(_MACH,),
            expected_attempt_ids_by_machine={_MACH.value: frozenset({aid})},
            due_at=_T0,
        ),
        actor=_CLI_ACTOR,
        updated_at=_T0,
    )
    obl = store.reader.read_obligation_item(prepared.obligation_id, ensure_durable=True)
    assert obl is not None

    # Step 1: Real ObligationRunner (local_cleanup_port=None) emits WaitScope.LOCAL_BLOCKER + 8-field intent.
    elig = proj_runner.LocalEligibilityStore(tmp_path / "elig", project_key="proj-c2-001")
    eng = proj_runner.ObligationRunner(local_eligibility_store=elig)
    worker_actor = kernel.VerifiedActor(
        principal=PrincipalKind.LIVE_AGENT,
        machine_name=_MACH,
        capabilities=kernel.effective_capabilities(PrincipalKind.LIVE_AGENT),
        runtime_id=RuntimeId("a" * 64),
        executor_epoch=Epoch(1),
        registration_generation=_gen(1),
    )
    rep1 = eng.advance_step(ctx, _budget(), actor=worker_actor, expected_key=obl.key, local_cleanup_port=None)
    assert rep1.wait_scope is WaitScope.LOCAL_BLOCKER
    assert isinstance(rep1.local_cleanup_intent, proj_runner.LocalCleanupIntent)
    r_intent = rep1.local_cleanup_intent
    assert len(fields(r_intent)) == 8
    iso_intent = LocalCleanupIntent(
        r_intent.obligation_id,
        r_intent.task_id,
        r_intent.cleanup_revision,
        r_intent.required_local_machine,
        r_intent.expected_attempt_ids,
        r_intent.shared_proof_kind,
        r_intent.shared_proof_ref,
        r_intent.shared_proof_digest,
    )

    # Wire real AgentReactor + AttemptSupervisor + LocalCommitLane.
    b1 = _binding(ident.runtime_id, 1, tmp_path)
    bk1 = BindingKey(ident.runtime_id, b1.project_id, b1.binding_generation)
    st = _make_state(ident.runtime_id, [b1])
    port = _FakePort()
    lane = LocalCommitLane(ledger)
    sync_sink = AgentExecutionSyncSink(
        port, binding_resolver=lambda _p: BindingContext(bk1, b1.shared_root, Revision(1))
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
        locks=LockHierarchy(),
        storage=DurableStore(),
    )
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, supervisor=sup, machine_name=_MACH)
    orig_rt = dispatch.run_tick
    dispatch.run_tick = lambda **kw: orig_rt(**{**kw, "enable_renewals": False, "enable_snapshots": False})  # type: ignore[method-assign]
    _seed_responsibility(
        ledger,
        b1,
        acq,
        tid,
        transitions=[
            MarkClaimCommitted(aid, 1, FencingToken(1), TxId(f"{1:032x}")),
            MarkLaunchAuthorized(LaunchId("launch-c7-1"), True),
            MarkLocalExited({"exit_code": 0}, ReasonRef("execution", "exited")),
            MarkSharedSettled("succeeded", "terminal_attempt", "ref-c7-1", _DIG_1),
        ],
    )
    # Plant real evidence including progress.json to prove deletion.
    ev_dir = paths.attempt_evidence_dir(b1.project_id, aid)
    _write_progress(ev_dir / "progress.json", {"protocol_version": 3, "local_seq": 4})
    (ev_dir / "progress.json.1.tmp").write_text("partial", encoding="utf-8")

    sup.cold_start_census(_budget())
    committed_receipt_writes = 0
    seen_receipt_ids: set[str] = set()
    orig_apply = ledger.apply_transition

    def _spy_apply(acq_id: AcquisitionId, expected_rev: ExpectedRevision, transition: Any, **kwargs: Any) -> Any:
        nonlocal committed_receipt_writes
        res = orig_apply(acq_id, expected_rev, transition, **kwargs)
        if isinstance(transition, IssueCleanupReceipt):
            seen_receipt_ids.add(transition.receipt.receipt_id)
            if hasattr(res, "record"):
                committed_receipt_writes += 1
        return res

    reactor = AgentReactor(
        st, port, lane, dispatch, supervisor=sup, execution_sync_sink=sync_sink, responsibility_sink=resp_sink
    )
    try:
        with patch.object(ledger, "apply_transition", side_effect=_spy_apply):
            ob_req = dispatch._mk_req(  # noqa: SLF001
                bk1,
                OperationKind.ADVANCE_OBLIGATION_STEP,
                AdvanceObligationStepRequestPayload(r_intent.obligation_id, "task_cleanup", None, None),
            )
            dispatch.queue_port_request(ob_req)
            reactor.run_once(now_mono=1.0, now_wall=1_766_365_201.0)
            sent_ob = next(r for r, _ in port.submitted if r.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP)
            blk_pl = AdvanceObligationStepResponsePayload(
                r_intent.obligation_id, ProgressScope.LOCAL, WaitScope.LOCAL_BLOCKER, None, True, True, iso_intent
            )
            # C4: duplicate LOCAL_BLOCKER for same (binding_key, obligation_id, task_id, cleanup_revision) merges cleanly.
            port.queue_event(sent_ob, effect=EffectStatus.COMMITTED, payload=blk_pl)
            dup_req = dispatch._mk_req(  # noqa: SLF001
                bk1,
                OperationKind.ADVANCE_OBLIGATION_STEP,
                AdvanceObligationStepRequestPayload(r_intent.obligation_id, "task_cleanup", None, None),
            )
            port.queue_event(dup_req, effect=EffectStatus.COMMITTED, payload=blk_pl)
            dispatch._inflight[dup_req.request_id] = type("_M", (), {"req": dup_req, "ack_key": None})()  # type: ignore[assignment, attr-defined]

            reactor.run_once(now_mono=2.0, now_wall=1_766_365_202.0)
            assert len(st.pending_local_cleanups) == 1
            assert LOCAL_CLEANUP_DEFERRAL_SECONDS == 5.0
            assert dispatch.is_obligation_deferred(r_intent.obligation_id, binding_key=bk1, now_mono=6.9)
            assert not dispatch.is_obligation_deferred(r_intent.obligation_id, binding_key=bk1, now_mono=7.1)

            # Suppress generic #11 spin while deferred.
            e1 = st.bindings[bk1]
            e1.snapshot_instance_id = st.instance_id
            e1.scope_vector_digest = _DIG_1
            reactor._working_set.mark_lane_state(  # noqa: SLF001
                b1.project_id, QuiescenceLane.SCHEDULER, "quiescent", scope_vector_digest=_DIG_1, now_mono=2.0
            )
            dispatch._rhealth[bk1] = RegistrationRenewalHealth(bk1, status="renewed", last_renewed_mono=2.0)  # noqa: SLF001
            reactor.run_once(now_mono=3.0, now_wall=1_766_365_203.0)
            assert not any(
                r.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP and r.payload.obligation_id is None
                for r, _ in port.submitted
            )

            # Advance until CLEANUP_RECEIPT_ISSUED commits and evidence/ (including progress.json) is deleted.
            now_t = 3.0
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline:
                cur = ledger.get_responsibility(acq)
                if cur is not None and cur.state.value == "CLEANUP_RECEIPT_ISSUED" and not ev_dir.exists():
                    break
                now_t += 5.1
                reactor.run_once(now_mono=now_t, now_wall=1_766_365_200.0 + now_t)
                time.sleep(0.02)
            assert committed_receipt_writes == 1
            assert len(seen_receipt_ids) == 1
            cur_rcpt = ledger.get_responsibility(acq)
            assert cur_rcpt is not None and cur_rcpt.state.value == "CLEANUP_RECEIPT_ISSUED"
            assert cur_rcpt.cleanup_receipt is not None
            assert len(cur_rcpt.cleanup_receipt.digest().value) == 64
            assert not ev_dir.exists()

            # Next tick emits pinned #11 request with 6-field wire ack; responsibility MUST stay alive pre-COMMITTED.
            now_t += 5.1
            reactor.run_once(now_mono=now_t, now_wall=1_766_365_200.0 + now_t)
            ack_reqs = [
                r
                for r, _ in port.submitted
                if r.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP and r.payload.completed_local_cleanup_acks
            ]
            assert len(ack_reqs) == 1
            wire_pl = ack_reqs[0].payload
            assert wire_pl.obligation_id == r_intent.obligation_id
            assert wire_pl.obligation_kind == "task_cleanup"
            assert len(wire_pl.completed_local_cleanup_acks) == 1
            assert len(fields(wire_pl.completed_local_cleanup_acks[0])) == 6
            assert ledger.get_responsibility(acq) is not None

            # Negative #11 ack (EffectStatus.UNKNOWN): MUST NOT retire, MUST keep CLEANUP_RECEIPT_ISSUED & pending!
            port.queue_event(ack_reqs[0], effect=EffectStatus.UNKNOWN, payload=None)
            now_t += 0.5
            reactor.run_once(now_mono=now_t, now_wall=1_766_365_200.0 + now_t)
            still_rcpt = ledger.get_responsibility(acq)
            assert still_rcpt is not None and still_rcpt.state.value == "CLEANUP_RECEIPT_ISSUED"
            assert len(st.pending_local_cleanups) == 1

            # Wait past deferral -> retry #11 ack emitted (still exactly 1 receipt write!).
            now_t += 5.5
            reactor.run_once(now_mono=now_t, now_wall=1_766_365_200.0 + now_t)
            ack_reqs = [
                r
                for r, _ in port.submitted
                if r.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP and r.payload.completed_local_cleanup_acks
            ]
            assert len(ack_reqs) == 2
            assert committed_receipt_writes == 1
            assert len(seen_receipt_ids) == 1
            wire_pl = ack_reqs[-1].payload

            # Exact pinned 10 <-> 6 mapping into REAL ProjectStore.record_cleanup_ack via ObligationRunner!
            expanded = extract_pinned_cleanup_ack_evidence(wire_pl, expected_intent=iso_intent)
            assert len(fields(expanded)) == 10
            runner_ack = proj_runner.LocalCleanupAckEvidence.from_wire_fields(
                obligation_id=expanded.obligation_id,
                task_id=expanded.task_id,
                cleanup_revision=expanded.cleanup_revision,
                machine_name=expanded.machine_name,
                proof_kind=expanded.proof_kind,
                receipt_id=expanded.receipt_id,
                receipt_digest=expanded.receipt_digest,
                cleaned_acquisition_ids=expanded.cleaned_acquisition_ids,
                verified_attempt_ids=expanded.verified_attempt_ids,
                completed_at=expanded.completed_at,
                expected_attempt_ids=r_intent.expected_attempt_ids,
            )
            # Fail-closed check: unpinned payload or cardinality != 1 rejected.
            with pytest.raises(ValidationError):
                extract_pinned_cleanup_ack_evidence(replace(wire_pl, obligation_id=None), expected_intent=iso_intent)
            with pytest.raises(ValidationError):
                extract_pinned_cleanup_ack_evidence(
                    replace(wire_pl, completed_local_cleanup_acks=()), expected_intent=iso_intent
                )
            # Sync DependencyIndex shards so finalization proves zero live dependents and writes tombstone.
            dep_index = proj_deps.DependencyIndex(
                store.layout,
                project_id=ProjectId("proj-c2-001"),
                storage=durable,
                locks=store.locks,
                project_store=store,
            )
            graph = store.reader.read_dependency_graph(ensure_durable=True)
            dep_scope = kernel.ScopeKey("dep:graph")
            cur_dep = store.reader.read_scope_fence(dep_scope, ensure_durable=True)
            dep_exp = ExpectedRevision(Revision(0 if cur_dep is None else cur_dep.rev.value))
            dep_cov = (0 if cur_dep is None else cur_dep.rev.value) + 1
            dep_clear = () if cur_dep is None else tuple(it.tx_id for it in cur_dep.pending.values())
            with (
                store.locks.shared(store.locks.schema_key(), create=False),
                store.locks.exclusive(store.locks.scope_key(dep_scope)),
            ):
                store.commit_scope_rebuild(
                    project.CommitScopeRebuildRequest(
                        scope_key=dep_scope,
                        expected_rev=dep_exp,
                        tx_id=TxId("tx-dep-c7-init"),
                        covered_rev=dep_cov,
                        domain_meta={"covered_graph_rev": graph.graph_rev},
                        clear_tx_ids=dep_clear,
                        updated_at=_T0,
                    ),
                    actor=_CLI_ACTOR,
                )
            for idx in range(project.DEPENDENCY_SHARD_COUNT):
                dep_index.rebuild_shard(f"{idx:02x}", actor=_CLI_ACTOR, updated_at=_T0)

            # Real ProjectStore.record_cleanup_ack via ObligationRunner (after 5 s local deferral window).
            obl_cur = store.reader.read_obligation_item(prepared.obligation_id, ensure_durable=True)
            assert obl_cur is not None
            ctx_t5 = replace(ctx, now_utc=lambda: _T0 + timedelta(seconds=5))
            rep_ack = eng.advance_step(
                ctx_t5,
                _budget(),
                actor=worker_actor,
                expected_key=obl_cur.key,
                local_cleanup_port=None,
                completed_local_acks=(runner_ack,),
            )
            assert rep_ack.wait_scope is WaitScope.NONE
            assert store.reader.read_task_tombstone(tid, ensure_durable=True) is not None

            # ONLY NOW deliver #11 COMMITTED on retry -> RetireResponsibility commits & clears pending_local_cleanups.
            port.queue_event(
                ack_reqs[-1],
                effect=EffectStatus.COMMITTED,
                payload=AdvanceObligationStepResponsePayload(
                    r_intent.obligation_id, ProgressScope.OBLIGATION_COMPLETE, WaitScope.NONE, None, False, False
                ),
            )
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline and (
                ledger.get_responsibility(acq) is not None or st.pending_local_cleanups
            ):
                now_t += 5.1
                reactor.run_once(now_mono=now_t, now_wall=1_766_365_200.0 + now_t)
                time.sleep(0.02)
            assert ledger.get_responsibility(acq) is None
            assert not st.pending_local_cleanups
            assert committed_receipt_writes == 1
            assert len(seen_receipt_ids) == 1
    finally:
        reactor.close()
        lane.stop(join_timeout_s=2.0)
        port.close()


def test_p0_c7_c2_post_receipt_crash_replay_recovers_digest_and_retires(tmp_path: Path) -> None:
    store, ctx, durable = _make_project_env(tmp_path)
    paths = MachinePaths.resolve(tmp_path / "runtime", allow_volatile_for_test=True)
    paths.ensure_layout()
    ident = MachineIdentity(paths).load_or_initialize(seed="p0-c2-c2", now_iso=_T0_STR)
    AgentLifecycleStore(paths).initialize_fresh(
        runtime_id=ident.runtime_id, registry_revision=Revision(0), now_iso=_T0_STR
    )

    tid = TaskId("000000000702")
    aid = AttemptId(tid, 1)
    acq = AcquisitionId("acq-c7-0702")
    _put_succeeded_task(store, durable, tid)
    prepared = store.prepare_task_cleanup(
        project.CleanupPrepareRequest(
            task_id=tid,
            participating_machines=(_MACH,),
            expected_attempt_ids_by_machine={_MACH.value: frozenset({aid})},
            due_at=_T0,
        ),
        actor=_CLI_ACTOR,
        updated_at=_T0,
    )
    b1 = _binding(ident.runtime_id, 1, tmp_path)
    bk1 = BindingKey(ident.runtime_id, b1.project_id, b1.binding_generation)
    iso_intent = LocalCleanupIntent(
        prepared.obligation_id,
        tid,
        prepared.final_task_rev,
        _MACH,
        (aid,),
        "task_terminal",
        f"tasks/{tid.value}/rev-{prepared.final_task_rev.value}",
        _DIG_1,
    )

    # Runtime #1: seed only up to SHARED_SETTLED + real evidence/ (progress.json + .tmp),
    # drive REAL AttemptSupervisor + LocalCommitLane to persist CLEANUP_RECEIPT_ISSUED & delete evidence/,
    # then CRASH (discard Runtime #1 including CapacityLedger!) BEFORE #11 ack is emitted!
    ledger1 = CapacityLedger(paths, runtime_id=ident.runtime_id, runtime_generation=1)
    ledger1.initialize_preemptible_lease_slot(runtime_generation=1, capabilities=_LOCAL_CAPS, blocking=True)
    ledger1.run_cold_start_census(blocking=True)
    _seed_responsibility(
        ledger1,
        b1,
        acq,
        tid,
        transitions=[
            MarkClaimCommitted(aid, 1, FencingToken(1), TxId(f"{1:032x}")),
            MarkLaunchAuthorized(LaunchId("launch-c7-2"), True),
            MarkLocalExited({"exit_code": 0}, ReasonRef("execution", "exited")),
            MarkSharedSettled("succeeded", "terminal_attempt", "ref-c2", _DIG_1),
        ],
    )
    ev_dir = paths.attempt_evidence_dir(b1.project_id, aid)
    _write_progress(ev_dir / "progress.json", {"protocol_version": 3, "local_seq": 9})
    (ev_dir / "progress.json.1.tmp").write_text("partial", encoding="utf-8")

    # Runtime #1 runs inside a REAL child Python subprocess, persists CLEANUP_RECEIPT_ISSUED
    # and deletes evidence/ BEFORE #11 ack leaves the process, then receives a hard SIGKILL!
    child_script = tmp_path / "c2_crash_child.py"
    child_script.write_text(
        f"import os, sys, time\n"
        f"sys.path.insert(0, {_REPO_SRC!r})\n"
        "from pathlib import Path\n"
        "from qqtools.plugins.qexp.agent.dispatch import DispatchCoordinator\n"
        "from qqtools.plugins.qexp.agent.local_lanes import LocalCommitLane\n"
        "from qqtools.plugins.qexp.agent.reactor import AgentReactor\n"
        "from qqtools.plugins.qexp.agent.state import BindingRuntimeState, ReactorState\n"
        "from qqtools.plugins.qexp.agent.sync_adapter import (\n"
        "    AgentExecutionSyncSink, AgentResponsibilitySink, BindingContext,\n"
        ")\n"
        "from qqtools.plugins.qexp.execution import AttemptSupervisor\n"
        "from qqtools.plugins.qexp.isolation import (\n"
        "    AdvanceObligationStepRequestPayload, AdvanceObligationStepResponsePayload,\n"
        "    BindingKey, LocalCleanupIntent, OperationKind, PoolHealthSnapshot, PortEvent, SubmitReceipt,\n"
        ")\n"
        "from qqtools.plugins.qexp.kernel import (\n"
        "    AcquisitionId, AttemptId, AuthorityStatus, BootId, Digest, EffectStatus, Epoch,\n"
        "    HostId, Incarnation, InstanceId, MachineName, OperationId, PrincipalCapabilities,\n"
        "    ProgressScope, ProjectId, Revision, RuntimeId, TaskId, WaitScope, WorkBudget, WorkBudgetPolicy,\n"
        ")\n"
        "from qqtools.plugins.qexp.machine import CapacityLedger, MachinePaths, ProjectBinding\n"
        "from qqtools.plugins.qexp.storage import DurableStore, LockHierarchy, os_env\n"
        "rt_root, shared_root, ob_id_s, tid_s, acq_s, rev_s, rid_s = sys.argv[1:8]\n"
        "caps = (PrincipalCapabilities.MUTATE_CAPACITY | PrincipalCapabilities.SPAWN_RUNNER |\n"
        "        PrincipalCapabilities.SEND_SIGNAL | PrincipalCapabilities.CLEANUP_RECEIPT |\n"
        "        PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP)\n"
        "paths = MachinePaths.resolve(Path(rt_root), allow_volatile_for_test=True)\n"
        "rid = RuntimeId(rid_s)\n"
        "mach = MachineName('node-p0-c2')\n"
        "pid_p = ProjectId('proj-c2-001')\n"
        "gen = Incarnation(f'{1:032x}')\n"
        "inst = InstanceId('1' * 32)\n"
        "b1 = ProjectBinding(pid_p, shared_root, mach, True, gen, rid, rt_root)\n"
        "bk1 = BindingKey(rid, pid_p, gen)\n"
        "tid = TaskId(tid_s)\n"
        "aid = AttemptId(tid, 1)\n"
        "acq = AcquisitionId(acq_s)\n"
        "ob_id = OperationId(ob_id_s)\n"
        "ev_dir = paths.attempt_evidence_dir(pid_p, aid)\n"
        "class _ChildPort:\n"
        "    current_epoch = Epoch(1)\n"
        "    def __init__(self):\n"
        "        self.submitted = []\n"
        "        self.events = []\n"
        "        self.ack_blocked = False\n"
        "    def poll_interests(self): return ()\n"
        "    def has_unfinished_work(self): return False\n"
        "    def in_flight_bindings(self): return frozenset()\n"
        "    def submit(self, req, *, gate_token=None):\n"
        "        if req.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP and req.payload.completed_local_cleanup_acks:\n"
        "            self.ack_blocked = True\n"
        "            raise RuntimeError('child_stop_before_ack')\n"
        "        self.submitted.append(req)\n"
        "        return SubmitReceipt(req.request_id, req.tx_id, req.operation_kind, req.binding_key, Epoch(1), 0, 0.0)\n"
        "    def poll(self, *, now_mono=None, max_events=64):\n"
        "        out = tuple(self.events[:max_events]); del self.events[:max_events]; return out\n"
        "    def health_snapshot(self, *, now_mono=None):\n"
        "        return PoolHealthSnapshot(2, Epoch(1), True, 'normal', 4, 2, 0, 4, 0, 0, 0, 0, 4, 'healthy', None, (), ())\n"
        "ledger = CapacityLedger(paths, runtime_id=rid, runtime_generation=1)\n"
        "ledger.initialize_preemptible_lease_slot(runtime_generation=1, capabilities=caps, blocking=True)\n"
        "ledger.run_cold_start_census(blocking=True)\n"
        "scope = os_env.current_process_scope(); obs = os_env.observe_process_identity(os.getpid())\n"
        "st = ReactorState(runtime_id=rid, instance_id=inst, startup_sequence=2,\n"
        "                  host_id=HostId(scope.host_id), boot_id=BootId(scope.boot_id),\n"
        "                  pid=os.getpid(), start_ticks=obs.stat.start_time_ticks,\n"
        "                  executor_epoch=Epoch(1), registry_revision=Revision(1),\n"
        "                  local_wake_turn=1, cold_census_complete=True)\n"
        "entry = BindingRuntimeState(b1, validated_registry_rev=Revision(1), local_wake_turn=1)\n"
        "st.bindings[entry.binding_key] = entry\n"
        "port = _ChildPort()\n"
        "lane = LocalCommitLane(ledger)\n"
        "sync = AgentExecutionSyncSink(port, binding_resolver=lambda _p: BindingContext(bk1, shared_root, Revision(1)))\n"
        "resp = AgentResponsibilitySink(ledger, lane, owner_instance_id=inst, executor_epoch=Epoch(1), registry_revision=Revision(1))\n"
        "sup = AttemptSupervisor(machine_root=paths.root, instance_id=inst, capabilities=caps,\n"
        "                        responsibilities=resp, sync_sink=sync, locks=LockHierarchy(), storage=DurableStore())\n"
        "sup.cold_start_census(WorkBudget(WorkBudgetPolicy(items_limit=64, operations_limit=256, soft_deadline_ms=5000), clock_ns=time.monotonic_ns))\n"
        "disp = DispatchCoordinator(st, port, lane, ledger=ledger, supervisor=sup, machine_name=mach)\n"
        "orig_rt = disp.run_tick\n"
        "disp.run_tick = lambda **kw: orig_rt(**{**kw, 'enable_renewals': False, 'enable_snapshots': False})\n"
        "rx = AgentReactor(st, port, lane, disp, supervisor=sup, execution_sync_sink=sync, responsibility_sink=resp)\n"
        "intent = LocalCleanupIntent(ob_id, tid, Revision(int(rev_s)), mach, (aid,), 'task_terminal', f'tasks/{tid_s}/rev-{rev_s}', Digest('a' * 64))\n"
        "disp.queue_port_request(disp._mk_req(bk1, OperationKind.ADVANCE_OBLIGATION_STEP, AdvanceObligationStepRequestPayload(ob_id, 'task_cleanup', None, None)))\n"
        "rx.run_once(now_mono=1.0, now_wall=1766365201.0)\n"
        "sent = next(r for r in port.submitted if r.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP)\n"
        "port.events.append(PortEvent(sent.request_id, sent.tx_id, sent.operation_kind, sent.binding_key, Epoch(1),\n"
        "                             sent.registry_revision, AuthorityStatus.CURRENT, EffectStatus.COMMITTED, None,\n"
        "                             AdvanceObligationStepResponsePayload(ob_id, ProgressScope.LOCAL, WaitScope.LOCAL_BLOCKER, None, True, True, intent),\n"
        "                             0, 1.0))\n"
        "now_r = 2.0\n"
        "dl = time.monotonic() + 20.0\n"
        "while time.monotonic() < dl:\n"
        "    rx.run_once(now_mono=now_r, now_wall=1766365200.0 + now_r)\n"
        "    cur = ledger.get_responsibility(acq)\n"
        "    if cur is not None and cur.state.value == 'CLEANUP_RECEIPT_ISSUED' and not ev_dir.exists():\n"
        "        break\n"
        "    if port.ack_blocked:\n"
        "        break\n"
        "    now_r += 5.1\n"
        "    time.sleep(0.02)\n"
        "cur = ledger.get_responsibility(acq)\n"
        "assert cur is not None and cur.state.value == 'CLEANUP_RECEIPT_ISSUED' and cur.cleanup_receipt is not None\n"
        "assert not ev_dir.exists()\n"
        "print(f'READY|{cur.cleanup_receipt.receipt_id}|{cur.cleanup_receipt.digest().value}', flush=True)\n"
        "time.sleep(120)\n",
        encoding="utf-8",
    )
    child = subprocess.Popen(
        [
            sys.executable,
            str(child_script),
            str(paths.root),
            b1.shared_root,
            prepared.obligation_id.value,
            tid.value,
            acq.value,
            str(prepared.final_task_rev.value),
            ident.runtime_id.value,
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=False,
        start_new_session=True,
    )
    try:
        assert child.stdout is not None
        ready_line = _readline_with_timeout(child.stdout, timeout_s=20.0)
        if not ready_line.startswith("READY|"):
            child.kill()
            child.wait(timeout=5.0)
            err_out = child.stderr.read().decode("utf-8", errors="replace") if child.stderr is not None else ""
            raise AssertionError(f"Crash child failed: line={ready_line!r}, stderr={err_out}")
        _, expected_receipt_id, expected_digest_hex = ready_line.split("|", 2)
        expected_digest = Digest(expected_digest_hex)
        # Hard SIGKILL with ZERO orderly close()/stop()!
        child.kill()
        child.wait(timeout=5.0)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5.0)
        for pipe in (child.stdout, child.stderr):
            if pipe is not None:
                pipe.close()

    # Runtime #2: BRAND-NEW CapacityLedger running cold-start census from disk!
    ledger2 = CapacityLedger(paths, runtime_id=ident.runtime_id, runtime_generation=1)
    ledger2.initialize_preemptible_lease_slot(runtime_generation=1, capabilities=_LOCAL_CAPS, blocking=True)
    ledger2.run_cold_start_census(blocking=True)
    recovered_rec = ledger2.get_responsibility(acq)
    assert recovered_rec is not None and recovered_rec.state.value == "CLEANUP_RECEIPT_ISSUED"
    assert recovered_rec.cleanup_receipt is not None
    assert recovered_rec.cleanup_receipt.receipt_id == expected_receipt_id
    assert recovered_rec.cleanup_receipt.digest() == expected_digest
    assert not ev_dir.exists()

    st = _make_state(ident.runtime_id, [b1], startup_sequence=3, instance_id=_INST_2)
    port = _FakePort()
    lane = LocalCommitLane(ledger2)
    sync_sink = AgentExecutionSyncSink(
        port, binding_resolver=lambda _p: BindingContext(bk1, b1.shared_root, Revision(1))
    )
    resp_sink = AgentResponsibilitySink(
        ledger2, lane, owner_instance_id=_INST_2, executor_epoch=Epoch(1), registry_revision=Revision(1)
    )
    sup = AttemptSupervisor(
        machine_root=paths.root,
        instance_id=_INST_2,
        capabilities=_LOCAL_CAPS,
        responsibilities=resp_sink,
        sync_sink=sync_sink,
        locks=LockHierarchy(),
        storage=DurableStore(),
    )
    sup.cold_start_census(_budget())
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger2, supervisor=sup, machine_name=_MACH)
    orig_rt = dispatch.run_tick
    dispatch.run_tick = lambda **kw: orig_rt(**{**kw, "enable_renewals": False, "enable_snapshots": False})  # type: ignore[method-assign]
    reactor = AgentReactor(
        st, port, lane, dispatch, supervisor=sup, execution_sync_sink=sync_sink, responsibility_sink=resp_sink
    )
    try:
        ob_req = dispatch._mk_req(  # noqa: SLF001
            bk1,
            OperationKind.ADVANCE_OBLIGATION_STEP,
            AdvanceObligationStepRequestPayload(prepared.obligation_id, "task_cleanup", None, None),
        )
        dispatch.queue_port_request(ob_req)
        reactor.run_once(now_mono=1.0, now_wall=1_766_365_201.0)
        sent = next(r for r, _ in port.submitted if r.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP)
        port.queue_event(
            sent,
            effect=EffectStatus.COMMITTED,
            payload=AdvanceObligationStepResponsePayload(
                prepared.obligation_id, ProgressScope.LOCAL, WaitScope.LOCAL_BLOCKER, None, True, True, iso_intent
            ),
        )
        now_t = 2.0
        deadline = time.monotonic() + 20.0
        ack_reqs: list[PortRequest[Any]] = []
        while time.monotonic() < deadline and not ack_reqs:
            reactor.run_once(now_mono=now_t, now_wall=1_766_365_200.0 + now_t)
            ack_reqs = [
                r
                for r, _ in port.submitted
                if r.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP and r.payload.completed_local_cleanup_acks
            ]
            now_t += 5.1
            time.sleep(0.02)
        assert len(ack_reqs) == 1
        wire_ack = ack_reqs[0].payload.completed_local_cleanup_acks[0]
        assert wire_ack.receipt_id == expected_receipt_id
        assert wire_ack.receipt_digest == expected_digest

        # Idempotent double replay into real ProjectStore.record_cleanup_ack!
        expanded = extract_pinned_cleanup_ack_evidence(ack_reqs[0].payload, expected_intent=iso_intent)
        runner_ack = proj_runner.LocalCleanupAckEvidence.from_wire_fields(
            obligation_id=expanded.obligation_id,
            task_id=expanded.task_id,
            cleanup_revision=expanded.cleanup_revision,
            machine_name=expanded.machine_name,
            proof_kind=expanded.proof_kind,
            receipt_id=expanded.receipt_id,
            receipt_digest=expanded.receipt_digest,
            cleaned_acquisition_ids=expanded.cleaned_acquisition_ids,
            verified_attempt_ids=expanded.verified_attempt_ids,
            completed_at=expanded.completed_at,
            expected_attempt_ids=(aid,),
        )
        ack_req_obj = runner_ack.to_cleanup_ack_request(expected_attempt_ids=(aid,))
        worker_actor = kernel.VerifiedActor(
            principal=PrincipalKind.LIVE_AGENT,
            machine_name=_MACH,
            capabilities=kernel.effective_capabilities(PrincipalKind.LIVE_AGENT),
            runtime_id=RuntimeId("a" * 64),
            executor_epoch=Epoch(1),
            registration_generation=_gen(1),
        )
        o1 = store.record_cleanup_ack(ack_req_obj, actor=worker_actor)
        o2 = store.record_cleanup_ack(ack_req_obj, actor=worker_actor)
        assert o1.status == "recorded" and o2.status in ("recorded", "already_recorded")
        assert ledger2.get_responsibility(acq) is not None  # still not retired pre-COMMITTED!

        port.queue_event(
            ack_reqs[0],
            effect=EffectStatus.COMMITTED,
            payload=AdvanceObligationStepResponsePayload(
                prepared.obligation_id, ProgressScope.OBLIGATION_COMPLETE, WaitScope.NONE, None, False, False
            ),
        )
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and (
            ledger2.get_responsibility(acq) is not None or st.pending_local_cleanups
        ):
            now_t += 5.1
            reactor.run_once(now_mono=now_t, now_wall=1_766_365_200.0 + now_t)
            time.sleep(0.02)
        assert ledger2.get_responsibility(acq) is None and not st.pending_local_cleanups
        assert ctx.project_id == ProjectId("proj-c2-001")
    finally:
        reactor.close()
        lane.stop(join_timeout_s=2.0)
        port.close()


def test_p0_c7_c3_historical_absence_attestation_and_orphan_fail_closed(tmp_path: Path) -> None:
    paths = MachinePaths.resolve(tmp_path / "rt", allow_volatile_for_test=True)
    paths.ensure_layout()
    ident = MachineIdentity(paths).load_or_initialize(seed="p0-c2-c3", now_iso=_T0_STR)
    b1 = _binding(ident.runtime_id, 1, tmp_path)
    tid = TaskId("000000000703")
    aid = AttemptId(tid, 1)

    class _OrderedLockSpy(LockHierarchy):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[tuple[str, int, bool]] = []
            self.edges: list[tuple[tuple[str, int], tuple[str, int]]] = []

        def _rec(self, key: LockKey, blocking: bool) -> None:
            self.calls.append((key.domain, key.rank, blocking))
            held = self.held_locks()
            if held:
                self.edges.append(((held[-1][0].domain, held[-1][0].rank), (key.domain, key.rank)))

        def exclusive(self, key: LockKey, *, blocking: bool = True, create: bool = False):  # type: ignore[override]
            self._rec(key, blocking)
            return super().exclusive(key, blocking=blocking, create=create)

        def shared(self, key: LockKey, *, blocking: bool = True, create: bool = False):  # type: ignore[override]
            self._rec(key, blocking)
            return super().shared(key, blocking=blocking, create=create)

    spy = _OrderedLockSpy()
    # cold_census_complete=False MUST refuse attestation!
    refused = verify_attempt_evidence_absent_and_attest(
        paths.root,
        runtime_id=ident.runtime_id,
        binding_generation=b1.binding_generation,
        project_id=b1.project_id,
        task_id=tid,
        expected_attempt_ids=(aid,),
        cold_census_complete=False,
        receipt_id="rcpt-hist-1",
        locks=spy,
        storage=DurableStore(),
    )
    assert isinstance(refused, BlockedOrphanEvidence)

    # cold_census_complete=True + empty evidence -> 50(NB) -> 60(NB) issues 64-hex verified_no_local_residue.
    attested = verify_attempt_evidence_absent_and_attest(
        paths.root,
        runtime_id=ident.runtime_id,
        binding_generation=b1.binding_generation,
        project_id=b1.project_id,
        task_id=tid,
        expected_attempt_ids=(aid,),
        cold_census_complete=True,
        receipt_id="rcpt-hist-1",
        locks=spy,
        storage=DurableStore(),
    )
    assert isinstance(attested, LocalAbsenceAttestation)
    assert attested.proof_kind == "verified_no_local_residue"
    assert len(attested.receipt_digest.value) == 64
    assert ("local", 50, False) in spy.calls
    assert ("local", 60, False) in spy.calls
    assert spy.calls.index(("local", 50, False)) < spy.calls.index(("local", 60, False))
    assert (("local", 50), ("local", 60)) in spy.edges
    assert all(rank != 40 for _domain, rank, _blk in spy.calls)
    assert all(blk is False for _domain, _rank, blk in spy.calls)

    # Plant orphan evidence -> Fail-Closed BlockedOrphanEvidence!
    orphan_dir = paths.attempt_evidence_dir(b1.project_id, aid)
    orphan_dir.mkdir(parents=True, exist_ok=True)
    (orphan_dir / "orphan.txt").write_text("residue", encoding="utf-8")
    blocked = verify_attempt_evidence_absent_and_attest(
        paths.root,
        runtime_id=ident.runtime_id,
        binding_generation=b1.binding_generation,
        project_id=b1.project_id,
        task_id=tid,
        expected_attempt_ids=(aid,),
        cold_census_complete=True,
        receipt_id="rcpt-hist-2",
        locks=spy,
        storage=DurableStore(),
    )
    assert isinstance(blocked, BlockedOrphanEvidence)
    assert blocked.attempt_ids == (aid,)

    # none_present MUST be rejected by domain DTO.
    with pytest.raises(ValidationError):
        proj_runner.LocalCleanupAckEvidence.from_wire_fields(
            obligation_id=OperationId("ob-x"),
            task_id=tid,
            cleanup_revision=Revision(1),
            machine_name=_MACH,
            proof_kind="none_present",
            receipt_id="r",
            receipt_digest=_DIG_1,
            cleaned_acquisition_ids=(),
            verified_attempt_ids=(aid,),
            completed_at=_T0_STR,
        )


def test_p0_c7_c5_on_demand_exit_coupled_to_pending_cleanup_and_tail(tmp_path: Path) -> None:
    paths = MachinePaths.resolve(tmp_path / "rt", allow_volatile_for_test=True)
    paths.ensure_layout()
    ident = MachineIdentity(paths).load_or_initialize(seed="p0-c2-c5", now_iso=_T0_STR)
    AgentLifecycleStore(paths).initialize_fresh(
        runtime_id=ident.runtime_id, registry_revision=Revision(0), now_iso=_T0_STR
    )
    ledger = CapacityLedger(paths, runtime_id=ident.runtime_id, runtime_generation=1)
    ledger.initialize_preemptible_lease_slot(runtime_generation=1, capabilities=_LOCAL_CAPS, blocking=True)
    ledger.run_cold_start_census(blocking=True)
    b1 = _binding(ident.runtime_id, 1, tmp_path)
    bk1 = BindingKey(ident.runtime_id, b1.project_id, b1.binding_generation)
    st = _make_state(ident.runtime_id, [], agent_mode="on_demand", loop_interval_s=5.0, census=True)
    port = _FakePort()
    lane = LocalCommitLane(ledger)
    ws = WorkingSetManager(state=st)
    dispatch = DispatchCoordinator(st, port, lane, ledger=ledger, machine_name=_MACH)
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
        on_idle_exit=lambda _p: True,
    )
    try:
        _complete_normal_quiescence(reactor, port, b1, start_t=10.0)
        tid = TaskId("000000000705")
        intent = LocalCleanupIntent(
            OperationId("ob-c5"), tid, Revision(1), _MACH, (AttemptId(tid, 1),), "terminal_attempt", "ref", _DIG_1
        )
        dispatch._dedup_cleanup(bk1, intent, 11.0)  # noqa: SLF001
        blocked = reactor.run_once(now_mono=12.0, now_wall=1_766_365_212.0)
        assert blocked.idle_exit_proof is not None and blocked.idle_exit_proof.can_exit is False
        assert "pending_local_cleanups" in blocked.idle_exit_proof.blocking_reasons
        assert blocked.idle_exit_committed is False

        # Clear pending_local_cleanups but leave tail unconfirmed -> still blocked!
        st.pending_local_cleanups.clear()
        st.bindings[bk1].outbox_tail_confirmed = False
        still = reactor.run_once(now_mono=12.5, now_wall=1_766_365_212.5)
        assert still.idle_exit_proof is not None and still.idle_exit_proof.can_exit is False

        # Confirm (more=False, idle_blocking=False) -> now exits after stability window.
        adv_req = dispatch._mk_req(  # noqa: SLF001
            bk1,
            OperationKind.ADVANCE_OBLIGATION_STEP,
            AdvanceObligationStepRequestPayload(None, None, None, None),
        )
        port.queue_event(
            adv_req,
            effect=EffectStatus.COMMITTED,
            payload=AdvanceObligationStepResponsePayload(None, ProgressScope.LOCAL, WaitScope.NONE, None, False, False),
        )
        ready = reactor.run_once(now_mono=13.0, now_wall=1_766_365_213.0)
        assert ready.idle_exit_proof is not None and ready.idle_exit_proof.can_exit is True
    finally:
        reactor.close()
        launcher.close()
        lane.stop(join_timeout_s=2.0)
        port.close()


# ===========================================================================
# P0-C8: progress_mailbox P1-P6 (AD-03)
# ===========================================================================


def test_p0_c8_p1_p2_p3_p4_p5_end_to_end_mailbox_and_dispatch(tmp_path: Path) -> None:
    paths = MachinePaths.resolve(tmp_path / "rt", allow_volatile_for_test=True)
    paths.ensure_layout()
    ident = MachineIdentity(paths).load_or_initialize(seed="p0-c2-c8", now_iso=_T0_STR)
    lifecycle = AgentLifecycleStore(paths)
    lifecycle.initialize_fresh(runtime_id=ident.runtime_id, registry_revision=Revision(0), now_iso=_T0_STR)
    host_id, boot_id, _pns, pid, ticks = _self_identity()
    s1 = lifecycle.enter_starting(
        runtime_id=ident.runtime_id,
        owner=LifecycleOwner(_INST_1, boot_id, pid, ticks),
        registry_revision=Revision(0),
        now_iso=_T0_STR,
    )
    assert isinstance(s1, LifecycleHandoffRecord) and s1.startup_sequence == 2
    ledger = CapacityLedger(paths, runtime_id=ident.runtime_id, runtime_generation=1)
    ledger.initialize_preemptible_lease_slot(runtime_generation=1, capabilities=_LOCAL_CAPS, blocking=True)
    ledger.run_cold_start_census(blocking=True)

    b1 = _binding(ident.runtime_id, 1, tmp_path)
    st = _make_state(ident.runtime_id, [b1], startup_sequence=s1.startup_sequence)
    port = _FakePort()
    lane = LocalCommitLane(ledger)
    faults = FaultStore()
    reader = ProgressMailboxReader(
        paths, startup_sequence=s1.startup_sequence, fault_store=faults, clock=lambda: _T0_STR
    )
    coord = DispatchCoordinator(
        st, port, lane, ledger=ledger, progress_reader=reader, machine_name=_MACH, clock_utc_fn=lambda: _T0_STR
    )
    reactor = AgentReactor(
        st,
        port,
        lane,
        coord,
        fault_store=faults,
        supervisor=_EmptySupervisor(),  # type: ignore[arg-type]
    )
    try:
        # P1: Valid wire v3 mailbox (<= 8 KiB) dispatches #12 PublishProgress with LIVE_AGENT & exact progress_seq.
        assert PROGRESS_MAILBOX_SDK_MAX_BYTES == 8_192 and PROGRESS_MAILBOX_READ_MAX_BYTES == 8_192

        def _v3(local_seq: int, step: int = 1, message: str | None = None) -> dict[str, Any]:
            return {
                "protocol_version": 3,
                "update_id": f"u-{local_seq}",
                "local_seq": local_seq,
                "activity": {"stage": "train", "current": step, "total": 10, "unit": "step", "message": message},
                "overall": {"current": step, "total": 10, "unit": "step", "label": None},
                "metrics": {},
                "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
            }

        t1 = TaskId("000000000801")
        a1 = AttemptId(t1, 1)
        mb1 = paths.attempt_evidence_dir(b1.project_id, a1) / "progress.json"
        _write_progress(mb1, _v3(50, step=5))
        ref1 = LiveAttemptRef(b1.project_id, t1, a1, FencingToken(1))
        coord.run_tick(now_mono=1.0, live_attempts=(ref1,), enable_renewals=False, enable_snapshots=False)
        p_reqs = [r for r, _ in port.submitted if r.operation_kind is OperationKind.PUBLISH_PROGRESS]
        assert len(p_reqs) == 1
        assert p_reqs[0].delegator_principal is PrincipalKind.LIVE_AGENT
        assert isinstance(p_reqs[0].payload, PublishProgressRequestPayload)
        assert p_reqs[0].payload.progress_seq == s1.startup_sequence * PROGRESS_SEQ_STRIDE + 50
        port.in_flight.clear()

        # P2: Real AgentLifecycleStore restart advances startup_sequence 2 -> 3; reset local_seq=0 stays strictly higher!
        s2 = lifecycle.enter_starting(
            runtime_id=ident.runtime_id,
            owner=LifecycleOwner(_INST_2, boot_id, pid, ticks),
            registry_revision=Revision(0),
            now_iso=_T0_STR,
        )
        assert isinstance(s2, LifecycleHandoffRecord) and s2.startup_sequence == 3
        reader2 = ProgressMailboxReader(paths, startup_sequence=s2.startup_sequence, fault_store=faults)
        _write_progress(mb1, _v3(0, step=0))
        restarted = reader2.poll_batch((ref1,))
        assert len(restarted) == 1
        assert restarted[0].progress_seq == s2.startup_sequence * PROGRESS_SEQ_STRIDE
        assert restarted[0].progress_seq > p_reqs[0].payload.progress_seq

        # P3: 9 live attempts -> spy on actual read_bytes_limited calls to prove <= 4 reads per poll_batch!
        refs9: list[LiveAttemptRef] = []
        for idx in range(9):
            ti = TaskId(f"0000000081{idx:02d}")
            ai = AttemptId(ti, 1)
            _write_progress(
                paths.attempt_evidence_dir(b1.project_id, ai) / "progress.json",
                _v3(idx + 1),
            )
            refs9.append(LiveAttemptRef(b1.project_id, ti, ai, FencingToken(idx + 1)))
        rr = ProgressMailboxReader(paths, startup_sequence=2)
        read_counts: list[int] = []
        orig_read_limited = rr._store.read_bytes_limited  # noqa: SLF001

        def _counting_read(*a: Any, **kw: Any) -> bytes:
            read_counts[-1] += 1
            return orig_read_limited(*a, **kw)

        with patch.object(rr._store, "read_bytes_limited", side_effect=_counting_read):  # noqa: SLF001
            read_counts.append(0)
            b_a = rr.poll_batch(refs9, limit=4)
            read_counts.append(0)
            b_b = rr.poll_batch(refs9, limit=4)
            read_counts.append(0)
            b_c = rr.poll_batch(refs9, limit=4)
        # Third wraparound batch reads 4 files (1 new + 3 already-seen deduped), every call strictly <= 4 reads!
        assert all(1 <= count <= PROGRESS_BATCH_LIMIT for count in read_counts)
        assert (len(b_a), len(b_b), len(b_c)) == (4, 4, 1)
        assert PROGRESS_BATCH_LIMIT == 4
        assert {s.attempt_id.value for s in (*b_a, *b_b, *b_c)} == {r.attempt_id.value for r in refs9}

        # P4 + P5 driven through REAL AgentReactor + DispatchCoordinator + FaultStore!
        bad_defs = []
        for idx in range(4):
            ti = TaskId(f"0000000082{idx:02d}")
            ai = AttemptId(ti, 1)
            bad_defs.append(LiveAttemptRef(b1.project_id, ti, ai, FencingToken(10 + idx)))
        # 0: symlink (O_NOFOLLOW)
        real_target = tmp_path / "sym-target.json"
        _write_progress(real_target, _v3(1))
        sym_path = paths.attempt_evidence_dir(b1.project_id, bad_defs[0].attempt_id) / "progress.json"
        sym_path.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(real_target, sym_path)
        # 1: semantically VALID wire v3 JSON made > 16 KiB via valid long string field
        short_valid_mb = paths.attempt_evidence_dir(b1.project_id, bad_defs[1].attempt_id) / "progress.json"
        _write_progress(short_valid_mb, _v3(2, message="ok"))
        ctl_reader = ProgressMailboxReader(paths, startup_sequence=2)
        assert len(ctl_reader.poll_batch((bad_defs[1],), limit=4)) == 1
        oversized_valid = {"protocol_version": 3, "local_seq": 3, "stage": "train", "message": "x" * 17_000}
        assert len(canonical_json_bytes(oversized_valid, record_type="progress_v3")) > PROGRESS_MAILBOX_READ_MAX_BYTES
        _write_progress(short_valid_mb, oversized_valid)
        # 2: corrupt JSON
        bad_path = paths.attempt_evidence_dir(b1.project_id, bad_defs[2].attempt_id) / "progress.json"
        _write_progress(bad_path, b"{not-json")
        # 3: unreadable (directory triggers InvalidFileTypeError / EISDIR even under uid 0)
        unr_path = paths.attempt_evidence_dir(b1.project_id, bad_defs[3].attempt_id) / "progress.json"
        unr_path.mkdir(parents=True, exist_ok=True)
        # Healthy attempt alongside malformed & overflow attempts.
        ok_t = TaskId("000000008299")
        ok_a = AttemptId(ok_t, 1)
        _write_progress(
            paths.attempt_evidence_dir(b1.project_id, ok_a) / "progress.json",
            _v3(7, message="healthy"),
        )
        ok_ref = LiveAttemptRef(b1.project_id, ok_t, ok_a, FencingToken(99))

        # P5 overflow mode A: local_seq >= PROGRESS_SEQ_STRIDE.
        max_startup = MAX_SIGNED_INT64 // PROGRESS_SEQ_STRIDE
        max_local = MAX_SIGNED_INT64 % PROGRESS_SEQ_STRIDE
        assert compute_progress_seq(max_startup, max_local) == MAX_SIGNED_INT64
        assert compute_progress_seq(max_startup + 1, 0) is None
        assert compute_progress_seq(1, PROGRESS_SEQ_STRIDE) is None

        ov_t = TaskId("000000008301")
        ov_a = AttemptId(ov_t, 1)
        ov_mb = paths.attempt_evidence_dir(b1.project_id, ov_a) / "progress.json"
        _write_progress(ov_mb, {"protocol_version": 3, "local_seq": PROGRESS_SEQ_STRIDE})
        ov_ref = LiveAttemptRef(b1.project_id, ov_t, ov_a, FencingToken(1))

        p4_faults = FaultStore()
        p4_reader = ProgressMailboxReader(paths, startup_sequence=2, fault_store=p4_faults, clock=lambda: _T0_STR)
        p4_st = _make_state(ident.runtime_id, [b1], startup_sequence=2)
        p4_port = _FakePort()
        p4_coord = DispatchCoordinator(
            p4_st,
            p4_port,
            lane,
            ledger=ledger,
            progress_reader=p4_reader,
            machine_name=_MACH,
            clock_utc_fn=lambda: _T0_STR,
        )
        p4_orig_rt = p4_coord.run_tick
        p4_coord.run_tick = lambda **kw: p4_orig_rt(**{**kw, "enable_renewals": False, "enable_snapshots": False})  # type: ignore[method-assign]
        mixed_refs = (*bad_defs, ov_ref, ok_ref)
        p4_reactor = AgentReactor(
            p4_st,
            p4_port,
            lane,
            p4_coord,
            fault_store=p4_faults,
            supervisor=_EmptySupervisor(),  # type: ignore[arg-type]
            live_attempts_loader=lambda: mixed_refs,
        )
        try:
            # 2 reactor ticks cover all 6 attempts (4 + 2) without crashing!
            for tick_idx in range(2):
                out_m = p4_reactor.run_once(now_mono=1.0 + tick_idx, now_wall=1_766_365_201.0 + tick_idx)
                assert out_m.errors == ()
                p4_port.in_flight.clear()
            for ref in bad_defs:
                assert ref.attempt_key in p4_reader.last_errors
            assert p4_reader.is_halted_overflow(b1.project_id, ov_a) is True
            assert any(
                rec.code == AgentReasonCode.PROGRESS_SEQ_OVERFLOW.value
                and rec.subject_key == f"{b1.project_id.value}:{ov_a.value}"
                for rec in p4_faults.active
            )
            p12_sent = [r for r, _ in p4_port.submitted if r.operation_kind is OperationKind.PUBLISH_PROGRESS]
            assert [r.payload.task_id for r in p12_sent] == [ok_t]
            # Re-writing a valid small local_seq on ov_ref remains permanently halted across subsequent reactor ticks!
            _write_progress(ov_mb, _v3(1))
            for tick_idx in range(2, 4):
                assert p4_reactor.run_once(now_mono=1.0 + tick_idx, now_wall=1_766_365_201.0 + tick_idx).errors == ()
                p4_port.in_flight.clear()
            assert [
                r.payload.task_id for r, _ in p4_port.submitted if r.operation_kind is OperationKind.PUBLISH_PROGRESS
            ] == [ok_t]

            # P4 PermissionError path explicitly isolated too.
            def _deny(*_a: Any, **_kw: Any) -> bytes:
                raise PermissionError("simulated_eacces")

            with patch.object(p4_reader._store, "read_bytes_limited", side_effect=_deny):  # noqa: SLF001
                assert p4_reader.poll_batch((ok_ref,), limit=4) == ()
            assert p4_reader.last_errors[ok_ref.attempt_key] == "PermissionError"
        finally:
            p4_reactor.close()
            p4_port.close()

        # P5 overflow mode B: dedicated high-startup_sequence AgentReactor (startup_sequence * 1e9 > MAX_SIGNED_INT64).
        ov2_t = TaskId("000000008302")
        ov2_a = AttemptId(ov2_t, 1)
        ov2_mb = paths.attempt_evidence_dir(b1.project_id, ov2_a) / "progress.json"
        _write_progress(ov2_mb, {"protocol_version": 3, "local_seq": 0})
        ov2_ref = LiveAttemptRef(b1.project_id, ov2_t, ov2_a, FencingToken(1))
        ov2_faults = FaultStore()
        ov2_reader = ProgressMailboxReader(
            paths, startup_sequence=max_startup + 1, fault_store=ov2_faults, clock=lambda: _T0_STR
        )
        ov2_st = _make_state(ident.runtime_id, [b1], startup_sequence=max_startup + 1)
        ov2_port = _FakePort()
        ov2_coord = DispatchCoordinator(
            ov2_st,
            ov2_port,
            lane,
            ledger=ledger,
            progress_reader=ov2_reader,
            machine_name=_MACH,
            clock_utc_fn=lambda: _T0_STR,
        )
        ov2_orig_rt = ov2_coord.run_tick
        ov2_coord.run_tick = lambda **kw: ov2_orig_rt(**{**kw, "enable_renewals": False, "enable_snapshots": False})  # type: ignore[method-assign]
        ov2_reactor = AgentReactor(
            ov2_st,
            ov2_port,
            lane,
            ov2_coord,
            fault_store=ov2_faults,
            supervisor=_EmptySupervisor(),  # type: ignore[arg-type]
            live_attempts_loader=lambda: (ov2_ref,),
        )
        try:
            assert ov2_reactor.run_once(now_mono=1.0, now_wall=1_766_365_201.0).errors == ()
            assert ov2_reader.is_halted_overflow(b1.project_id, ov2_a) is True
            assert any(
                rec.code == AgentReasonCode.PROGRESS_SEQ_OVERFLOW.value
                and rec.subject_key == f"{b1.project_id.value}:{ov2_a.value}"
                for rec in ov2_faults.active
            )
            assert not any(r.operation_kind is OperationKind.PUBLISH_PROGRESS for r, _ in ov2_port.submitted)
            # Subsequent tick stays permanently halted.
            assert ov2_reactor.run_once(now_mono=2.0, now_wall=1_766_365_202.0).errors == ()
            assert not any(r.operation_kind is OperationKind.PUBLISH_PROGRESS for r, _ in ov2_port.submitted)
        finally:
            ov2_reactor.close()
            ov2_port.close()
    finally:
        reactor.close()
        lane.stop(join_timeout_s=2.0)
        port.close()


def test_p0_c8_p6_python_isolated_module_and_lazy_import_probe() -> None:
    probe_mods = (
        f"import sys; sys.path.insert(0, {_REPO_SRC!r}); "
        "import qqtools.plugins.qexp.agent.progress_mailbox; "
        "mb_bad = [m for m in sys.modules if any("
        "m.startswith(f'qqtools.plugins.qexp.{p}') "
        "for p in ('app', 'isolation', 'execution', 'project', 'projections', 'machine'))]; "
        "assert not mb_bad, f'progress_mailbox loaded forbidden: {mb_bad}'; "
        "import qqtools.plugins.qexp.agent.daemon; "
        "import qqtools.plugins.qexp.agent.reactor; "
        "app_bad = [m for m in sys.modules if m == 'qqtools.plugins.qexp.app' "
        "or m.startswith('qqtools.plugins.qexp.app.')]; "
        "assert not app_bad, f'daemon/reactor loaded app: {app_bad}'"
    )
    res1 = subprocess.run([sys.executable, "-I", "-c", probe_mods], check=False, capture_output=True, text=True)
    assert res1.returncode == 0, f"stdout={res1.stdout}\nstderr={res1.stderr}"

    probe_lazy = (
        f"import sys; sys.path.insert(0, {_REPO_SRC!r}); "
        "from qqtools.plugins.qexp.agent import TelemetryReader; "
        "assert TelemetryReader is not None; "
        "bad = [m for m in sys.modules if any("
        "m == f'qqtools.plugins.qexp.{p}' or m.startswith(f'qqtools.plugins.qexp.{p}.') "
        "for p in ('agent.progress_mailbox', 'agent.idle_controller', 'agent.daemon', "
        "'agent.reactor', 'agent.dispatch', 'agent.sync_adapter', 'machine', 'isolation', 'execution'))]; "
        "assert not bad, f'TelemetryReader lazy import leaked: {bad}'"
    )
    res2 = subprocess.run([sys.executable, "-I", "-c", probe_lazy], check=False, capture_output=True, text=True)
    assert res2.returncode == 0, f"stdout={res2.stdout}\nstderr={res2.stderr}"
