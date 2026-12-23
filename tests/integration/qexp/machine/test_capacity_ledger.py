"""Integration tests for ``qexp_v2.machine.capacity`` (Narrow Waist #4 ``CapacityLedger``)."""

from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

import pytest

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
    LaunchId,
    MachineName,
    OperationId,
    PrincipalCapabilities,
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
from qqtools.plugins.qexp.machine import (
    AgentConfig,
    AgentLifecycleStore,
    BorrowGrant,
    BusyLockYield,
    CapacityLedger,
    CensusSnapshot,
    CensusSummary,
    CleanupReceipt,
    CpuLanePolicy,
    GateCasConflict,
    GateNotFound,
    HandoffFenceSnapshot,
    IdleInstanceId,
    IssueCleanupReceipt,
    LeaseOwnerIdentity,
    LocalAdmissionLockRank,
    LocalConfigLockRank,
    LocalRegistryLockRank,
    LocalResponsibilityRecord,
    LocalResponsibilityState,
    MachineConfigStore,
    MachineIdentity,
    MachinePaths,
    MachineReasonCode,
    MarkClaimCommitted,
    MarkClaimProvenNoEffect,
    MarkLaunchAuthorized,
    MarkLive,
    MarkLocalExited,
    MarkSharedSettled,
    MarkTerminating,
    MarkUnstartedClosed,
    OfferCasConflict,
    OfferReleased,
    PreemptibleActivated,
    PreemptibleActivateRejected,
    PreemptibleActivateRequest,
    PreemptibleGoLocalSnapshot,
    PreemptibleLease,
    PreemptibleLeaseSlot,
    PreemptiblePrepareCommitted,
    PreemptiblePrepareRejected,
    PreemptiblePrepareRequest,
    PreemptibleRetryReceipt,
    PreemptibleSendResult,
    PreemptibleStopRecord,
    PreemptibleTransitionCommitted,
    PreemptibleTransitionRejected,
    ProvisionalReserveRequest,
    RecordUnlinked,
    ReservationMatch,
    ReservedProvisional,
    ReserveRejected,
    ResponsibilityTransitionError,
    RetireResponsibility,
    SendGateCommitted,
    TransitionApplied,
    TransitionCasConflict,
    TransitionNotFound,
    WaitingForIdleExit,
    WritersQuiescentProof,
    detect_legacy_idle_markers,
    evaluate_preemptible_go,
    preemptible_lease_bootstrap_marker_path,
    resolve_preemptible_gpu_ids,
)
from qqtools.plugins.qexp.machine import capacity as capacity_mod
from qqtools.plugins.qexp.storage import (
    LockKey,
    LockMode,
    atomic_replace_json,
    canonical_json_digest,
    observe_lock_contention,
    os_env,
    read_json_limited,
    read_only_guard,
)
from qqtools.plugins.qexp.storage import store as storage_store

NOW = "2026-12-21T00:00:00Z"
RUNTIME_ID = RuntimeId("a" * 64)
HOST_ID = HostId("host-test-01")
BOOT_ID = BootId("550e8400-e29b-41d4-a716-446655440000")
AGENT_INST = InstanceId("1" * 32)
IDLE_INST = IdleInstanceId("idle-001")
GEN_1 = Incarnation("gen-1")
PROJ_A = ProjectId("proj-a")
PROJ_B = ProjectId("proj-b")
TASK_1 = TaskId("0123456789ab")
TASK_2 = TaskId("abcdefghjkm0")
ATT_1 = AttemptId(TASK_1, 1)
NODE_A = MachineName("node-a")
SHARED_A = Path("/mnt/shared/proj-a/.qexp")
SHARED_B = Path("/mnt/shared/proj-b/.qexp")
TX_1 = TxId("tx-001")
REQ_1 = RequestId("req-001")
EPOCH_1 = Epoch(1)
LAUNCH_1 = LaunchId("launch-001")
OP_1 = OperationId("op-001")
DIGEST_1 = Digest("d" * 64)
DIGEST_2 = Digest("e" * 64)

LIVE_AGENT_CAP = (
    PrincipalCapabilities.MUTATE_CAPACITY
    | PrincipalCapabilities.SEND_SIGNAL
    | PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
    | PrincipalCapabilities.CLEANUP_RECEIPT
)
CLI_DRAIN_CAP = PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP | PrincipalCapabilities.CLEANUP_RECEIPT


def _host_local_persistent(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_classify(path: str | Path, *, mountinfo_text: str | None = None) -> os_env.MountClassification:
        return os_env.MountClassification(
            fstype="ext4",
            mount_point="/",
            locality="local_persistent",
            is_overlay=False,
        )

    monkeypatch.setattr(os_env, "classify_filesystem_mount", _fake_classify)


def _make_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str = "rt") -> MachinePaths:
    _host_local_persistent(monkeypatch)
    return MachinePaths.resolve(tmp_path / name)


def _bootstrap_lifecycle(
    paths: MachinePaths,
    *,
    runtime_id: RuntimeId = RUNTIME_ID,
) -> None:
    if not paths.agent_lifecycle_file.exists():
        AgentLifecycleStore(paths).initialize_fresh(
            runtime_id=runtime_id,
            registry_revision=Revision(0),
            now_iso=NOW,
        )


def _make_ledger(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    name: str = "rt",
    *,
    max_records: int | None = None,
    scanned: bool = True,
    init_slot: bool = True,
) -> tuple[MachinePaths, CapacityLedger]:
    paths = _make_paths(monkeypatch, tmp_path, name)
    ledger = CapacityLedger(paths, runtime_id=RUNTIME_ID, max_records=max_records)
    if scanned:
        summary = ledger.run_cold_start_census()
        assert isinstance(summary, CensusSummary)
        assert summary.census_complete is True
    if init_slot:
        _bootstrap_lifecycle(paths)
        slot = ledger.initialize_preemptible_lease_slot(capabilities=LIVE_AGENT_CAP)
        assert isinstance(slot, PreemptibleLeaseSlot)
    return paths, ledger


def _gpu_req(
    *,
    project_id: ProjectId = PROJ_A,
    shared_root: Path = SHARED_A,
    task_id: TaskId = TASK_1,
    gpu_ids: tuple[int, ...] = (0,),
    admission_role: str = "primary",
    admitted_as_borrow: bool = False,
    expected_registry_revision: Revision = Revision(1),
    gpu_limit_gpus: int | None = None,
    acquisition_id: AcquisitionId | None = None,
) -> ProvisionalReserveRequest:
    return ProvisionalReserveRequest(
        project_id=project_id,
        shared_root=shared_root,
        machine_name=NODE_A,
        binding_generation=GEN_1,
        task_id=task_id,
        group_name=None,
        lane="gpu",
        gpu_ids=gpu_ids,
        cpu_slots=None,
        admission_role=admission_role,  # type: ignore[arg-type]
        admitted_as_borrow=admitted_as_borrow,
        gpu_limit_gpus=gpu_limit_gpus,
        group_worker_set_epoch=None,
        worker_state_epoch=None,
        expected_registry_revision=expected_registry_revision,
        acquisition_id=acquisition_id,
    )


def _cpu_req(
    *,
    project_id: ProjectId = PROJ_B,
    shared_root: Path = SHARED_B,
    task_id: TaskId = TASK_2,
    cpu_slots: int = 1,
    acquisition_id: AcquisitionId | None = None,
) -> ProvisionalReserveRequest:
    return ProvisionalReserveRequest(
        project_id=project_id,
        shared_root=shared_root,
        machine_name=NODE_A,
        binding_generation=GEN_1,
        task_id=task_id,
        group_name=None,
        lane="cpu",
        gpu_ids=None,
        cpu_slots=cpu_slots,
        admission_role="primary",
        admitted_as_borrow=False,
        gpu_limit_gpus=None,
        group_worker_set_epoch=None,
        worker_state_epoch=None,
        expected_registry_revision=Revision(1),
        acquisition_id=acquisition_id,
    )


def _hold_flock_in_background(lock_path: Path) -> tuple[threading.Event, threading.Event, threading.Thread]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    acquired = threading.Event()
    release = threading.Event()

    def _worker() -> None:
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            acquired.set()
            release.wait(timeout=5.0)
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    assert acquired.wait(timeout=2.0)
    return acquired, release, thread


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
    idle_enabled: bool = True,
    idle_rev: int = 1,
    gpu_ids: tuple[int, ...] = (-1,),
    command_argv: tuple[str, ...] = ("python3", "-c", "pass"),
    agent_mode: str = "daemon",
    agent_rev: int = 1,
    gpu_rev: int = 1,
    draining_gpu_ids: tuple[int, ...] | None = None,
    usable_gpu_ids: tuple[int, ...] | None = None,
    visible_gpu_ids: tuple[int, ...] = (0, 1, 2, 3),
) -> tuple[Digest, Digest]:
    MachineConfigStore(paths).save_config(
        AgentConfig(
            schema_version=2,
            revision=Revision(agent_rev),
            machine_name=NODE_A,
            agent_mode=agent_mode,  # type: ignore[arg-type]
            updated_at=NOW,
        )
    )
    paths.idle_job_dir.mkdir(parents=True, exist_ok=True)
    idle_cfg: dict[str, object] = {
        "schema_version": 2,
        "enabled": idle_enabled,
        "revision": idle_rev,
        "gpu_ids": list(gpu_ids),
        "command_argv": list(command_argv),
    }
    paths.idle_job_config_file.write_text(json.dumps(idle_cfg), encoding="utf-8")
    gpu_policy: dict[str, object] = {
        "schema_version": 2,
        "revision": gpu_rev,
        "visible_gpu_ids": list(visible_gpu_ids),
    }
    if draining_gpu_ids is not None:
        gpu_policy["draining_gpu_ids"] = list(draining_gpu_ids)
    if usable_gpu_ids is not None:
        gpu_policy["usable_gpu_ids"] = list(usable_gpu_ids)
    paths.gpu_policy_file.write_text(json.dumps(gpu_policy), encoding="utf-8")
    return (Digest(canonical_json_digest(gpu_policy)), Digest(canonical_json_digest(idle_cfg)))


def _make_exit_receipt(
    *,
    idle_instance_id: IdleInstanceId = IDLE_INST,
    runtime_id: RuntimeId = RUNTIME_ID,
    kind: str = "exited",
    exit_code: int = 0,
    pgid_absent_verified: bool = True,
    process_group_id: int | None = 4242,
    process_group_start_ticks: int | None = 99,
    sender_sealed: bool = True,
    reason: str = "done",
    observed_at: str = NOW,
) -> dict[str, object]:
    base: dict[str, object] = {
        "schema_version": 2,
        "idle_instance_id": idle_instance_id.value,
        "runtime_id": runtime_id.value,
        "kind": kind,
        "pgid_absent_verified": pgid_absent_verified,
        "observed_at": observed_at,
    }
    if process_group_id is not None and process_group_start_ticks is not None:
        base["process_group_id"] = process_group_id
        base["process_group_start_ticks"] = process_group_start_ticks
    if kind == "exited":
        base["exit_code"] = exit_code
    elif kind == "unstarted_sealed":
        base["sender_sealed"] = sender_sealed
        base["reason"] = reason
    else:
        if process_group_id is None or process_group_start_ticks is None:
            base["sender_sealed"] = sender_sealed
        base["reason"] = reason
    return base


def _make_retry_receipt(
    *,
    idle_instance_id: IdleInstanceId = IDLE_INST,
    boot_id: BootId = BOOT_ID,
    outcome: str = "succeeded",
    exit_code: int | None = 0,
    failure_count: int = 0,
    terminal_receipt_digest: Digest | None = DIGEST_1,
) -> PreemptibleRetryReceipt:
    return PreemptibleRetryReceipt(
        idle_instance_id=idle_instance_id,
        outcome=outcome,  # type: ignore[arg-type]
        exit_code=exit_code,
        exited_at=NOW,
        failure_count=failure_count,
        next_retry_at=None,
        boot_id=boot_id,
        terminal_receipt_digest=terminal_receipt_digest,
    )


def _make_prepare_req(
    *,
    owner: LeaseOwnerIdentity,
    gpu_fp: Digest,
    config_digest: Digest = DIGEST_2,
    expected_demand_revision: Revision = Revision(0),
    handoff_membership_rev: int = 3,
    resolved_gpu_ids: tuple[int, ...] = (3,),
    idle_instance_id: IdleInstanceId = IDLE_INST,
    runtime_generation: int = 1,
    idle_config_revision: int = 1,
    agent_config_revision: int = 1,
    gpu_policy_revision: int = 1,
) -> PreemptiblePrepareRequest:
    return PreemptiblePrepareRequest(
        idle_instance_id=idle_instance_id,
        owner_instance_id=AGENT_INST,
        owner_identity=owner,
        runtime_generation=runtime_generation,
        resolved_gpu_ids=resolved_gpu_ids,
        idle_config_revision=Revision(idle_config_revision),
        agent_config_revision=Revision(agent_config_revision),
        gpu_policy_revision=Revision(gpu_policy_revision),
        gpu_policy_fingerprint=gpu_fp,
        expected_demand_revision=expected_demand_revision,
        handoff_membership_rev=handoff_membership_rev,
        config_digest=config_digest,
        stop_timeout_seconds=10.0,
    )


def _make_activate_req(
    *,
    owner: LeaseOwnerIdentity,
    process_identity: ProcessIdentity,
    gpu_fp: Digest,
    expected_record_rev: Revision,
    config_digest: Digest = DIGEST_2,
    expected_demand_revision: Revision = Revision(0),
    handoff_membership_rev: int = 3,
    expires_mono: float | None = None,
    resolved_gpu_ids: tuple[int, ...] = (3,),
    idle_instance_id: IdleInstanceId = IDLE_INST,
    runtime_id: RuntimeId = RUNTIME_ID,
    runtime_generation: int = 1,
    idle_config_revision: int = 1,
    agent_config_revision: int = 1,
    gpu_policy_revision: int = 1,
) -> PreemptibleActivateRequest:
    return PreemptibleActivateRequest(
        idle_instance_id=idle_instance_id,
        owner_instance_id=AGENT_INST,
        runtime_id=runtime_id,
        runtime_generation=runtime_generation,
        expected_record_rev=ExpectedRevision(expected_record_rev),
        owner_identity=owner,
        process_identity=process_identity,
        resolved_gpu_ids=resolved_gpu_ids,
        idle_config_revision=Revision(idle_config_revision),
        agent_config_revision=Revision(agent_config_revision),
        gpu_policy_revision=Revision(gpu_policy_revision),
        gpu_policy_fingerprint=gpu_fp,
        config_digest=config_digest,
        handoff_membership_rev=handoff_membership_rev,
        expires_mono=time.monotonic() + 30.0 if expires_mono is None else expires_mono,
        expected_demand_revision=expected_demand_revision,
    )


def _make_valid_go_snapshot(req: PreemptibleActivateRequest) -> PreemptibleGoLocalSnapshot:
    return PreemptibleGoLocalSnapshot(
        slot_present=True,
        slot_valid=True,
        runtime_id=req.runtime_id,
        runtime_generation=req.runtime_generation,
        record_rev=req.expected_record_rev.value,
        lease_phase="PREPARING",
        idle_instance_id=req.idle_instance_id,
        owner_instance_id=req.owner_instance_id,
        owner_identity=req.owner_identity,
        resolved_gpu_ids=req.resolved_gpu_ids,
        idle_config_enabled=True,
        agent_mode="daemon",
        idle_config_revision=req.idle_config_revision,
        agent_config_revision=req.agent_config_revision,
        gpu_policy_revision=req.gpu_policy_revision,
        gpu_policy_fingerprint=req.gpu_policy_fingerprint,
        re_resolved_gpu_ids=req.resolved_gpu_ids,
        cpu_policy_valid=True,
        handoff_snapshot=HandoffFenceSnapshot(membership_rev=req.handoff_membership_rev, pending_count=0),
        owner_alive=True,
        now_mono=req.expires_mono - 5.0,
        current_demand_revision=req.expected_demand_revision,
        stop_present=False,
        process_identity_valid=True,
        census_clean=True,
        backpressure_active=False,
        capacity_held_count=0,
        visible_gpu_ids=(0, 1, 2, 3),
        lease_handoff_membership_rev=req.handoff_membership_rev,
        lease_idle_config_revision=req.idle_config_revision,
        lease_agent_config_revision=req.agent_config_revision,
        lease_gpu_policy_revision=req.gpu_policy_revision,
        lease_gpu_policy_fingerprint=req.gpu_policy_fingerprint,
        lease_demand_revision_at_prepare=req.expected_demand_revision,
        lease_config_digest=req.config_digest,
        live_config_digest=req.config_digest,
        idle_config_valid=True,
        gpu_policy_valid=True,
        visible_gpu_ids_present=True,
    )


def _advance_to_exit_awaiting_shared(ledger: CapacityLedger, acq_id: AcquisitionId) -> LocalResponsibilityRecord:
    g = ledger.commit_send_gate(
        acq_id,
        ExpectedRevision(Revision(1)),
        capabilities=LIVE_AGENT_CAP,
        tx_id=TX_1,
        epoch=EPOCH_1,
        request_id=REQ_1,
    )
    assert isinstance(g, SendGateCommitted)
    t1 = ledger.apply_transition(
        acq_id,
        ExpectedRevision(Revision(2)),
        MarkClaimCommitted(
            attempt_id=ATT_1,
            attempt_number=1,
            fencing_token=FencingToken(7),
            claim_tx_id=TX_1,
        ),
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(t1, TransitionApplied)
    t2 = ledger.apply_transition(
        acq_id,
        ExpectedRevision(Revision(3)),
        MarkLaunchAuthorized(launch_id=LAUNCH_1, evidence_dir_created=True),
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(t2, TransitionApplied)
    t3 = ledger.apply_transition(
        acq_id,
        ExpectedRevision(Revision(4)),
        MarkLive(
            process_identity=ProcessIdentity(
                host_id=HOST_ID,
                boot_id=BOOT_ID,
                pid_ns=12345,
                wrapper_pid=100,
                wrapper_start_ticks=10,
                process_group_id=101,
                process_group_start_ticks=11,
            ),
            process_created_at=NOW,
        ),
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(t3, TransitionApplied)
    t4 = ledger.apply_transition(
        acq_id,
        ExpectedRevision(Revision(5)),
        MarkLocalExited(
            exit_proof={"exit_code": 0},
            reason=ReasonRef(namespace="execution", code="exited"),
        ),
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(t4, TransitionApplied)
    return t4.record


def test_lock_rank_declaration_order() -> None:
    assert int(LocalAdmissionLockRank.LOCAL_ADMISSION) == 40
    assert LocalConfigLockRank.CONFIG < LocalRegistryLockRank.REGISTRY < LocalAdmissionLockRank.LOCAL_ADMISSION


def test_unscanned_fail_closed_then_census_tiers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths, ledger = _make_ledger(monkeypatch, tmp_path, "unscanned", scanned=False, init_slot=True)
    assert ledger.census_summary().census_complete is False

    rej = ledger.reserve_provisional(_gpu_req(), capabilities=LIVE_AGENT_CAP)
    assert isinstance(rej, ReserveRejected)
    assert rej.reason == MachineReasonCode.CENSUS_INCOMPLETE.to_reason_ref()

    owner = _current_owner_identity()
    act_req = _make_activate_req(
        owner=owner,
        process_identity=_guardian_identity(owner),
        gpu_fp=DIGEST_1,
        expected_record_rev=Revision(2),
    )
    sent = False

    def _never_send() -> PreemptibleSendResult:
        nonlocal sent
        sent = True
        return PreemptibleSendResult("sent")

    go_rej = ledger.activate_preemptible_lease_and_send(
        act_req,
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        send_go=_never_send,
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(go_rej, PreemptibleActivateRejected)
    assert go_rej.blocking_reasons == (MachineReasonCode.CENSUS_INCOMPLETE.to_reason_ref(),)
    assert go_rej.send_status == "definitely_unsent"
    assert go_rej.armed_written is False
    assert sent is False

    summary = ledger.run_cold_start_census()
    assert isinstance(summary, CensusSummary)
    assert summary.census_complete is True
    assert summary.total_records == 0

    r_hot = ledger.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
    r_drain = ledger.reserve_provisional(_gpu_req(gpu_ids=(1,)), capabilities=LIVE_AGENT_CAP)
    r_cleanup = ledger.reserve_provisional(_gpu_req(gpu_ids=(2,)), capabilities=LIVE_AGENT_CAP)
    assert isinstance(r_hot, ReservedProvisional)
    assert isinstance(r_drain, ReservedProvisional)
    assert isinstance(r_cleanup, ReservedProvisional)

    _advance_to_exit_awaiting_shared(ledger, r_drain.record.acquisition_id)
    exited = _advance_to_exit_awaiting_shared(ledger, r_cleanup.record.acquisition_id)
    settled = ledger.apply_transition(
        exited.acquisition_id,
        ExpectedRevision(Revision(exited.rev)),
        MarkSharedSettled(
            shared_outcome="succeeded",
            shared_proof_kind="terminal_attempt",
            shared_proof_ref="tx-term-1",
            shared_proof_digest=DIGEST_2,
        ),
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(settled, TransitionApplied)

    snap = ledger.read_census()
    assert isinstance(snap, CensusSnapshot)
    assert snap.summary.hot_count == 1
    assert snap.summary.drain_shared_count == 1
    assert snap.summary.cleanup_count == 1
    assert snap.summary.total_records == 3
    assert snap.occupancy.held_gpu_ids == frozenset({0})
    assert len(ledger.list_responsibilities(tier="HOT")) == 1
    assert len(ledger.list_responsibilities(tier="DRAIN_SHARED")) == 1
    assert len(ledger.list_responsibilities(tier="CLEANUP")) == 1
    assert paths.responsibilities_dir.is_dir()


def test_backpressure_cap_and_uncertain_recovery(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class _SmallCapLedger(CapacityLedger):
        MAX_RESPONSIBILITY_RECORDS = 2

    paths = _make_paths(monkeypatch, tmp_path, "cap")
    ledger = _SmallCapLedger(paths, runtime_id=RUNTIME_ID)
    assert isinstance(ledger.run_cold_start_census(), CensusSummary)
    _bootstrap_lifecycle(paths)
    assert isinstance(ledger.initialize_preemptible_lease_slot(capabilities=LIVE_AGENT_CAP), PreemptibleLeaseSlot)

    r1 = ledger.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
    r2 = ledger.reserve_provisional(_gpu_req(gpu_ids=(1,)), capabilities=LIVE_AGENT_CAP)
    assert isinstance(r1, ReservedProvisional)
    assert isinstance(r2, ReservedProvisional)
    assert ledger.census_summary().backpressure_active is True

    # At cap: new reservations rejected, Idle GO rejected, cleanup allowed.
    rej = ledger.reserve_provisional(_gpu_req(gpu_ids=(2,)), capabilities=LIVE_AGENT_CAP)
    assert isinstance(rej, ReserveRejected)
    assert rej.reason == MachineReasonCode.BACKPRESSURE_CAP_EXCEEDED.to_reason_ref()

    # Release one offer -> count drops below cap -> backpressure clears automatically.
    rel = ledger.release_unprepared_offer(
        r1.record.acquisition_id,
        ExpectedRevision(Revision(1)),
        capabilities=LIVE_AGENT_CAP,
        expected=ReservationMatch(
            project_id=PROJ_A,
            binding_generation=GEN_1,
            task_id=TASK_1,
            lane="gpu",
            gpu_ids=(0,),
        ),
    )
    assert isinstance(rel, OfferReleased)
    assert ledger.census_summary().backpressure_active is False

    r3 = ledger.reserve_provisional(_gpu_req(gpu_ids=(2,)), capabilities=LIVE_AGENT_CAP)
    assert isinstance(r3, ReservedProvisional)

    # Drain r2 so count == 1 < cap, then inject corrupt file to verify corrupt detection directly.
    ledger.release_unprepared_offer(
        r2.record.acquisition_id,
        ExpectedRevision(Revision(1)),
        capabilities=LIVE_AGENT_CAP,
        expected=ReservationMatch(
            project_id=PROJ_A,
            binding_generation=GEN_1,
            task_id=TASK_1,
            lane="gpu",
            gpu_ids=(1,),
        ),
    )
    corrupt_path = paths.responsibilities_dir / f"{'f' * 32}.json"
    corrupt_path.write_text("{bad", encoding="utf-8")
    uncertain = ledger.run_cold_start_census()
    assert isinstance(uncertain, CensusSummary)
    assert uncertain.capacity_uncertain is True
    assert uncertain.backpressure_active is True
    assert corrupt_path.name in uncertain.corrupt_files

    rej_uncertain = ledger.reserve_provisional(_gpu_req(gpu_ids=(3,)), capabilities=LIVE_AGENT_CAP)
    assert isinstance(rej_uncertain, ReserveRejected)
    assert rej_uncertain.reason == MachineReasonCode.CAPACITY_UNCERTAIN.to_reason_ref()

    # Draining a valid record does NOT clear capacity_uncertain.
    ledger.release_unprepared_offer(
        r3.record.acquisition_id,
        ExpectedRevision(Revision(1)),
        capabilities=LIVE_AGENT_CAP,
        expected=ReservationMatch(
            project_id=PROJ_A,
            binding_generation=GEN_1,
            task_id=TASK_1,
            lane="gpu",
            gpu_ids=(2,),
        ),
    )
    assert ledger.census_summary().capacity_uncertain is True

    # Replace corrupt file with a symlink -> still uncertain and recorded in corrupt_files.
    corrupt_path.unlink()
    corrupt_path.symlink_to(tmp_path / "nonexistent.json")
    sym_summary = ledger.run_cold_start_census()
    assert isinstance(sym_summary, CensusSummary)
    assert sym_summary.capacity_uncertain is True
    assert corrupt_path.name in sym_summary.corrupt_files

    # Remove bad entry & inject overflow (3 > cap=2) -> uncertain.
    corrupt_path.unlink()
    ledger.run_cold_start_census()
    r4 = ledger.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
    r5 = ledger.reserve_provisional(_gpu_req(gpu_ids=(1,)), capabilities=LIVE_AGENT_CAP)
    assert isinstance(r4, ReservedProvisional)
    assert isinstance(r5, ReservedProvisional)
    extra_id = AcquisitionId("c" * 32)
    extra_rec = LocalResponsibilityRecord.from_dict(
        dict(r4.record.to_dict(), acquisition_id=extra_id.value),
        expected_acquisition_id=extra_id,
    )
    (paths.responsibilities_dir / f"{extra_id.value}.json").write_text(
        json.dumps(extra_rec.to_dict()),
        encoding="utf-8",
    )
    overflow_summary = ledger.run_cold_start_census()
    assert isinstance(overflow_summary, CensusSummary)
    assert overflow_summary.capacity_uncertain is True

    # Clean up excess & re-run census -> recovers cleanly.
    (paths.responsibilities_dir / f"{extra_id.value}.json").unlink()
    (paths.responsibilities_dir / f"{r4.record.acquisition_id.value}.json").unlink()
    recovered = ledger.run_cold_start_census()
    assert isinstance(recovered, CensusSummary)
    assert recovered.capacity_uncertain is False
    assert recovered.backpressure_active is False


def test_dual_order_reserved_unsent_cas(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _, ledger = _make_ledger(monkeypatch, tmp_path, "dual-order")
    match_0 = ReservationMatch(
        project_id=PROJ_A,
        binding_generation=GEN_1,
        task_id=TASK_1,
        lane="gpu",
        gpu_ids=(0,),
    )

    # Order A: commit_send_gate wins -> release_unprepared_offer returns OfferCasConflict.
    res_a = ledger.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
    assert isinstance(res_a, ReservedProvisional)
    acq_a = res_a.record.acquisition_id

    gate = ledger.commit_send_gate(
        acq_a,
        ExpectedRevision(Revision(1)),
        capabilities=LIVE_AGENT_CAP,
        tx_id=TX_1,
        epoch=EPOCH_1,
        request_id=REQ_1,
    )
    assert isinstance(gate, SendGateCommitted)
    assert gate.record.rev == 2
    assert gate.record.state is LocalResponsibilityState.MAY_HAVE_SENT

    conflict = ledger.release_unprepared_offer(
        acq_a,
        ExpectedRevision(Revision(1)),
        capabilities=LIVE_AGENT_CAP,
        expected=match_0,
    )
    assert isinstance(conflict, OfferCasConflict)
    assert conflict.actual_rev == 2
    assert conflict.actual_state is LocalResponsibilityState.MAY_HAVE_SENT

    # Order B: release_unprepared_offer wins -> commit_send_gate returns GateNotFound.
    res_b = ledger.reserve_provisional(_gpu_req(gpu_ids=(1,)), capabilities=LIVE_AGENT_CAP)
    assert isinstance(res_b, ReservedProvisional)
    acq_b = res_b.record.acquisition_id
    match_1 = ReservationMatch(
        project_id=PROJ_A,
        binding_generation=GEN_1,
        task_id=TASK_1,
        lane="gpu",
        gpu_ids=(1,),
    )

    # Mismatched ReservationMatch is rejected without deleting record.
    wrong_match = ReservationMatch(
        project_id=PROJ_B,
        binding_generation=GEN_1,
        task_id=TASK_1,
        lane="gpu",
        gpu_ids=(1,),
    )
    mismatch = ledger.release_unprepared_offer(
        acq_b,
        ExpectedRevision(Revision(1)),
        capabilities=LIVE_AGENT_CAP,
        expected=wrong_match,
    )
    assert isinstance(mismatch, OfferCasConflict)

    released = ledger.release_unprepared_offer(
        acq_b,
        ExpectedRevision(Revision(1)),
        capabilities=LIVE_AGENT_CAP,
        expected=match_1,
    )
    assert isinstance(released, OfferReleased)
    assert released.released_rev == 1

    not_found = ledger.commit_send_gate(
        acq_b,
        ExpectedRevision(Revision(1)),
        capabilities=LIVE_AGENT_CAP,
        tx_id=TX_1,
        epoch=EPOCH_1,
        request_id=REQ_1,
    )
    assert isinstance(not_found, GateNotFound)

    # GateCasConflict on stale revision.
    gate_stale = ledger.commit_send_gate(
        acq_a,
        ExpectedRevision(Revision(1)),
        capabilities=LIVE_AGENT_CAP,
        tx_id=TX_1,
        epoch=EPOCH_1,
        request_id=REQ_1,
    )
    assert isinstance(gate_stale, GateCasConflict)


def test_full_lifecycle_gpu_reuse_and_cli_drain_capability(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths, ledger = _make_ledger(monkeypatch, tmp_path, "lifecycle")

    # CLI_DRAIN cannot reserve capacity.
    with pytest.raises(ResponsibilityTransitionError):
        ledger.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=CLI_DRAIN_CAP)

    res = ledger.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
    assert isinstance(res, ReservedProvisional)
    acq_id = res.record.acquisition_id

    # Duplicate GPU reservation rejected while held.
    dup = ledger.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
    assert isinstance(dup, ReserveRejected)

    exited = _advance_to_exit_awaiting_shared(ledger, acq_id)
    assert exited.state is LocalResponsibilityState.EXIT_AWAITING_SHARED
    assert exited.capacity_held is False

    # GPU 0 is immediately reusable while first record awaits shared settlement.
    reuse = ledger.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
    assert isinstance(reuse, ReservedProvisional)

    # CLI_DRAIN denied on capacity-held transition.
    with pytest.raises(ResponsibilityTransitionError):
        ledger.apply_transition(
            reuse.record.acquisition_id,
            ExpectedRevision(Revision(1)),
            MarkLocalExited(exit_proof={"exit_code": 0}, reason=ReasonRef("execution", "exited")),
            capabilities=CLI_DRAIN_CAP,
        )

    # CAS conflict on stale rev.
    cas_bad = ledger.apply_transition(
        acq_id,
        ExpectedRevision(Revision(1)),
        MarkSharedSettled(
            shared_outcome="succeeded",
            shared_proof_kind="terminal_attempt",
            shared_proof_ref="tx-term-1",
            shared_proof_digest=DIGEST_2,
        ),
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(cas_bad, TransitionCasConflict)

    settled = ledger.apply_transition(
        acq_id,
        ExpectedRevision(Revision(exited.rev)),
        MarkSharedSettled(
            shared_outcome="succeeded",
            shared_proof_kind="terminal_attempt",
            shared_proof_ref="tx-term-1",
            shared_proof_digest=DIGEST_2,
        ),
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(settled, TransitionApplied)
    assert settled.record.state is LocalResponsibilityState.SHARED_SETTLED

    receipt = CleanupReceipt(
        schema_version=2,
        receipt_id="rcpt-001",
        issued_at=NOW,
        issued_by_principal="cli_drain",
        runtime_id=RUNTIME_ID,
        project_id=PROJ_A,
        binding_generation=GEN_1,
        acquisition_id=acq_id,
        task_id=TASK_1,
        attempt_id=ATT_1,
        attempt_number=1,
        fencing_token=FencingToken(7),
        operation_id=OP_1,
        shared_proof_kind="terminal_attempt",
        shared_proof_ref="tx-term-1",
        shared_proof_digest=DIGEST_2,
        capacity_released_at=NOW,
        writers_quiescent_proof=WritersQuiescentProof(
            host_id=HOST_ID,
            boot_id=BOOT_ID,
            pgid_absent_verified=True,
            wrapper_absent_verified=True,
            launch_gate_sealed_or_consumed=True,
            verified_at=NOW,
        ),
    )

    # CLI_DRAIN allowed on IssueCleanupReceipt and RetireResponsibility.
    issued = ledger.apply_transition(
        acq_id,
        ExpectedRevision(Revision(settled.record.rev)),
        IssueCleanupReceipt(receipt=receipt),
        capabilities=CLI_DRAIN_CAP,
    )
    assert isinstance(issued, TransitionApplied)
    assert issued.record.state is LocalResponsibilityState.CLEANUP_RECEIPT_ISSUED

    unlinked = ledger.apply_transition(
        acq_id,
        ExpectedRevision(Revision(issued.record.rev)),
        RetireResponsibility(receipt_id=receipt.receipt_id, receipt_digest=receipt.digest()),
        capabilities=CLI_DRAIN_CAP,
    )
    assert isinstance(unlinked, RecordUnlinked)
    assert not paths.responsibility_file(acq_id).exists()

    # MarkClaimProvenNoEffect also unlinks MAY_HAVE_SENT.
    gate2 = ledger.commit_send_gate(
        reuse.record.acquisition_id,
        ExpectedRevision(Revision(1)),
        capabilities=LIVE_AGENT_CAP,
        tx_id=TX_1,
        epoch=EPOCH_1,
        request_id=REQ_1,
    )
    assert isinstance(gate2, SendGateCommitted)
    proven = ledger.apply_transition(
        reuse.record.acquisition_id,
        ExpectedRevision(Revision(2)),
        MarkClaimProvenNoEffect(tx_id=TX_1, reconcile_proof={"disposition": "sealed_rejected"}),
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(proven, RecordUnlinked)


def test_cross_thread_nonblocking_busy_lock_yield(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths, ledger = _make_ledger(monkeypatch, tmp_path, "busy")
    _, release, thread = _hold_flock_in_background(paths.local_admission_lock)
    try:
        assert isinstance(ledger.run_cold_start_census(blocking=False), BusyLockYield)
        assert isinstance(ledger.read_census(blocking=False), BusyLockYield)
        assert isinstance(ledger.reserve_provisional(_gpu_req(), capabilities=LIVE_AGENT_CAP), BusyLockYield)
        assert isinstance(
            ledger.commit_send_gate(
                AcquisitionId("1" * 32),
                ExpectedRevision(Revision(1)),
                capabilities=LIVE_AGENT_CAP,
                tx_id=TX_1,
                epoch=EPOCH_1,
                request_id=REQ_1,
            ),
            BusyLockYield,
        )
        assert isinstance(
            ledger.release_unprepared_offer(
                AcquisitionId("1" * 32),
                ExpectedRevision(Revision(1)),
                capabilities=LIVE_AGENT_CAP,
                expected=ReservationMatch(
                    project_id=PROJ_A,
                    binding_generation=GEN_1,
                    task_id=TASK_1,
                    lane="gpu",
                    gpu_ids=(0,),
                ),
            ),
            BusyLockYield,
        )
        assert isinstance(ledger.set_cpu_lane_capacity(2, blocking=False), BusyLockYield)
        owner = _current_owner_identity()
        act_req = _make_activate_req(
            owner=owner,
            process_identity=_guardian_identity(owner),
            gpu_fp=DIGEST_1,
            expected_record_rev=Revision(2),
        )
        go_busy = ledger.activate_preemptible_lease_and_send(
            act_req,
            capabilities=LIVE_AGENT_CAP,
            handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
            send_go=lambda: PreemptibleSendResult("sent"),
            visible_gpu_ids=(0, 1, 2, 3),
        )
        assert isinstance(go_busy, BusyLockYield)
        assert go_busy.lock_name == "local_admission"
    finally:
        release.set()
        thread.join(timeout=2.0)

    # Contended config.lock yields BusyLockYield("config") before touching local_admission.lock.
    _, release_cfg, thread_cfg = _hold_flock_in_background(paths.config_lock)
    try:
        cfg_busy = ledger.activate_preemptible_lease_and_send(
            act_req,
            capabilities=LIVE_AGENT_CAP,
            handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
            send_go=lambda: PreemptibleSendResult("sent"),
            visible_gpu_ids=(0, 1, 2, 3),
        )
        assert isinstance(cfg_busy, BusyLockYield)
        assert cfg_busy.lock_name == "config"
    finally:
        release_cfg.set()
        thread_cfg.join(timeout=2.0)


def test_evaluate_preemptible_go_all_7_families_and_exact_gpu_reresolution() -> None:
    owner = LeaseOwnerIdentity(host_id="h1", boot_id=BOOT_ID, pid_ns=1234, pid=100, start_ticks=200)
    req = _make_activate_req(
        owner=owner,
        process_identity=_guardian_identity(owner),
        gpu_fp=DIGEST_1,
        expected_record_rev=Revision(2),
        resolved_gpu_ids=(2,),
    )
    base = _make_valid_go_snapshot(req)
    ok = evaluate_preemptible_go(req, base)
    assert ok.allowed is True
    assert ok.failed_checks == ()
    assert ok.blocking_reasons == ()

    cases = [
        (1, MachineReasonCode.IDLE_GO_OWNER_MISMATCH, dict(lease_phase="STOPPING")),
        (1, MachineReasonCode.IDLE_GO_OWNER_MISMATCH, dict(record_rev=Revision(3))),
        (1, MachineReasonCode.IDLE_GO_OWNER_MISMATCH, dict(runtime_generation=2)),
        (1, MachineReasonCode.IDLE_GO_OWNER_MISMATCH, dict(owner_instance_id=InstanceId("9" * 32))),
        (2, MachineReasonCode.IDLE_GO_CONFIG_CHANGED, dict(agent_mode="on_demand")),
        (2, MachineReasonCode.IDLE_GO_CONFIG_CHANGED, dict(gpu_policy_fingerprint=DIGEST_2)),
        (2, MachineReasonCode.IDLE_GO_CONFIG_CHANGED, dict(re_resolved_gpu_ids=(3,))),
        (2, MachineReasonCode.IDLE_GO_CONFIG_CHANGED, dict(cpu_policy_valid=False)),
        (
            3,
            MachineReasonCode.IDLE_GO_HANDOFF_CHANGED,
            dict(handoff_snapshot=HandoffFenceSnapshot(membership_rev=3, pending_count=1)),
        ),
        (3, MachineReasonCode.IDLE_GO_HANDOFF_CHANGED, dict(owner_alive=False)),
        (4, MachineReasonCode.IDLE_GO_PERMIT_EXPIRED, dict(now_mono=req.expires_mono)),
        (5, MachineReasonCode.IDLE_GO_DEMAND_CHANGED, dict(current_demand_revision=Revision(1))),
        (6, MachineReasonCode.IDLE_GO_STOP_PENDING, dict(stop_present=True)),
        (6, MachineReasonCode.IDLE_GO_STOP_PENDING, dict(process_identity_valid=False)),
        (7, MachineReasonCode.IDLE_GO_LANE_OCCUPIED, dict(capacity_held_count=1)),
        (7, MachineReasonCode.IDLE_GO_LANE_OCCUPIED, dict(census_clean=False)),
        (7, MachineReasonCode.IDLE_GO_LANE_OCCUPIED, dict(backpressure_active=True)),
        (7, MachineReasonCode.IDLE_GO_LANE_OCCUPIED, dict(visible_gpu_ids=(0, 1, 3))),
    ]
    for check_idx, expected_code, overrides in cases:
        bad_snap = PreemptibleGoLocalSnapshot(**{**{f: getattr(base, f) for f in base.__slots__}, **overrides})
        ev = evaluate_preemptible_go(req, bad_snap)
        assert ev.allowed is False
        assert [f.check_index for f in ev.failed_checks] == [check_idx]
        assert ev.blocking_reasons == (expected_code.to_reason_ref(),)


def test_option_c_null_lease_aba_and_corrupt_slot_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths, ledger = _make_ledger(monkeypatch, tmp_path, "optc-aba")
    gpu_fp, cfg_digest = _write_idle_configs(paths)
    owner = _current_owner_identity()

    # Reserve -> release_unprepared_offer with null lease bumps demand_revision 0 -> 1.
    res = ledger.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
    assert isinstance(res, ReservedProvisional)
    obs = ledger.observe_preemptible_lease_readonly()
    assert obs.present and obs.valid and obs.slot is not None
    assert obs.slot.lease is None
    assert obs.slot.demand_revision == Revision(1)

    rel = ledger.release_unprepared_offer(
        res.record.acquisition_id,
        ExpectedRevision(Revision(1)),
        capabilities=LIVE_AGENT_CAP,
        expected=ReservationMatch(
            project_id=PROJ_A, binding_generation=GEN_1, task_id=TASK_1, lane="gpu", gpu_ids=(0,)
        ),
    )
    assert isinstance(rel, OfferReleased)

    # Stale begin_preemptible_lease expecting demand_revision=0 MUST fail closed!
    stale_prep = ledger.begin_preemptible_lease(
        _make_prepare_req(owner=owner, gpu_fp=gpu_fp, config_digest=cfg_digest, expected_demand_revision=Revision(0)),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(stale_prep, PreemptiblePrepareRejected)
    assert stale_prep.reason == MachineReasonCode.IDLE_GO_DEMAND_CHANGED.to_reason_ref()

    # Fresh demand_revision=1 succeeds.
    good_prep = ledger.begin_preemptible_lease(
        _make_prepare_req(owner=owner, gpu_fp=gpu_fp, config_digest=cfg_digest, expected_demand_revision=Revision(1)),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(good_prep, PreemptiblePrepareCommitted)
    assert good_prep.slot.lease is not None
    assert good_prep.slot.lease.phase == "PREPARING"

    # Missing/corrupt/symlink preemptible-lease.json fails closed & invalidates BorrowGrant.
    for mode in ("missing", "corrupt", "symlink"):
        p_case, l_case = _make_ledger(monkeypatch, tmp_path, f"optc-{mode}", init_slot=False)
        _bootstrap_lifecycle(p_case)
        real_slot: Path | None = None
        foreign_bytes: bytes | None = None
        if mode == "corrupt":
            p_case.preemptible_lease_file.write_text("{corrupt", encoding="utf-8")
        elif mode == "symlink":
            real_slot = tmp_path / f"real-slot-{mode}.json"
            foreign_slot_payload = PreemptibleLeaseSlot(
                2, RuntimeId("f" * 64), 1, Revision(1), Revision(0), None, None
            ).to_dict()
            foreign_bytes = json.dumps(foreign_slot_payload).encode("utf-8")
            real_slot.write_bytes(foreign_bytes)
            p_case.preemptible_lease_file.symlink_to(real_slot)
        grant = BorrowGrant(
            grant_id=f"grant-{mode}",
            project_id=PROJ_A,
            task_id=TASK_1,
            capacity_digest=l_case.capacity_digest_readonly(),
            registry_revision=Revision(1),
            expires_mono=time.monotonic() + 30.0,
            lane="gpu",
            gpu_ids=(0,),
        )
        rej = l_case.reserve_provisional(
            _gpu_req(gpu_ids=(0,), admission_role="borrow", admitted_as_borrow=True),
            capabilities=LIVE_AGENT_CAP,
            borrow_grant=grant,
        )
        assert isinstance(rej, ReserveRejected)
        assert rej.reason == MachineReasonCode.CAPACITY_UNCERTAIN.to_reason_ref()
        if real_slot is not None and foreign_bytes is not None:
            assert real_slot.read_bytes() == foreign_bytes

        # Re-initializing healthy slot and retrying same BorrowGrant fails with BORROW_GRANT_CONSUMED.
        if mode != "missing":
            p_case.preemptible_lease_file.unlink()
        assert isinstance(l_case.initialize_preemptible_lease_slot(capabilities=LIVE_AGENT_CAP), PreemptibleLeaseSlot)
        reused = l_case.reserve_provisional(
            _gpu_req(gpu_ids=(0,), admission_role="borrow", admitted_as_borrow=True),
            capabilities=LIVE_AGENT_CAP,
            borrow_grant=grant,
        )
        assert isinstance(reused, ReserveRejected)
        assert reused.reason == MachineReasonCode.BORROW_GRANT_CONSUMED.to_reason_ref()


def test_option_c_activate_holds_locks_during_send_go_and_classifies_outcomes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths, ledger = _make_ledger(monkeypatch, tmp_path, "optc-send-go")
    gpu_fp, cfg_digest = _write_idle_configs(paths)
    owner = _current_owner_identity()
    guard_pi = _guardian_identity(owner)

    prep = ledger.begin_preemptible_lease(
        _make_prepare_req(owner=owner, gpu_fp=gpu_fp, config_digest=cfg_digest, expected_demand_revision=Revision(0)),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(prep, PreemptiblePrepareCommitted)
    act_req = _make_activate_req(
        owner=owner,
        process_identity=guard_pi,
        gpu_fp=gpu_fp,
        config_digest=cfg_digest,
        expected_record_rev=prep.slot.record_rev,
        expected_demand_revision=Revision(0),
    )

    # Check failure MUST NOT write ARMED or invoke send_go().
    called = False

    def _fail_send() -> PreemptibleSendResult:
        nonlocal called
        called = True
        return PreemptibleSendResult("sent")

    bad_check = ledger.activate_preemptible_lease_and_send(
        act_req,
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=99, pending_count=0),
        send_go=_fail_send,
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(bad_check, PreemptibleActivateRejected)
    assert bad_check.armed_written is False
    assert bad_check.send_status == "definitely_unsent"
    assert called is False
    obs_after_deny = ledger.observe_preemptible_lease_readonly()
    assert obs_after_deny.slot is not None and obs_after_deny.slot.lease is not None
    assert obs_after_deny.slot.lease.phase == "PREPARING"

    # Successful activation: verify BOTH CONFIG(20) & LOCAL_ADMISSION(40) are held during send_go(),
    # AND ARMED is already durably written on disk before send_go() runs!
    lock_events: list[tuple[str, int, str]] = []

    class _Recorder:
        def on_wait_start(self, key: LockKey, mode: LockMode) -> None:
            lock_events.append((key.domain, key.rank, key.path.name))

        def on_wait_end(self, key: LockKey, mode: LockMode, acquired: bool, waited_ns: int) -> None:
            pass

    probe_results: dict[str, object] = {}

    def _send_and_probe() -> PreemptibleSendResult:
        raw_on_disk = json.loads(paths.preemptible_lease_file.read_text(encoding="utf-8"))
        probe_results["phase_on_disk"] = raw_on_disk["lease"]["phase"]
        probe_results["pi_on_disk"] = raw_on_disk["lease"]["process_identity"]

        def _probe_locks() -> None:
            for nm, lp in (("config", paths.config_lock), ("local_admission", paths.local_admission_lock)):
                fd = os.open(lp, os.O_RDONLY)
                try:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        probe_results[nm] = "unlocked"
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    except BlockingIOError:
                        probe_results[nm] = "held"
                finally:
                    os.close(fd)

        t = threading.Thread(target=_probe_locks)
        t.start()
        t.join(timeout=2.0)
        return PreemptibleSendResult("sent")

    with observe_lock_contention(_Recorder()):
        activated = ledger.activate_preemptible_lease_and_send(
            act_req,
            capabilities=LIVE_AGENT_CAP,
            handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
            send_go=_send_and_probe,
            visible_gpu_ids=(0, 1, 2, 3),
        )
    assert isinstance(activated, PreemptibleActivated)
    assert activated.slot.lease is not None and activated.slot.lease.phase == "ARMED"
    assert lock_events == [("local", 20, "config.lock"), ("local", 40, "local_admission.lock")]
    assert probe_results["phase_on_disk"] == "ARMED"
    assert probe_results["pi_on_disk"] is not None
    assert probe_results["config"] == "held"
    assert probe_results["local_admission"] == "held"

    # Confirm ARMED -> RUNNING, then late confirm after STOPPING MUST fail.
    conf = ledger.confirm_preemptible_lease_running(
        IDLE_INST,
        expected_record_rev=ExpectedRevision(activated.slot.record_rev),
        command_started_at=NOW,
        command_witness_digest=DIGEST_1,
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(conf, PreemptibleTransitionCommitted) and conf.operation == "confirm"
    assert conf.slot.lease is not None and conf.slot.lease.phase == "RUNNING"

    # Repeated reserve_provisional atomically bumps demand_revision + sets STOPPING preserving first stop & PI.
    w1 = ledger.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
    assert isinstance(w1, WaitingForIdleExit)
    assert w1.idle_instance_id == IDLE_INST
    assert w1.idle_state == "STOPPING"
    assert w1.demand_revision == Revision(1)
    assert w1.stop_written is True
    obs1 = ledger.observe_preemptible_lease_readonly()
    assert obs1.slot is not None and obs1.slot.lease is not None
    first_stop = obs1.slot.lease.stop
    assert isinstance(first_stop, PreemptibleStopRecord)
    assert first_stop.origin_phase == "RUNNING"
    assert obs1.slot.lease.process_identity == guard_pi

    w2 = ledger.reserve_provisional(_cpu_req(cpu_slots=1), capabilities=LIVE_AGENT_CAP)
    assert isinstance(w2, WaitingForIdleExit)
    assert w2.demand_revision == Revision(2)
    obs2 = ledger.observe_preemptible_lease_readonly()
    assert obs2.slot is not None and obs2.slot.lease is not None
    assert obs2.slot.lease.stop == first_stop
    assert obs2.slot.lease.process_identity == guard_pi

    # Late confirm witness cannot reverse STOPPING.
    late_conf = ledger.confirm_preemptible_lease_running(
        IDLE_INST,
        expected_record_rev=ExpectedRevision(obs2.slot.record_rev),
        command_started_at=NOW,
        command_witness_digest=DIGEST_2,
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(late_conf, PreemptibleTransitionRejected) and late_conf.operation == "confirm"
    assert late_conf.reason == MachineReasonCode.IDLE_GO_STOP_PENDING.to_reason_ref()

    # Release rejects wrong record_rev & invalid exit_receipt, then succeeds preserving envelope + demand_revision.
    good_exit = _make_exit_receipt()
    retry = _make_retry_receipt(terminal_receipt_digest=Digest(canonical_json_digest(good_exit)))
    bad_rev = ledger.release_preemptible_lease(
        IDLE_INST,
        expected_record_rev=ExpectedRevision(Revision(1)),
        exit_receipt=good_exit,
        retry_receipt=retry,
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(bad_rev, PreemptibleTransitionRejected) and bad_rev.operation == "release"
    assert bad_rev.reason == MachineReasonCode.CAS_CONFLICT.to_reason_ref()

    for bad_exit in (
        {"alive": True},
        _make_exit_receipt(idle_instance_id=IdleInstanceId("idle-other")),
        _make_exit_receipt(runtime_id=RuntimeId("b" * 64)),
        _make_exit_receipt(pgid_absent_verified=False),
        _make_exit_receipt(exit_code=True),  # type: ignore[arg-type]
        _make_exit_receipt(kind="unstarted_sealed", sender_sealed=False),
        _make_exit_receipt(kind="unstarted_sealed", sender_sealed=True),
    ):
        rej = ledger.release_preemptible_lease(
            IDLE_INST,
            expected_record_rev=ExpectedRevision(obs2.slot.record_rev),
            exit_receipt=bad_exit,
            retry_receipt=retry,
            capabilities=LIVE_AGENT_CAP,
        )
        assert isinstance(rej, PreemptibleTransitionRejected) and rej.operation == "release"
        assert paths.preemptible_lease_file.exists()

    released = ledger.release_preemptible_lease(
        IDLE_INST,
        expected_record_rev=ExpectedRevision(obs2.slot.record_rev),
        exit_receipt=good_exit,
        retry_receipt=retry,
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(released, PreemptibleTransitionCommitted) and released.operation == "release"
    assert released.slot.lease is None
    assert released.slot.retry_receipt == retry
    assert released.slot.demand_revision == Revision(2)
    assert paths.preemptible_lease_file.exists()

    # Post-ARMED expiry NEVER calls send_go(); raised exception classifies as "uncertain".
    for case in ("post_armed_expiry", "send_unsent", "send_raises"):
        pc, lc = _make_ledger(monkeypatch, tmp_path, f"optc-{case}")
        gfp, cdig = _write_idle_configs(pc)
        pr = lc.begin_preemptible_lease(
            _make_prepare_req(owner=owner, gpu_fp=gfp, config_digest=cdig, expected_demand_revision=Revision(0)),
            capabilities=LIVE_AGENT_CAP,
            handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
            visible_gpu_ids=(0, 1, 2, 3),
        )
        assert isinstance(pr, PreemptiblePrepareCommitted)
        if case == "post_armed_expiry":
            times = iter([100.0, 105.0])
            monkeypatch.setattr(time, "monotonic", lambda: next(times))
            ar = _make_activate_req(
                owner=owner,
                process_identity=guard_pi,
                gpu_fp=gfp,
                config_digest=cdig,
                expected_record_rev=pr.slot.record_rev,
                expires_mono=102.0,
            )
            invoked = False

            def _should_not_run() -> PreemptibleSendResult:
                nonlocal invoked
                invoked = True
                return PreemptibleSendResult("sent")

            out = lc.activate_preemptible_lease_and_send(
                ar,
                capabilities=LIVE_AGENT_CAP,
                handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
                send_go=_should_not_run,
                visible_gpu_ids=(0, 1, 2, 3),
            )
            monkeypatch.undo()
            _host_local_persistent(monkeypatch)
            assert isinstance(out, PreemptibleActivateRejected)
            assert out.armed_written is True
            assert out.send_status == "definitely_unsent"
            assert invoked is False
            assert out.slot is not None and out.slot.lease is not None and out.slot.lease.phase == "ARMED"
        elif case == "send_unsent":
            ar = _make_activate_req(
                owner=owner,
                process_identity=guard_pi,
                gpu_fp=gfp,
                config_digest=cdig,
                expected_record_rev=pr.slot.record_rev,
            )
            out = lc.activate_preemptible_lease_and_send(
                ar,
                capabilities=LIVE_AGENT_CAP,
                handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
                send_go=lambda: PreemptibleSendResult("definitely_unsent", "pipe_closed"),
                visible_gpu_ids=(0, 1, 2, 3),
            )
            assert isinstance(out, PreemptibleActivateRejected)
            assert out.armed_written is True
            assert out.send_status == "definitely_unsent"
        else:
            ar = _make_activate_req(
                owner=owner,
                process_identity=guard_pi,
                gpu_fp=gfp,
                config_digest=cdig,
                expected_record_rev=pr.slot.record_rev,
            )

            def _boom() -> PreemptibleSendResult:
                raise OSError("epipe")

            out = lc.activate_preemptible_lease_and_send(
                ar,
                capabilities=LIVE_AGENT_CAP,
                handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
                send_go=_boom,
                visible_gpu_ids=(0, 1, 2, 3),
            )
            assert isinstance(out, PreemptibleActivateRejected)
            assert out.armed_written is True
            assert out.send_status == "uncertain"


def test_option_c_stop_idempotent_and_lease_phase_invariants(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths, ledger = _make_ledger(monkeypatch, tmp_path, "optc-stop")
    gpu_fp, cfg_digest = _write_idle_configs(paths)
    owner = _current_owner_identity()
    guard_pi = _guardian_identity(owner)

    # Idempotent init; corrupt/mismatch init fails closed.
    slot1 = ledger.initialize_preemptible_lease_slot(capabilities=LIVE_AGENT_CAP)
    slot2 = ledger.initialize_preemptible_lease_slot(capabilities=LIVE_AGENT_CAP)
    assert slot1 == slot2
    with pytest.raises(ResponsibilityTransitionError):
        ledger.initialize_preemptible_lease_slot(runtime_generation=2, capabilities=LIVE_AGENT_CAP)

    # PREPARING -> STOPPING preserves null process_identity; repeated request_preemptible_stop preserves first stop.
    prep = ledger.begin_preemptible_lease(
        _make_prepare_req(owner=owner, gpu_fp=gpu_fp, config_digest=cfg_digest),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(prep, PreemptiblePrepareCommitted)
    s1 = ledger.request_preemptible_stop(
        IDLE_INST,
        reason=ReasonRef("machine", "first_stop"),
        requester="reactor",
        grace_deadline_mono=10.0,
        grace_deadline_boot_id=owner.boot_id,
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(s1, PreemptibleTransitionCommitted) and s1.operation == "stop"
    assert s1.slot.lease is not None and s1.slot.lease.phase == "STOPPING"
    assert s1.slot.lease.process_identity is None
    assert s1.slot.lease.stop is not None and s1.slot.lease.stop.origin_phase == "PREPARING"

    s2 = ledger.request_preemptible_stop(
        IDLE_INST,
        reason=ReasonRef("machine", "second_stop"),
        requester="cli",
        grace_deadline_mono=99.0,
        grace_deadline_boot_id=owner.boot_id,
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(s2, PreemptibleTransitionCommitted) and s2.operation == "stop"
    assert s2.slot.demand_revision == Revision(2)
    assert s2.slot.record_rev == s1.slot.record_rev.next()
    assert s2.slot.lease is not None and s2.slot.lease.stop == s1.slot.lease.stop

    # unstarted_sealed with sender_sealed=True (even pgid_absent_verified=False) is allowed for PREPARING origin.
    unstarted_exit = _make_exit_receipt(
        kind="unstarted_sealed",
        pgid_absent_verified=False,
        process_group_id=None,
        process_group_start_ticks=None,
        sender_sealed=True,
    )
    rel = ledger.release_preemptible_lease(
        IDLE_INST,
        expected_record_rev=ExpectedRevision(s2.slot.record_rev),
        exit_receipt=unstarted_exit,
        retry_receipt=_make_retry_receipt(
            outcome="unstarted_sealed",
            exit_code=None,
            terminal_receipt_digest=Digest(canonical_json_digest(unstarted_exit)),
        ),
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(rel, PreemptibleTransitionCommitted) and rel.operation == "release"

    # Strict phase invariant checks on PreemptibleLease construction.
    with pytest.raises(ValidationError):
        PreemptibleLease(
            "idle_job",
            IDLE_INST,
            AGENT_INST,
            owner,
            "ARMED",
            NOW,
            NOW,
            (3,),
            Revision(1),
            Revision(1),
            Revision(1),
            gpu_fp,
            Revision(0),
            3,
            DIGEST_2,
            10.0,
            process_identity=None,
        )
    with pytest.raises(ValidationError):
        PreemptibleLease(
            "idle_job",
            IDLE_INST,
            AGENT_INST,
            owner,
            "RUNNING",
            NOW,
            NOW,
            (3,),
            Revision(1),
            Revision(1),
            Revision(1),
            gpu_fp,
            Revision(0),
            3,
            DIGEST_2,
            10.0,
            process_identity=guard_pi,
        )


def test_readonly_guard_creates_zero_files_or_locks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths = _make_paths(monkeypatch, tmp_path, "ro-fresh")
    ledger = CapacityLedger(paths, runtime_id=RUNTIME_ID)

    with read_only_guard("test_capacity_readonly"):
        occ = ledger.observe_readonly()
        assert occ.total_record_count == 0
        assert occ.held_gpu_ids == frozenset()
        assert ledger.binding_blockers(PROJ_A) == ()
        assert ledger.get_responsibility(AcquisitionId("1" * 32)) is None
        assert ledger.load_cpu_lane_policy().capacity == 1
        digest = ledger.capacity_digest_readonly()
        assert isinstance(digest, Digest)
        obs = ledger.observe_preemptible_lease_readonly()
        assert obs.present is False and obs.valid is False
    assert not paths.root.exists()

    # Initialize identity & slot & add a record, then verify binding_blockers under read_only_guard.
    ident = MachineIdentity(paths).load_or_initialize(now_iso=NOW)
    _bootstrap_lifecycle(paths, runtime_id=ident.runtime_id)
    ledger_ro = CapacityLedger(paths, runtime_id=ident.runtime_id)
    ledger_ro.run_cold_start_census()
    ledger_ro.initialize_preemptible_lease_slot(capabilities=LIVE_AGENT_CAP)
    res = ledger_ro.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
    assert isinstance(res, ReservedProvisional)
    before = sorted(p.relative_to(paths.root).as_posix() for p in paths.root.rglob("*"))
    with read_only_guard("test_capacity_readonly_populated"):
        assert ledger_ro.observe_readonly().held_gpu_ids == frozenset({0})
        blockers = ledger_ro.binding_blockers(PROJ_A, read_only=True)
        assert blockers == (ReasonRef("machine", "responsibility_active"),)
        assert ledger_ro.binding_blockers(PROJ_B, read_only=True) == ()
    after = sorted(p.relative_to(paths.root).as_posix() for p in paths.root.rglob("*"))
    assert before == after


def test_cpu_lane_blocks_preemptible_go_and_post_write_expiry_keeps_armed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths, ledger = _make_ledger(monkeypatch, tmp_path, "cpu-and-expiry")
    gpu_fp, cfg_digest = _write_idle_configs(paths)
    owner = _current_owner_identity()
    guard_pi = _guardian_identity(owner)
    ledger.set_cpu_lane_capacity(2)

    prep = ledger.begin_preemptible_lease(
        _make_prepare_req(owner=owner, gpu_fp=gpu_fp, config_digest=cfg_digest, expected_demand_revision=Revision(0)),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(prep, PreemptiblePrepareCommitted)
    act_req = _make_activate_req(
        owner=owner,
        process_identity=guard_pi,
        gpu_fp=gpu_fp,
        config_digest=cfg_digest,
        expected_record_rev=prep.slot.record_rev,
        expected_demand_revision=Revision(0),
    )

    # Inject a CPU-only capacity-held record directly on disk to test Check 7 cross-lane block.
    cpu_acq = AcquisitionId("2" * 32)
    cpu_rec = LocalResponsibilityRecord.from_dict(
        {
            "schema_version": 2,
            "acquisition_id": cpu_acq.value,
            "rev": 1,
            "state": "RESERVED_UNSENT",
            "capacity_held": True,
            "identity": {
                "runtime_id": RUNTIME_ID.value,
                "project_id": PROJ_B.value,
                "shared_root": os.fspath(SHARED_B),
                "machine_name": NODE_A.value,
                "binding_generation": GEN_1.value,
                "task_id": TASK_2.value,
                "group_name": None,
                "attempt_id": None,
                "attempt_number": None,
                "fencing_token": None,
            },
            "resources": {
                "lane": "cpu",
                "gpu_ids": None,
                "cpu_slots": 1,
                "admission_role": "primary",
                "admitted_as_borrow": False,
                "borrow_grant_id": None,
                "gpu_limit_gpus": None,
                "group_worker_set_epoch": None,
                "worker_state_epoch": None,
            },
            "send_gate": {
                "tx_id": None,
                "executor_epoch": None,
                "request_id": None,
                "committed_at": None,
            },
            "execution": {
                "launch_id": None,
                "launch_claimant": None,
                "process_identity": None,
                "process_created_at": None,
                "launch_unverifiable_intent_digest": None,
                "launch_unverifiable_reason": None,
                "detached_historical": False,
                "evidence_dir_created": False,
                "termination_decision_id": None,
                "termination_reason": None,
                "termination_requested_at": None,
                "local_exited_at": None,
                "local_exit_proof": None,
            },
            "settlement": {
                "shared_outcome": None,
                "shared_proof_kind": None,
                "shared_proof_ref": None,
                "shared_proof_digest": None,
                "shared_settled_at": None,
                "release_due_effect_id": None,
                "task_cleaned_tombstone": False,
            },
            "cleanup_receipt": None,
            "created_at": NOW,
            "updated_at": NOW,
        },
        expected_acquisition_id=cpu_acq,
    )
    paths.responsibilities_dir.mkdir(parents=True, exist_ok=True)
    paths.responsibility_file(cpu_acq).write_text(json.dumps(cpu_rec.to_dict()), encoding="utf-8")

    # Even though in-memory ledger didn't insert cpu_acq, Check 7 scans disk fresh and rejects GO.
    cpu_blocked = ledger.activate_preemptible_lease_and_send(
        act_req,
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        send_go=lambda: PreemptibleSendResult("sent"),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(cpu_blocked, PreemptibleActivateRejected)
    assert cpu_blocked.blocking_reasons == (MachineReasonCode.IDLE_GO_LANE_OCCUPIED.to_reason_ref(),)
    assert cpu_blocked.armed_written is False

    paths.responsibility_file(cpu_acq).unlink()

    # Post-write Check 4 expiry leaves lease.phase == "ARMED" on disk and never calls send_go().
    times = iter([100.0, 105.0])
    monkeypatch.setattr(time, "monotonic", lambda: next(times))
    exp_req = _make_activate_req(
        owner=owner,
        process_identity=guard_pi,
        gpu_fp=gpu_fp,
        config_digest=cfg_digest,
        expected_record_rev=prep.slot.record_rev,
        expected_demand_revision=Revision(0),
        expires_mono=102.0,
    )
    exp_res = ledger.activate_preemptible_lease_and_send(
        exp_req,
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        send_go=lambda: PreemptibleSendResult("sent"),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(exp_res, PreemptibleActivateRejected)
    assert exp_res.blocking_reasons == (MachineReasonCode.IDLE_GO_PERMIT_EXPIRED.to_reason_ref(),)
    assert exp_res.armed_written is True
    assert exp_res.send_status == "definitely_unsent"
    persisted = json.loads(paths.preemptible_lease_file.read_text(encoding="utf-8"))
    assert persisted["lease"]["phase"] == "ARMED"


# ---------------------------------------------------------------------------
# Astra Gate G1.5 Part B regression tests (M1, M2, M5, M6, M9, M10, M11)
# ---------------------------------------------------------------------------


def test_m1_fsync_failure_invalidates_admission_and_cross_instance_revalidation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # (1) Storage parent sync failure during demand_revision bump fails closed without creating a record.
    paths, ledger = _make_ledger(monkeypatch, tmp_path, "m1-fsync")
    real_fsync = capacity_mod.fsync_directory
    real_os_fsync = storage_store.os.fsync
    root_stat = os.stat(paths.root)

    def _boom_root_os_fsync(fd: int) -> None:
        st = os.fstat(fd)
        if (st.st_dev, st.st_ino) == (root_stat.st_dev, root_stat.st_ino):
            raise OSError("injected root fsync failure")
        real_os_fsync(fd)

    monkeypatch.setattr(storage_store.os, "fsync", _boom_root_os_fsync)
    bump_rej = ledger.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
    monkeypatch.setattr(storage_store.os, "fsync", real_os_fsync)
    assert isinstance(bump_rej, ReserveRejected)
    assert bump_rej.reason == MachineReasonCode.CAPACITY_UNCERTAIN.to_reason_ref()
    assert len(list(paths.responsibilities_dir.glob("*.json"))) == 0

    # (1b) fsync_directory failure on responsibilities_dir after create_if_absent_json invalidates admission.
    def _boom_fsync(path: Path) -> None:
        if path == paths.responsibilities_dir:
            raise OSError("injected fsync failure")
        real_fsync(path)

    monkeypatch.setattr(capacity_mod, "fsync_directory", _boom_fsync)
    with pytest.raises(OSError, match="injected fsync failure"):
        ledger.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
    monkeypatch.setattr(capacity_mod, "fsync_directory", real_fsync)

    summary = ledger.census_summary()
    assert summary.census_complete is False
    assert summary.capacity_uncertain is True
    assert summary.backpressure_active is True

    retry = ledger.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
    assert isinstance(retry, ReserveRejected)
    assert retry.reason == MachineReasonCode.CENSUS_INCOMPLETE.to_reason_ref()
    assert len(list(paths.responsibilities_dir.glob("*.json"))) == 1

    # Reconciling via cold-start census recovers the persisted file and blocks GPU 0.
    reconciled = ledger.run_cold_start_census()
    assert isinstance(reconciled, CensusSummary)
    assert reconciled.total_records == 1
    assert reconciled.capacity_uncertain is False
    dup = ledger.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
    assert isinstance(dup, ReserveRejected)

    # (2) Two CapacityLedger instances A and B on the same root never double-sell GPU, CPU, quota, or cap.
    shared_paths = _make_paths(monkeypatch, tmp_path, "m1-dual")
    _bootstrap_lifecycle(shared_paths)
    ledger_a = CapacityLedger(shared_paths, runtime_id=RUNTIME_ID, max_records=2)
    ledger_b = CapacityLedger(shared_paths, runtime_id=RUNTIME_ID, max_records=2)
    ledger_a.set_cpu_lane_capacity(1)
    assert isinstance(ledger_a.run_cold_start_census(), CensusSummary)
    assert isinstance(ledger_b.run_cold_start_census(), CensusSummary)
    assert isinstance(ledger_a.initialize_preemptible_lease_slot(capabilities=LIVE_AGENT_CAP), PreemptibleLeaseSlot)

    sale_a = ledger_a.reserve_provisional(_gpu_req(gpu_ids=(0,), gpu_limit_gpus=1), capabilities=LIVE_AGENT_CAP)
    assert isinstance(sale_a, ReservedProvisional)
    sale_b_gpu = ledger_b.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
    assert isinstance(sale_b_gpu, ReserveRejected)
    sale_b_quota = ledger_b.reserve_provisional(
        _gpu_req(gpu_ids=(1,), gpu_limit_gpus=1),
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(sale_b_quota, ReserveRejected)

    cpu_b = ledger_b.reserve_provisional(_cpu_req(cpu_slots=1), capabilities=LIVE_AGENT_CAP)
    assert isinstance(cpu_b, ReservedProvisional)
    cpu_a = ledger_a.reserve_provisional(_cpu_req(cpu_slots=1), capabilities=LIVE_AGENT_CAP)
    assert isinstance(cpu_a, ReserveRejected)

    # Cap=2 reached across A+B: A sees B's record and rejects a third reservation.
    cap_a = ledger_a.reserve_provisional(
        _gpu_req(project_id=PROJ_B, shared_root=SHARED_B, gpu_ids=(2,)),
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(cap_a, ReserveRejected)
    assert cap_a.reason == MachineReasonCode.BACKPRESSURE_CAP_EXCEEDED.to_reason_ref()


def _advance_to_terminating(ledger: CapacityLedger, acq_id: AcquisitionId) -> LocalResponsibilityRecord:
    g = ledger.commit_send_gate(
        acq_id,
        ExpectedRevision(Revision(1)),
        capabilities=LIVE_AGENT_CAP,
        tx_id=TX_1,
        epoch=EPOCH_1,
        request_id=REQ_1,
    )
    assert isinstance(g, SendGateCommitted)
    t1 = ledger.apply_transition(
        acq_id,
        ExpectedRevision(Revision(2)),
        MarkClaimCommitted(
            attempt_id=ATT_1,
            attempt_number=1,
            fencing_token=FencingToken(7),
            claim_tx_id=TX_1,
        ),
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(t1, TransitionApplied)
    t2 = ledger.apply_transition(
        acq_id,
        ExpectedRevision(Revision(3)),
        MarkLaunchAuthorized(launch_id=LAUNCH_1, evidence_dir_created=True),
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(t2, TransitionApplied)
    t3 = ledger.apply_transition(
        acq_id,
        ExpectedRevision(Revision(4)),
        MarkLive(
            process_identity=ProcessIdentity(
                host_id=HOST_ID,
                boot_id=BOOT_ID,
                pid_ns=12345,
                wrapper_pid=100,
                wrapper_start_ticks=10,
                process_group_id=101,
                process_group_start_ticks=11,
            ),
            process_created_at=NOW,
        ),
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(t3, TransitionApplied)
    t4 = ledger.apply_transition(
        acq_id,
        ExpectedRevision(Revision(5)),
        MarkTerminating(decision_id="dec-cancel", cause="cancel"),
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(t4, TransitionApplied)
    assert t4.record.rev == 6
    return t4.record


def test_m2_tampered_terminating_as_exit_or_reserved_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Counterexample 1: rev-6 TERMINATING tampered to EXIT_AWAITING_SHARED + capacity_held=False.
    paths1, ledger1 = _make_ledger(monkeypatch, tmp_path, "m2-term-exit")
    gpu_fp1, cfg_digest1 = _write_idle_configs(paths1)
    owner = _current_owner_identity()
    guard_pi = _guardian_identity(owner)
    act_req1 = _make_activate_req(
        owner=owner,
        process_identity=guard_pi,
        gpu_fp=gpu_fp1,
        config_digest=cfg_digest1,
        expected_record_rev=Revision(2),
    )

    res1 = ledger1.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
    assert isinstance(res1, ReservedProvisional)
    term1 = _advance_to_terminating(ledger1, res1.record.acquisition_id)
    target1 = paths1.responsibility_file(term1.acquisition_id)
    payload1 = json.loads(target1.read_text(encoding="utf-8"))
    payload1["state"] = "EXIT_AWAITING_SHARED"
    payload1["capacity_held"] = False
    target1.write_text(json.dumps(payload1), encoding="utf-8")

    summary1 = ledger1.run_cold_start_census()
    assert isinstance(summary1, CensusSummary)
    assert summary1.capacity_uncertain is True
    assert summary1.backpressure_active is True
    assert summary1.drain_shared_count == 0
    assert summary1.hot_count == 0
    assert target1.name in summary1.corrupt_files

    rej1 = ledger1.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
    assert isinstance(rej1, ReserveRejected)
    assert rej1.reason == MachineReasonCode.CAPACITY_UNCERTAIN.to_reason_ref()

    go1 = ledger1.activate_preemptible_lease_and_send(
        act_req1,
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        send_go=lambda: PreemptibleSendResult("sent"),
    )
    assert isinstance(go1, PreemptibleActivateRejected)

    with pytest.raises(ResponsibilityTransitionError) as exc1:
        ledger1.apply_transition(
            term1.acquisition_id,
            ExpectedRevision(Revision(6)),
            MarkLocalExited(exit_proof={"exit_code": 0}, reason=ReasonRef("execution", "exited")),
            capabilities=LIVE_AGENT_CAP,
        )
    assert exc1.value.code == "state_invariant_violated"
    assert target1.exists()
    assert ledger1.census_summary().capacity_uncertain is True

    # Counterexample 2: same rev-6 TERMINATING tampered to RESERVED_UNSENT (capacity_held left True).
    paths2, ledger2 = _make_ledger(monkeypatch, tmp_path, "m2-term-unsent")
    gpu_fp2, cfg_digest2 = _write_idle_configs(paths2)
    act_req2 = _make_activate_req(
        owner=owner,
        process_identity=guard_pi,
        gpu_fp=gpu_fp2,
        config_digest=cfg_digest2,
        expected_record_rev=Revision(2),
    )

    res2 = ledger2.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
    assert isinstance(res2, ReservedProvisional)
    term2 = _advance_to_terminating(ledger2, res2.record.acquisition_id)
    target2 = paths2.responsibility_file(term2.acquisition_id)
    payload2 = json.loads(target2.read_text(encoding="utf-8"))
    payload2["state"] = "RESERVED_UNSENT"
    target2.write_text(json.dumps(payload2), encoding="utf-8")

    summary2 = ledger2.run_cold_start_census()
    assert isinstance(summary2, CensusSummary)
    assert summary2.capacity_uncertain is True
    assert summary2.backpressure_active is True
    assert summary2.hot_count == 0
    assert target2.name in summary2.corrupt_files

    with pytest.raises(ResponsibilityTransitionError) as exc2:
        ledger2.release_unprepared_offer(
            term2.acquisition_id,
            ExpectedRevision(Revision(6)),
            capabilities=LIVE_AGENT_CAP,
            expected=ReservationMatch(
                project_id=PROJ_A,
                binding_generation=GEN_1,
                task_id=TASK_1,
                lane="gpu",
                gpu_ids=(0,),
            ),
        )
    assert exc2.value.code == "state_invariant_violated"
    assert target2.exists()
    assert ledger2.census_summary().capacity_uncertain is True

    rej2 = ledger2.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
    assert isinstance(rej2, ReserveRejected)
    assert rej2.reason == MachineReasonCode.CAPACITY_UNCERTAIN.to_reason_ref()

    go2 = ledger2.activate_preemptible_lease_and_send(
        act_req2,
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        send_go=lambda: PreemptibleSendResult("sent"),
    )
    assert isinstance(go2, PreemptibleActivateRejected)

    # Valid unstarted closure still passes cold census and frees GPU 0 for reuse.
    paths3, ledger3 = _make_ledger(monkeypatch, tmp_path, "m2-unstarted-ok")
    res3 = ledger3.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
    assert isinstance(res3, ReservedProvisional)
    g3 = ledger3.commit_send_gate(
        res3.record.acquisition_id,
        ExpectedRevision(Revision(1)),
        capabilities=LIVE_AGENT_CAP,
        tx_id=TX_1,
        epoch=EPOCH_1,
        request_id=REQ_1,
    )
    assert isinstance(g3, SendGateCommitted)
    c3 = ledger3.apply_transition(
        res3.record.acquisition_id,
        ExpectedRevision(Revision(2)),
        MarkClaimCommitted(
            attempt_id=ATT_1,
            attempt_number=1,
            fencing_token=FencingToken(7),
            claim_tx_id=TX_1,
        ),
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(c3, TransitionApplied)
    u3 = ledger3.apply_transition(
        res3.record.acquisition_id,
        ExpectedRevision(Revision(3)),
        MarkUnstartedClosed(aborted_digest=None, shared_settled=False),
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(u3, TransitionApplied)
    assert u3.record.state is LocalResponsibilityState.EXIT_AWAITING_SHARED
    assert u3.record.capacity_held is False

    summary3 = ledger3.run_cold_start_census()
    assert isinstance(summary3, CensusSummary)
    assert summary3.capacity_uncertain is False
    assert summary3.drain_shared_count == 1
    assert summary3.corrupt_files == ()
    assert isinstance(
        ledger3.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP), ReservedProvisional
    )


def test_m2_tampered_shared_settled_record_blocks_census_and_admission(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths, ledger = _make_ledger(monkeypatch, tmp_path, "m2-tamper")
    res = ledger.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
    assert isinstance(res, ReservedProvisional)
    target = paths.responsibility_file(res.record.acquisition_id)
    payload = json.loads(target.read_text(encoding="utf-8"))
    payload["state"] = "SHARED_SETTLED"
    payload["capacity_held"] = False
    target.write_text(json.dumps(payload), encoding="utf-8")

    summary = ledger.run_cold_start_census()
    assert isinstance(summary, CensusSummary)
    assert summary.capacity_uncertain is True
    assert summary.cleanup_count == 0
    assert target.name in summary.corrupt_files

    rej = ledger.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
    assert isinstance(rej, ReserveRejected)
    assert rej.reason == MachineReasonCode.CAPACITY_UNCERTAIN.to_reason_ref()


def test_m5_strict_exit_receipt_and_unknown_outcome_validation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths, ledger = _make_ledger(monkeypatch, tmp_path, "m5-idle")
    gpu_fp, cfg_digest = _write_idle_configs(paths)
    owner = _current_owner_identity()
    guard_pi = _guardian_identity(owner)
    prep = ledger.begin_preemptible_lease(
        _make_prepare_req(owner=owner, gpu_fp=gpu_fp, config_digest=cfg_digest),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(prep, PreemptiblePrepareCommitted)
    act = ledger.activate_preemptible_lease_and_send(
        _make_activate_req(
            owner=owner,
            process_identity=guard_pi,
            gpu_fp=gpu_fp,
            config_digest=cfg_digest,
            expected_record_rev=prep.slot.record_rev,
        ),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        send_go=lambda: PreemptibleSendResult("sent"),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(act, PreemptibleActivated)
    unk_receipt = _make_exit_receipt(kind="unknown", reason="guardian_lost_after_g")
    retry = _make_retry_receipt(
        outcome="unknown",
        exit_code=None,
        terminal_receipt_digest=Digest(canonical_json_digest(unk_receipt)),
    )

    bad_records: list[dict[str, object]] = [
        {"alive": True},
        _make_exit_receipt(idle_instance_id=IdleInstanceId("idle-other")),
        _make_exit_receipt(runtime_id=RuntimeId("b" * 64)),
        _make_exit_receipt(pgid_absent_verified=False),
        {k: v for k, v in _make_exit_receipt().items() if k != "pgid_absent_verified"},
        _make_exit_receipt(exit_code=True),  # type: ignore[arg-type]
        _make_exit_receipt(kind="unstarted_sealed", sender_sealed=False),
        _make_exit_receipt(kind="unknown", process_group_id=9999, process_group_start_ticks=99),
    ]
    for bad_exit in bad_records:
        rej = ledger.release_preemptible_lease(
            IDLE_INST,
            expected_record_rev=ExpectedRevision(act.slot.record_rev),
            exit_receipt=bad_exit,
            retry_receipt=retry,
            capabilities=LIVE_AGENT_CAP,
        )
        assert isinstance(rej, PreemptibleTransitionRejected) and rej.operation == "release"
        assert ledger.observe_preemptible_lease_readonly().slot is not None
        assert ledger.observe_preemptible_lease_readonly().slot.lease is not None  # type: ignore[union-attr]

    # Valid "unknown" exit receipt releases ARMED lease cleanly preserving demand_revision.
    rel = ledger.release_preemptible_lease(
        IDLE_INST,
        expected_record_rev=ExpectedRevision(act.slot.record_rev),
        exit_receipt=unk_receipt,
        retry_receipt=retry,
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(rel, PreemptibleTransitionCommitted) and rel.operation == "release"
    assert rel.slot.lease is None
    assert rel.slot.retry_receipt == retry
    assert paths.preemptible_lease_file.exists()


def test_m6_failed_conditional_unlink_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths, ledger = _make_ledger(monkeypatch, tmp_path, "m6-unlink")
    real_unlink = capacity_mod.unlink_if_same_inode

    def _replace_then_unlink(path: Path, dev: int, ino: int, *, sync_parent: bool = True) -> bool:
        tmp_copy = path.with_suffix(".swap")
        tmp_copy.write_bytes(path.read_bytes())
        os.replace(tmp_copy, path)
        return real_unlink(path, dev, ino, sync_parent=sync_parent)

    # (1) release_unprepared_offer on replaced inode returns OfferCasConflict and latches uncertainty.
    res = ledger.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
    assert isinstance(res, ReservedProvisional)
    monkeypatch.setattr(capacity_mod, "unlink_if_same_inode", _replace_then_unlink)
    rel = ledger.release_unprepared_offer(
        res.record.acquisition_id,
        ExpectedRevision(Revision(1)),
        capabilities=LIVE_AGENT_CAP,
        expected=ReservationMatch(
            project_id=PROJ_A,
            binding_generation=GEN_1,
            task_id=TASK_1,
            lane="gpu",
            gpu_ids=(0,),
        ),
    )
    monkeypatch.setattr(capacity_mod, "unlink_if_same_inode", real_unlink)
    assert isinstance(rel, OfferCasConflict)
    assert paths.responsibility_file(res.record.acquisition_id).exists()
    assert ledger.census_summary().capacity_uncertain is True
    assert ledger.census_summary().total_records == 1

    # (2) apply_transition unlink (MarkClaimProvenNoEffect) on replaced inode returns TransitionCasConflict.
    assert isinstance(ledger.run_cold_start_census(), CensusSummary)
    gate = ledger.commit_send_gate(
        res.record.acquisition_id,
        ExpectedRevision(Revision(1)),
        capabilities=LIVE_AGENT_CAP,
        tx_id=TX_1,
        epoch=EPOCH_1,
        request_id=REQ_1,
    )
    assert isinstance(gate, SendGateCommitted)
    monkeypatch.setattr(capacity_mod, "unlink_if_same_inode", _replace_then_unlink)
    trans = ledger.apply_transition(
        res.record.acquisition_id,
        ExpectedRevision(Revision(2)),
        MarkClaimProvenNoEffect(tx_id=TX_1, reconcile_proof={"decision": "rejected"}),
        capabilities=LIVE_AGENT_CAP,
    )
    monkeypatch.setattr(capacity_mod, "unlink_if_same_inode", real_unlink)
    assert isinstance(trans, TransitionCasConflict)
    assert paths.responsibility_file(res.record.acquisition_id).exists()
    assert ledger.census_summary().capacity_uncertain is True

    # (3) Concurrent disappearance returns TransitionNotFound (never RecordUnlinked).
    assert isinstance(ledger.run_cold_start_census(), CensusSummary)

    def _delete_then_unlink(path: Path, dev: int, ino: int, *, sync_parent: bool = True) -> bool:
        path.unlink()
        return real_unlink(path, dev, ino, sync_parent=sync_parent)

    monkeypatch.setattr(capacity_mod, "unlink_if_same_inode", _delete_then_unlink)
    gone = ledger.apply_transition(
        res.record.acquisition_id,
        ExpectedRevision(Revision(2)),
        MarkClaimProvenNoEffect(tx_id=TX_1, reconcile_proof={"decision": "rejected"}),
        capabilities=LIVE_AGENT_CAP,
    )
    monkeypatch.setattr(capacity_mod, "unlink_if_same_inode", real_unlink)
    assert isinstance(gone, TransitionNotFound)
    assert ledger.census_summary().capacity_uncertain is True


def test_m9_hard_4096_cap_and_tmp_symlink_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths = _make_paths(monkeypatch, tmp_path, "m9-cap")
    with pytest.raises(ValueError):
        CapacityLedger(paths, runtime_id=RUNTIME_ID, max_records=4097)

    class _OversizedLedger(CapacityLedger):
        MAX_RESPONSIBILITY_RECORDS = 4097

    with pytest.raises(ValueError):
        _OversizedLedger(paths, runtime_id=RUNTIME_ID)

    ledger = CapacityLedger(paths, runtime_id=RUNTIME_ID)
    _bootstrap_lifecycle(paths)
    gpu_fp, cfg_digest = _write_idle_configs(paths)
    owner = _current_owner_identity()
    guard_pi = _guardian_identity(owner)
    paths.responsibilities_dir.mkdir(parents=True, exist_ok=True)
    assert isinstance(ledger.run_cold_start_census(), CensusSummary)
    assert isinstance(ledger.initialize_preemptible_lease_slot(capabilities=LIVE_AGENT_CAP), PreemptibleLeaseSlot)
    prep = ledger.begin_preemptible_lease(
        _make_prepare_req(owner=owner, gpu_fp=gpu_fp, config_digest=cfg_digest),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(prep, PreemptiblePrepareCommitted)
    act_req = _make_activate_req(
        owner=owner,
        process_identity=guard_pi,
        gpu_fp=gpu_fp,
        config_digest=cfg_digest,
        expected_record_rev=prep.slot.record_rev,
    )

    # Real staging filenames from storage.store._make_tmp_name_bytes for short, boundary, and long IDs.
    staged_paths: list[Path] = []
    for length in (1, 32, 58, 59, 60, 61, 62, 63, 64, 80, 128):
        target_name = f"{'a' * length}.json"
        tmp_name = os.fsdecode(storage_store._make_tmp_name_bytes(target_name))
        tmp_path_file = paths.responsibilities_dir / tmp_name
        tmp_path_file.write_text("{partial", encoding="utf-8")
        staged_paths.append(tmp_path_file)

    # Also capture a real staging file name created by atomic_replace_json (interrupted replace).
    real_target = paths.responsibilities_dir / f"{'b' * 32}.json"
    captured_stage_names: list[str] = []

    def _capture_stage(_stat: os.stat_result) -> None:
        for entry in paths.responsibilities_dir.iterdir():
            if entry.name.startswith(f".{'b' * 32}.json."):
                captured_stage_names.append(entry.name)

    atomic_replace_json(real_target, {"placeholder": True}, max_bytes=4096, before_replace=_capture_stage)
    assert len(captured_stage_names) == 1
    interrupted_stage = paths.responsibilities_dir / captured_stage_names[0]
    interrupted_stage.write_text("{partial", encoding="utf-8")
    real_target.unlink()
    staged_paths.append(interrupted_stage)

    # Regular real staging files MUST NOT corrupt census, block Idle GO, or block admission.
    clean_summary = ledger.run_cold_start_census()
    assert isinstance(clean_summary, CensusSummary)
    assert clean_summary.capacity_uncertain is False
    assert clean_summary.backpressure_active is False
    assert clean_summary.corrupt_files == ()

    go_ok = ledger.activate_preemptible_lease_and_send(
        act_req,
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        send_go=lambda: PreemptibleSendResult("sent"),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(go_ok, PreemptibleActivated)

    m9_exit = _make_exit_receipt()
    assert isinstance(
        ledger.release_preemptible_lease(
            IDLE_INST,
            expected_record_rev=ExpectedRevision(go_ok.slot.record_rev),
            exit_receipt=m9_exit,
            retry_receipt=_make_retry_receipt(terminal_receipt_digest=Digest(canonical_json_digest(m9_exit))),
            capabilities=LIVE_AGENT_CAP,
        ),
        PreemptibleTransitionCommitted,
    )
    reserved = ledger.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
    assert isinstance(reserved, ReservedProvisional)
    assert isinstance(
        ledger.release_unprepared_offer(
            reserved.record.acquisition_id,
            ExpectedRevision(Revision(1)),
            capabilities=LIVE_AGENT_CAP,
            expected=ReservationMatch(
                project_id=PROJ_A,
                binding_generation=GEN_1,
                task_id=TASK_1,
                lane="gpu",
                gpu_ids=(0,),
            ),
        ),
        OfferReleased,
    )

    # Symlink, directory, and unrelated/malformed temp names (including missing .json suffix and >64-char prefix)
    # MUST fail closed and block census and admission.
    valid_stage_name = os.fsdecode(storage_store._make_tmp_name_bytes(f"{'a' * 32}.json"))
    for p in staged_paths:
        p.unlink()

    bad_entries: list[tuple[str, str]] = [
        (".stale.tmp", "file"),
        (f".acq12345.{'0' * 32}.tmp", "file"),
        (f".{'a' * 64}.json.{'0' * 32}.tmp", "file"),
        (f"..json.{'0' * 32}.tmp", "file"),
        (f"...json.{'0' * 32}.tmp", "file"),
        (valid_stage_name, "symlink"),
        (valid_stage_name, "dir"),
    ]
    for bad_name, kind in bad_entries:
        bad_path = paths.responsibilities_dir / bad_name
        if kind == "file":
            bad_path.write_text("{partial", encoding="utf-8")
        elif kind == "symlink":
            bad_path.symlink_to(tmp_path / "missing-target")
        else:
            bad_path.mkdir()
        bad_summary = ledger.run_cold_start_census()
        assert isinstance(bad_summary, CensusSummary)
        assert bad_summary.capacity_uncertain is True, (bad_name, kind)
        assert bad_summary.backpressure_active is True, (bad_name, kind)
        assert bad_name in bad_summary.corrupt_files, (bad_name, kind)
        rej = ledger.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
        assert isinstance(rej, ReserveRejected), (bad_name, kind)
        assert rej.reason == MachineReasonCode.CAPACITY_UNCERTAIN.to_reason_ref()
        if kind == "dir":
            bad_path.rmdir()
        else:
            bad_path.unlink()


def test_m10_read_census_readonly_cache_reuse_and_check7_short_circuit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # (1) read_census on absent root under read_only_guard creates zero files or locks.
    absent_paths = _make_paths(monkeypatch, tmp_path, "m10-absent")
    absent_ledger = CapacityLedger(absent_paths, runtime_id=RUNTIME_ID)
    with read_only_guard("m10_read_census_absent"):
        snap = absent_ledger.read_census()
    assert isinstance(snap, CensusSnapshot)
    assert snap.summary.total_records == 0
    assert not absent_paths.root.exists()

    # (2) Calling read_census immediately after cold-start census performs zero JSON reads.
    paths, ledger = _make_ledger(monkeypatch, tmp_path, "m10-cache")
    r1 = ledger.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
    r2 = ledger.reserve_provisional(_gpu_req(gpu_ids=(1,)), capabilities=LIVE_AGENT_CAP)
    assert isinstance(r1, ReservedProvisional)
    assert isinstance(r2, ReservedProvisional)
    assert isinstance(ledger.run_cold_start_census(), CensusSummary)

    json_reads = 0
    real_read_at = capacity_mod.read_json_limited_at

    def _counting_read(*args: object, **kwargs: object) -> object:
        nonlocal json_reads
        json_reads += 1
        return real_read_at(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(capacity_mod, "read_json_limited_at", _counting_read)
    cached_snap = ledger.read_census()
    assert isinstance(cached_snap, CensusSnapshot)
    assert cached_snap.summary.total_records == 2
    assert json_reads == 0

    # (3) activate_preemptible_lease_and_send Check 7 performs a fresh scan and short-circuits on the first held record.
    gpu_fp, cfg_digest = _write_idle_configs(paths)
    owner = _current_owner_identity()
    guard_pi = _guardian_identity(owner)
    prep = ledger.begin_preemptible_lease(
        _make_prepare_req(owner=owner, gpu_fp=gpu_fp, config_digest=cfg_digest, expected_demand_revision=Revision(2)),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(prep, PreemptiblePrepareRejected)
    act_req = _make_activate_req(
        owner=owner,
        process_identity=guard_pi,
        gpu_fp=gpu_fp,
        config_digest=cfg_digest,
        expected_record_rev=Revision(2),
        expected_demand_revision=Revision(2),
    )
    json_reads = 0
    go_res = ledger.activate_preemptible_lease_and_send(
        act_req,
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        send_go=lambda: PreemptibleSendResult("sent"),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(go_res, PreemptibleActivateRejected)
    assert MachineReasonCode.IDLE_GO_LANE_OCCUPIED.to_reason_ref() in go_res.blocking_reasons
    assert json_reads == 1


def test_m11_provisional_request_admission_role_consistency() -> None:
    for role, flag in (("borrow", False), ("primary", True)):
        with pytest.raises(ValidationError) as exc_info:
            _gpu_req(admission_role=role, admitted_as_borrow=flag)
        assert exc_info.value.code == "admission_role_borrow_mismatch"


def test_m2_r3_live_and_terminating_reject_unstarted_exit_proof_and_tampered_disk(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    scope = os_env.current_process_scope()
    host_id = HostId(scope.host_id)
    boot_id = BootId(scope.boot_id)
    proc = subprocess.Popen(
        ["sleep", "60"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        initial_status = os_env.observe_exact_process(proc.pid, 0, expected_boot_id=boot_id.value)
        assert initial_status.stat is not None
        start_ticks = initial_status.stat.start_time_ticks
        assert os_env.observe_exact_process(proc.pid, start_ticks, expected_boot_id=boot_id.value).state == "alive"
        live_identity = ProcessIdentity(
            host_id=host_id,
            boot_id=boot_id,
            pid_ns=scope.pid_ns_inode,
            wrapper_pid=proc.pid,
            wrapper_start_ticks=start_ticks,
            process_group_id=proc.pid,
            process_group_start_ticks=start_ticks,
        )

        # Constructing MarkLocalExited with unstarted_closed proof is rejected immediately.
        with pytest.raises(ResponsibilityTransitionError) as exc_ctor:
            MarkLocalExited(
                exit_proof={"unstarted_closed": True},
                reason=ReasonRef("execution", "unstarted_closed"),
            )
        assert exc_ctor.value.code == "invalid_local_exit_proof"

        # LIVE (rev 5): bypassed MarkLocalExited with unstarted_closed proof leaves disk, rev, and census intact.
        paths, ledger = _make_ledger(monkeypatch, tmp_path, "m2-r3-live-proof")
        gpu_fp, cfg_digest = _write_idle_configs(paths)
        owner = _current_owner_identity()
        guard_pi = _guardian_identity(owner)
        act_req = _make_activate_req(
            owner=owner,
            process_identity=guard_pi,
            gpu_fp=gpu_fp,
            config_digest=cfg_digest,
            expected_record_rev=Revision(2),
        )

        res = ledger.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
        assert isinstance(res, ReservedProvisional)
        acq_id = res.record.acquisition_id
        assert isinstance(
            ledger.commit_send_gate(
                acq_id,
                ExpectedRevision(Revision(1)),
                capabilities=LIVE_AGENT_CAP,
                tx_id=TX_1,
                epoch=EPOCH_1,
                request_id=REQ_1,
            ),
            SendGateCommitted,
        )
        assert isinstance(
            ledger.apply_transition(
                acq_id,
                ExpectedRevision(Revision(2)),
                MarkClaimCommitted(
                    attempt_id=ATT_1,
                    attempt_number=1,
                    fencing_token=FencingToken(7),
                    claim_tx_id=TX_1,
                ),
                capabilities=LIVE_AGENT_CAP,
            ),
            TransitionApplied,
        )
        assert isinstance(
            ledger.apply_transition(
                acq_id,
                ExpectedRevision(Revision(3)),
                MarkLaunchAuthorized(launch_id=LAUNCH_1, evidence_dir_created=True),
                capabilities=LIVE_AGENT_CAP,
            ),
            TransitionApplied,
        )
        live_res = ledger.apply_transition(
            acq_id,
            ExpectedRevision(Revision(4)),
            MarkLive(process_identity=live_identity, process_created_at=NOW),
            capabilities=LIVE_AGENT_CAP,
        )
        assert isinstance(live_res, TransitionApplied)
        assert live_res.record.rev == 5
        assert live_res.record.state is LocalResponsibilityState.LIVE

        target = paths.responsibility_file(acq_id)
        live_bytes = target.read_bytes()
        bypassed_unstarted = MarkLocalExited(exit_proof={"exit_code": 0}, reason=ReasonRef("execution", "exited"))
        object.__setattr__(bypassed_unstarted, "exit_proof", {"unstarted_closed": True})
        with pytest.raises(ResponsibilityTransitionError) as exc_live:
            ledger.apply_transition(
                acq_id,
                ExpectedRevision(Revision(5)),
                bypassed_unstarted,
                capabilities=LIVE_AGENT_CAP,
            )
        assert exc_live.value.code == "invalid_local_exit_proof"
        assert target.read_bytes() == live_bytes
        live_loaded = LocalResponsibilityRecord.from_dict(read_json_limited(target, max_bytes=65_536))
        assert live_loaded.rev == 5
        assert live_loaded.state is LocalResponsibilityState.LIVE
        live_census = ledger.run_cold_start_census()
        assert isinstance(live_census, CensusSummary)
        assert live_census.census_complete is True
        assert live_census.capacity_uncertain is False
        assert live_census.hot_count == 1
        assert live_census.drain_shared_count == 0
        assert isinstance(
            ledger.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP), ReserveRejected
        )
        assert os_env.observe_exact_process(proc.pid, start_ticks, expected_boot_id=boot_id.value).state == "alive"

        # TERMINATING (rev 6): same rejection holds with unchanged disk bytes, rev, HOT count, and blocked resale.
        term_res = ledger.apply_transition(
            acq_id,
            ExpectedRevision(Revision(5)),
            MarkTerminating(decision_id="dec-cancel", cause="cancel"),
            capabilities=LIVE_AGENT_CAP,
        )
        assert isinstance(term_res, TransitionApplied)
        assert term_res.record.rev == 6
        assert term_res.record.state is LocalResponsibilityState.TERMINATING
        term_bytes = target.read_bytes()
        for bad_proof in ({"unstarted_closed": True}, {"unstarted_closed": False}):
            bypassed_term = MarkLocalExited(exit_proof={"exit_code": 0}, reason=ReasonRef("execution", "exited"))
            object.__setattr__(bypassed_term, "exit_proof", bad_proof)
            with pytest.raises(ResponsibilityTransitionError) as exc_term:
                ledger.apply_transition(
                    acq_id,
                    ExpectedRevision(Revision(6)),
                    bypassed_term,
                    capabilities=LIVE_AGENT_CAP,
                )
            assert exc_term.value.code == "invalid_local_exit_proof"
            assert target.read_bytes() == term_bytes
        term_loaded = LocalResponsibilityRecord.from_dict(read_json_limited(target, max_bytes=65_536))
        assert term_loaded.rev == 6
        assert term_loaded.state is LocalResponsibilityState.TERMINATING
        term_census = ledger.run_cold_start_census()
        assert isinstance(term_census, CensusSummary)
        assert term_census.census_complete is True
        assert term_census.capacity_uncertain is False
        assert term_census.hot_count == 1
        assert term_census.drain_shared_count == 0
        assert isinstance(
            ledger.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP), ReserveRejected
        )
        assert os_env.observe_exact_process(proc.pid, start_ticks, expected_boot_id=boot_id.value).state == "alive"

        # Tampered disk file pairing EXIT_AWAITING_SHARED + unstarted_closed proof + bound process_identity
        # fails closed in cold census, blocks resale and Idle GO, and rejects direct mutation.
        raw_payload = dict(read_json_limited(target, max_bytes=65_536))
        assert isinstance(raw_payload["execution"], dict)
        tampered_exec = dict(raw_payload["execution"])
        tampered_exec["local_exited_at"] = NOW
        tampered_exec["local_exit_proof"] = {"unstarted_closed": True}
        raw_payload["state"] = "EXIT_AWAITING_SHARED"
        raw_payload["capacity_held"] = False
        raw_payload["execution"] = tampered_exec
        atomic_replace_json(target, raw_payload, max_bytes=65_536)

        tampered_census = ledger.run_cold_start_census()
        assert isinstance(tampered_census, CensusSummary)
        assert tampered_census.capacity_uncertain is True
        assert tampered_census.backpressure_active is True
        assert tampered_census.hot_count == 0
        assert tampered_census.drain_shared_count == 0
        assert target.name in tampered_census.corrupt_files

        resale_rej = ledger.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
        assert isinstance(resale_rej, ReserveRejected)
        assert resale_rej.reason == MachineReasonCode.CAPACITY_UNCERTAIN.to_reason_ref()

        go_rej = ledger.activate_preemptible_lease_and_send(
            act_req,
            capabilities=LIVE_AGENT_CAP,
            handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
            send_go=lambda: PreemptibleSendResult("sent"),
        )
        assert isinstance(go_rej, PreemptibleActivateRejected)

        with pytest.raises(ResponsibilityTransitionError) as exc_mut:
            ledger.apply_transition(
                acq_id,
                ExpectedRevision(Revision(6)),
                MarkSharedSettled(
                    shared_outcome="succeeded",
                    shared_proof_kind="terminal_attempt",
                    shared_proof_ref="tx-term-tampered",
                    shared_proof_digest=DIGEST_2,
                ),
                capabilities=LIVE_AGENT_CAP,
            )
        assert exc_mut.value.code == "state_invariant_violated"
        assert target.exists()
        assert ledger.census_summary().capacity_uncertain is True
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5.0)


# ---------------------------------------------------------------------------
# Astra Step 3 R1 regressions (P0 #1, P1 #2/#3/#4/#5/#8, P2 #12/#13)
# ---------------------------------------------------------------------------


def test_r1_p0_1_slot_first_install_crash_resume_loss_and_legacy_cutover(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # (1) Pre-lifecycle refusal: bootstrap marker alone or empty root cannot create slot before lifecycle.json.
    p_pre = _make_paths(monkeypatch, tmp_path, "r1-p0-pre-life")
    l_pre = CapacityLedger(p_pre, runtime_id=RUNTIME_ID)
    assert isinstance(l_pre.run_cold_start_census(), CensusSummary)
    with pytest.raises(ResponsibilityTransitionError) as pre_exc:
        l_pre.initialize_preemptible_lease_slot(capabilities=LIVE_AGENT_CAP)
    assert pre_exc.value.code == "preemptible_lease_before_lifecycle"
    assert not p_pre.preemptible_lease_file.exists()

    # (2) Crash BEFORE initial slot creation (marker present, slot absent) is resumable.
    p_crash = _make_paths(monkeypatch, tmp_path, "r1-p0-crash")
    _bootstrap_lifecycle(p_crash)
    marker_path = preemptible_lease_bootstrap_marker_path(p_crash)
    assert marker_path.is_file()
    l_crash = CapacityLedger(p_crash, runtime_id=RUNTIME_ID)
    assert isinstance(l_crash.run_cold_start_census(), CensusSummary)

    real_create = capacity_mod.create_if_absent_json

    def _fail_slot_create(path: Path, value: object, **kwargs: object) -> os.stat_result:
        if Path(path) == p_crash.preemptible_lease_file:
            raise OSError("injected before slot create")
        return real_create(path, value, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(capacity_mod, "create_if_absent_json", _fail_slot_create)
    with pytest.raises(OSError, match="injected before slot create"):
        l_crash.initialize_preemptible_lease_slot(capabilities=LIVE_AGENT_CAP)
    monkeypatch.setattr(capacity_mod, "create_if_absent_json", real_create)
    assert not p_crash.preemptible_lease_file.exists()
    assert marker_path.is_file()

    # (3) Crash AFTER initial slot creation BEFORE marker unlink is resumable and consumes marker.
    real_unlink = capacity_mod.unlink_if_same_inode

    def _fail_marker_unlink(path: Path, dev: int, ino: int, *, sync_parent: bool = True) -> bool:
        if Path(path) == marker_path:
            raise OSError("injected before marker unlink")
        return real_unlink(path, dev, ino, sync_parent=sync_parent)

    monkeypatch.setattr(capacity_mod, "unlink_if_same_inode", _fail_marker_unlink)
    with pytest.raises(OSError, match="injected before marker unlink"):
        l_crash.initialize_preemptible_lease_slot(capabilities=LIVE_AGENT_CAP)
    monkeypatch.setattr(capacity_mod, "unlink_if_same_inode", real_unlink)
    assert p_crash.preemptible_lease_file.is_file()
    assert marker_path.is_file()

    resumed_slot = l_crash.initialize_preemptible_lease_slot(capabilities=LIVE_AGENT_CAP)
    assert isinstance(resumed_slot, PreemptibleLeaseSlot)
    assert not marker_path.exists()

    # (4) Restart after losing NULL slot fails closed without rewriting.
    p_crash.preemptible_lease_file.unlink()
    l_lost_null = CapacityLedger(p_crash, runtime_id=RUNTIME_ID)
    assert isinstance(l_lost_null.run_cold_start_census(), CensusSummary)
    with pytest.raises(ResponsibilityTransitionError) as lost_null_exc:
        l_lost_null.initialize_preemptible_lease_slot(capabilities=LIVE_AGENT_CAP)
    assert lost_null_exc.value.code == "preemptible_lease_slot_lost"
    assert not p_crash.preemptible_lease_file.exists()

    # (5) Restart after losing ARMED slot fails closed without rewriting.
    p_armed, l_armed = _make_ledger(monkeypatch, tmp_path, "r1-p0-lost-armed")
    gpu_fp, cfg_digest = _write_idle_configs(p_armed)
    owner = _current_owner_identity()
    prep = l_armed.begin_preemptible_lease(
        _make_prepare_req(owner=owner, gpu_fp=gpu_fp, config_digest=cfg_digest),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(prep, PreemptiblePrepareCommitted)
    act = l_armed.activate_preemptible_lease_and_send(
        _make_activate_req(
            owner=owner,
            process_identity=_guardian_identity(owner),
            gpu_fp=gpu_fp,
            config_digest=cfg_digest,
            expected_record_rev=prep.slot.record_rev,
        ),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        send_go=lambda: PreemptibleSendResult("sent"),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(act, PreemptibleActivated)
    p_armed.preemptible_lease_file.unlink()
    l_restarted = CapacityLedger(p_armed, runtime_id=RUNTIME_ID)
    assert isinstance(l_restarted.run_cold_start_census(), CensusSummary)
    with pytest.raises(ResponsibilityTransitionError) as lost_armed_exc:
        l_restarted.initialize_preemptible_lease_slot(capabilities=LIVE_AGENT_CAP)
    assert lost_armed_exc.value.code == "preemptible_lease_slot_lost"
    assert not p_armed.preemptible_lease_file.exists()

    # (6) Valid identity + each legacy leaf (regular and dangling symlink) blocks both lanes without rewriting;
    #     normal idle-job/status.json remains allowed.
    for leaf in ("ownership.json", "demand.json", "state.json"):
        for as_symlink in (False, True):
            p_leg = _make_paths(monkeypatch, tmp_path, f"r1-p0-leg-{leaf}-{as_symlink}")
            ident = MachineIdentity(p_leg).load_or_initialize(now_iso=NOW, seed=f"seed-{leaf}-{as_symlink}")
            _bootstrap_lifecycle(p_leg, runtime_id=ident.runtime_id)
            l_leg = CapacityLedger(p_leg, runtime_id=ident.runtime_id)
            assert isinstance(l_leg.run_cold_start_census(), CensusSummary)
            assert isinstance(
                l_leg.initialize_preemptible_lease_slot(capabilities=LIVE_AGENT_CAP), PreemptibleLeaseSlot
            )
            gfp, cdig = _write_idle_configs(p_leg)
            p_leg.idle_job_status_file.write_text('{"state":"idle"}', encoding="utf-8")
            assert detect_legacy_idle_markers(p_leg) == ()
            slot_bytes = p_leg.preemptible_lease_file.read_bytes()

            legacy_path = p_leg.idle_job_dir / leaf
            if as_symlink:
                legacy_path.symlink_to(tmp_path / f"missing-{leaf}")
            else:
                legacy_path.write_text('{"legacy":true}', encoding="utf-8")

            with pytest.raises(ResponsibilityTransitionError) as init_leg_exc:
                l_leg.initialize_preemptible_lease_slot(capabilities=LIVE_AGENT_CAP)
            assert init_leg_exc.value.code == "legacy_idle_layout_detected"

            res_leg = l_leg.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
            assert isinstance(res_leg, ReserveRejected)
            assert res_leg.reason == MachineReasonCode.CAPACITY_UNCERTAIN.to_reason_ref()

            prep_leg = l_leg.begin_preemptible_lease(
                _make_prepare_req(owner=owner, gpu_fp=gfp, config_digest=cdig),
                capabilities=LIVE_AGENT_CAP,
                handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
                visible_gpu_ids=(0, 1, 2, 3),
            )
            assert isinstance(prep_leg, PreemptiblePrepareRejected)
            assert prep_leg.reason == MachineReasonCode.CAPACITY_UNCERTAIN.to_reason_ref()
            assert p_leg.preemptible_lease_file.read_bytes() == slot_bytes
            assert os.path.lexists(legacy_path)


def test_r1_p1_2_runtime_and_generation_fence_all_mutations_and_fresh_ledger(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths = _make_paths(monkeypatch, tmp_path, "r1-p1-2-fence")
    ident = MachineIdentity(paths).load_or_initialize(now_iso=NOW, seed="r1-p1-2-seed")
    _bootstrap_lifecycle(paths, runtime_id=ident.runtime_id)
    ledger = CapacityLedger(paths)
    assert isinstance(ledger.run_cold_start_census(), CensusSummary)
    assert isinstance(ledger.initialize_preemptible_lease_slot(capabilities=LIVE_AGENT_CAP), PreemptibleLeaseSlot)
    gpu_fp, cfg_digest = _write_idle_configs(paths)
    owner = _current_owner_identity()
    guard_pi = _guardian_identity(owner)

    # Create a real ARMED lease first so we can test confirm/stop/release too.
    prep = ledger.begin_preemptible_lease(
        _make_prepare_req(owner=owner, gpu_fp=gpu_fp, config_digest=cfg_digest),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(prep, PreemptiblePrepareCommitted)
    orig_bytes = paths.preemptible_lease_file.read_bytes()
    orig_payload = json.loads(orig_bytes.decode("utf-8"))

    foreign_rid = RuntimeId("f" * 64)
    for case_name, mut_payload in (
        ("swapped_generation", {**orig_payload, "runtime_generation": 2}),
        ("foreign_runtime_id", {**orig_payload, "runtime_id": foreign_rid.value}),
    ):
        paths.preemptible_lease_file.write_text(json.dumps(mut_payload), encoding="utf-8")
        expected_bytes = paths.preemptible_lease_file.read_bytes()

        # Both original ledger AND freshly constructed ledger without cached ID must reject!
        fresh_ledger = CapacityLedger(paths)
        assert isinstance(fresh_ledger.run_cold_start_census(), CensusSummary)

        for target_ledger in (ledger, fresh_ledger):
            obs = target_ledger.observe_preemptible_lease_readonly()
            assert obs.present is True and obs.valid is True
            assert obs.matches_bound_generation is False

            grant = BorrowGrant(
                grant_id=f"grant-{case_name}-{id(target_ledger)}",
                project_id=PROJ_A,
                task_id=TASK_1,
                capacity_digest=target_ledger.capacity_digest_readonly(),
                registry_revision=Revision(1),
                expires_mono=time.monotonic() + 30.0,
                lane="gpu",
                gpu_ids=(0,),
            )
            rej = target_ledger.reserve_provisional(
                _gpu_req(gpu_ids=(0,), admission_role="borrow", admitted_as_borrow=True),
                capabilities=LIVE_AGENT_CAP,
                borrow_grant=grant,
            )
            assert isinstance(rej, ReserveRejected)
            assert rej.reason == MachineReasonCode.CAPACITY_UNCERTAIN.to_reason_ref()
            assert len(list(paths.responsibilities_dir.glob("*.json"))) == 0

            # Grant was invalidated.
            rej2 = target_ledger.reserve_provisional(
                _gpu_req(gpu_ids=(0,), admission_role="borrow", admitted_as_borrow=True),
                capabilities=LIVE_AGENT_CAP,
                borrow_grant=grant,
            )
            assert isinstance(rej2, ReserveRejected)
            assert rej2.reason == MachineReasonCode.BORROW_GRANT_CONSUMED.to_reason_ref()

            send_called = False

            def _never_send() -> PreemptibleSendResult:
                nonlocal send_called
                send_called = True
                return PreemptibleSendResult("sent")

            act_rej = target_ledger.activate_preemptible_lease_and_send(
                _make_activate_req(
                    owner=owner,
                    process_identity=guard_pi,
                    gpu_fp=gpu_fp,
                    config_digest=cfg_digest,
                    runtime_id=ident.runtime_id,
                    expected_record_rev=prep.slot.record_rev,
                ),
                capabilities=LIVE_AGENT_CAP,
                handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
                send_go=_never_send,
                visible_gpu_ids=(0, 1, 2, 3),
            )
            assert isinstance(act_rej, PreemptibleActivateRejected)
            assert act_rej.armed_written is False
            assert send_called is False

            assert isinstance(
                target_ledger.confirm_preemptible_lease_running(
                    IDLE_INST,
                    expected_record_rev=ExpectedRevision(prep.slot.record_rev),
                    command_started_at=NOW,
                    command_witness_digest=DIGEST_1,
                    capabilities=LIVE_AGENT_CAP,
                ),
                PreemptibleTransitionRejected,
            )
            stop_rej = target_ledger.request_preemptible_stop(
                IDLE_INST,
                reason=ReasonRef("machine", "test"),
                requester="test",
                grace_deadline_mono=None,
                grace_deadline_boot_id=owner.boot_id,
                capabilities=LIVE_AGENT_CAP,
            )
            assert stop_rej.reason == MachineReasonCode.IDLE_GO_OWNER_MISMATCH.to_reason_ref()

            exit_r = _make_exit_receipt()
            rel_rej = target_ledger.release_preemptible_lease(
                IDLE_INST,
                expected_record_rev=ExpectedRevision(prep.slot.record_rev),
                exit_receipt=exit_r,
                retry_receipt=_make_retry_receipt(terminal_receipt_digest=Digest(canonical_json_digest(exit_r))),
                capabilities=LIVE_AGENT_CAP,
            )
            assert isinstance(rel_rej, PreemptibleTransitionRejected) and rel_rej.operation == "release"
            assert paths.preemptible_lease_file.read_bytes() == expected_bytes


def test_r1_p1_3_immutable_preparing_facts_block_refreshed_activation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths, ledger = _make_ledger(monkeypatch, tmp_path, "r1-p1-3-immut")
    gpu_fp, cfg_digest = _write_idle_configs(paths, idle_rev=1, gpu_rev=1)
    owner = _current_owner_identity()
    guard_pi = _guardian_identity(owner)

    prep = ledger.begin_preemptible_lease(
        _make_prepare_req(
            owner=owner,
            gpu_fp=gpu_fp,
            config_digest=cfg_digest,
            handoff_membership_rev=3,
            expected_demand_revision=Revision(0),
        ),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(prep, PreemptiblePrepareCommitted)
    preparing_bytes = paths.preemptible_lease_file.read_bytes()
    sent = False

    def _never_send() -> PreemptibleSendResult:
        nonlocal sent
        sent = True
        return PreemptibleSendResult("sent")

    # (1) Handoff membership rev 3 -> 5 (pending=0, D unchanged) with caller refreshing request to 5.
    r_hf = ledger.activate_preemptible_lease_and_send(
        _make_activate_req(
            owner=owner,
            process_identity=guard_pi,
            gpu_fp=gpu_fp,
            config_digest=cfg_digest,
            handoff_membership_rev=5,
            expected_record_rev=prep.slot.record_rev,
        ),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=5, pending_count=0),
        send_go=_never_send,
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(r_hf, PreemptibleActivateRejected)
    assert MachineReasonCode.IDLE_GO_HANDOFF_CHANGED.to_reason_ref() in r_hf.blocking_reasons
    assert r_hf.armed_written is False and sent is False
    assert paths.preemptible_lease_file.read_bytes() == preparing_bytes

    # (2) Disable / re-enable idle-job/config.json (rev 1 -> 3) with caller refreshing request.
    gpu_fp2, cfg_digest2 = _write_idle_configs(paths, idle_rev=3, gpu_rev=1)
    r_cfg = ledger.activate_preemptible_lease_and_send(
        _make_activate_req(
            owner=owner,
            process_identity=guard_pi,
            gpu_fp=gpu_fp2,
            config_digest=cfg_digest2,
            idle_config_revision=3,
            expected_record_rev=prep.slot.record_rev,
        ),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        send_go=_never_send,
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(r_cfg, PreemptibleActivateRejected)
    assert MachineReasonCode.IDLE_GO_CONFIG_CHANGED.to_reason_ref() in r_cfg.blocking_reasons
    assert r_cfg.armed_written is False and sent is False
    assert paths.preemptible_lease_file.read_bytes() == preparing_bytes

    # (3) Policy edit / reset (gpu-policy rev 1 -> 3) with caller refreshing request.
    gpu_fp3, cfg_digest3 = _write_idle_configs(paths, idle_rev=1, gpu_rev=3)
    r_pol = ledger.activate_preemptible_lease_and_send(
        _make_activate_req(
            owner=owner,
            process_identity=guard_pi,
            gpu_fp=gpu_fp3,
            config_digest=cfg_digest3,
            gpu_policy_revision=3,
            expected_record_rev=prep.slot.record_rev,
        ),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        send_go=_never_send,
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(r_pol, PreemptibleActivateRejected)
    assert MachineReasonCode.IDLE_GO_CONFIG_CHANGED.to_reason_ref() in r_pol.blocking_reasons
    assert r_pol.armed_written is False and sent is False
    assert paths.preemptible_lease_file.read_bytes() == preparing_bytes


def test_r1_p1_4_pure_gpu_reresolution_and_no_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Pure resolver checks
    assert resolve_preemptible_gpu_ids((-1,), visible_gpu_ids=(0, 2, 3), draining_gpu_ids=(3,)) == (2,)
    assert resolve_preemptible_gpu_ids((-1,), visible_gpu_ids=(0,), draining_gpu_ids=(0,)) is None
    assert resolve_preemptible_gpu_ids((2, 0), visible_gpu_ids=(0, 1, 2)) == (0, 2)
    assert resolve_preemptible_gpu_ids((2, 0), visible_gpu_ids=(0, 1, 2), draining_gpu_ids=(2,)) is None
    for bad_sel in ((), (-2,), (-1, 0), (0, 0), (True,)):
        with pytest.raises(ValidationError):
            resolve_preemptible_gpu_ids(bad_sel, visible_gpu_ids=(0, 1))  # type: ignore[arg-type]

    paths, ledger = _make_ledger(monkeypatch, tmp_path, "r1-p1-4-gpu")
    gpu_fp, cfg_digest = _write_idle_configs(paths, gpu_ids=(-1,), visible_gpu_ids=(0, 1, 2))
    owner = _current_owner_identity()
    guard_pi = _guardian_identity(owner)

    # (1) Omitted visible_gpu_ids MUST fail closed in begin even when gpu-policy.json carries visible_gpu_ids!
    no_vis_prep = ledger.begin_preemptible_lease(
        _make_prepare_req(owner=owner, gpu_fp=gpu_fp, config_digest=cfg_digest, resolved_gpu_ids=(2,)),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        visible_gpu_ids=None,
    )
    assert isinstance(no_vis_prep, PreemptiblePrepareRejected)
    assert no_vis_prep.detail == "visible_gpu_ids_missing"

    # (2) Positive exact match for -1 selector (resolves to (2,) on (0, 1, 2)).
    prep = ledger.begin_preemptible_lease(
        _make_prepare_req(owner=owner, gpu_fp=gpu_fp, config_digest=cfg_digest, resolved_gpu_ids=(2,)),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        visible_gpu_ids=(0, 1, 2),
    )
    assert isinstance(prep, PreemptiblePrepareCommitted)
    act_req = _make_activate_req(
        owner=owner,
        process_identity=guard_pi,
        gpu_fp=gpu_fp,
        config_digest=cfg_digest,
        resolved_gpu_ids=(2,),
        expected_record_rev=prep.slot.record_rev,
    )

    # (3) Omitted visible_gpu_ids fails closed in activate too.
    no_vis_act = ledger.activate_preemptible_lease_and_send(
        act_req,
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        send_go=lambda: PreemptibleSendResult("sent"),
        visible_gpu_ids=None,
    )
    assert isinstance(no_vis_act, PreemptibleActivateRejected)
    assert no_vis_act.armed_written is False

    # (4) Moved -1 selector: GPU 3 appears while 2 is still visible -> -1 now resolves to (3,) != (2,) -> rejected!
    moved_act = ledger.activate_preemptible_lease_and_send(
        act_req,
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        send_go=lambda: PreemptibleSendResult("sent"),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(moved_act, PreemptibleActivateRejected)
    assert MachineReasonCode.IDLE_GO_CONFIG_CHANGED.to_reason_ref() in moved_act.blocking_reasons
    assert moved_act.armed_written is False

    # (5) Invalid config with unchanged revision fails closed.
    bad_cfg = {"schema_version": 2, "enabled": True, "revision": 1, "gpu_ids": [-1]}  # missing command / command_argv
    paths.idle_job_config_file.write_text(json.dumps(bad_cfg), encoding="utf-8")
    inv_act = ledger.activate_preemptible_lease_and_send(
        act_req,
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        send_go=lambda: PreemptibleSendResult("sent"),
        visible_gpu_ids=(0, 1, 2),
    )
    assert isinstance(inv_act, PreemptibleActivateRejected)
    assert MachineReasonCode.IDLE_GO_CONFIG_CHANGED.to_reason_ref() in inv_act.blocking_reasons

    # (6) Explicit selector positive match succeeds.
    p2, l2 = _make_ledger(monkeypatch, tmp_path, "r1-p1-4-explicit")
    gfp2, cdig2 = _write_idle_configs(p2, gpu_ids=(2,), visible_gpu_ids=(0, 1, 2, 3))
    prep2 = l2.begin_preemptible_lease(
        _make_prepare_req(owner=owner, gpu_fp=gfp2, config_digest=cdig2, resolved_gpu_ids=(2,)),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(prep2, PreemptiblePrepareCommitted)
    act2 = l2.activate_preemptible_lease_and_send(
        _make_activate_req(
            owner=owner,
            process_identity=guard_pi,
            gpu_fp=gfp2,
            config_digest=cdig2,
            resolved_gpu_ids=(2,),
            expected_record_rev=prep2.slot.record_rev,
        ),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        send_go=lambda: PreemptibleSendResult("sent"),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(act2, PreemptibleActivated)


def test_r1_p1_5_guardian_scope_mismatch_rejected_activation_and_decode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths, ledger = _make_ledger(monkeypatch, tmp_path, "r1-p1-5-scope")
    gpu_fp, cfg_digest = _write_idle_configs(paths)
    owner = _current_owner_identity()
    good_pi = _guardian_identity(owner)
    prep = ledger.begin_preemptible_lease(
        _make_prepare_req(owner=owner, gpu_fp=gpu_fp, config_digest=cfg_digest),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(prep, PreemptiblePrepareCommitted)
    assert prep.slot.lease is not None

    mismatches = (
        ProcessIdentity(
            host_id=HostId("foreign-host"),
            boot_id=owner.boot_id,
            pid_ns=owner.pid_ns,
            wrapper_pid=None,
            wrapper_start_ticks=None,
            process_group_id=4242,
            process_group_start_ticks=99,
        ),
        ProcessIdentity(
            host_id=HostId(owner.host_id),
            boot_id=BootId("660e8400-e29b-41d4-a716-446655440000"),
            pid_ns=owner.pid_ns,
            wrapper_pid=None,
            wrapper_start_ticks=None,
            process_group_id=4242,
            process_group_start_ticks=99,
        ),
        ProcessIdentity(
            host_id=HostId(owner.host_id),
            boot_id=owner.boot_id,
            pid_ns=owner.pid_ns + 1,
            wrapper_pid=None,
            wrapper_start_ticks=None,
            process_group_id=4242,
            process_group_start_ticks=99,
        ),
    )
    for bad_pi in mismatches:
        rej = ledger.activate_preemptible_lease_and_send(
            _make_activate_req(
                owner=owner,
                process_identity=bad_pi,
                gpu_fp=gpu_fp,
                config_digest=cfg_digest,
                expected_record_rev=prep.slot.record_rev,
            ),
            capabilities=LIVE_AGENT_CAP,
            handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
            send_go=lambda: PreemptibleSendResult("sent"),
            visible_gpu_ids=(0, 1, 2, 3),
        )
        assert isinstance(rej, PreemptibleActivateRejected)
        assert MachineReasonCode.IDLE_GO_STOP_PENDING.to_reason_ref() in rej.blocking_reasons
        assert rej.armed_written is False

        # Disk decoding MUST reject mismatched guardian scope too.
        armed_dict = prep.slot.lease.to_dict()
        armed_dict["phase"] = "ARMED"
        armed_dict["process_identity"] = {
            "host_id": bad_pi.host_id.value,
            "boot_id": bad_pi.boot_id.value,
            "pid_ns": bad_pi.pid_ns,
            "wrapper_pid": bad_pi.wrapper_pid,
            "wrapper_start_ticks": bad_pi.wrapper_start_ticks,
            "process_group_id": bad_pi.process_group_id,
            "process_group_start_ticks": bad_pi.process_group_start_ticks,
        }
        with pytest.raises(ValidationError) as dec_exc:
            PreemptibleLease.from_dict(armed_dict)
        assert dec_exc.value.code == "guardian_scope_mismatch"

    # Positive control still works.
    ok_armed = prep.slot.lease.to_dict()
    ok_armed["phase"] = "ARMED"
    ok_armed["process_identity"] = {
        "host_id": good_pi.host_id.value,
        "boot_id": good_pi.boot_id.value,
        "pid_ns": good_pi.pid_ns,
        "wrapper_pid": good_pi.wrapper_pid,
        "wrapper_start_ticks": good_pi.wrapper_start_ticks,
        "process_group_id": good_pi.process_group_id,
        "process_group_start_ticks": good_pi.process_group_start_ticks,
    }
    assert PreemptibleLease.from_dict(ok_armed).process_identity == good_pi


def test_r1_p1_8_strict_exit_receipt_phase_witness_retry_and_replay(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    owner = _current_owner_identity()
    guard_pi = _guardian_identity(owner)

    # (1) PREPARING rejects exited, sender_sealed=False, digest/outcome mismatch; accepts sealed unstarted.
    p_prep, l_prep = _make_ledger(monkeypatch, tmp_path, "r1-p1-8-prep")
    gfp, cdig = _write_idle_configs(p_prep)
    pr = l_prep.begin_preemptible_lease(
        _make_prepare_req(owner=owner, gpu_fp=gfp, config_digest=cdig),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(pr, PreemptiblePrepareCommitted)
    bad_exited = _make_exit_receipt(process_group_id=None, process_group_start_ticks=None)
    assert isinstance(
        l_prep.release_preemptible_lease(
            IDLE_INST,
            expected_record_rev=ExpectedRevision(pr.slot.record_rev),
            exit_receipt=bad_exited,
            retry_receipt=_make_retry_receipt(
                outcome="succeeded", exit_code=0, terminal_receipt_digest=Digest(canonical_json_digest(bad_exited))
            ),
            capabilities=LIVE_AGENT_CAP,
        ),
        PreemptibleTransitionRejected,
    )
    unsealed = _make_exit_receipt(
        kind="unstarted_sealed",
        pgid_absent_verified=True,
        process_group_id=None,
        process_group_start_ticks=None,
        sender_sealed=False,
    )
    assert isinstance(
        l_prep.release_preemptible_lease(
            IDLE_INST,
            expected_record_rev=ExpectedRevision(pr.slot.record_rev),
            exit_receipt=unsealed,
            retry_receipt=_make_retry_receipt(
                outcome="unstarted_sealed",
                exit_code=None,
                terminal_receipt_digest=Digest(canonical_json_digest(unsealed)),
            ),
            capabilities=LIVE_AGENT_CAP,
        ),
        PreemptibleTransitionRejected,
    )
    sealed_ok = _make_exit_receipt(
        kind="unstarted_sealed",
        pgid_absent_verified=False,
        process_group_id=None,
        process_group_start_ticks=None,
        sender_sealed=True,
    )
    # Digest mismatch rejected
    assert isinstance(
        l_prep.release_preemptible_lease(
            IDLE_INST,
            expected_record_rev=ExpectedRevision(pr.slot.record_rev),
            exit_receipt=sealed_ok,
            retry_receipt=_make_retry_receipt(
                outcome="unstarted_sealed", exit_code=None, terminal_receipt_digest=DIGEST_2
            ),
            capabilities=LIVE_AGENT_CAP,
        ),
        PreemptibleTransitionRejected,
    )
    # Outcome mismatch rejected
    assert isinstance(
        l_prep.release_preemptible_lease(
            IDLE_INST,
            expected_record_rev=ExpectedRevision(pr.slot.record_rev),
            exit_receipt=sealed_ok,
            retry_receipt=_make_retry_receipt(
                outcome="succeeded",
                exit_code=0,
                terminal_receipt_digest=Digest(canonical_json_digest(sealed_ok)),
            ),
            capabilities=LIVE_AGENT_CAP,
        ),
        PreemptibleTransitionRejected,
    )

    # (2) ARMED fast exit accepted (nonzero exit_code -> failed), and replay cannot touch a successor lease.
    p_fast, l_fast = _make_ledger(monkeypatch, tmp_path, "r1-p1-8-fast")
    gfp_f, cdig_f = _write_idle_configs(p_fast)
    pr_f = l_fast.begin_preemptible_lease(
        _make_prepare_req(owner=owner, gpu_fp=gfp_f, config_digest=cdig_f),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(pr_f, PreemptiblePrepareCommitted)
    act_f = l_fast.activate_preemptible_lease_and_send(
        _make_activate_req(
            owner=owner,
            process_identity=guard_pi,
            gpu_fp=gfp_f,
            config_digest=cdig_f,
            expected_record_rev=pr_f.slot.record_rev,
        ),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        send_go=lambda: PreemptibleSendResult("sent"),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(act_f, PreemptibleActivated)
    fast_exit = _make_exit_receipt(kind="exited", exit_code=2)
    fast_retry = _make_retry_receipt(
        outcome="failed",
        exit_code=2,
        failure_count=1,
        terminal_receipt_digest=Digest(canonical_json_digest(fast_exit)),
    )
    rel_f = l_fast.release_preemptible_lease(
        IDLE_INST,
        expected_record_rev=ExpectedRevision(act_f.slot.record_rev),
        exit_receipt=fast_exit,
        retry_receipt=fast_retry,
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(rel_f, PreemptibleTransitionCommitted) and rel_f.operation == "release"
    assert rel_f.slot.retry_receipt == fast_retry

    # Replay after release leaves retry_receipt unchanged.
    replay_empty = l_fast.release_preemptible_lease(
        IDLE_INST,
        expected_record_rev=ExpectedRevision(act_f.slot.record_rev),
        exit_receipt=fast_exit,
        retry_receipt=fast_retry,
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(replay_empty, PreemptibleTransitionRejected) and replay_empty.operation == "release"
    assert l_fast.observe_preemptible_lease_readonly().slot.retry_receipt == fast_retry  # type: ignore[union-attr]

    # Start successor lease; replay of old release never touches successor.
    succ_id = IdleInstanceId("idle-002")
    succ = l_fast.begin_preemptible_lease(
        _make_prepare_req(owner=owner, gpu_fp=gfp_f, config_digest=cdig_f, idle_instance_id=succ_id),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(succ, PreemptiblePrepareCommitted)
    succ_bytes = p_fast.preemptible_lease_file.read_bytes()
    replay_succ = l_fast.release_preemptible_lease(
        IDLE_INST,
        expected_record_rev=ExpectedRevision(succ.slot.record_rev),
        exit_receipt=fast_exit,
        retry_receipt=fast_retry,
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(replay_succ, PreemptibleTransitionRejected) and replay_succ.operation == "release"
    assert p_fast.preemptible_lease_file.read_bytes() == succ_bytes

    # (3) RUNNING rejects unstarted_sealed even with sender_sealed=True and matching pgid/ticks.
    act_s = l_fast.activate_preemptible_lease_and_send(
        _make_activate_req(
            owner=owner,
            process_identity=guard_pi,
            gpu_fp=gfp_f,
            config_digest=cdig_f,
            idle_instance_id=succ_id,
            expected_record_rev=succ.slot.record_rev,
        ),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        send_go=lambda: PreemptibleSendResult("sent"),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(act_s, PreemptibleActivated)
    conf_s = l_fast.confirm_preemptible_lease_running(
        succ_id,
        expected_record_rev=ExpectedRevision(act_s.slot.record_rev),
        command_started_at=NOW,
        command_witness_digest=DIGEST_1,
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(conf_s, PreemptibleTransitionCommitted) and conf_s.operation == "confirm"
    bad_running = _make_exit_receipt(idle_instance_id=succ_id, kind="unstarted_sealed", sender_sealed=True)
    rej_run = l_fast.release_preemptible_lease(
        succ_id,
        expected_record_rev=ExpectedRevision(conf_s.slot.record_rev),
        exit_receipt=bad_running,
        retry_receipt=_make_retry_receipt(
            idle_instance_id=succ_id,
            outcome="unstarted_sealed",
            exit_code=None,
            terminal_receipt_digest=Digest(canonical_json_digest(bad_running)),
        ),
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(rej_run, PreemptibleTransitionRejected) and rej_run.operation == "release"
    assert rej_run.detail == "exit_receipt_unstarted_forbidden_after_running"


def test_r1_p2_12_and_13_active_slot_write_failure_borrow_and_single_parent_sync(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths, ledger = _make_ledger(monkeypatch, tmp_path, "r1-p2-sync")
    gpu_fp, cfg_digest = _write_idle_configs(paths)
    owner = _current_owner_identity()
    guard_pi = _guardian_identity(owner)
    prep = ledger.begin_preemptible_lease(
        _make_prepare_req(owner=owner, gpu_fp=gpu_fp, config_digest=cfg_digest),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(prep, PreemptiblePrepareCommitted)
    act = ledger.activate_preemptible_lease_and_send(
        _make_activate_req(
            owner=owner,
            process_identity=guard_pi,
            gpu_fp=gpu_fp,
            config_digest=cfg_digest,
            expected_record_rev=prep.slot.record_rev,
        ),
        capabilities=LIVE_AGENT_CAP,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=3, pending_count=0),
        send_go=lambda: PreemptibleSendResult("sent"),
        visible_gpu_ids=(0, 1, 2, 3),
    )
    assert isinstance(act, PreemptibleActivated)

    # (1) Count parent os.fsync calls on a single slot write: must be EXACTLY 1 (no duplicate root fsync).
    root_stat = os.stat(paths.root)
    real_os_fsync = storage_store.os.fsync
    root_fsync_count = 0

    def _counting_os_fsync(fd: int) -> None:
        nonlocal root_fsync_count
        st = os.fstat(fd)
        if (st.st_dev, st.st_ino) == (root_stat.st_dev, root_stat.st_ino):
            root_fsync_count += 1
        real_os_fsync(fd)

    monkeypatch.setattr(storage_store.os, "fsync", _counting_os_fsync)
    conf = ledger.confirm_preemptible_lease_running(
        IDLE_INST,
        expected_record_rev=ExpectedRevision(act.slot.record_rev),
        command_started_at=NOW,
        command_witness_digest=DIGEST_1,
        capabilities=LIVE_AGENT_CAP,
    )
    monkeypatch.setattr(storage_store.os, "fsync", real_os_fsync)
    assert isinstance(conf, PreemptibleTransitionCommitted) and conf.operation == "confirm"
    assert root_fsync_count == 1

    # (2) Active Idle + BorrowGrant + failure BEFORE replace -> stop_written=False, no resp, lease stays RUNNING,
    #     grant consumed after cleanup.
    grant_pre = BorrowGrant(
        grant_id="grant-pre-replace",
        project_id=PROJ_A,
        task_id=TASK_1,
        capacity_digest=ledger.capacity_digest_readonly(),
        registry_revision=Revision(1),
        expires_mono=time.monotonic() + 30.0,
        lane="gpu",
        gpu_ids=(0,),
    )
    real_replace = capacity_mod.atomic_replace_json

    def _fail_before_replace(path: Path, value: object, **kwargs: object) -> os.stat_result | None:
        if Path(path) == paths.preemptible_lease_file:
            raise OSError("injected pre-replace failure")
        return real_replace(path, value, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(capacity_mod, "atomic_replace_json", _fail_before_replace)
    w_pre = ledger.reserve_provisional(
        _gpu_req(gpu_ids=(0,), admission_role="borrow", admitted_as_borrow=True),
        capabilities=LIVE_AGENT_CAP,
        borrow_grant=grant_pre,
    )
    monkeypatch.setattr(capacity_mod, "atomic_replace_json", real_replace)
    assert isinstance(w_pre, WaitingForIdleExit)
    assert w_pre.stop_written is False
    assert w_pre.idle_state == "RUNNING"
    assert len(list(paths.responsibilities_dir.glob("*.json"))) == 0

    # (3) Active Idle + BorrowGrant + failure DURING storage parent sync after visible replace ->
    #     stop_written=False, no resp, fresh observation sees STOPPING, grant consumed after cleanup!
    grant_post = BorrowGrant(
        grant_id="grant-post-replace-sync",
        project_id=PROJ_A,
        task_id=TASK_1,
        capacity_digest=ledger.capacity_digest_readonly(),
        registry_revision=Revision(1),
        expires_mono=time.monotonic() + 30.0,
        lane="gpu",
        gpu_ids=(0,),
    )

    def _fail_root_sync(fd: int) -> None:
        st = os.fstat(fd)
        if (st.st_dev, st.st_ino) == (root_stat.st_dev, root_stat.st_ino):
            raise OSError("injected post-replace parent sync failure")
        real_os_fsync(fd)

    monkeypatch.setattr(storage_store.os, "fsync", _fail_root_sync)
    w_post = ledger.reserve_provisional(
        _gpu_req(gpu_ids=(0,), admission_role="borrow", admitted_as_borrow=True),
        capabilities=LIVE_AGENT_CAP,
        borrow_grant=grant_post,
    )
    monkeypatch.setattr(storage_store.os, "fsync", real_os_fsync)
    assert isinstance(w_post, WaitingForIdleExit)
    assert w_post.stop_written is False
    assert len(list(paths.responsibilities_dir.glob("*.json"))) == 0

    obs_after = ledger.observe_preemptible_lease_readonly()
    assert obs_after.slot is not None and obs_after.slot.lease is not None
    assert obs_after.slot.lease.phase == "STOPPING"

    # Clean up Idle and verify BOTH grants remain consumed.
    exit_done = _make_exit_receipt()
    rel = ledger.release_preemptible_lease(
        IDLE_INST,
        expected_record_rev=ExpectedRevision(obs_after.slot.record_rev),
        exit_receipt=exit_done,
        retry_receipt=_make_retry_receipt(terminal_receipt_digest=Digest(canonical_json_digest(exit_done))),
        capabilities=LIVE_AGENT_CAP,
    )
    assert isinstance(rel, PreemptibleTransitionCommitted) and rel.operation == "release"
    for used_grant in (grant_pre, grant_post):
        reused = ledger.reserve_provisional(
            _gpu_req(gpu_ids=(0,), admission_role="borrow", admitted_as_borrow=True),
            capabilities=LIVE_AGENT_CAP,
            borrow_grant=used_grant,
        )
        assert isinstance(reused, ReserveRejected)
        assert reused.reason == MachineReasonCode.BORROW_GRANT_CONSUMED.to_reason_ref()


def test_r2_f1_f2_f6_f8_f9_capacity_and_bootstrap_regressions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Close Astra R2 Findings 1, 2, 6, 8, and 9 on CapacityLedger and lifecycle bootstrap."""
    import qqtools.plugins.qexp.storage.store as storage_store
    from qqtools.plugins.qexp.machine import LifecycleOwner, preemptible_lease_bootstrap_marker_path

    # --- Finding 1: cached / explicit-runtime_id ledger enforces authoritative identity + generation continuity ---
    paths_f1 = _make_paths(monkeypatch, tmp_path, "r2-f1")
    ident_f1 = MachineIdentity(paths_f1).load_or_initialize(now_iso=NOW)
    AgentLifecycleStore(paths_f1).initialize_fresh(
        runtime_id=ident_f1.runtime_id,
        registry_revision=Revision(0),
        now_iso=NOW,
    )
    ledger_cached = CapacityLedger(paths_f1)
    assert isinstance(ledger_cached.run_cold_start_census(), CensusSummary)
    assert isinstance(
        ledger_cached.initialize_preemptible_lease_slot(capabilities=LIVE_AGENT_CAP),
        PreemptibleLeaseSlot,
    )
    ledger_explicit = CapacityLedger(paths_f1, runtime_id=ident_f1.runtime_id)
    assert isinstance(ledger_explicit.run_cold_start_census(), CensusSummary)

    # Corrupt identity.json -> cached AND explicit ledgers must reject mutations and observe mismatch.
    orig_ident_bytes = paths_f1.identity_file.read_bytes()
    paths_f1.identity_file.write_text("{corrupt", encoding="utf-8")
    for lg in (ledger_cached, ledger_explicit):
        obs_bad = lg.observe_preemptible_lease_readonly()
        assert obs_bad.matches_bound_generation is False
        res_bad = lg.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
        assert isinstance(res_bad, ReserveRejected)
        assert res_bad.reason == MachineReasonCode.CAPACITY_UNCERTAIN.to_reason_ref()
    paths_f1.identity_file.write_bytes(orig_ident_bytes)

    # Missing current-generation.json -> must reject unconditionally.
    orig_gen_bytes = paths_f1.current_generation_file.read_bytes()
    paths_f1.current_generation_file.unlink()
    for lg in (ledger_cached, ledger_explicit):
        obs_no_gen = lg.observe_preemptible_lease_readonly()
        assert obs_no_gen.matches_bound_generation is False
        res_no_gen = lg.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
        assert isinstance(res_no_gen, ReserveRejected)
        assert res_no_gen.reason == MachineReasonCode.CAPACITY_UNCERTAIN.to_reason_ref()
    paths_f1.current_generation_file.write_bytes(orig_gen_bytes)

    # Disappearing identity.json on an established ledger -> must reject (no silent fallback).
    paths_f1.identity_file.unlink()
    paths_f1.current_generation_file.unlink()
    for lg in (ledger_cached, ledger_explicit):
        res_gone = lg.reserve_provisional(_gpu_req(gpu_ids=(0,)), capabilities=LIVE_AGENT_CAP)
        assert isinstance(res_gone, ReserveRejected)
        assert res_gone.reason == MachineReasonCode.CAPACITY_UNCERTAIN.to_reason_ref()

    # --- Finding 2: existing-slot bootstrap recovery verifies durability before consuming marker ---
    paths_f2 = _make_paths(monkeypatch, tmp_path, "r2-f2")
    ident_f2 = MachineIdentity(paths_f2).load_or_initialize(now_iso=NOW)
    AgentLifecycleStore(paths_f2).initialize_fresh(
        runtime_id=ident_f2.runtime_id,
        registry_revision=Revision(0),
        now_iso=NOW,
    )
    marker_f2 = preemptible_lease_bootstrap_marker_path(paths_f2)
    assert marker_f2.is_file()
    ledger_f2 = CapacityLedger(paths_f2, runtime_id=ident_f2.runtime_id)
    root_st = os.stat(paths_f2.root)
    real_fsync = storage_store.os.fsync
    root_fsync_calls = 0

    def _fail_root_fsync(fd: int) -> None:
        nonlocal root_fsync_calls
        st = os.fstat(fd)
        if (st.st_dev, st.st_ino) == (root_st.st_dev, root_st.st_ino):
            root_fsync_calls += 1
            raise OSError("injected root fsync failure after link")
        real_fsync(fd)

    monkeypatch.setattr(storage_store.os, "fsync", _fail_root_fsync)
    try:
        # First init links preemptible-lease.json then fails on parent dir fsync -> slot visible, marker survives.
        with pytest.raises(OSError, match="injected root fsync failure"):
            ledger_f2.initialize_preemptible_lease_slot(capabilities=LIVE_AGENT_CAP)
        assert paths_f2.preemptible_lease_file.is_file()
        assert marker_f2.is_file()

        # Recovery attempt while parent fsync STILL fails must fail closed WITHOUT unlinking marker!
        with pytest.raises(ResponsibilityTransitionError) as dur_exc:
            ledger_f2.initialize_preemptible_lease_slot(capabilities=LIVE_AGENT_CAP)
        assert dur_exc.value.code == "preemptible_lease_durability_unverified"
        assert marker_f2.is_file()
    finally:
        monkeypatch.setattr(storage_store.os, "fsync", real_fsync)

    # Once fsync works again, recovery verifies slot + parent durability and consumes the marker.
    slot_f2 = ledger_f2.initialize_preemptible_lease_slot(capabilities=LIVE_AGENT_CAP)
    assert isinstance(slot_f2, PreemptibleLeaseSlot)
    assert not marker_f2.exists()
    assert root_fsync_calls >= 2

    # --- Finding 6: outcome-specific exit_code invariants in DTO, persisted decode, and release validator ---
    for bad_outcome, bad_code in (
        ("succeeded", 1),
        ("succeeded", None),
        ("failed", 0),
        ("failed", None),
        ("unstarted_sealed", 9),
        ("unknown", 0),
    ):
        with pytest.raises(ValidationError) as vc:
            PreemptibleRetryReceipt(
                idle_instance_id=IDLE_INST,
                outcome=bad_outcome,  # type: ignore[arg-type]
                exit_code=bad_code,
                exited_at=NOW,
                failure_count=0,
                next_retry_at=None,
                boot_id=BOOT_ID,
                terminal_receipt_digest=DIGEST_1,
            )
        assert vc.value.code == "invalid_retry_exit_code"
        # Malformed persisted receipt also fails PreemptibleRetryReceipt.from_dict().
        with pytest.raises(ValidationError) as dec_vc:
            PreemptibleRetryReceipt.from_dict(
                {
                    "idle_instance_id": IDLE_INST.value,
                    "outcome": bad_outcome,
                    "exit_code": bad_code,
                    "exited_at": NOW,
                    "failure_count": 0,
                    "next_retry_at": None,
                    "boot_id": BOOT_ID.value,
                    "terminal_receipt_digest": DIGEST_1.value,
                }
            )
        assert dec_vc.value.code == "invalid_retry_exit_code"

    # --- Finding 8: fresh direct enter_starting() participates in ordered lease bootstrap ---
    paths_f8 = _make_paths(monkeypatch, tmp_path, "r2-f8-direct-start")
    life_store_f8 = AgentLifecycleStore(paths_f8)
    owner_f8 = LifecycleOwner(instance_id=AGENT_INST, boot_id=BOOT_ID, pid=os.getpid(), start_ticks=1234)
    started = life_store_f8.enter_starting(
        runtime_id=RUNTIME_ID,
        owner=owner_f8,
        registry_revision=Revision(0),
        now_iso=NOW,
    )
    assert not isinstance(started, BusyLockYield)
    assert started.startup_sequence == 1
    assert preemptible_lease_bootstrap_marker_path(paths_f8).is_file()
    ledger_f8 = CapacityLedger(paths_f8, runtime_id=RUNTIME_ID)
    slot_f8 = ledger_f8.initialize_preemptible_lease_slot(capabilities=LIVE_AGENT_CAP)
    assert isinstance(slot_f8, PreemptibleLeaseSlot)
    assert not preemptible_lease_bootstrap_marker_path(paths_f8).exists()

    # --- Finding 9: invalid capabilities raises structured ResponsibilityTransitionError, not TypeError ---
    with pytest.raises(ResponsibilityTransitionError) as cap_exc_1:
        ledger_f8.initialize_preemptible_lease_slot(capabilities="not-caps")  # type: ignore[arg-type]
    assert cap_exc_1.value.code == "invalid_capabilities"
    with pytest.raises(ResponsibilityTransitionError) as cap_exc_2:
        ledger_f8.apply_transition(
            AcquisitionId("1" * 32),
            ExpectedRevision(Revision(1)),
            MarkClaimCommitted(
                attempt_id=ATT_1,
                attempt_number=1,
                fencing_token=FencingToken(1),
                claim_tx_id=TX_1,
            ),
            capabilities=123,  # type: ignore[arg-type]
        )
    assert cap_exc_2.value.code == "invalid_capabilities"


def test_r3_f1_late_identity_corrupt_gen_latch_and_f8_locked_update_bootstrap(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Close Astra R3 residual F1 (late identity latch) and F8 (initial locked_update bootstrap + crash resume)."""
    from qqtools.plugins.qexp.machine import (
        LifecycleHandoffRecord,
        LifecycleStateCorruptError,
        preemptible_lease_bootstrap_marker_path,
    )

    # --- R3 F1: ledger constructed BEFORE identity exists -> late identity + corrupt generation -> both removed ---
    paths_f1 = _make_paths(monkeypatch, tmp_path, "r3-f1-late-ident")
    ledger_late = CapacityLedger(paths_f1, runtime_id=RUNTIME_ID)
    ident_late = MachineIdentity(paths_f1).load_or_initialize(now_iso=NOW)
    ledger_late_exact = CapacityLedger(paths_f1, runtime_id=ident_late.runtime_id)
    # Also test ledger constructed when files were absent (before load_or_initialize) with matching runtime_id:
    paths_f1b = _make_paths(monkeypatch, tmp_path, "r3-f1-before-ident")
    ident_seed = "r3-f1-seed"
    from qqtools.plugins.qexp.machine import compute_runtime_id

    scope_host = os_env.current_process_scope().host_id
    expected_rid = compute_runtime_id(ident_seed, HostId(scope_host))
    ledger_pre = CapacityLedger(paths_f1b, runtime_id=expected_rid)
    assert ledger_pre._bound_to_authoritative_identity is False
    MachineIdentity(paths_f1b).load_or_initialize(now_iso=NOW, seed=ident_seed)
    paths_f1b.current_generation_file.write_text("{corrupt-gen", encoding="utf-8")
    with pytest.raises(ResponsibilityTransitionError):
        ledger_pre._resolve_runtime_binding()
    assert ledger_pre._bound_to_authoritative_identity is True
    # Remove both files -> must STILL reject and never fall back to identity-free explicit runtime_id.
    paths_f1b.identity_file.unlink()
    paths_f1b.current_generation_file.unlink()
    with pytest.raises(ResponsibilityTransitionError) as gone_exc:
        ledger_pre._resolve_runtime_binding()
    assert gone_exc.value.code == "runtime_identity_missing"
    assert ledger_late._bound_to_authoritative_identity is False
    assert ledger_late_exact._bound_to_authoritative_identity is True

    # --- R3 F8: initial locked_update() creates lease bootstrap marker and supports crash resumption ---
    paths_f8 = _make_paths(monkeypatch, tmp_path, "r3-f8-locked-update")
    life_store = AgentLifecycleStore(paths_f8)
    init_rec = LifecycleHandoffRecord(
        schema_version=2,
        state="STOPPED",
        runtime_id=RUNTIME_ID,
        startup_sequence=1,
        registry_revision=Revision(0),
        exiting_from_wake_turn=None,
        owner=None,
        owner_exited=False,
        handover=None,
        updated_at=NOW,
    )
    # Simulate crash right after marker write, before lifecycle.json write.
    real_write = life_store._write_record

    def _crash_write(_rec: LifecycleHandoffRecord) -> None:
        raise OSError("injected crash before lifecycle write")

    monkeypatch.setattr(life_store, "_write_record", _crash_write)
    with pytest.raises(OSError, match="injected crash before lifecycle write"):
        life_store.locked_update(lambda _cur: init_rec)
    assert preemptible_lease_bootstrap_marker_path(paths_f8).is_file()
    assert not paths_f8.agent_lifecycle_file.exists()
    monkeypatch.setattr(life_store, "_write_record", real_write)

    # No-op mutator on crashed partial install fails closed; matching initial record resumes cleanly.
    with pytest.raises(LifecycleStateCorruptError):
        life_store.locked_update(lambda _cur: None)
    published = life_store.locked_update(lambda _cur: init_rec)
    assert published == init_rec
    assert paths_f8.agent_lifecycle_file.is_file()

    # Subsequent slot initialization succeeds and consumes the bootstrap marker.
    ledger_f8 = CapacityLedger(paths_f8, runtime_id=RUNTIME_ID)
    slot_f8 = ledger_f8.initialize_preemptible_lease_slot(capabilities=LIVE_AGENT_CAP)
    assert isinstance(slot_f8, PreemptibleLeaseSlot)
    assert not preemptible_lease_bootstrap_marker_path(paths_f8).exists()
