"""P0 fault-injection invariants for machine capacity, responsibilities, and cross-layer protocols.

Covers:
1. Gate G0 deferral ``ST-07``: ``storage.StrictJsonCodec(max_depth=16)`` vs
   ``isolation.SchemaCodec`` canonical byte, digest, and rejection equivalence across
   representative L1 payloads (``LaunchClaimant``, ``Resolution``, ``CleanupAckRequest``,
   ``ScopeFence``, ``PreemptibleLease``).
2. Gate G0 deferral ``ST-09``: real ``ProjectRegistry.upsert_binding`` plus
   ``ProjectStore.{initialize_project, register_machine}`` ``AA-03`` symlink rejection and
   ``storage.forbid_root_io_guard(process_wide=True)`` zero-``lstat`` synergy.
3. ``04-machine.md`` §7.2 remaining redlines: Option C ``PreemptibleLease`` revocation
   barriers inside the ``20(NB)->40(NB)`` critical section, lease-less ``reserve->release``
   ABA protection and independent ``HandoffFenceSnapshot`` pulse, cross-card GPU and pure
   CPU atomic ``D+1 + STOPPING -> WaitingForIdleExit``, ``ExternalVramObserver.probe``
   ``ARMED``/``RUNNING``/``STOPPING`` same-GPU subtraction and fail-closed exclusions,
   ``RecoveryStore`` end-to-end, ``IdentityReplacementStore`` end-to-end preserving
   ``isolation/worker-slot-*.lock`` inodes, and bidirectional ``on_demand <-> idle.enabled``
   mutual exclusion under ``CONFIG(20)``.
4. 12-family x 3-delegator ``PrincipalCapabilities`` matrix across ``isolation/``,
   ``project/``, and ``machine.route_resolution()`` (including ``RUNNER`` confinement).
5. Gate G1 static manifest and dual-domain lock-rank completeness assertions.
"""

from __future__ import annotations

import ast
import fcntl
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any, Literal

import pytest

from qqtools.plugins.qexp import isolation, kernel, machine, project, storage
from qqtools.plugins.qexp.isolation.contracts import (
    DRAIN_CONVERGENCE_OBLIGATIONS,
    OPERATION_CONTRACTS,
    AdvanceObligationStepRequestPayload,
    AuthorizeLaunchRequestPayload,
    BindingKey,
    CommitClaimRequestPayload,
    CommitTerminalAttemptRequestPayload,
    CommitTerminationSignalRequestPayload,
    ContractViolationError,
    LocalCleanupAckEvidence,
    ObserveCandidatesRequestPayload,
    ObserveScopeStateRequestPayload,
    OperationKind,
    PortRequest,
    PublishMachineSnapshotRequestPayload,
    PublishProgressRequestPayload,
    ReconcileTxRequestPayload,
    ReconcileTxResponsePayload,
    SyncRunningAttemptRequestPayload,
    ValidateAndRenewRegistrationRequestPayload,
    validate_port_request,
)
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    AuthorityMode,
    AuthorityStatus,
    BootId,
    CapabilityDeniedError,
    ClockObservation,
    ClockProviderKind,
    ConsumeLaunchStatus,
    Digest,
    EffectStatus,
    Epoch,
    ExpectedRevision,
    FencingToken,
    Generation,
    GroupName,
    HostId,
    Incarnation,
    InstanceId,
    Lane,
    LaunchClaimant,
    LaunchId,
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
    ScopeKey,
    TaskId,
    TxDecisionStatus,
    TxId,
    TxSubjectKind,
    VerifiedActor,
    WorkBudget,
    WorkBudgetPolicy,
    effective_capabilities,
)
from qqtools.plugins.qexp.machine import (
    AgentConfig,
    BorrowGrant,
    BusyLockYield,
    CapacityLedger,
    CloseExistingClaimAction,
    ExternalVramObserver,
    HandoffFenceSnapshot,
    HoldAndReconcileAction,
    IdentityReplacementStore,
    IdleInstanceId,
    IdleJobConfig,
    LeaseOwnerIdentity,
    LocalConfigLockRank,
    LocalResponsibilityRecord,
    LocalResponsibilityState,
    MachineConfigError,
    MachineConfigStore,
    MachineIdentityError,
    MachinePaths,
    MachineReasonCode,
    NvmlGpuSample,
    NvmlProcessMemory,
    OfferReleased,
    PreemptibleActivated,
    PreemptibleActivateRejected,
    PreemptibleActivateRequest,
    PreemptibleLease,
    PreemptibleLeaseSlot,
    PreemptiblePrepareCommitted,
    PreemptiblePrepareRejected,
    PreemptiblePrepareRequest,
    PreemptibleSendResult,
    PreemptibleStopRecord,
    PreemptibleTransitionCommitted,
    PreemptibleTransitionRejected,
    ProjectBinding,
    ProjectRegistry,
    ProvisionalReserveRequest,
    RecoveryMutationBlocked,
    RecoveryReceipt,
    RecoveryStore,
    RegistryError,
    RegistrySnapshot,
    ReleaseClaimOfferAction,
    ReservationMatch,
    ReservedProvisional,
    ResponsibilityExecution,
    ResponsibilityIdentity,
    ResponsibilityResources,
    ResponsibilitySendGate,
    ResponsibilitySettlement,
    RetainProcessAndEvidenceAction,
    ScopedResolution,
    SendGateCommitted,
    SharedPrecheckOutcome,
    SharedRetirementEvidence,
    VerifyTombstoneAndSettleAction,
    WaitingForIdleExit,
    compute_runtime_id,
    diagnose_machine_identity,
    route_resolution,
    verified_preemptible_lease_pids,
)
from qqtools.plugins.qexp.project import (
    AuthorizeLaunchRequest,
    CleanupAckRequest,
    CleanupPrepareRequest,
    CloseUnconsumedLaunchRequest,
    CommitClaimRequest,
    CommitHistoricalTerminalRequest,
    CommitTerminalRequest,
    CommitTerminationRequest,
    ExpirePrelaunchRequest,
    FinalizeTaskCleanupStepRequest,
    GroupCancelStepRequest,
    MachineSnapshotRequest,
    ProjectStore,
    ReconcileTxRequest,
    RegisterMachineRequest,
    RegistrationRenewRequest,
    RenewLeaseRequest,
    SubmissionItemInput,
    SubmissionRequest,
    SupersedeRequest,
    SyncRunningRequest,
)
from qqtools.plugins.qexp.project.locks import SHARED_LOCK_RANKS
from qqtools.plugins.qexp.storage import (
    DurableStore,
    IoBoundaryViolationError,
    MutationFence,
    MutationFenceError,
    RecordSizeError,
    StrictJsonCodec,
    StrictJsonError,
    SymlinkRejectedError,
    atomic_replace_json,
    canonical_json_digest,
    forbid_root_io_guard,
    os_env,
    read_only_guard,
    require_strict_int,
)
from tests.unit.qexp.gates import manifests

REPO_ROOT = Path(__file__).resolve().parents[4]
QEXP_V2_ROOT = REPO_ROOT / "src" / "qqtools" / "plugins" / "qexp"

_T0 = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
_T0_STR = "2026-12-21T12:00:00Z"
_MACHINE = MachineName("gpu-01")
_GROUP = GroupName("exp-g1")
_TASK_ID = TaskId("0123456789ab")
_ATTEMPT_ID = AttemptId(_TASK_ID, 1)
_OWNER_INST = InstanceId("b" * 32)
_IDLE_ID = IdleInstanceId("idle-g1-01")
_REG_GEN_1 = Incarnation("c" * 32)
_REG_GEN_2 = Incarnation("d" * 32)
_EPOCH_1 = Epoch(1)
_SEED_1 = "1" * 64
_SEED_2 = "2" * 64
_GIB_MIB = 1024
_IDLE_VRAM_MIB = 18 * _GIB_MIB
_JUPYTER_VRAM_MIB = 8 * _GIB_MIB
_TOTAL_VRAM_MIB = _IDLE_VRAM_MIB + _JUPYTER_VRAM_MIB
_EXT_PID = 515151


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _digest(seed: str) -> Digest:
    return Digest(canonical_json_digest({"seed": seed}))


def _host_id() -> HostId:
    return HostId(os_env.read_host_machine_id())


def _boot_id() -> BootId:
    return BootId(os_env.read_boot_id())


def _pid_ns() -> int:
    return os_env.read_pid_namespace_inode()


def _clock(now: datetime = _T0, *, monotonic_observed_at: float = 100.0) -> ClockObservation:
    return ClockObservation(
        observation_id=f"obs-{secrets.token_hex(4)}",
        provider=ClockProviderKind.CHRONY,
        observed_at=now,
        monotonic_observed_at=monotonic_observed_at,
        boot_id=_boot_id(),
        lower_error_seconds=-0.005,
        upper_error_seconds=0.005,
        max_drift_rate=0.0005,
        provider_margin_seconds=0.002,
    )


def _budget(*, items_limit: int = 32) -> WorkBudget:
    return WorkBudget(
        WorkBudgetPolicy(
            items_limit=items_limit,
            operations_limit=256,
            bytes_limit=1024 * 1024,
            soft_deadline_ms=5000,
        ),
        clock_ns=time.monotonic_ns,
    )


def _actor(
    principal: PrincipalKind,
    *,
    runtime_id: RuntimeId | None = None,
    reg_gen: Incarnation | None = _REG_GEN_1,
    epoch: Epoch | None = _EPOCH_1,
) -> VerifiedActor:
    caps = effective_capabilities(principal)
    needs_claim = PrincipalCapabilities.CLAIM_AND_RENEW in caps
    return VerifiedActor.for_principal(
        principal,
        machine_name=_MACHINE,
        runtime_id=runtime_id,
        registration_generation=reg_gen if needs_claim else None,
        executor_epoch=epoch if needs_claim else None,
    )


def _worker_actor(
    delegator: PrincipalKind,
    *,
    runtime_id: RuntimeId,
    reg_gen: Incarnation = _REG_GEN_1,
    epoch: Epoch = _EPOCH_1,
) -> VerifiedActor:
    caps = effective_capabilities(PrincipalKind.WORKER, delegator=delegator)
    needs_claim = PrincipalCapabilities.CLAIM_AND_RENEW in caps
    return VerifiedActor.for_principal(
        PrincipalKind.WORKER,
        delegator=delegator,
        machine_name=_MACHINE,
        capabilities=caps,
        runtime_id=runtime_id,
        registration_generation=reg_gen if needs_claim else None,
        executor_epoch=epoch if needs_claim else None,
    )


def _owner_identity() -> LeaseOwnerIdentity:
    scope = os_env.current_process_scope()
    obs = os_env.observe_process_identity(os.getpid())
    assert obs.state == "present" and obs.stat is not None
    return LeaseOwnerIdentity(
        scope.host_id, BootId(scope.boot_id), scope.pid_ns_inode, os.getpid(), obs.stat.start_time_ticks
    )


def _guardian_pi(pgid: int = 12345, pg_ticks: int = 1) -> ProcessIdentity:
    scope = os_env.current_process_scope()
    return ProcessIdentity(HostId(scope.host_id), BootId(scope.boot_id), scope.pid_ns_inode, None, None, pgid, pg_ticks)


def _make_runtime(
    tmp_path: Path,
    name: str = "rt",
    *,
    seed: str = _SEED_1,
    gpu_ids: tuple[int, ...] = (3,),
    cpu_capacity: int = 4,
    enable_idle: bool = True,
) -> tuple[MachinePaths, RuntimeId, MachineConfigStore, CapacityLedger, IdleJobConfig, Digest]:
    paths = MachinePaths(tmp_path / name, allow_volatile_for_test=True)
    replaced = IdentityReplacementStore(paths).replace_identity(
        machine_name=_MACHINE,
        agent_mode="daemon",
        loop_interval_s=2.0,
        seed=seed,
        transaction_id=OperationId(f"init-{secrets.token_hex(4)}"),
    )
    rid = replaced.new_runtime_id
    cfg_store = MachineConfigStore(paths)
    idle_cfg = cfg_store.set_idle_job_config(
        enabled=enable_idle,
        command="python -c pass",
        gpu_ids=gpu_ids,
        idle_delay_seconds=60,
        stop_timeout_seconds=10,
    )
    assert isinstance(idle_cfg, IdleJobConfig)
    gpu_policy_payload: dict[str, object] = {
        "schema_version": 2,
        "revision": 1,
        "usable_gpu_ids": [0, 1, 2, 3],
        "draining_gpu_ids": [],
    }
    atomic_replace_json(paths.gpu_policy_file, gpu_policy_payload, max_bytes=65_536, mode=0o644)
    gpu_fp = Digest(canonical_json_digest(gpu_policy_payload))

    ledger = CapacityLedger(paths, runtime_id=rid, runtime_generation=1)
    assert not isinstance(ledger.set_cpu_lane_capacity(cpu_capacity, blocking=True), BusyLockYield)
    summary = ledger.run_cold_start_census(blocking=True)
    assert not isinstance(summary, BusyLockYield)
    assert summary.census_complete
    return paths, rid, cfg_store, ledger, idle_cfg, gpu_fp


def _make_prepare_req(
    *,
    owner: LeaseOwnerIdentity,
    gpu_ids: tuple[int, ...],
    gpu_fp: Digest,
    idle_cfg: IdleJobConfig,
    agent_cfg_rev: Revision,
    demand_rev: Revision,
    handoff_rev: int = 0,
    idle_id: IdleInstanceId = _IDLE_ID,
) -> PreemptiblePrepareRequest:
    return PreemptiblePrepareRequest(
        idle_instance_id=idle_id,
        owner_instance_id=_OWNER_INST,
        owner_identity=owner,
        runtime_generation=1,
        resolved_gpu_ids=gpu_ids,
        idle_config_revision=idle_cfg.revision,
        agent_config_revision=agent_cfg_rev,
        gpu_policy_revision=Revision(1),
        gpu_policy_fingerprint=gpu_fp,
        expected_demand_revision=demand_rev,
        handoff_membership_rev=handoff_rev,
        config_digest=Digest(canonical_json_digest(idle_cfg.to_dict())),
        stop_timeout_seconds=10.0,
    )


def _make_activate_req(
    prep: PreemptiblePrepareRequest,
    *,
    rid: RuntimeId,
    expected_record_rev: Revision,
    expires_mono: float,
    pi: ProcessIdentity | None = None,
) -> PreemptibleActivateRequest:
    return PreemptibleActivateRequest(
        idle_instance_id=prep.idle_instance_id,
        owner_instance_id=prep.owner_instance_id,
        runtime_id=rid,
        runtime_generation=prep.runtime_generation,
        expected_record_rev=ExpectedRevision(expected_record_rev),
        owner_identity=prep.owner_identity,
        process_identity=_guardian_pi() if pi is None else pi,
        resolved_gpu_ids=prep.resolved_gpu_ids,
        idle_config_revision=prep.idle_config_revision,
        agent_config_revision=prep.agent_config_revision,
        gpu_policy_revision=prep.gpu_policy_revision,
        gpu_policy_fingerprint=prep.gpu_policy_fingerprint,
        config_digest=prep.config_digest,
        handoff_membership_rev=prep.handoff_membership_rev,
        expires_mono=expires_mono,
        expected_demand_revision=prep.expected_demand_revision,
    )


def _reserve_req(
    *,
    shared_root: Path,
    lane: machine.Lane = "gpu",
    gpu_ids: tuple[int, ...] | None = (0,),
    cpu_slots: int | None = None,
    acq_id: AcquisitionId | None = None,
    task_id: TaskId = _TASK_ID,
    registry_rev: Revision = Revision(1),
) -> ProvisionalReserveRequest:
    return ProvisionalReserveRequest(
        project_id=ProjectId("proj-g1"),
        shared_root=shared_root,
        machine_name=_MACHINE,
        binding_generation=_REG_GEN_1,
        task_id=task_id,
        group_name=None,
        lane=lane,
        gpu_ids=gpu_ids,
        cpu_slots=cpu_slots,
        admission_role="primary",
        admitted_as_borrow=False,
        gpu_limit_gpus=4 if lane == "gpu" else None,
        group_worker_set_epoch=None,
        worker_state_epoch=None,
        expected_registry_revision=registry_rev,
        acquisition_id=acq_id,
    )


def _new_project_store(tmp_path: Path, name: str = "shared") -> tuple[Path, DurableStore, ProjectStore]:
    root = tmp_path / name
    durable = DurableStore()
    store = ProjectStore(root, storage=durable, require_class_a_for_multiwriter=False, now_fn=lambda: _T0)
    return root, durable, store


def _bootstrap_project(
    tmp_path: Path,
    *,
    name: str = "shared",
    rid: RuntimeId | None = None,
) -> tuple[Path, DurableStore, ProjectStore, RuntimeId, ProjectId, TaskId]:
    root, durable, store = _new_project_store(tmp_path, name=name)
    resolved_rid = compute_runtime_id(_SEED_1, _host_id()) if rid is None else rid
    cli = _actor(PrincipalKind.CLI)
    agent = _actor(PrincipalKind.LIVE_AGENT, runtime_id=resolved_rid)
    ident = store.initialize_project(actor=cli, updated_at=_T0)
    store.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=resolved_rid,
            shared_root=root,
            host_id=_host_id(),
            registration_generation=_REG_GEN_1,
            now_utc=_T0,
        ),
        actor=agent,
    )
    prep = store.prepare_submission(
        SubmissionRequest(
            items=(
                SubmissionItemInput(
                    command=("python", "train.py"),
                    working_directory="/work",
                    lane=Lane.GPU,
                    requested_gpus=1,
                    name="g1-task",
                ),
            ),
            target_group=_GROUP,
            create_group=True,
            worker_delta={_MACHINE.value: {"scheduling_role": "primary"}},
            idempotency_key=f"idem-{secrets.token_hex(6)}",
        ),
        actor=cli,
        updated_at=_T0,
    )
    res = store.continue_submission(
        prep.operation_id,
        ExpectedRevision(prep.prepared_rev),
        actor=cli,
        updated_at=_T0,
    )
    assert len(res.task_ids) == 1
    return root, durable, store, resolved_rid, ident.project_id, res.task_ids[0]


def _make_claimant(
    *,
    rid: RuntimeId,
    project_id: ProjectId,
    acq_id: AcquisitionId,
    attempt_id: AttemptId,
    token: FencingToken,
    launch_id: LaunchId,
) -> LaunchClaimant:
    return LaunchClaimant(
        runtime_id=rid,
        project_id=project_id,
        binding_gen=_REG_GEN_1,
        acquisition_id=acq_id,
        attempt_id=attempt_id,
        fencing_token=token,
        launch_id=launch_id,
        runner_nonce=Nonce(secrets.token_hex(16)),
        host_id=_host_id(),
        boot_id=_boot_id(),
        pid_ns=_pid_ns(),
        wrapper_pid=12345,
        wrapper_start_ticks=98765,
    )


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int, int]]:
    snap: dict[str, tuple[int, int, int]] = {}
    if not root.exists():
        return snap
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            full = Path(dirpath) / name
            st = os.lstat(full)
            snap[os.path.relpath(full, root)] = (st.st_size, st.st_ino, st.st_mtime_ns)
    return snap


# ---------------------------------------------------------------------------
# 1. Gate G0 Deferral ST-07: StrictJsonCodec(16) vs SchemaCodec Equivalence
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _ResolutionWireDto:
    subject_kind: TxSubjectKind
    task_id: TaskId
    tx_id: TxId
    decision: TxDecisionStatus
    authority_status: AuthorityStatus
    effect_status: EffectStatus
    attempt_id: AttemptId | None
    acquisition_id: AcquisitionId | None
    input_digest: Digest | None
    current_disposition: str
    winner_rev: Revision | None


@dataclass(frozen=True, slots=True)
class _CleanupAckWireDto:
    obligation_id: OperationId
    task_id: TaskId
    machine_name: MachineName
    proof_kind: Literal["cleanup_receipt", "verified_no_local_residue"]
    receipt_id: str
    receipt_digest: Digest
    verified_attempt_ids: tuple[AttemptId, ...]
    acknowledged_at: str


@dataclass(frozen=True, slots=True)
class _ScopePendingWireDto:
    entity_kind: Literal["task", "group", "submission", "dependency", "gather", "catalog"]
    subject_kind: TxSubjectKind | None
    subject_id: str
    min_source_rev: Annotated[int, isolation.IntRange(min_value=0)]
    expected_graph_rev: Annotated[int, isolation.IntRange(min_value=0)] | None
    op_kind: str
    permanent_delete: bool
    registered_at: str


@dataclass(frozen=True, slots=True)
class _ScopeFenceWireDto:
    schema_version: Literal[1]
    project_id: ProjectId
    domain: Literal["ready", "observation", "dependency"]
    scope_key: ScopeKey
    scope_incarnation: Incarnation
    covered_rev: Annotated[int, isolation.IntRange(min_value=0)]
    view_root: str | None
    view_root_digest: Digest | None
    domain_meta: Mapping[str, int]
    pending: Mapping[str, _ScopePendingWireDto]
    overflow_root_ref: str | None
    overflow_count: Annotated[int, isolation.IntRange(min_value=0)]
    updated_at: str


@dataclass(frozen=True, slots=True)
class _LeaseOwnerWireDto:
    host_id: str
    boot_id: BootId
    pid_ns: Annotated[int, isolation.IntRange(min_value=1)]
    pid: Annotated[int, isolation.IntRange(min_value=1)]
    start_ticks: Annotated[int, isolation.IntRange(min_value=0)]


@dataclass(frozen=True, slots=True)
class _PreemptibleStopWireDto:
    reason: str
    requester: str
    requested_at: str
    grace_deadline_mono: float | None
    grace_deadline_boot_id: BootId
    origin_phase: Literal["PREPARING", "ARMED", "RUNNING"]


@dataclass(frozen=True, slots=True)
class _PreemptibleLeaseWireDto:
    lease_kind: Literal["idle_job"]
    idle_instance_id: str
    owner_instance_id: InstanceId
    owner_identity: _LeaseOwnerWireDto
    phase: Literal["PREPARING", "ARMED", "RUNNING", "STOPPING"]
    created_at: str
    updated_at: str
    resolved_gpu_ids: tuple[int, ...]
    idle_config_revision: Revision
    agent_config_revision: Revision
    gpu_policy_revision: Revision
    gpu_policy_fingerprint: Digest
    demand_revision_at_prepare: Revision
    handoff_membership_rev: Annotated[int, isolation.IntRange(min_value=0)]
    config_digest: Digest
    stop_timeout_seconds: float
    process_identity: ProcessIdentity | None
    command_started_at: str | None
    command_witness_digest: Digest | None
    stop: _PreemptibleStopWireDto | None


def test_st07_strict_json_and_schema_codec_equivalence_across_l1_payloads() -> None:
    """Close ST-07 across LaunchClaimant, Resolution, CleanupAckRequest, ScopeFence, and PreemptibleLease."""
    strict = StrictJsonCodec(max_depth=16)
    schema = isolation.SchemaCodec()
    assert isinstance(schema.strict_json, StrictJsonCodec)

    rid = compute_runtime_id(_SEED_1, _host_id())
    pid = ProjectId("proj-st07")
    acq = AcquisitionId("acq-st07-1")
    lch = LaunchId("lch-st07-1")
    tok = FencingToken(3)
    dig = _digest("st07-α")

    # 1. LaunchClaimant (direct kernel type compiled by SchemaCodec)
    claimant = _make_claimant(rid=rid, project_id=pid, acq_id=acq, attempt_id=_ATTEMPT_ID, token=tok, launch_id=lch)
    claimant_plain = {
        "runtime_id": claimant.runtime_id.value,
        "project_id": claimant.project_id.value,
        "binding_gen": claimant.binding_gen.value,
        "acquisition_id": claimant.acquisition_id.value,
        "attempt_id": claimant.attempt_id.value,
        "fencing_token": claimant.fencing_token.value,
        "launch_id": claimant.launch_id.value,
        "runner_nonce": claimant.runner_nonce.value,
        "host_id": claimant.host_id.value,
        "boot_id": claimant.boot_id.value,
        "pid_ns": claimant.pid_ns,
        "wrapper_pid": claimant.wrapper_pid,
        "wrapper_start_ticks": claimant.wrapper_start_ticks,
    }

    # 2. Resolution (real project.Resolution + isolation ReconcileTxResponsePayload)
    proj_res = project.Resolution(
        subject_kind=TxSubjectKind.COMMIT_CLAIM,
        task_id=_TASK_ID,
        tx_id=TxId("tx-res-1"),
        decision=TxDecisionStatus.SEALED_REJECTED,
        authority_status=AuthorityStatus.CURRENT,
        effect_status=EffectStatus.PROVEN_NO_EFFECT,
        attempt_id=None,
        acquisition_id=acq,
        input_digest=dig,
        current_disposition="claim_not_committed_provisional_releasable",
        winner_rev=Revision(4),
    )
    res_dto = _ResolutionWireDto(
        subject_kind=proj_res.subject_kind,
        task_id=proj_res.task_id,
        tx_id=proj_res.tx_id,
        decision=proj_res.decision,
        authority_status=proj_res.authority_status,
        effect_status=proj_res.effect_status,
        attempt_id=proj_res.attempt_id,
        acquisition_id=proj_res.acquisition_id,
        input_digest=proj_res.input_digest,
        current_disposition=proj_res.current_disposition,
        winner_rev=proj_res.winner_rev,
    )
    res_plain = {
        "subject_kind": "commit_claim",
        "task_id": _TASK_ID.value,
        "tx_id": "tx-res-1",
        "decision": "sealed_rejected",
        "authority_status": "current",
        "effect_status": "proven_no_effect",
        "attempt_id": None,
        "acquisition_id": acq.value,
        "input_digest": dig.value,
        "current_disposition": proj_res.current_disposition,
        "winner_rev": 4,
    }

    # 3. CleanupAckRequest (real project.CleanupAckRequest + isolation LocalCleanupAckEvidence)
    ack = CleanupAckRequest(
        obligation_id=OperationId("obl-ack-1"),
        task_id=_TASK_ID,
        machine_name=_MACHINE,
        proof_kind="cleanup_receipt",
        receipt_id="rcpt-st07-α",
        receipt_digest=dig,
        verified_attempt_ids=frozenset({_ATTEMPT_ID}),
        acknowledged_at=_T0_STR,
    )
    ack_dto = _CleanupAckWireDto(
        obligation_id=ack.obligation_id,
        task_id=ack.task_id,
        machine_name=ack.machine_name,
        proof_kind=ack.proof_kind,
        receipt_id=ack.receipt_id,
        receipt_digest=ack.receipt_digest,
        verified_attempt_ids=tuple(sorted(ack.verified_attempt_ids, key=lambda a: a.value)),
        acknowledged_at=ack.acknowledged_at,
    )
    ack_plain = {
        "obligation_id": ack.obligation_id.value,
        "task_id": ack.task_id.value,
        "machine_name": ack.machine_name.value,
        "proof_kind": ack.proof_kind,
        "receipt_id": ack.receipt_id,
        "receipt_digest": ack.receipt_digest.value,
        "verified_attempt_ids": [_ATTEMPT_ID.value],
        "acknowledged_at": ack.acknowledged_at,
    }

    # 4. ScopeFence payload
    pending_dto = _ScopePendingWireDto(
        entity_kind="task",
        subject_kind=TxSubjectKind.COMMIT_CLAIM,
        subject_id=_TASK_ID.value,
        min_source_rev=2,
        expected_graph_rev=None,
        op_kind="commit_claim",
        permanent_delete=False,
        registered_at=_T0_STR,
    )
    fence_dto = _ScopeFenceWireDto(
        schema_version=1,
        project_id=pid,
        domain="ready",
        scope_key=ScopeKey("ready:group.exp-g1"),
        scope_incarnation=_REG_GEN_1,
        covered_rev=2,
        view_root="views/v2.json",
        view_root_digest=dig,
        domain_meta=MappingProxyType({"gather_rev": 1}),
        pending=MappingProxyType({"tx-z": pending_dto}),
        overflow_root_ref=None,
        overflow_count=0,
        updated_at=_T0_STR,
    )
    fence_plain = {
        "schema_version": 1,
        "project_id": pid.value,
        "domain": "ready",
        "scope_key": "ready:group.exp-g1",
        "scope_incarnation": _REG_GEN_1.value,
        "covered_rev": 2,
        "view_root": "views/v2.json",
        "view_root_digest": dig.value,
        "domain_meta": {"gather_rev": 1},
        "pending": {
            "tx-z": {
                "entity_kind": "task",
                "subject_kind": "commit_claim",
                "subject_id": _TASK_ID.value,
                "min_source_rev": 2,
                "expected_graph_rev": None,
                "op_kind": "commit_claim",
                "permanent_delete": False,
                "registered_at": _T0_STR,
            }
        },
        "overflow_root_ref": None,
        "overflow_count": 0,
        "updated_at": _T0_STR,
    }

    # 5. PreemptibleLease (real machine.PreemptibleLease.to_dict() parity)
    owner = _owner_identity()
    guard_pi = _guardian_pi(pgid=22222, pg_ticks=55)
    real_lease = PreemptibleLease(
        lease_kind="idle_job",
        idle_instance_id=_IDLE_ID,
        owner_instance_id=_OWNER_INST,
        owner_identity=owner,
        phase="ARMED",
        created_at=_T0_STR,
        updated_at=_T0_STR,
        resolved_gpu_ids=(3,),
        idle_config_revision=Revision(1),
        agent_config_revision=Revision(1),
        gpu_policy_revision=Revision(1),
        gpu_policy_fingerprint=dig,
        demand_revision_at_prepare=Revision(2),
        handoff_membership_rev=0,
        config_digest=dig,
        stop_timeout_seconds=10.5,
        process_identity=guard_pi,
    )
    lease_dto = _PreemptibleLeaseWireDto(
        lease_kind="idle_job",
        idle_instance_id=_IDLE_ID.value,
        owner_instance_id=_OWNER_INST,
        owner_identity=_LeaseOwnerWireDto(owner.host_id, owner.boot_id, owner.pid_ns, owner.pid, owner.start_ticks),
        phase="ARMED",
        created_at=_T0_STR,
        updated_at=_T0_STR,
        resolved_gpu_ids=(3,),
        idle_config_revision=Revision(1),
        agent_config_revision=Revision(1),
        gpu_policy_revision=Revision(1),
        gpu_policy_fingerprint=dig,
        demand_revision_at_prepare=Revision(2),
        handoff_membership_rev=0,
        config_digest=dig,
        stop_timeout_seconds=10.5,
        process_identity=guard_pi,
        command_started_at=None,
        command_witness_digest=None,
        stop=None,
    )

    iso_reconcile = ReconcileTxResponsePayload(
        subject_kind=TxSubjectKind.COMMIT_CLAIM,
        task_id=_TASK_ID,
        attempt_id=None,
        acquisition_id=acq,
        tx_id=TxId("tx-res-1"),
        input_digest=dig,
        decision=TxDecisionStatus.SEALED_REJECTED,
        current_disposition="claim_not_committed",
    )
    iso_ack = LocalCleanupAckEvidence(
        proof_kind="cleanup_receipt",
        receipt_id="rcpt-iso-1",
        receipt_digest=dig,
        cleaned_acquisition_ids=(acq,),
        verified_attempt_ids=(_ATTEMPT_ID,),
        completed_at=_T0_STR,
    )

    cases: tuple[tuple[type[Any], Any, Mapping[str, Any]], ...] = (
        (LaunchClaimant, claimant, claimant_plain),
        (_ResolutionWireDto, res_dto, res_plain),
        (_CleanupAckWireDto, ack_dto, ack_plain),
        (_ScopeFenceWireDto, fence_dto, fence_plain),
        (_PreemptibleLeaseWireDto, lease_dto, real_lease.to_dict()),
        (
            ReconcileTxResponsePayload,
            iso_reconcile,
            {
                "subject_kind": "commit_claim",
                "task_id": _TASK_ID.value,
                "attempt_id": None,
                "acquisition_id": acq.value,
                "tx_id": "tx-res-1",
                "input_digest": dig.value,
                "decision": "sealed_rejected",
                "current_disposition": "claim_not_committed",
                "reason": None,
            },
        ),
        (
            LocalCleanupAckEvidence,
            iso_ack,
            {
                "proof_kind": "cleanup_receipt",
                "receipt_id": "rcpt-iso-1",
                "receipt_digest": dig.value,
                "cleaned_acquisition_ids": [acq.value],
                "verified_attempt_ids": [_ATTEMPT_ID.value],
                "completed_at": _T0_STR,
            },
        ),
    )

    for schema_type, value, plain in cases:
        schema_bytes = schema.encode_bytes(schema_type, value, max_bytes=8192)
        strict_bytes = strict.encode_canonical_bytes(plain, max_bytes=8192, record_type=schema_type.__name__)
        assert schema_bytes == strict_bytes, f"canonical bytes diverged for {schema_type.__name__}"
        assert schema.canonical_digest(schema_type, value, max_bytes=8192).value == canonical_json_digest(plain)
        assert schema.decode_bytes(schema_type, schema_bytes, max_bytes=8192) == value

        with pytest.raises(RecordSizeError):
            strict.encode_canonical_bytes(plain, max_bytes=len(schema_bytes) - 1, record_type=schema_type.__name__)
        with pytest.raises(isolation.CodecSizeError):
            schema.encode_bytes(schema_type, value, max_bytes=len(schema_bytes) - 1)

    # Strict bool-vs-int rejection parity (bool True/False rejected where int required).
    bool_as_int_raw = strict.encode_canonical_bytes(
        {**claimant_plain, "fencing_token": True}, max_bytes=4096, record_type="LaunchClaimant"
    )
    parsed_bool = strict.decode_bytes(bool_as_int_raw, max_bytes=4096, record_type="LaunchClaimant")
    with pytest.raises(StrictJsonError) as strict_bool_err:
        require_strict_int(parsed_bool["fencing_token"], field_name="fencing_token")
    assert strict_bool_err.value.reason == "bool_as_int"
    with pytest.raises(isolation.CodecTypeError):
        schema.decode_bytes(LaunchClaimant, bool_as_int_raw, max_bytes=4096)

    # Depth 16 accepted; depth 17 rejected by both codecs.
    depth_16 = (b'{"a":' * 16) + b"1" + (b"}" * 16)
    assert isinstance(strict.decode_bytes(depth_16, max_bytes=4096, record_type="d16"), dict)

    bad_inputs: tuple[tuple[bytes, str, type[isolation.CodecError]], ...] = (
        (b'{"a":1,"a":2}', "duplicate_key", isolation.CodecDuplicateKeyError),
        (b'{"x":NaN}', "non_finite_number", isolation.CodecValueError),
        (b'{"x":Infinity}', "non_finite_number", isolation.CodecValueError),
        (b'{"x":-Infinity}', "non_finite_number", isolation.CodecValueError),
        ((b'{"a":' * 17) + b"1" + (b"}" * 17), "max_depth_exceeded", isolation.CodecDepthError),
    )
    for raw, strict_reason, schema_exc in bad_inputs:
        with pytest.raises(StrictJsonError) as err:
            strict.decode_bytes(raw, max_bytes=4096, record_type="st07_bad")
        assert err.value.reason == strict_reason
        with pytest.raises(schema_exc):
            schema.decode_bytes(LaunchClaimant, raw, max_bytes=4096)


# ---------------------------------------------------------------------------
# 2. Gate G0 Deferral ST-09: AA-03 Symlink Rejection + 0-lstat Guard Synergy
# ---------------------------------------------------------------------------


def test_st09_aa03_symlink_rejection_and_process_wide_guard_zero_lstat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Close ST-09 across ProjectStore, ProjectRegistry, and process_wide forbid_root_io_guard."""
    real_parent = tmp_path / "real-parent"
    canonical_root = real_parent / "proj" / ".qexp"
    canonical_root.mkdir(parents=True)

    leaf_holder = tmp_path / "leaf-holder"
    leaf_holder.mkdir()
    leaf_symlink = leaf_holder / ".qexp"
    leaf_symlink.symlink_to(canonical_root)

    parent_symlink = tmp_path / "link-parent"
    parent_symlink.symlink_to(real_parent)
    intermediate_symlink = parent_symlink / "proj" / ".qexp"

    durable = DurableStore()
    cli = _actor(PrincipalKind.CLI)
    rid = compute_runtime_id(_SEED_1, _host_id())
    agent = _actor(PrincipalKind.LIVE_AGENT, runtime_id=rid)

    # ProjectStore.initialize_project rejects symlinked roots (leaf + intermediate).
    for bad_root in (leaf_symlink, intermediate_symlink):
        bad_store = ProjectStore(bad_root, storage=durable, require_class_a_for_multiwriter=False)
        with pytest.raises(SymlinkRejectedError):
            bad_store.initialize_project(actor=cli, updated_at=_T0)

    # Canonical root succeeds and persists zero-symlink canonical_shared_root.
    store = ProjectStore(canonical_root, storage=durable, require_class_a_for_multiwriter=False)
    ident = store.initialize_project(actor=cli, updated_at=_T0)
    assert ident.canonical_shared_root == os.fspath(canonical_root)

    # ProjectStore.register_machine rejects symlinked shared_root and accepts canonical_root.
    for bad_root in (leaf_symlink, intermediate_symlink):
        with pytest.raises(SymlinkRejectedError):
            store.register_machine(
                RegisterMachineRequest(
                    machine_name=_MACHINE,
                    runtime_id=rid,
                    shared_root=bad_root,
                    host_id=_host_id(),
                    registration_generation=_REG_GEN_1,
                    now_utc=_T0,
                ),
                actor=agent,
            )
    reg = store.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=rid,
            shared_root=canonical_root,
            host_id=_host_id(),
            registration_generation=_REG_GEN_1,
            now_utc=_T0,
        ),
        actor=agent,
    )
    assert reg.canonical_shared_root == os.fspath(canonical_root)

    # ProjectRegistry.upsert_binding rejects symlinked shared_root and accepts canonical_root.
    m_paths, m_rid, cfg_store, ledger, _, _ = _make_runtime(tmp_path, name="st09-rt", enable_idle=False)
    registry = ProjectRegistry(m_paths)

    def _binding(shared_root: Path) -> ProjectBinding:
        return ProjectBinding(
            project_id=ident.project_id,
            shared_root=os.fspath(shared_root),
            machine_name=_MACHINE,
            enabled=True,
            binding_generation=_REG_GEN_1,
            runtime_id=m_rid,
            runtime_root=os.fspath(m_paths.root),
        )

    for bad_root in (leaf_symlink, intermediate_symlink):
        with pytest.raises(RegistryError) as exc_info:
            registry.upsert_binding(_binding(bad_root))
        assert exc_info.value.reason == MachineReasonCode.UNCANONICAL_SHARED_ROOT.to_reason_ref()
    snap = registry.upsert_binding(_binding(canonical_root))
    assert isinstance(snap, RegistrySnapshot)
    assert snap.bindings[0].shared_root == os.fspath(canonical_root)
    assert not (m_paths.root / "inventory.json").exists()

    # Spy on os.lstat and os.stat during guard installation -> ZERO calls on canonical_root (0 total).
    real_lstat = os.lstat
    real_stat = os.stat
    stat_calls: list[tuple[str, str]] = []

    def _spy_lstat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        stat_calls.append(("lstat", os.fsdecode(path)))
        return real_lstat(path, *args, **kwargs)

    def _spy_stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        stat_calls.append(("stat", os.fsdecode(path)))
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", _spy_lstat)
    monkeypatch.setattr(os, "stat", _spy_stat)

    guard_cm = forbid_root_io_guard((canonical_root,), process_wide=True)
    guard_cm.__enter__()
    try:
        assert stat_calls == [], f"Unexpected lstat/stat calls during guard install: {stat_calls}"

        # Direct and symlink-alias access on main thread raise IoBoundaryViolationError.
        for alias in (canonical_root, leaf_symlink, intermediate_symlink):
            with pytest.raises(IoBoundaryViolationError):
                durable.read_bytes_limited(alias / "project" / "identity.json", max_bytes=4096)
        with pytest.raises(IoBoundaryViolationError):
            durable.atomic_replace_json(canonical_root / "blocked.json", {"x": 1}, max_bytes=1024)
        with pytest.raises(IoBoundaryViolationError):
            store.reader.read_project_identity()

        # Process-wide guard also blocks a separate OS thread (direct + symlink alias).
        thread_errors: list[BaseException] = []

        def _worker() -> None:
            for alias in (canonical_root, leaf_symlink, intermediate_symlink):
                try:
                    durable.read_bytes_limited(alias / "project" / "identity.json", max_bytes=4096)
                except BaseException as exc:  # noqa: BLE001
                    thread_errors.append(exc)

        t = threading.Thread(target=_worker)
        t.start()
        t.join(timeout=5.0)
        assert not t.is_alive()
        assert len(thread_errors) == 3
        assert all(isinstance(exc, IoBoundaryViolationError) for exc in thread_errors)

        # Local MachinePaths reads/writes continue cleanly under the process-wide guard.
        updated_cfg = cfg_store.save_config(
            AgentConfig(2, Revision(2), _MACHINE, "daemon", 3.0, _T0_STR),
            expected_revision=ExpectedRevision(Revision(1)),
        )
        assert isinstance(updated_cfg, AgentConfig)
        assert updated_cfg.loop_interval_s == 3.0
        assert cfg_store.load_readonly() == updated_cfg
        assert len(registry.load_uncached().bindings) == 1
        assert ledger.observe_readonly().census_complete is True
    finally:
        guard_cm.__exit__(None, None, None)


# ---------------------------------------------------------------------------
# 3. 04-machine.md §7.2 Remaining Redlines (Option C, VRAM, Recovery, Replace)
# ---------------------------------------------------------------------------


def _spawn_go_sentinel(
    sentinel_path: Path,
    *,
    hold_alive: bool = False,
) -> tuple[subprocess.Popen[bytes], int, int | None, ProcessIdentity]:
    """Spawn a real child process blocked on an anonymous pipe until receiving ``b'G'`` or EOF.

    When ``hold_alive=True``, after writing the sentinel the child blocks on a second
    keep-alive pipe until the parent closes its write end.
    """
    code = (
        "import os, sys; from pathlib import Path; "
        "fd = int(sys.argv[1]); marker = Path(sys.argv[2]); keep_fd = int(sys.argv[3]); "
        "data = os.read(fd, 1); os.close(fd); "
        "tmp = Path(f'{marker}.tmp'); "
        "(tmp.write_text('executed\\n', encoding='utf-8'), os.replace(tmp, marker)) if data == b'G' else None; "
        "(os.read(keep_fd, 1), os.close(keep_fd)) if (data == b'G' and keep_fd >= 0) else None"
    )
    read_fd, write_fd = os.pipe()
    keep_r: int | None = None
    keep_w: int | None = None
    os.set_inheritable(read_fd, True)
    os.set_blocking(write_fd, False)
    pass_fds: list[int] = [read_fd]
    if hold_alive:
        keep_r, keep_w = os.pipe()
        os.set_inheritable(keep_r, True)
        pass_fds.append(keep_r)
    try:
        proc = subprocess.Popen(
            [sys.executable, "-c", code, str(read_fd), str(sentinel_path), str(-1 if keep_r is None else keep_r)],
            pass_fds=tuple(pass_fds),
            close_fds=True,
            start_new_session=True,
        )
    except BaseException:
        os.close(read_fd)
        os.close(write_fd)
        if keep_r is not None:
            os.close(keep_r)
        if keep_w is not None:
            os.close(keep_w)
        raise
    os.close(read_fd)
    if keep_r is not None:
        os.close(keep_r)
    obs = os_env.observe_process_identity(proc.pid)
    assert obs.state == "present" and obs.stat is not None
    return proc, write_fd, keep_w, _guardian_pi(pgid=proc.pid, pg_ticks=obs.stat.start_time_ticks)


def _close_fd_idempotent(fd_box: list[int | None]) -> None:
    fd = fd_box[0]
    if fd is not None:
        fd_box[0] = None
        try:
            os.close(fd)
        except OSError:
            pass


def _wait_for_file_text(path: Path, *, expected: str | None = None, timeout_s: float = 5.0) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            if (expected is None and text) or (expected is not None and text == expected):
                return text
        time.sleep(0.01)
    raise AssertionError(f"Timed out waiting for sentinel {path}")


def _unstarted_exit_receipt(idle_id: IdleInstanceId, rid: RuntimeId) -> dict[str, object]:
    return {
        "schema_version": 2,
        "idle_instance_id": idle_id.value,
        "runtime_id": rid.value,
        "kind": "unstarted_sealed",
        "pgid_absent_verified": True,
        "observed_at": _T0_STR,
        "sender_sealed": True,
        "reason": "revoked_before_go",
    }


def test_activate_preemptible_lease_revocation_barriers_and_race(tmp_path: Path) -> None:
    """Deterministic pre/post-GO revocation matrix using a real child first-instruction sentinel."""
    caps = PrincipalCapabilities.MUTATE_CAPACITY
    shared = tmp_path / "shared" / ".qexp"
    owner = _owner_identity()

    # Case 1: Real monotonic TTL expiry strictly BEFORE GO (zero time.monotonic monkeypatching).
    paths_1, rid_1, cfg_1, ledger_1, idle_1, fp_1 = _make_runtime(tmp_path, name="act-expiry-real")
    agent_1 = cfg_1.load_readonly()
    assert agent_1 is not None
    prep_1 = _make_prepare_req(
        owner=owner, gpu_ids=(3,), gpu_fp=fp_1, idle_cfg=idle_1, agent_cfg_rev=agent_1.revision, demand_rev=Revision(0)
    )
    p_1 = ledger_1.begin_preemptible_lease(
        prep_1,
        capabilities=caps,
        handoff_check=lambda: HandoffFenceSnapshot(0, 0),
        visible_gpu_ids=(0, 1, 2, 3),
        blocking=True,
    )
    assert isinstance(p_1, PreemptiblePrepareCommitted)
    sentinel_1 = tmp_path / "sentinel-case1.marker"
    proc_1, wfd_1, _, pi_1 = _spawn_go_sentinel(sentinel_1)
    wbox_1: list[int | None] = [wfd_1]
    send_calls_1: list[int] = []
    try:
        short_deadline = time.monotonic() + 0.03
        time.sleep(0.06)

        def _send_1() -> PreemptibleSendResult:
            send_calls_1.append(1)
            assert wbox_1[0] is not None
            assert os.write(wbox_1[0], b"G") == 1
            _close_fd_idempotent(wbox_1)
            return PreemptibleSendResult("sent")

        act_1 = ledger_1.activate_preemptible_lease_and_send(
            _make_activate_req(
                prep_1, rid=rid_1, expected_record_rev=p_1.slot.record_rev, expires_mono=short_deadline, pi=pi_1
            ),
            capabilities=caps,
            handoff_check=lambda: HandoffFenceSnapshot(0, 0),
            send_go=_send_1,
            visible_gpu_ids=(0, 1, 2, 3),
            blocking=True,
        )
        assert isinstance(act_1, PreemptibleActivateRejected)
        assert MachineReasonCode.IDLE_GO_PERMIT_EXPIRED.to_reason_ref() in act_1.blocking_reasons
        assert act_1.armed_written is False
        assert act_1.send_status == "definitely_unsent"
        assert send_calls_1 == []

        _close_fd_idempotent(wbox_1)
        assert proc_1.wait(timeout=5.0) == 0
        assert not sentinel_1.exists()

        rcpt_1 = _unstarted_exit_receipt(_IDLE_ID, rid_1)
        rel_1 = ledger_1.release_preemptible_lease(
            _IDLE_ID,
            expected_record_rev=ExpectedRevision(p_1.slot.record_rev),
            exit_receipt=rcpt_1,
            retry_receipt=machine.PreemptibleRetryReceipt(
                _IDLE_ID, "unstarted_sealed", None, _T0_STR, 0, None, _boot_id(), Digest(canonical_json_digest(rcpt_1))
            ),
            capabilities=caps,
            blocking=True,
        )
        assert isinstance(rel_1, machine.PreemptibleTransitionCommitted) and rel_1.operation == "release"
        assert isinstance(
            ledger_1.reserve_provisional(
                _reserve_req(shared_root=shared, lane="gpu", gpu_ids=(0,)),
                capabilities=caps,
                blocking=True,
            ),
            ReservedProvisional,
        )
    finally:
        _close_fd_idempotent(wbox_1)
        if proc_1.poll() is None:
            proc_1.kill()
            proc_1.wait(timeout=5.0)

    # Case 1b: Real monotonic deadline expires AFTER ARMED durability write and BEFORE send_go()
    # (hits capacity.py post-ARMED final expiry recheck with zero time.monotonic monkeypatching).
    paths_1b, rid_1b, cfg_1b, ledger_1b, idle_1b, fp_1b = _make_runtime(tmp_path, name="act-post-armed-expiry")
    agent_1b = cfg_1b.load_readonly()
    assert agent_1b is not None
    prep_1b = _make_prepare_req(
        owner=owner,
        gpu_ids=(3,),
        gpu_fp=fp_1b,
        idle_cfg=idle_1b,
        agent_cfg_rev=agent_1b.revision,
        demand_rev=Revision(0),
    )
    p_1b = ledger_1b.begin_preemptible_lease(
        prep_1b,
        capabilities=caps,
        handoff_check=lambda: HandoffFenceSnapshot(0, 0),
        visible_gpu_ids=(0, 1, 2, 3),
        blocking=True,
    )
    assert isinstance(p_1b, PreemptiblePrepareCommitted)
    sentinel_1b = tmp_path / "sentinel-case1b.marker"
    proc_1b, wfd_1b, _, pi_1b = _spawn_go_sentinel(sentinel_1b)
    wbox_1b: list[int | None] = [wfd_1b]
    send_calls_1b: list[int] = []
    armed_persisted_1b: list[str] = []
    orig_persist_1b = ledger_1b._persist_slot
    try:
        deadline_1b = time.monotonic() + 0.08

        def _stall_after_armed_write(slot: PreemptibleLeaseSlot) -> None:
            orig_persist_1b(slot)
            if slot.lease is not None and slot.lease.phase == "ARMED":
                armed_persisted_1b.append(slot.lease.phase)
                remaining = deadline_1b - time.monotonic()
                if remaining >= 0.0:
                    time.sleep(remaining + 0.03)

        ledger_1b._persist_slot = _stall_after_armed_write  # type: ignore[method-assign]

        def _send_1b() -> PreemptibleSendResult:
            send_calls_1b.append(1)
            assert wbox_1b[0] is not None
            assert os.write(wbox_1b[0], b"G") == 1
            _close_fd_idempotent(wbox_1b)
            return PreemptibleSendResult("sent")

        act_1b = ledger_1b.activate_preemptible_lease_and_send(
            _make_activate_req(
                prep_1b, rid=rid_1b, expected_record_rev=p_1b.slot.record_rev, expires_mono=deadline_1b, pi=pi_1b
            ),
            capabilities=caps,
            handoff_check=lambda: HandoffFenceSnapshot(0, 0),
            send_go=_send_1b,
            visible_gpu_ids=(0, 1, 2, 3),
            blocking=True,
        )
        assert armed_persisted_1b == ["ARMED"]
        assert isinstance(act_1b, PreemptibleActivateRejected)
        assert MachineReasonCode.IDLE_GO_PERMIT_EXPIRED.to_reason_ref() in act_1b.blocking_reasons
        assert act_1b.armed_written is True
        assert act_1b.send_status == "definitely_unsent"
        assert send_calls_1b == []
        assert act_1b.slot is not None and act_1b.slot.lease is not None and act_1b.slot.lease.phase == "ARMED"

        _close_fd_idempotent(wbox_1b)
        assert proc_1b.wait(timeout=5.0) == 0
        assert not sentinel_1b.exists()

        rcpt_1b = {
            "schema_version": 2,
            "idle_instance_id": _IDLE_ID.value,
            "runtime_id": rid_1b.value,
            "kind": "unstarted_sealed",
            "pgid_absent_verified": True,
            "observed_at": _T0_STR,
            "process_group_id": pi_1b.process_group_id,
            "process_group_start_ticks": pi_1b.process_group_start_ticks,
            "sender_sealed": True,
            "reason": "activation_expired_after_armed_write",
        }
        rel_1b = ledger_1b.release_preemptible_lease(
            _IDLE_ID,
            expected_record_rev=ExpectedRevision(act_1b.slot.record_rev),
            exit_receipt=rcpt_1b,
            retry_receipt=machine.PreemptibleRetryReceipt(
                _IDLE_ID,
                "unstarted_sealed",
                None,
                _T0_STR,
                0,
                None,
                _boot_id(),
                Digest(canonical_json_digest(rcpt_1b)),
            ),
            capabilities=caps,
            blocking=True,
        )
        assert isinstance(rel_1b, machine.PreemptibleTransitionCommitted) and rel_1b.operation == "release"
        assert isinstance(
            ledger_1b.reserve_provisional(
                _reserve_req(shared_root=shared, lane="gpu", gpu_ids=(0,)),
                capabilities=caps,
                blocking=True,
            ),
            ReservedProvisional,
        )
    finally:
        ledger_1b._persist_slot = orig_persist_1b  # type: ignore[method-assign]
        _close_fd_idempotent(wbox_1b)
        if proc_1b.poll() is None:
            proc_1b.kill()
            proc_1b.wait(timeout=5.0)

    # Case 2: Concurrent revoke synchronized strictly BEFORE GO boundary (Event ordering + critical-section lock check).
    paths_2, rid_2, cfg_2, ledger_2, idle_2, fp_2 = _make_runtime(tmp_path, name="act-pre-go-revoke")
    ledger_2_other = CapacityLedger(paths_2, runtime_id=rid_2, runtime_generation=1)
    assert not isinstance(ledger_2_other.run_cold_start_census(blocking=True), BusyLockYield)
    agent_2 = cfg_2.load_readonly()
    assert agent_2 is not None
    prep_2 = _make_prepare_req(
        owner=owner, gpu_ids=(3,), gpu_fp=fp_2, idle_cfg=idle_2, agent_cfg_rev=agent_2.revision, demand_rev=Revision(0)
    )
    p_2 = ledger_2.begin_preemptible_lease(
        prep_2,
        capabilities=caps,
        handoff_check=lambda: HandoffFenceSnapshot(0, 0),
        visible_gpu_ids=(0, 1, 2, 3),
        blocking=True,
    )
    assert isinstance(p_2, PreemptiblePrepareCommitted)
    sentinel_2 = tmp_path / "sentinel-case2.marker"
    proc_2, wfd_2, _, pi_2 = _spawn_go_sentinel(sentinel_2)
    wbox_2: list[int | None] = [wfd_2]
    send_calls_2: list[int] = []
    revoke_won = threading.Event()
    res_2_box: dict[str, Any] = {}
    try:

        def _revoke_first() -> None:
            res_2_box["reserve"] = ledger_2_other.reserve_provisional(
                _reserve_req(shared_root=shared, lane="gpu", gpu_ids=(3,)),
                capabilities=caps,
                blocking=True,
            )
            revoke_won.set()

        def _activate_after_revoke() -> None:
            assert revoke_won.wait(timeout=5.0)

            def _send_2() -> PreemptibleSendResult:
                send_calls_2.append(1)
                assert wbox_2[0] is not None
                assert os.write(wbox_2[0], b"G") == 1
                _close_fd_idempotent(wbox_2)
                return PreemptibleSendResult("sent")

            res_2_box["activate"] = ledger_2.activate_preemptible_lease_and_send(
                _make_activate_req(
                    prep_2,
                    rid=rid_2,
                    expected_record_rev=p_2.slot.record_rev,
                    expires_mono=time.monotonic() + 60.0,
                    pi=pi_2,
                ),
                capabilities=caps,
                handoff_check=lambda: HandoffFenceSnapshot(0, 0),
                send_go=_send_2,
                visible_gpu_ids=(0, 1, 2, 3),
                blocking=True,
            )

        t_rev = threading.Thread(target=_revoke_first)
        t_act = threading.Thread(target=_activate_after_revoke)
        t_act.start()
        t_rev.start()
        t_rev.join(timeout=5.0)
        t_act.join(timeout=5.0)
        assert not t_rev.is_alive() and not t_act.is_alive()

        assert isinstance(res_2_box["reserve"], WaitingForIdleExit)
        assert res_2_box["reserve"].stop_written is True
        act_2 = res_2_box["activate"]
        assert isinstance(act_2, PreemptibleActivateRejected)
        assert act_2.armed_written is False
        assert act_2.send_status == "definitely_unsent"
        assert MachineReasonCode.IDLE_GO_DEMAND_CHANGED.to_reason_ref() in act_2.blocking_reasons
        assert MachineReasonCode.IDLE_GO_STOP_PENDING.to_reason_ref() in act_2.blocking_reasons
        assert send_calls_2 == []
        _close_fd_idempotent(wbox_2)
        assert proc_2.wait(timeout=5.0) == 0
        assert not sentinel_2.exists()

        # confirm_preemptible_lease_running strictly rejects STOPPING with IDLE_GO_STOP_PENDING.
        slot_2_after = ledger_2.observe_preemptible_lease_readonly().slot
        assert slot_2_after is not None and slot_2_after.lease is not None
        assert slot_2_after.lease.phase == "STOPPING"
        cfm_bad = ledger_2.confirm_preemptible_lease_running(
            _IDLE_ID,
            expected_record_rev=ExpectedRevision(slot_2_after.record_rev),
            command_started_at=_T0_STR,
            command_witness_digest=_digest("late-witness"),
            capabilities=caps,
            blocking=True,
        )
        assert isinstance(cfm_bad, PreemptibleTransitionRejected) and cfm_bad.operation == "confirm"
        assert cfm_bad.reason == MachineReasonCode.IDLE_GO_STOP_PENDING.to_reason_ref()
        assert ledger_2.observe_readonly().held_gpu_ids == frozenset()
    finally:
        _close_fd_idempotent(wbox_2)
        if proc_2.poll() is None:
            proc_2.kill()
            proc_2.wait(timeout=5.0)

    # Case 3: Revoke/preemption arrives strictly AFTER GO succeeded (child sentinel executes; post-launch eviction required).
    paths_3, rid_3, cfg_3, ledger_3, idle_3, fp_3 = _make_runtime(tmp_path, name="act-post-go-revoke")
    ledger_3_other = CapacityLedger(paths_3, runtime_id=rid_3, runtime_generation=1)
    assert not isinstance(ledger_3_other.run_cold_start_census(blocking=True), BusyLockYield)
    agent_3 = cfg_3.load_readonly()
    assert agent_3 is not None
    prep_3 = _make_prepare_req(
        owner=owner, gpu_ids=(3,), gpu_fp=fp_3, idle_cfg=idle_3, agent_cfg_rev=agent_3.revision, demand_rev=Revision(0)
    )
    p_3 = ledger_3.begin_preemptible_lease(
        prep_3,
        capabilities=caps,
        handoff_check=lambda: HandoffFenceSnapshot(0, 0),
        visible_gpu_ids=(0, 1, 2, 3),
        blocking=True,
    )
    assert isinstance(p_3, PreemptiblePrepareCommitted)
    sentinel_3 = tmp_path / "sentinel-case3.marker"
    proc_3, wfd_3, keep_w_3, pi_3 = _spawn_go_sentinel(sentinel_3, hold_alive=True)
    wbox_3: list[int | None] = [wfd_3]
    kbox_3: list[int | None] = [keep_w_3]
    entered_handoff = threading.Event()
    release_handoff = threading.Event()
    go_committed = threading.Event()
    send_calls_3: list[int] = []
    res_3_box: dict[str, Any] = {}
    try:

        def _handoff_barrier() -> HandoffFenceSnapshot:
            entered_handoff.set()
            assert release_handoff.wait(timeout=5.0)
            return HandoffFenceSnapshot(0, 0)

        def _activate_first() -> None:
            def _send_3() -> PreemptibleSendResult:
                send_calls_3.append(1)
                assert wbox_3[0] is not None
                assert os.write(wbox_3[0], b"G") == 1
                _close_fd_idempotent(wbox_3)
                return PreemptibleSendResult("sent")

            res_3_box["activate"] = ledger_3.activate_preemptible_lease_and_send(
                _make_activate_req(
                    prep_3,
                    rid=rid_3,
                    expected_record_rev=p_3.slot.record_rev,
                    expires_mono=time.monotonic() + 60.0,
                    pi=pi_3,
                ),
                capabilities=caps,
                handoff_check=_handoff_barrier,
                send_go=_send_3,
                visible_gpu_ids=(0, 1, 2, 3),
                blocking=True,
            )
            go_committed.set()

        def _contend_then_revoke_after_go() -> None:
            assert entered_handoff.wait(timeout=5.0)
            # While activate holds LOCAL_ADMISSION(40), non-blocking reserve MUST yield instead of racing past GO.
            res_3_box["during_lock"] = ledger_3_other.reserve_provisional(
                _reserve_req(shared_root=shared, lane="gpu", gpu_ids=(3,)),
                capabilities=caps,
                blocking=False,
            )
            release_handoff.set()
            assert go_committed.wait(timeout=5.0)
            res_3_box["post_go_reserve"] = ledger_3_other.reserve_provisional(
                _reserve_req(shared_root=shared, lane="gpu", gpu_ids=(3,)),
                capabilities=caps,
                blocking=True,
            )

        t_act3 = threading.Thread(target=_activate_first)
        t_rev3 = threading.Thread(target=_contend_then_revoke_after_go)
        t_act3.start()
        t_rev3.start()
        t_act3.join(timeout=5.0)
        t_rev3.join(timeout=5.0)
        assert not t_act3.is_alive() and not t_rev3.is_alive()

        assert isinstance(res_3_box["during_lock"], BusyLockYield)
        assert isinstance(res_3_box["activate"], PreemptibleActivated)
        assert send_calls_3 == [1]
        assert _wait_for_file_text(sentinel_3) == "executed\n"
        # Child process group MUST still be genuinely alive after writing its sentinel.
        assert proc_3.poll() is None

        # Post-GO demand MUST return WaitingForIdleExit and move ARMED -> STOPPING (never claiming GO never fired).
        post_res = res_3_box["post_go_reserve"]
        assert isinstance(post_res, WaitingForIdleExit)
        assert post_res.idle_state == "STOPPING"
        assert post_res.stop_written is True
        slot_3_after = ledger_3.observe_preemptible_lease_readonly().slot
        assert slot_3_after is not None and slot_3_after.lease is not None
        assert slot_3_after.lease.phase == "STOPPING"
        assert slot_3_after.lease.stop is not None and slot_3_after.lease.stop.origin_phase == "ARMED"
        assert ledger_3.observe_readonly().held_gpu_ids == frozenset()

        # Second training admission attempt while child process group is STILL ALIVE must still be refused.
        assert proc_3.poll() is None
        post_res_2 = ledger_3_other.reserve_provisional(
            _reserve_req(shared_root=shared, lane="gpu", gpu_ids=(3,)),
            capabilities=caps,
            blocking=True,
        )
        assert isinstance(post_res_2, WaitingForIdleExit)
        assert post_res_2.idle_state == "STOPPING"
        assert post_res_2.demand_revision == Revision(post_res.demand_revision.value + 1)

        # Cannot reverse STOPPING back to RUNNING; training remains blocked until child exits & receipt releases.
        slot_3_still_stopping = ledger_3.observe_preemptible_lease_readonly().slot
        assert slot_3_still_stopping is not None
        late_cfm = ledger_3.confirm_preemptible_lease_running(
            _IDLE_ID,
            expected_record_rev=ExpectedRevision(slot_3_still_stopping.record_rev),
            command_started_at=_T0_STR,
            command_witness_digest=_digest("post-go-late"),
            capabilities=caps,
            blocking=True,
        )
        assert isinstance(late_cfm, PreemptibleTransitionRejected) and late_cfm.operation == "confirm"
        assert late_cfm.reason == MachineReasonCode.IDLE_GO_STOP_PENDING.to_reason_ref()

        _close_fd_idempotent(kbox_3)
        assert proc_3.wait(timeout=5.0) == 0
        exited_receipt_3 = {
            "schema_version": 2,
            "idle_instance_id": _IDLE_ID.value,
            "runtime_id": rid_3.value,
            "kind": "exited",
            "pgid_absent_verified": True,
            "observed_at": _T0_STR,
            "process_group_id": pi_3.process_group_id,
            "process_group_start_ticks": pi_3.process_group_start_ticks,
            "exit_code": 0,
        }
        rel_3 = ledger_3.release_preemptible_lease(
            _IDLE_ID,
            expected_record_rev=ExpectedRevision(slot_3_still_stopping.record_rev),
            exit_receipt=exited_receipt_3,
            retry_receipt=machine.PreemptibleRetryReceipt(
                _IDLE_ID,
                "succeeded",
                0,
                _T0_STR,
                0,
                None,
                _boot_id(),
                Digest(canonical_json_digest(exited_receipt_3)),
            ),
            capabilities=caps,
            blocking=True,
        )
        assert isinstance(rel_3, machine.PreemptibleTransitionCommitted) and rel_3.operation == "release"
        assert isinstance(
            ledger_3_other.reserve_provisional(
                _reserve_req(shared_root=shared, lane="gpu", gpu_ids=(3,)),
                capabilities=caps,
                blocking=True,
            ),
            ReservedProvisional,
        )
    finally:
        release_handoff.set()
        _close_fd_idempotent(wbox_3)
        _close_fd_idempotent(kbox_3)
        if proc_3.poll() is None:
            proc_3.kill()
            proc_3.wait(timeout=5.0)


def test_leaseless_reserve_release_aba_and_independent_handoff_pulse(tmp_path: Path) -> None:
    """Verify lease-less reserve->release bumps D and HandoffFenceSnapshot pulses independently."""
    caps = PrincipalCapabilities.MUTATE_CAPACITY
    shared = tmp_path / "shared" / ".qexp"
    _, rid, cfg_store, ledger, idle_cfg, gpu_fp = _make_runtime(tmp_path, name="aba-rt")
    agent_cfg = cfg_store.load_readonly()
    assert agent_cfg is not None
    owner = _owner_identity()

    slot0 = ledger.observe_preemptible_lease_readonly().slot
    assert slot0 is not None and slot0.lease is None
    d0 = slot0.demand_revision

    # Lease-less reserve -> release MUST increment demand_revision even with lease=None.
    acq_id = AcquisitionId("a" * 32)
    r_out = ledger.reserve_provisional(
        _reserve_req(shared_root=shared, lane="gpu", gpu_ids=(0,), acq_id=acq_id),
        capabilities=caps,
        blocking=True,
    )
    assert isinstance(r_out, ReservedProvisional)
    rel_out = ledger.release_unprepared_offer(
        acq_id,
        ExpectedRevision(Revision(1)),
        capabilities=caps,
        expected=ReservationMatch(
            project_id=ProjectId("proj-g1"),
            task_id=_TASK_ID,
            lane="gpu",
            gpu_ids=(0,),
            cpu_slots=None,
            binding_generation=_REG_GEN_1,
        ),
        blocking=True,
    )
    assert isinstance(rel_out, OfferReleased)

    slot1 = ledger.observe_preemptible_lease_readonly().slot
    assert slot1 is not None and slot1.lease is None
    d1 = slot1.demand_revision
    assert d1 == Revision(d0.value + 1)

    # Stale prepare using d0 is rejected (ABA defeated).
    stale_prep = _make_prepare_req(
        owner=owner,
        gpu_ids=(3,),
        gpu_fp=gpu_fp,
        idle_cfg=idle_cfg,
        agent_cfg_rev=agent_cfg.revision,
        demand_rev=d0,
        handoff_rev=5,
    )
    stale_res = ledger.begin_preemptible_lease(
        stale_prep,
        capabilities=caps,
        handoff_check=lambda: HandoffFenceSnapshot(5, 0),
        visible_gpu_ids=(0, 1, 2, 3),
        blocking=True,
    )
    assert isinstance(stale_res, PreemptiblePrepareRejected)
    assert stale_res.reason == MachineReasonCode.IDLE_GO_DEMAND_CHANGED.to_reason_ref()

    # Fresh prepare at d1 succeeds; independent handoff pulse (with D unchanged) blocks activation.
    fresh_prep = _make_prepare_req(
        owner=owner,
        gpu_ids=(3,),
        gpu_fp=gpu_fp,
        idle_cfg=idle_cfg,
        agent_cfg_rev=agent_cfg.revision,
        demand_rev=d1,
        handoff_rev=5,
    )
    prep_ok = ledger.begin_preemptible_lease(
        fresh_prep,
        capabilities=caps,
        handoff_check=lambda: HandoffFenceSnapshot(5, 0),
        visible_gpu_ids=(0, 1, 2, 3),
        blocking=True,
    )
    assert isinstance(prep_ok, PreemptiblePrepareCommitted)
    for pulse in (HandoffFenceSnapshot(6, 0), HandoffFenceSnapshot(5, 1)):
        send_calls: list[int] = []

        def _send_pulse() -> PreemptibleSendResult:
            send_calls.append(1)
            return PreemptibleSendResult("sent")

        act = ledger.activate_preemptible_lease_and_send(
            _make_activate_req(
                fresh_prep, rid=rid, expected_record_rev=prep_ok.slot.record_rev, expires_mono=time.monotonic() + 60.0
            ),
            capabilities=caps,
            handoff_check=lambda p=pulse: p,
            send_go=_send_pulse,
            visible_gpu_ids=(0, 1, 2, 3),
            blocking=True,
        )
        assert isinstance(act, PreemptibleActivateRejected)
        assert MachineReasonCode.IDLE_GO_HANDOFF_CHANGED.to_reason_ref() in act.blocking_reasons
        assert act.armed_written is False and send_calls == []
    assert ledger.observe_preemptible_lease_readonly().slot.demand_revision == d1  # type: ignore[union-attr]


def test_cross_card_gpu_and_cpu_demand_atomic_stop_and_borrow_invalidation(tmp_path: Path) -> None:
    """Verify cross-card GPU and pure CPU demand atomically bump D+1, flip STOPPING, and return WaitingForIdleExit."""
    caps = PrincipalCapabilities.MUTATE_CAPACITY
    shared = tmp_path / "shared" / ".qexp"
    _, rid, cfg_store, ledger, idle_cfg, gpu_fp = _make_runtime(tmp_path, name="cross-card")
    agent_cfg = cfg_store.load_readonly()
    assert agent_cfg is not None
    owner = _owner_identity()

    def _arm_lease(idle_id: IdleInstanceId, demand_rev: Revision) -> PreemptibleLeaseSlot:
        prep = _make_prepare_req(
            owner=owner,
            gpu_ids=(3,),
            gpu_fp=gpu_fp,
            idle_cfg=idle_cfg,
            agent_cfg_rev=agent_cfg.revision,
            demand_rev=demand_rev,
            idle_id=idle_id,
        )
        p_res = ledger.begin_preemptible_lease(
            prep,
            capabilities=caps,
            handoff_check=lambda: HandoffFenceSnapshot(0, 0),
            visible_gpu_ids=(0, 1, 2, 3),
            blocking=True,
        )
        assert isinstance(p_res, PreemptiblePrepareCommitted)
        a_res = ledger.activate_preemptible_lease_and_send(
            _make_activate_req(
                prep, rid=rid, expected_record_rev=p_res.slot.record_rev, expires_mono=time.monotonic() + 60.0
            ),
            capabilities=caps,
            handoff_check=lambda: HandoffFenceSnapshot(0, 0),
            send_go=lambda: PreemptibleSendResult("sent"),
            visible_gpu_ids=(0, 1, 2, 3),
            blocking=True,
        )
        assert isinstance(a_res, PreemptibleActivated)
        c_res = ledger.confirm_preemptible_lease_running(
            idle_id,
            expected_record_rev=ExpectedRevision(a_res.slot.record_rev),
            command_started_at=_T0_STR,
            command_witness_digest=_digest(idle_id.value),
            capabilities=caps,
            blocking=True,
        )
        assert isinstance(c_res, PreemptibleTransitionCommitted) and c_res.operation == "confirm"
        return c_res.slot

    # 1. Cross-card GPU(0) while Idle runs on GPU(3) -> WaitingForIdleExit + D+1 + STOPPING + BorrowGrant consumed.
    slot_run = _arm_lease(IdleInstanceId("idle-cc-1"), Revision(0))
    grant = BorrowGrant(
        grant_id="grant-cc-1",
        project_id=ProjectId("proj-g1"),
        task_id=_TASK_ID,
        lane="gpu",
        gpu_ids=(0,),
        cpu_slots=None,
        capacity_digest=ledger.capacity_digest_readonly(),
        registry_revision=Revision(1),
        expires_mono=time.monotonic() + 60.0,
    )
    gpu_req = ProvisionalReserveRequest(
        project_id=ProjectId("proj-g1"),
        shared_root=shared,
        machine_name=_MACHINE,
        binding_generation=_REG_GEN_1,
        task_id=_TASK_ID,
        group_name=None,
        lane="gpu",
        gpu_ids=(0,),
        cpu_slots=None,
        admission_role="borrow",
        admitted_as_borrow=True,
        gpu_limit_gpus=4,
        group_worker_set_epoch=None,
        worker_state_epoch=None,
        expected_registry_revision=Revision(1),
    )
    wait_gpu = ledger.reserve_provisional(gpu_req, capabilities=caps, borrow_grant=grant, blocking=True)
    assert isinstance(wait_gpu, WaitingForIdleExit)
    assert wait_gpu.idle_state == "STOPPING"
    assert wait_gpu.stop_written is True
    assert wait_gpu.demand_revision == Revision(slot_run.demand_revision.value + 1)
    assert ledger.observe_readonly().total_record_count == 0

    after_gpu = ledger.observe_preemptible_lease_readonly().slot
    assert after_gpu is not None and after_gpu.lease is not None
    assert after_gpu.lease.phase == "STOPPING"
    first_stop = after_gpu.lease.stop
    assert first_stop is not None and first_stop.origin_phase == "RUNNING"

    # Reusing the invalidated BorrowGrant is rejected.
    reuse = ledger.reserve_provisional(gpu_req, capabilities=caps, borrow_grant=grant, blocking=True)
    assert isinstance(reuse, machine.ReserveRejected)
    assert reuse.reason == MachineReasonCode.BORROW_GRANT_CONSUMED.to_reason_ref()

    # Repeated pure CPU demand preserves first stop record verbatim while bumping D+1.
    wait_cpu_repeat = ledger.reserve_provisional(
        _reserve_req(shared_root=shared, lane="cpu", gpu_ids=None, cpu_slots=1),
        capabilities=caps,
        blocking=True,
    )
    assert isinstance(wait_cpu_repeat, WaitingForIdleExit)
    assert wait_cpu_repeat.demand_revision == Revision(after_gpu.demand_revision.value + 1)
    after_repeat = ledger.observe_preemptible_lease_readonly().slot
    assert after_repeat is not None and after_repeat.lease is not None
    assert after_repeat.lease.stop == first_stop

    # Release first lease and start fresh lease; pure CPU demand alone stops active Idle lease.
    exit_receipt = {
        "schema_version": 2,
        "idle_instance_id": "idle-cc-1",
        "runtime_id": rid.value,
        "kind": "exited",
        "pgid_absent_verified": True,
        "observed_at": _T0_STR,
        "process_group_id": 12345,
        "process_group_start_ticks": 1,
        "exit_code": 0,
    }
    retry_rcpt = machine.PreemptibleRetryReceipt(
        IdleInstanceId("idle-cc-1"),
        "succeeded",
        0,
        _T0_STR,
        0,
        None,
        _boot_id(),
        Digest(canonical_json_digest(exit_receipt)),
    )
    rel = ledger.release_preemptible_lease(
        IdleInstanceId("idle-cc-1"),
        expected_record_rev=ExpectedRevision(after_repeat.record_rev),
        exit_receipt=exit_receipt,
        retry_receipt=retry_rcpt,
        capabilities=caps,
        blocking=True,
    )
    assert isinstance(rel, machine.PreemptibleTransitionCommitted) and rel.operation == "release"

    slot_run_2 = _arm_lease(IdleInstanceId("idle-cc-2"), rel.slot.demand_revision)
    wait_cpu = ledger.reserve_provisional(
        _reserve_req(shared_root=shared, lane="cpu", gpu_ids=None, cpu_slots=1),
        capabilities=caps,
        blocking=True,
    )
    assert isinstance(wait_cpu, WaitingForIdleExit)
    assert wait_cpu.idle_instance_id == IdleInstanceId("idle-cc-2")
    assert wait_cpu.idle_state == "STOPPING"
    assert wait_cpu.demand_revision == Revision(slot_run_2.demand_revision.value + 1)
    assert ledger.observe_readonly().total_record_count == 0


class _StaticNvmlProvider:
    def __init__(self, samples: Mapping[int, NvmlGpuSample]) -> None:
        self._samples = samples

    def sample_gpus(self, gpu_ids: Sequence[int]) -> Mapping[int, NvmlGpuSample]:
        return {gid: self._samples[gid] for gid in gpu_ids if gid in self._samples}


def _spawn_pg_with_child() -> tuple[subprocess.Popen[bytes], int, int, int, int]:
    script = (
        "import subprocess, sys, time; "
        "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        "print(c.pid, flush=True); time.sleep(60)"
    )
    leader = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, start_new_session=True)
    assert leader.stdout is not None
    child_pid = int(leader.stdout.readline().decode("ascii").strip())
    l_obs = os_env.observe_process_identity(leader.pid)
    c_obs = os_env.observe_process_identity(child_pid)
    assert l_obs.stat is not None and c_obs.stat is not None
    return leader, leader.pid, l_obs.stat.start_time_ticks, child_pid, c_obs.stat.start_time_ticks


def test_external_vram_probe_armed_running_stopping_and_fail_closed(tmp_path: Path) -> None:
    """Verify same-GPU Idle VRAM subtraction from ARMED->RUNNING->STOPPING and fail-closed exclusions."""
    paths, rid, cfg_store, ledger, _, _ = _make_runtime(tmp_path, name="vram-rt")
    scope = os_env.current_process_scope()
    leader, pgid, pg_ticks, child_pid, _ = _spawn_pg_with_child()
    try:
        samples = {
            0: NvmlGpuSample(0, 2 * _GIB_MIB, (NvmlProcessMemory(_EXT_PID + 1, 2 * _GIB_MIB),)),
            3: NvmlGpuSample(
                3,
                _TOTAL_VRAM_MIB,
                (
                    NvmlProcessMemory(pgid, 10 * _GIB_MIB, "compute"),
                    NvmlProcessMemory(child_pid, 8 * _GIB_MIB, "compute"),
                    NvmlProcessMemory(_EXT_PID, _JUPYTER_VRAM_MIB, "compute"),
                ),
            ),
        }
        observer = ExternalVramObserver(paths, cfg_store, ledger, nvml_provider=_StaticNvmlProvider(samples))

        def _write_slot(
            *,
            phase: str,
            with_identity: bool = True,
            origin_phase: str = "RUNNING",
            override_ticks: int = pg_ticks,
            gen: int = 1,
        ) -> None:
            owner = LeaseOwnerIdentity(scope.host_id, BootId(scope.boot_id), scope.pid_ns_inode, os.getpid(), 1)
            pi = (
                ProcessIdentity(
                    HostId(scope.host_id), BootId(scope.boot_id), scope.pid_ns_inode, None, None, pgid, override_ticks
                )
                if with_identity
                else None
            )
            stop = (
                PreemptibleStopRecord("training", "agent", _T0_STR, 100.0, BootId(scope.boot_id), origin_phase)  # type: ignore[arg-type]
                if phase == "STOPPING"
                else None
            )
            started = _T0_STR if phase == "RUNNING" or (phase == "STOPPING" and origin_phase == "RUNNING") else None
            witness = _digest("w") if started is not None else None
            lease = PreemptibleLease(
                lease_kind="idle_job",
                idle_instance_id=_IDLE_ID,
                owner_instance_id=_OWNER_INST,
                owner_identity=owner,
                phase=phase,  # type: ignore[arg-type]
                created_at=_T0_STR,
                updated_at=_T0_STR,
                resolved_gpu_ids=(3,),
                idle_config_revision=Revision(1),
                agent_config_revision=Revision(1),
                gpu_policy_revision=Revision(1),
                gpu_policy_fingerprint=_digest("fp"),
                demand_revision_at_prepare=Revision(0),
                handoff_membership_rev=0,
                config_digest=_digest("cfg"),
                stop_timeout_seconds=10.0,
                process_identity=pi,
                command_started_at=started,
                command_witness_digest=witness,
                stop=stop,
            )
            slot = PreemptibleLeaseSlot(2, rid, gen, Revision(2), Revision(0), lease, None)
            atomic_replace_json(paths.preemptible_lease_file, slot.to_dict(), max_bytes=16_384, mode=0o644)

        # Positive: ARMED, RUNNING, STOPPING-with-identity subtract 18 GiB Idle leaving 8 GiB Jupyter.
        for phase in ("ARMED", "RUNNING", "STOPPING"):
            _write_slot(phase=phase, with_identity=True, origin_phase="RUNNING")
            snap = observer.probe((0, 3), reserved_gpu_ids=(), runtime_id=rid)
            assert snap.per_gpu_external_mib == {0: 2 * _GIB_MIB, 3: _JUPYTER_VRAM_MIB}
            assert snap.excluded_idle_gpu_ids == (3,)
            assert snap.accounting_mode == "process_level"

        # Fail-closed: PREPARING, empty-identity STOPPING, PID reuse, mismatched generation.
        fail_cases = (
            dict(phase="PREPARING", with_identity=False, origin_phase="PREPARING", override_ticks=pg_ticks, gen=1),
            dict(phase="STOPPING", with_identity=False, origin_phase="PREPARING", override_ticks=pg_ticks, gen=1),
            dict(phase="RUNNING", with_identity=True, origin_phase="RUNNING", override_ticks=pg_ticks + 999, gen=1),
            dict(phase="RUNNING", with_identity=True, origin_phase="RUNNING", override_ticks=pg_ticks, gen=2),
        )
        for kwargs in fail_cases:
            _write_slot(**kwargs)  # type: ignore[arg-type]
            assert not verified_preemptible_lease_pids(ledger, runtime_id=rid).pids
            snap = observer.probe((0, 3), reserved_gpu_ids=(), runtime_id=rid)
            assert snap.per_gpu_external_mib == {0: 2 * _GIB_MIB, 3: _TOTAL_VRAM_MIB}
            assert snap.excluded_idle_gpu_ids == ()
    finally:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except OSError:
            pass
        if leader.stdout is not None:
            leader.stdout.close()
        leader.wait(timeout=5.0)


def test_recovery_store_end_to_end_and_blocks_ordinary_mutations(tmp_path: Path) -> None:
    """Verify RecoveryStore full lifecycle, fence blocking, durable receipt, and atomic confirm."""
    paths, rid, _, ledger, _, _ = _make_runtime(tmp_path, name="rec-rt", enable_idle=False)
    shared = tmp_path / "rec-shared" / ".qexp"
    shared.mkdir(parents=True)
    registry = ProjectRegistry(paths)
    binding = ProjectBinding(
        project_id=ProjectId("proj-rec-g1"),
        shared_root=os.fspath(shared),
        machine_name=_MACHINE,
        enabled=True,
        binding_generation=_REG_GEN_1,
        runtime_id=rid,
        runtime_root=os.fspath(paths.root),
    )
    assert isinstance(registry.upsert_binding(binding), RegistrySnapshot)
    store = RecoveryStore(paths, registry, ledger)
    op_id = OperationId("op-rec-g1-001")
    proof = SharedRetirementEvidence(
        project_id=binding.project_id,
        machine_name=_MACHINE,
        retired_generation=_REG_GEN_1,
        successor_generation=_REG_GEN_2,
        retirement_proof_digest=_digest("ret-proof"),
        retired_at=_T0_STR,
    )

    preview = store.preview(binding.project_id, proof)
    assert preview.can_prepare is True
    prep = store.prepare(
        binding.project_id,
        operation_id=op_id,
        expected_digest=preview.expected_digest,
        shared_proof=proof,
    )
    assert not isinstance(prep, BusyLockYield)
    assert prep.phase == "prepared"

    # Active recovery blocks normal upsert_binding, set_enabled, and remove_binding.
    with pytest.raises(RecoveryMutationBlocked):
        registry.upsert_binding(binding)
    with pytest.raises(RecoveryMutationBlocked):
        registry.set_enabled(binding.project_id, False, expected_machine_name=_MACHINE)
    with pytest.raises(RecoveryMutationBlocked):
        registry.remove_binding(binding.project_id)

    inst = store.install_disabled_successor(binding.project_id, op_id)
    assert not isinstance(inst, BusyLockYield)
    assert inst.phase == "awaiting_precheck"

    chk = store.record_precheck_result(
        binding.project_id,
        op_id,
        SharedPrecheckOutcome(
            operation_id=op_id,
            project_id=binding.project_id,
            successor_generation=_REG_GEN_2,
            passed=True,
            precheck_digest=_digest("precheck-ok"),
            checked_at=_T0_STR,
        ),
    )
    assert not isinstance(chk, BusyLockYield)
    assert chk.phase == "awaiting_confirmation"

    receipt = store.confirm_enablement(binding.project_id, op_id, confirm_generation=_REG_GEN_2)
    assert isinstance(receipt, RecoveryReceipt)
    assert store.read_receipt(op_id) == receipt

    final_snap = registry.load_uncached()
    assert binding.project_id not in final_snap.active_recoveries
    enabled_b = final_snap.bindings[0]
    assert enabled_b.enabled is True
    assert enabled_b.binding_generation == _REG_GEN_2
    assert enabled_b.recovery_confirmed_at == receipt.confirmed_at
    assert store.read_stage(enabled_b) == "confirmed"


def test_identity_replacement_end_to_end_preserves_worker_slot_inodes(tmp_path: Path) -> None:
    """Verify diagnose readonly, blockers, same-runtime_id rejection, archive, and preserved slot lock inodes."""
    paths, old_rid, cfg_store, ledger, idle_cfg, gpu_fp = _make_runtime(tmp_path, name="rep-rt")
    store = IdentityReplacementStore(paths)
    shared = tmp_path / "rep-shared" / ".qexp"
    shared.mkdir(parents=True)

    # Create all 4 isolation worker-slot lock files and snapshot their (st_dev, st_ino).
    paths.isolation_dir.mkdir(parents=True, exist_ok=True)
    slot_inodes: dict[str, tuple[int, int]] = {}
    for idx in range(4):
        slot_lock = paths.isolation_dir / f"worker-slot-{idx}.lock"
        slot_lock.write_bytes(b"")
        st = os.lstat(slot_lock)
        slot_inodes[slot_lock.name] = (st.st_dev, st.st_ino)

    # diagnose_machine_identity works strictly under read_only_guard() with zero writes.
    before = _snapshot_tree(paths.root)
    with read_only_guard():
        diag = diagnose_machine_identity(paths)
    assert diag.status == "healthy"
    assert diag.identity is not None and diag.identity.runtime_id == old_rid
    assert _snapshot_tree(paths.root) == before

    caps = PrincipalCapabilities.MUTATE_CAPACITY
    owner = _owner_identity()
    agent_cfg = cfg_store.load_readonly()
    assert agent_cfg is not None

    # Blocker 1: active PreemptibleLease blocks replacement.
    prep = _make_prepare_req(
        owner=owner,
        gpu_ids=(3,),
        gpu_fp=gpu_fp,
        idle_cfg=idle_cfg,
        agent_cfg_rev=agent_cfg.revision,
        demand_rev=Revision(0),
    )
    p_out = ledger.begin_preemptible_lease(
        prep,
        capabilities=caps,
        handoff_check=lambda: HandoffFenceSnapshot(0, 0),
        visible_gpu_ids=(0, 1, 2, 3),
        blocking=True,
    )
    assert isinstance(p_out, PreemptiblePrepareCommitted)
    with pytest.raises(MachineIdentityError):
        store.replace_identity(seed=_SEED_2, transaction_id=OperationId("rep-blk-lease"))
    unstarted_receipt = {
        "schema_version": 2,
        "idle_instance_id": _IDLE_ID.value,
        "runtime_id": old_rid.value,
        "kind": "unstarted_sealed",
        "pgid_absent_verified": True,
        "observed_at": _T0_STR,
        "sender_sealed": True,
        "reason": "test_cleanup",
    }
    rel = ledger.release_preemptible_lease(
        _IDLE_ID,
        expected_record_rev=ExpectedRevision(p_out.slot.record_rev),
        exit_receipt=unstarted_receipt,
        retry_receipt=machine.PreemptibleRetryReceipt(
            _IDLE_ID,
            "unstarted_sealed",
            None,
            _T0_STR,
            0,
            None,
            _boot_id(),
            Digest(canonical_json_digest(unstarted_receipt)),
        ),
        capabilities=caps,
        blocking=True,
    )
    assert isinstance(rel, machine.PreemptibleTransitionCommitted) and rel.operation == "release"

    # Blocker 2: active responsibility blocks replacement.
    acq = AcquisitionId("b" * 32)
    res_out = ledger.reserve_provisional(
        _reserve_req(shared_root=shared, lane="gpu", gpu_ids=(0,), acq_id=acq),
        capabilities=caps,
        blocking=True,
    )
    assert isinstance(res_out, ReservedProvisional)
    with pytest.raises(MachineIdentityError):
        store.replace_identity(seed=_SEED_2, transaction_id=OperationId("rep-blk-resp"))
    assert isinstance(
        ledger.release_unprepared_offer(
            acq,
            ExpectedRevision(Revision(1)),
            capabilities=caps,
            expected=ReservationMatch(
                project_id=ProjectId("proj-g1"),
                task_id=_TASK_ID,
                lane="gpu",
                gpu_ids=(0,),
                cpu_slots=None,
                binding_generation=_REG_GEN_1,
            ),
            blocking=True,
        ),
        OfferReleased,
    )

    # Blocker 3: active recovery fence blocks replacement.
    registry = ProjectRegistry(paths)
    binding = ProjectBinding(
        ProjectId("proj-rep-rec"), os.fspath(shared), _MACHINE, True, _REG_GEN_1, old_rid, os.fspath(paths.root)
    )
    assert isinstance(registry.upsert_binding(binding), RegistrySnapshot)
    rec_store = RecoveryStore(paths, registry, ledger)
    proof = SharedRetirementEvidence(binding.project_id, _MACHINE, _REG_GEN_1, _REG_GEN_2, _digest("rep-ret"), _T0_STR)
    prev = rec_store.preview(binding.project_id, proof)
    rec_store.prepare(
        binding.project_id,
        operation_id=OperationId("op-rep-blk"),
        expected_digest=prev.expected_digest,
        shared_proof=proof,
    )
    with pytest.raises(RecoveryMutationBlocked):
        store.replace_identity(seed=_SEED_2, transaction_id=OperationId("rep-blk-rec"))
    rec_store.install_disabled_successor(binding.project_id, OperationId("op-rep-blk"))
    rec_store.record_precheck_result(
        binding.project_id,
        OperationId("op-rep-blk"),
        SharedPrecheckOutcome(OperationId("op-rep-blk"), binding.project_id, _REG_GEN_2, True, _digest("ok"), _T0_STR),
    )
    assert isinstance(
        rec_store.confirm_enablement(binding.project_id, OperationId("op-rep-blk"), confirm_generation=_REG_GEN_2),
        RecoveryReceipt,
    )

    # Reject same runtime_id (same seed on same host).
    with pytest.raises(MachineIdentityError) as same_exc:
        store.replace_identity(seed=_SEED_1, transaction_id=OperationId("rep-same-rid"))
    assert same_exc.value.code == "unchanged_runtime_id"

    # Full replacement succeeds, archives old gen, preserves worker-slot-*.lock inodes.
    outcome = store.replace_identity(
        machine_name=_MACHINE,
        agent_mode="daemon",
        seed=_SEED_2,
        transaction_id=OperationId("rep-ok-001"),
    )
    assert outcome.old_runtime_id == old_rid
    assert outcome.new_runtime_id != old_rid
    assert outcome.archive_dir is not None and (outcome.archive_dir / "manifest.json").is_file()
    for name, expected_ino in slot_inodes.items():
        st = os.lstat(paths.isolation_dir / name)
        assert (st.st_dev, st.st_ino) == expected_ino

    with read_only_guard():
        diag_after = diagnose_machine_identity(paths)
    assert diag_after.status == "healthy"
    assert diag_after.identity is not None and diag_after.identity.runtime_id == outcome.new_runtime_id


def test_config_bidirectional_on_demand_idle_mutual_exclusion(tmp_path: Path) -> None:
    """Verify bidirectional on_demand <-> idle.enabled exclusion and non-blocking BusyLockYield under CONFIG(20)."""
    paths = MachinePaths(tmp_path / "cfg-rt", allow_volatile_for_test=True)
    cfg = MachineConfigStore(paths)
    saved = cfg.save_config(AgentConfig(2, Revision(1), _MACHINE, "on_demand", 5.0, _T0_STR))
    assert isinstance(saved, AgentConfig)

    # on_demand -> idle.enabled=True rejected.
    with pytest.raises(MachineConfigError) as exc1:
        cfg.set_idle_job_config(enabled=True, command="python idle.py", gpu_ids=(0,))
    assert exc1.value.code == "idle_job_conflict"
    assert not paths.idle_job_config_file.exists()

    # Switch to daemon -> enable idle -> reverse on_demand rejected.
    assert isinstance(cfg.set_idle_job_config(enabled=False, command="python idle.py", gpu_ids=(0,)), IdleJobConfig)
    assert isinstance(cfg.set_agent_mode("daemon", now_iso=_T0_STR), AgentConfig)
    assert isinstance(cfg.set_idle_job_config(enabled=True), IdleJobConfig)
    with pytest.raises(MachineConfigError) as exc2:
        cfg.set_agent_mode("on_demand", now_iso=_T0_STR)
    assert exc2.value.code == "idle_job_conflict"
    with pytest.raises(MachineConfigError) as exc3:
        cfg.save_config(AgentConfig(2, Revision(3), _MACHINE, "on_demand", 5.0, _T0_STR))
    assert exc3.value.code == "idle_job_conflict"

    # Non-blocking contention on locks/config.lock (Rank 20) yields BusyLockYield.
    assert int(LocalConfigLockRank.CONFIG) == 20
    held = threading.Event()
    release = threading.Event()

    def _hold() -> None:
        fd = os.open(paths.config_lock, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            held.set()
            release.wait(timeout=5.0)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    t = threading.Thread(target=_hold, daemon=True)
    t.start()
    try:
        assert held.wait(timeout=2.0)
        assert isinstance(cfg.set_agent_mode("daemon", blocking=False), BusyLockYield)
    finally:
        release.set()
        t.join(timeout=5.0)


# ---------------------------------------------------------------------------
# 4. 12-Family x 3-Delegator Matrix Across isolation/ + project/ + machine/
# ---------------------------------------------------------------------------


def test_12_family_x_3_delegator_matrix_and_route_resolution(tmp_path: Path) -> None:
    """Exercise all 12 operation families x 3 worker delegators, RUNNER confinement, and route_resolution()."""
    assert len(OperationKind) == 12
    assert set(OPERATION_CONTRACTS) == set(OperationKind)

    # Exact attenuated capability masks for WORKER & {LIVE_AGENT, CLI, CLI_DRAIN}.
    w_live = effective_capabilities(PrincipalKind.WORKER, delegator=PrincipalKind.LIVE_AGENT)
    w_cli = effective_capabilities(PrincipalKind.WORKER, delegator=PrincipalKind.CLI)
    w_drain = effective_capabilities(PrincipalKind.WORKER, delegator=PrincipalKind.CLI_DRAIN)
    assert PrincipalCapabilities.PUBLISH_EXECUTION_STATE in w_live
    assert PrincipalCapabilities.SEND_SIGNAL not in w_live
    assert PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP in w_drain
    assert PrincipalCapabilities.CLEANUP_RECEIPT not in w_drain
    assert PrincipalCapabilities.CLAIM_AND_RENEW not in w_cli

    rid = compute_runtime_id(_SEED_1, _host_id())
    binding_key = BindingKey(rid, ProjectId("proj-mat"), _REG_GEN_1)
    proc_id = _guardian_pi(pgid=33333, pg_ticks=77)
    dig = _digest("mat")

    def _port_req(kind: OperationKind, delegator: PrincipalKind, payload: Any) -> PortRequest[Any]:
        return PortRequest(
            request_id=RequestId(f"req-{kind.value[:10]}-{delegator.value}"),
            tx_id=TxId(f"tx-{kind.value[:10]}-{delegator.value}"),
            operation_kind=kind,
            binding_key=binding_key,
            canonical_shared_root="/mnt/shared/proj-mat/.qexp",
            registry_revision=Revision(1),
            delegator_principal=delegator,
            actor_capabilities=effective_capabilities(PrincipalKind.WORKER, delegator=delegator),
            binding_enabled=True,
            source_revisions={},
            payload=payload,
        )

    assert "terminal_cleanup" in DRAIN_CONVERGENCE_OBLIGATIONS
    matrix_cases: tuple[tuple[OperationKind, Any, frozenset[PrincipalKind]], ...] = (
        (
            OperationKind.VALIDATE_AND_RENEW_REGISTRATION,
            ValidateAndRenewRegistrationRequestPayload("renew", _MACHINE, _REG_GEN_1, ExpectedRevision(Revision(1))),
            frozenset({PrincipalKind.LIVE_AGENT, PrincipalKind.CLI}),
        ),
        (
            OperationKind.PUBLISH_MACHINE_SNAPSHOT,
            PublishMachineSnapshotRequestPayload(_MACHINE, _OWNER_INST, Revision(1), False, _T0_STR),
            frozenset({PrincipalKind.LIVE_AGENT}),
        ),
        (
            OperationKind.OBSERVE_SCOPE_STATE,
            ObserveScopeStateRequestPayload("quiescence"),
            frozenset({PrincipalKind.LIVE_AGENT, PrincipalKind.CLI, PrincipalKind.CLI_DRAIN}),
        ),
        (
            OperationKind.OBSERVE_CANDIDATES,
            ObserveCandidatesRequestPayload("gpu", "primary", OperationId("op-cand-1")),
            frozenset({PrincipalKind.LIVE_AGENT}),
        ),
        (
            OperationKind.COMMIT_CLAIM,
            CommitClaimRequestPayload(
                _TASK_ID, AcquisitionId("acq-mat-1"), _MACHINE, "gpu", ExpectedRevision(Revision(0)), dig, (0,), 0
            ),
            frozenset({PrincipalKind.LIVE_AGENT}),
        ),
        (
            OperationKind.AUTHORIZE_LAUNCH,
            AuthorizeLaunchRequestPayload(
                _TASK_ID,
                _ATTEMPT_ID,
                FencingToken(1),
                LaunchId("lch-mat-1"),
                AcquisitionId("acq-mat-1"),
                ExpectedRevision(Revision(1)),
                dig,
            ),
            frozenset({PrincipalKind.LIVE_AGENT}),
        ),
        (
            OperationKind.RECONCILE_TX,
            ReconcileTxRequestPayload(
                "execution_reconcile", TxSubjectKind.COMMIT_CLAIM, _TASK_ID, TxId("tx-rec-1"), dig
            ),
            frozenset({PrincipalKind.LIVE_AGENT, PrincipalKind.CLI_DRAIN}),
        ),
        (
            OperationKind.RECONCILE_TX,
            ReconcileTxRequestPayload(
                "scope_fence_seal", TxSubjectKind.TASK_WORKLOAD_MUTATION, _TASK_ID, TxId("tx-seal-1"), dig
            ),
            frozenset({PrincipalKind.LIVE_AGENT, PrincipalKind.CLI}),
        ),
        (
            OperationKind.SYNC_RUNNING_ATTEMPT,
            SyncRunningAttemptRequestPayload(
                "publish_running", _TASK_ID, _ATTEMPT_ID, FencingToken(1), process_identity=proc_id
            ),
            frozenset({PrincipalKind.LIVE_AGENT}),
        ),
        (
            OperationKind.COMMIT_TERMINATION_SIGNAL,
            CommitTerminationSignalRequestPayload(
                _TASK_ID, _ATTEMPT_ID, FencingToken(1), "sigterm", OperationId("op-sig-1"), _T0_STR
            ),
            frozenset({PrincipalKind.LIVE_AGENT}),
        ),
        (
            OperationKind.COMMIT_TERMINAL_ATTEMPT,
            CommitTerminalAttemptRequestPayload("active_terminal", _TASK_ID, _ATTEMPT_ID, FencingToken(1), dig),
            frozenset({PrincipalKind.LIVE_AGENT, PrincipalKind.CLI_DRAIN}),
        ),
        (
            OperationKind.COMMIT_TERMINAL_ATTEMPT,
            CommitTerminalAttemptRequestPayload("historical_terminal", _TASK_ID, _ATTEMPT_ID, FencingToken(1), dig),
            frozenset({PrincipalKind.LIVE_AGENT, PrincipalKind.CLI_DRAIN}),
        ),
        (
            OperationKind.COMMIT_TERMINAL_ATTEMPT,
            CommitTerminalAttemptRequestPayload("ack_release_due", _TASK_ID, _ATTEMPT_ID, FencingToken(1), dig),
            frozenset({PrincipalKind.LIVE_AGENT, PrincipalKind.CLI_DRAIN}),
        ),
        (
            OperationKind.COMMIT_TERMINAL_ATTEMPT,
            CommitTerminalAttemptRequestPayload("expire_prelaunch", _TASK_ID, _ATTEMPT_ID, FencingToken(1), dig),
            frozenset({PrincipalKind.LIVE_AGENT, PrincipalKind.CLI_DRAIN}),
        ),
        (
            OperationKind.COMMIT_TERMINAL_ATTEMPT,
            CommitTerminalAttemptRequestPayload("close_unconsumed_launch", _TASK_ID, _ATTEMPT_ID, FencingToken(1), dig),
            frozenset({PrincipalKind.LIVE_AGENT}),
        ),
        (
            OperationKind.ADVANCE_OBLIGATION_STEP,
            AdvanceObligationStepRequestPayload(OperationId("obl-1"), "terminal_cleanup", Generation(1), "scan"),
            frozenset({PrincipalKind.LIVE_AGENT, PrincipalKind.CLI, PrincipalKind.CLI_DRAIN}),
        ),
        (
            OperationKind.ADVANCE_OBLIGATION_STEP,
            AdvanceObligationStepRequestPayload(OperationId("obl-2"), "group_cancel", Generation(1), "scan"),
            frozenset({PrincipalKind.LIVE_AGENT, PrincipalKind.CLI}),
        ),
        (
            OperationKind.PUBLISH_PROGRESS,
            PublishProgressRequestPayload(_TASK_ID, _ATTEMPT_ID, FencingToken(1), "ctx-1", 1, '{"ok":true}', dig),
            frozenset({PrincipalKind.LIVE_AGENT}),
        ),
    )

    covered_kinds = {kind for kind, _, _ in matrix_cases}
    assert covered_kinds == set(OperationKind)

    for kind, payload, allowed_delegators in matrix_cases:
        contract = OPERATION_CONTRACTS[kind]
        for delegator in (PrincipalKind.LIVE_AGENT, PrincipalKind.CLI, PrincipalKind.CLI_DRAIN):
            req = _port_req(kind, delegator, payload)
            if delegator in allowed_delegators:
                validate_port_request(req, contract=contract)
            else:
                with pytest.raises(ContractViolationError):
                    validate_port_request(req, contract=contract)

    # Real ProjectStore integration across WORKER delegators, RUNNER, and route_resolution().
    root, _, store, proj_rid, proj_id, task_id = _bootstrap_project(tmp_path, name="mat-proj", rid=rid)
    worker_live = _worker_actor(PrincipalKind.LIVE_AGENT, runtime_id=proj_rid)
    worker_cli = _worker_actor(PrincipalKind.CLI, runtime_id=proj_rid)
    worker_drain = _worker_actor(PrincipalKind.CLI_DRAIN, runtime_id=proj_rid)
    runner = _actor(PrincipalKind.RUNNER, runtime_id=proj_rid)
    cli = _actor(PrincipalKind.CLI)

    # #1 ValidateAndRenewRegistration
    renew_req = RegistrationRenewRequest(
        _MACHINE, proj_rid, _REG_GEN_1, validate_only=False, lease_ttl_seconds=60.0, now_utc=_T0
    )
    assert store.validate_and_renew_registration(renew_req, actor=worker_live).status == "renewed"
    assert store.validate_and_renew_registration(renew_req, actor=worker_cli).status == "renewed"
    with pytest.raises(CapabilityDeniedError):
        store.validate_and_renew_registration(renew_req, actor=worker_drain)
    with pytest.raises(CapabilityDeniedError):
        store.validate_and_renew_registration(renew_req, actor=runner)

    # #2 PublishMachineSnapshot
    snap_req = MachineSnapshotRequest(_MACHINE, proj_rid, _REG_GEN_1, "agent", {"status": "ok"}, updated_at=_T0)
    assert store.publish_machine_snapshot(snap_req, actor=worker_live).published is True
    with pytest.raises(CapabilityDeniedError):
        store.publish_machine_snapshot(snap_req, actor=worker_drain)
    with pytest.raises(CapabilityDeniedError):
        store.publish_machine_snapshot(snap_req, actor=runner)

    # #5 CommitClaim (allowed only WORKER(LIVE_AGENT))
    acq_id = AcquisitionId("acq-mat-live-1")
    claim_req = CommitClaimRequest(
        task_id=task_id,
        tx_id=TxId("tx-mat-claim"),
        machine_name=_MACHINE,
        acquisition_id=acq_id,
        assigned_gpus=(0,),
        authority_mode=AuthorityMode.BOUNDED_LEASE,
        clock_observation=_clock(_T0),
        lease_ttl_seconds=60.0,
        updated_at=_T0,
    )
    for denied in (worker_cli, worker_drain, runner):
        with pytest.raises(CapabilityDeniedError):
            store.commit_claim(claim_req, actor=denied)
    assert store.commit_claim(claim_req, actor=worker_live).status in {"committed", "won"}
    claimed_task = store.reader.read_task(task_id)
    assert (
        claimed_task is not None and claimed_task.active_claim is not None and claimed_task.current_attempt is not None
    )
    attempt_id = claimed_task.current_attempt.attempt_id
    token = claimed_task.active_claim.fencing_token

    # #6 AuthorizeLaunch (allowed only WORKER(LIVE_AGENT))
    launch_id = LaunchId("lch-mat-live-1")
    auth_req = AuthorizeLaunchRequest(
        task_id=task_id,
        tx_id=TxId("tx-mat-auth"),
        attempt_id=attempt_id,
        fencing_token=token,
        machine_name=_MACHINE,
        acquisition_id=acq_id,
        launch_id=launch_id,
        caller_clock=_clock(_T0),
        updated_at=_T0,
    )
    for denied in (worker_cli, worker_drain, runner):
        with pytest.raises(CapabilityDeniedError):
            store.authorize_launch(auth_req, actor=denied)
    assert store.authorize_launch(auth_req, actor=worker_live).status == "authorized"

    # RUNNER allowed ONLY consume_launch.
    claimant = _make_claimant(
        rid=proj_rid, project_id=proj_id, acq_id=acq_id, attempt_id=attempt_id, token=token, launch_id=launch_id
    )
    consume_out = store.consume_launch(claimant, actor=runner, updated_at=_T0 + timedelta(seconds=5))
    assert consume_out.status is ConsumeLaunchStatus.FIRST_GRANTED

    # #8 SyncRunningAttempt (allowed only WORKER(LIVE_AGENT))
    run_pi = ProcessIdentity(
        _host_id(), claimant.boot_id, claimant.pid_ns, claimant.wrapper_pid, claimant.wrapper_start_ticks, 44444, 88
    )
    sync_req = SyncRunningRequest(
        task_id=task_id,
        attempt_id=attempt_id,
        fencing_token=token,
        process_identity=run_pi,
        launch_claimant=claimant,
        running_at=_T0 + timedelta(seconds=6),
    )
    for denied in (worker_cli, worker_drain, runner):
        with pytest.raises(CapabilityDeniedError):
            store.sync_running_attempt(sync_req, actor=denied)
    assert store.sync_running_attempt(sync_req, actor=worker_live).status == "committed"

    # #9 CommitTerminationSignal (WORKER(LIVE_AGENT) has PUBLISH_EXECUTION_STATE ONLY, ZERO SEND_SIGNAL)
    sig_req = CommitTerminationRequest(
        task_id=task_id,
        attempt_id=attempt_id,
        fencing_token=token,
        decision_id="dec-mat-1",
        signal_digest=_digest("mat-sig"),
        process_identity=run_pi,
        recorded_at=_T0 + timedelta(seconds=7),
        signal=15,
    )
    for denied in (worker_cli, worker_drain, runner):
        with pytest.raises(CapabilityDeniedError):
            store.commit_termination_signal(sig_req, actor=denied)
    assert store.commit_termination_signal(sig_req, actor=worker_live).status == "committed"

    # #7 ReconcileTx both modes + faithful production Resolution -> machine.route_resolution()
    res_claim = store.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=task_id,
            tx_id=TxId("tx-unseen-claim"),
            subject_kind=TxSubjectKind.COMMIT_CLAIM,
            mode="execution_reconcile",
            input_digest=dig,
            acquisition_id=acq_id,
        ),
        actor=worker_drain,
    )
    assert res_claim.decision is TxDecisionStatus.SEALED_REJECTED
    assert res_claim.authority_status is AuthorityStatus.CURRENT
    assert res_claim.effect_status is EffectStatus.PROVEN_NO_EFFECT
    assert res_claim.attempt_id is None
    assert res_claim.acquisition_id == acq_id
    assert res_claim.input_digest == dig
    assert res_claim.winner_rev is not None

    res_auth = store.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=task_id,
            tx_id=TxId("tx-unseen-auth"),
            subject_kind=TxSubjectKind.AUTHORIZE_LAUNCH,
            mode="execution_reconcile",
            input_digest=dig,
            attempt_id=attempt_id,
            acquisition_id=acq_id,
        ),
        actor=worker_live,
    )
    assert res_auth.authority_status is AuthorityStatus.CURRENT
    assert res_auth.attempt_id == attempt_id
    assert res_auth.acquisition_id == acq_id
    assert res_auth.input_digest == dig

    res_sig = store.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=task_id,
            tx_id=TxId("tx-unseen-sig"),
            subject_kind=TxSubjectKind.TERMINATION_SIGNAL,
            mode="execution_reconcile",
            input_digest=dig,
            attempt_id=attempt_id,
            acquisition_id=acq_id,
        ),
        actor=worker_live,
    )
    assert res_sig.authority_status is AuthorityStatus.CURRENT
    assert res_sig.attempt_id == attempt_id
    assert res_sig.acquisition_id == acq_id
    assert res_sig.input_digest == dig

    with pytest.raises(CapabilityDeniedError):
        store.resolve_or_seal_tx(
            ReconcileTxRequest(
                task_id=task_id,
                tx_id=TxId("tx-cli-exec"),
                subject_kind=TxSubjectKind.COMMIT_CLAIM,
                mode="execution_reconcile",
            ),
            actor=worker_cli,
        )
    seal_res = store.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=task_id,
            tx_id=TxId("tx-cli-seal"),
            subject_kind=TxSubjectKind.TASK_WORKLOAD_MUTATION,
            mode="scope_fence_seal",
            input_digest=dig,
        ),
        actor=worker_cli,
    )
    assert seal_res.decision is TxDecisionStatus.SEALED_REJECTED
    assert seal_res.authority_status is AuthorityStatus.CURRENT
    assert seal_res.input_digest == dig
    with pytest.raises(CapabilityDeniedError):
        store.resolve_or_seal_tx(
            ReconcileTxRequest(
                task_id=task_id,
                tx_id=TxId("tx-drain-seal"),
                subject_kind=TxSubjectKind.TASK_WORKLOAD_MUTATION,
                mode="scope_fence_seal",
            ),
            actor=worker_drain,
        )
    with pytest.raises(CapabilityDeniedError):
        store.resolve_or_seal_tx(
            ReconcileTxRequest(
                task_id=task_id,
                tx_id=TxId("tx-run-rec"),
                subject_kind=TxSubjectKind.COMMIT_CLAIM,
                mode="execution_reconcile",
            ),
            actor=runner,
        )

    def _to_scoped(r: project.Resolution) -> ScopedResolution:
        assert r.input_digest is not None, f"Resolution.input_digest missing for tx={r.tx_id.value}"
        assert r.current_disposition, f"Resolution.current_disposition empty for tx={r.tx_id.value}"
        return ScopedResolution(
            authority_status=r.authority_status,
            effect_status=r.effect_status,
            subject_kind=r.subject_kind,
            decision=r.decision,
            task_id=r.task_id,
            attempt_id=r.attempt_id,
            acquisition_id=r.acquisition_id,
            tx_id=r.tx_id,
            input_digest=r.input_digest,
            current_disposition=r.current_disposition,
        )

    may_sent_rec = LocalResponsibilityRecord(
        schema_version=2,
        acquisition_id=acq_id,
        rev=2,
        state=LocalResponsibilityState.MAY_HAVE_SENT,
        capacity_held=True,
        identity=ResponsibilityIdentity(
            proj_rid, proj_id, os.fspath(root), _MACHINE, _REG_GEN_1, task_id, _GROUP, None, None, None
        ),
        resources=ResponsibilityResources("gpu", (0,), None, "primary", False, None, 1, None, None),
        send_gate=ResponsibilitySendGate(TxId("tx-unseen-claim"), _EPOCH_1, RequestId("req-send-1"), _T0_STR),
        execution=ResponsibilityExecution(),
        settlement=ResponsibilitySettlement(),
        cleanup_receipt=None,
        created_at=_T0_STR,
        updated_at=_T0_STR,
    )
    # Positive routing from faithful production Resolution values.
    assert isinstance(route_resolution(may_sent_rec, _to_scoped(res_claim)), ReleaseClaimOfferAction)
    assert isinstance(route_resolution(may_sent_rec, _to_scoped(res_auth)), CloseExistingClaimAction)
    assert isinstance(route_resolution(may_sent_rec, _to_scoped(res_sig)), RetainProcessAndEvidenceAction)

    # Negative routing (a): isolated STALE_FENCED with non-UNKNOWN effect_status and matching IDs,
    # plus real STALE_FENCED from tripping MutationFence.
    stale_isolated = ScopedResolution(
        authority_status=AuthorityStatus.STALE_FENCED,
        effect_status=res_claim.effect_status,
        subject_kind=res_claim.subject_kind,
        decision=res_claim.decision,
        task_id=res_claim.task_id,
        attempt_id=res_claim.attempt_id,
        acquisition_id=res_claim.acquisition_id,
        tx_id=res_claim.tx_id,
        input_digest=res_claim.input_digest or dig,
        current_disposition=res_claim.current_disposition,
    )
    assert stale_isolated.effect_status is EffectStatus.PROVEN_NO_EFFECT
    stale_iso_action = route_resolution(may_sent_rec, stale_isolated)
    assert isinstance(stale_iso_action, HoldAndReconcileAction)
    assert stale_iso_action.detail == "authority_stale_fenced"

    def _raise_stale() -> None:
        raise MutationFenceError("binding_stale_fenced")

    stale_res = store.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=task_id,
            tx_id=TxId("tx-stale-fence"),
            subject_kind=TxSubjectKind.COMMIT_CLAIM,
            mode="execution_reconcile",
            input_digest=dig,
            acquisition_id=acq_id,
        ),
        actor=worker_live,
        fence=MutationFence(root=root, before_write=_raise_stale),
    )
    assert stale_res.authority_status is AuthorityStatus.STALE_FENCED
    assert stale_res.effect_status is EffectStatus.UNKNOWN
    stale_real_action = route_resolution(may_sent_rec, _to_scoped(stale_res))
    assert isinstance(stale_real_action, HoldAndReconcileAction)
    assert stale_real_action.detail == "authority_stale_fenced"

    # Negative routing (b): isolated EffectStatus.UNKNOWN with CURRENT authority and matching IDs.
    absent_task_id = TaskId("ffffffffffff")
    missing_res = store.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=absent_task_id,
            tx_id=TxId("tx-missing-task"),
            subject_kind=TxSubjectKind.COMMIT_CLAIM,
            mode="execution_reconcile",
            input_digest=dig,
            acquisition_id=acq_id,
        ),
        actor=worker_live,
    )
    assert missing_res.authority_status is AuthorityStatus.CURRENT
    assert missing_res.effect_status is EffectStatus.UNKNOWN
    absent_task_rec = LocalResponsibilityRecord(
        schema_version=2,
        acquisition_id=acq_id,
        rev=2,
        state=LocalResponsibilityState.MAY_HAVE_SENT,
        capacity_held=True,
        identity=ResponsibilityIdentity(
            proj_rid, proj_id, os.fspath(root), _MACHINE, _REG_GEN_1, absent_task_id, _GROUP, None, None, None
        ),
        resources=may_sent_rec.resources,
        send_gate=ResponsibilitySendGate(TxId("tx-missing-task"), _EPOCH_1, RequestId("req-send-2"), _T0_STR),
        execution=may_sent_rec.execution,
        settlement=may_sent_rec.settlement,
        cleanup_receipt=None,
        created_at=_T0_STR,
        updated_at=_T0_STR,
    )
    unknown_action = route_resolution(absent_task_rec, _to_scoped(missing_res))
    assert isinstance(unknown_action, HoldAndReconcileAction)
    assert unknown_action.detail == "effect_unknown"

    # Negative routing (c): mismatched task_id, acquisition_id, and attempt_id.
    wrong_task_rec = LocalResponsibilityRecord(
        schema_version=2,
        acquisition_id=acq_id,
        rev=2,
        state=LocalResponsibilityState.MAY_HAVE_SENT,
        capacity_held=True,
        identity=ResponsibilityIdentity(
            proj_rid, proj_id, os.fspath(root), _MACHINE, _REG_GEN_1, TaskId("aaaaaaaaaaaa"), _GROUP, None, None, None
        ),
        resources=ResponsibilityResources("gpu", (0,), None, "primary", False, None, 1, None, None),
        send_gate=ResponsibilitySendGate(TxId("tx-unseen-claim"), _EPOCH_1, RequestId("req-send-1"), _T0_STR),
        execution=ResponsibilityExecution(),
        settlement=ResponsibilitySettlement(),
        cleanup_receipt=None,
        created_at=_T0_STR,
        updated_at=_T0_STR,
    )
    wrong_acq_rec = LocalResponsibilityRecord(
        schema_version=2,
        acquisition_id=AcquisitionId("acq-wrong-1"),
        rev=2,
        state=LocalResponsibilityState.MAY_HAVE_SENT,
        capacity_held=True,
        identity=may_sent_rec.identity,
        resources=may_sent_rec.resources,
        send_gate=may_sent_rec.send_gate,
        execution=may_sent_rec.execution,
        settlement=may_sent_rec.settlement,
        cleanup_receipt=None,
        created_at=_T0_STR,
        updated_at=_T0_STR,
    )
    wrong_attempt_rec = LocalResponsibilityRecord(
        schema_version=2,
        acquisition_id=acq_id,
        rev=2,
        state=LocalResponsibilityState.AUTH_PENDING,
        capacity_held=True,
        identity=ResponsibilityIdentity(
            proj_rid,
            proj_id,
            os.fspath(root),
            _MACHINE,
            _REG_GEN_1,
            task_id,
            _GROUP,
            AttemptId(task_id, 99),
            99,
            FencingToken(99),
        ),
        resources=may_sent_rec.resources,
        send_gate=may_sent_rec.send_gate,
        execution=may_sent_rec.execution,
        settlement=may_sent_rec.settlement,
        cleanup_receipt=None,
        created_at=_T0_STR,
        updated_at=_T0_STR,
    )
    wrong_task_action = route_resolution(wrong_task_rec, _to_scoped(res_claim))
    wrong_acq_action = route_resolution(wrong_acq_rec, _to_scoped(res_claim))
    wrong_attempt_action = route_resolution(wrong_attempt_rec, _to_scoped(res_auth))
    assert isinstance(wrong_task_action, HoldAndReconcileAction)
    assert wrong_task_action.detail == "task_id_mismatch"
    assert isinstance(wrong_acq_action, HoldAndReconcileAction)
    assert wrong_acq_action.detail == "acquisition_id_mismatch"
    assert isinstance(wrong_attempt_action, HoldAndReconcileAction)
    assert wrong_attempt_action.detail == "attempt_id_mismatch"

    # #10 CommitTerminalAttempt mode 1/5: active_terminal (LIVE_AGENT & CLI_DRAIN allowed; CLI & RUNNER denied).
    term_req = CommitTerminalRequest(
        task_id=task_id,
        attempt_id=attempt_id,
        fencing_token=token,
        terminal_phase="succeeded",
        completed_at=_T0 + timedelta(seconds=10),
        exit_code=0,
        process_identity=run_pi,
    )
    for denied in (worker_cli, runner):
        with pytest.raises(CapabilityDeniedError):
            store.commit_terminal(term_req, actor=denied)
    assert store.commit_terminal(term_req, actor=worker_drain).status == "committed"

    # #10 mode 5/5 (close_unconsumed_launch) + mode 3/5 (ack_release_due) + mode 4/5 (expire_prelaunch_claim).
    sub_b = store.prepare_submission(
        SubmissionRequest(
            items=(
                SubmissionItemInput(
                    command=("python", "train_b.py"),
                    working_directory="/work",
                    lane=Lane.GPU,
                    requested_gpus=1,
                    name="g1-task-b",
                ),
            ),
            target_group=_GROUP,
            idempotency_key=f"idem-b-{secrets.token_hex(4)}",
        ),
        actor=cli,
        updated_at=_T0,
    )
    task_b = store.continue_submission(
        sub_b.operation_id, ExpectedRevision(sub_b.prepared_rev), actor=cli, updated_at=_T0
    ).task_ids[0]
    acq_b = AcquisitionId("acq-mat-close-1")
    assert store.commit_claim(
        CommitClaimRequest(
            task_id=task_b,
            tx_id=TxId("tx-mat-claim-b"),
            machine_name=_MACHINE,
            acquisition_id=acq_b,
            assigned_gpus=(0,),
            authority_mode=AuthorityMode.BOUNDED_LEASE,
            clock_observation=_clock(_T0),
            lease_ttl_seconds=60.0,
            updated_at=_T0,
        ),
        actor=worker_live,
    ).status in {"committed", "won"}
    tb_claimed = store.reader.read_task(task_b)
    assert tb_claimed is not None and tb_claimed.active_claim is not None and tb_claimed.current_attempt is not None
    att_b = tb_claimed.current_attempt.attempt_id
    tok_b = tb_claimed.active_claim.fencing_token
    lch_b = LaunchId("lch-mat-close-1")

    # mode 4/5: expire_prelaunch_claim (dedicated task_d so task_b remains claimed for close_unconsumed_launch).
    # Both isolation.contracts and ProjectStore allow LIVE_AGENT & CLI_DRAIN and deny WORKER(CLI) & RUNNER.
    sub_d = store.prepare_submission(
        SubmissionRequest(
            items=(
                SubmissionItemInput(
                    command=("python", "train_d.py"),
                    working_directory="/work",
                    lane=Lane.GPU,
                    requested_gpus=1,
                    name="g1-task-d",
                ),
            ),
            target_group=_GROUP,
            idempotency_key=f"idem-d-{secrets.token_hex(4)}",
        ),
        actor=cli,
        updated_at=_T0,
    )
    task_d = store.continue_submission(
        sub_d.operation_id, ExpectedRevision(sub_d.prepared_rev), actor=cli, updated_at=_T0
    ).task_ids[0]
    acq_d = AcquisitionId("acq-mat-expire-1")
    assert store.commit_claim(
        CommitClaimRequest(
            task_id=task_d,
            tx_id=TxId("tx-mat-claim-d"),
            machine_name=_MACHINE,
            acquisition_id=acq_d,
            assigned_gpus=(0,),
            authority_mode=AuthorityMode.BOUNDED_LEASE,
            clock_observation=_clock(_T0),
            lease_ttl_seconds=60.0,
            updated_at=_T0,
        ),
        actor=worker_live,
    ).status in {"committed", "won"}
    td_claimed = store.reader.read_task(task_d)
    assert td_claimed is not None and td_claimed.active_claim is not None and td_claimed.current_attempt is not None
    exp_req = ExpirePrelaunchRequest(
        task_id=task_d,
        attempt_id=td_claimed.current_attempt.attempt_id,
        fencing_token=td_claimed.active_claim.fencing_token,
        tx_id=TxId("tx-mat-expire-d"),
        expired_at=_T0 + timedelta(seconds=120),
    )
    exp_clock = _clock(_T0 + timedelta(seconds=120), monotonic_observed_at=time.monotonic())
    for denied in (worker_cli, runner):
        with pytest.raises(CapabilityDeniedError):
            store.expire_prelaunch_claim(exp_req, reclaimer_clock=exp_clock, actor=denied)
    exp_drain_out = store.expire_prelaunch_claim(exp_req, reclaimer_clock=exp_clock, actor=worker_drain)
    assert exp_drain_out.status == "expired"
    assert store.expire_prelaunch_claim(exp_req, reclaimer_clock=exp_clock, actor=worker_live).status == "replayed"

    assert (
        store.authorize_launch(
            AuthorizeLaunchRequest(
                task_id=task_b,
                tx_id=TxId("tx-mat-auth-b"),
                attempt_id=att_b,
                fencing_token=tok_b,
                machine_name=_MACHINE,
                acquisition_id=acq_b,
                launch_id=lch_b,
                caller_clock=_clock(_T0),
                updated_at=_T0,
            ),
            actor=worker_live,
        ).status
        == "authorized"
    )
    close_req = CloseUnconsumedLaunchRequest(
        task_id=task_b,
        tx_id=TxId("tx-mat-close-b"),
        attempt_id=att_b,
        fencing_token=tok_b,
        machine_name=_MACHINE,
        acquisition_id=acq_b,
        launch_id=lch_b,
        effect_id="rel-close-b-1",
        updated_at=_T0 + timedelta(seconds=2),
    )
    # close_unconsumed_launch: LIVE_AGENT & CLI_DRAIN (via RECONCILE_SETTLED_CLEANUP); CLI & RUNNER MUST be denied!
    for denied in (worker_cli, runner):
        with pytest.raises(CapabilityDeniedError):
            store.close_unconsumed_launch(close_req, actor=denied)
    close_out = store.close_unconsumed_launch(close_req, actor=worker_live)
    assert close_out.status == "closed_unconsumed"
    assert close_out.release_due is not None

    # mode 3/5: ack_release_due (LIVE_AGENT & CLI_DRAIN allowed; CLI & RUNNER denied).
    for denied in (worker_cli, runner):
        with pytest.raises(CapabilityDeniedError):
            store.ack_release_due(task_b, close_out.release_due.effect_id, actor=denied, updated_at=_T0)
    assert (
        store.ack_release_due(
            task_b, close_out.release_due.effect_id, actor=worker_drain, updated_at=_T0 + timedelta(seconds=3)
        ).status
        == "acked"
    )
    assert (
        store.ack_release_due(
            task_b, close_out.release_due.effect_id, actor=worker_live, updated_at=_T0 + timedelta(seconds=4)
        ).status
        == "already_acked"
    )

    # #10 mode 2/5: commit_historical_terminal (LIVE_AGENT & CLI_DRAIN allowed; CLI & RUNNER denied).
    sub_c = store.prepare_submission(
        SubmissionRequest(
            items=(
                SubmissionItemInput(
                    command=("python", "train_c.py"),
                    working_directory="/work",
                    lane=Lane.GPU,
                    requested_gpus=1,
                    name="g1-task-c",
                ),
            ),
            target_group=_GROUP,
            idempotency_key=f"idem-c-{secrets.token_hex(4)}",
        ),
        actor=cli,
        updated_at=_T0,
    )
    task_c = store.continue_submission(
        sub_c.operation_id, ExpectedRevision(sub_c.prepared_rev), actor=cli, updated_at=_T0
    ).task_ids[0]
    acq_c = AcquisitionId("acq-mat-hist-1")
    assert store.commit_claim(
        CommitClaimRequest(
            task_id=task_c,
            tx_id=TxId("tx-mat-claim-c"),
            machine_name=_MACHINE,
            acquisition_id=acq_c,
            assigned_gpus=(0,),
            authority_mode=AuthorityMode.BOUNDED_LEASE,
            clock_observation=_clock(_T0),
            lease_ttl_seconds=60.0,
            updated_at=_T0,
        ),
        actor=worker_live,
    ).status in {"committed", "won"}
    tc_claimed = store.reader.read_task(task_c)
    assert tc_claimed is not None and tc_claimed.active_claim is not None and tc_claimed.current_attempt is not None
    att_c = tc_claimed.current_attempt.attempt_id
    tok_c = tc_claimed.active_claim.fencing_token
    lch_c = LaunchId("lch-mat-hist-1")
    assert (
        store.authorize_launch(
            AuthorizeLaunchRequest(
                task_id=task_c,
                tx_id=TxId("tx-mat-auth-c"),
                attempt_id=att_c,
                fencing_token=tok_c,
                machine_name=_MACHINE,
                acquisition_id=acq_c,
                launch_id=lch_c,
                caller_clock=_clock(_T0),
                updated_at=_T0,
            ),
            actor=worker_live,
        ).status
        == "authorized"
    )
    claimant_c = _make_claimant(
        rid=proj_rid, project_id=proj_id, acq_id=acq_c, attempt_id=att_c, token=tok_c, launch_id=lch_c
    )
    assert store.consume_launch(claimant_c, actor=runner, updated_at=_T0 + timedelta(seconds=2)).status is (
        ConsumeLaunchStatus.FIRST_GRANTED
    )
    sup_out = store.supersede_active_attempt(
        SupersedeRequest(
            task_id=task_c,
            expected_attempt_id=att_c,
            expected_fencing_token=tok_c,
            target_phase="queued",
            updated_at=_T0 + timedelta(seconds=3),
        ),
        actor=cli,
    )
    assert sup_out.status == "superseded"
    hist_req = CommitHistoricalTerminalRequest(
        task_id=task_c,
        attempt_id=att_c,
        fencing_token=tok_c,
        terminal_phase="failed",
        completed_at=_T0 + timedelta(seconds=5),
        exit_code=1,
    )
    for denied in (worker_cli, runner):
        with pytest.raises(CapabilityDeniedError):
            store.commit_historical_terminal(hist_req, actor=denied)
    assert store.commit_historical_terminal(hist_req, actor=worker_drain).status == "committed"

    # #11 AdvanceObligationStep: record_cleanup_ack (WORKER(CLI_DRAIN) allowed) & advance_group_cancel_step.
    prep_cln = store.prepare_task_cleanup(
        CleanupPrepareRequest(
            task_id=task_id,
            participating_machines=(_MACHINE,),
            expected_attempt_ids_by_machine={_MACHINE.value: frozenset({attempt_id})},
            due_at=_T0 + timedelta(seconds=12),
        ),
        actor=cli,
    )
    ack_req = CleanupAckRequest(
        obligation_id=prep_cln.obligation_id,
        task_id=task_id,
        machine_name=_MACHINE,
        proof_kind="cleanup_receipt",
        receipt_id="rcpt-mat-1",
        receipt_digest=_digest("rcpt-mat-1"),
        verified_attempt_ids=frozenset({attempt_id}),
        acknowledged_at="2026-12-21T12:00:15Z",
    )
    with pytest.raises(CapabilityDeniedError):
        store.record_cleanup_ack(ack_req, actor=runner)
    assert store.record_cleanup_ack(ack_req, actor=worker_drain).status == "recorded"

    cancel_step = GroupCancelStepRequest(group_name=_GROUP, obligation_id=OperationId("obl-mat-noop"))
    assert (
        store.advance_group_cancel_step(cancel_step, budget=_budget(items_limit=4), actor=worker_live).status
        == "noop_stale"
    )
    assert (
        store.advance_group_cancel_step(cancel_step, budget=_budget(items_limit=4), actor=worker_cli).status
        == "noop_stale"
    )
    for denied in (worker_drain, runner):
        with pytest.raises(CapabilityDeniedError):
            store.advance_group_cancel_step(cancel_step, budget=_budget(items_limit=4), actor=denied)

    # Negative routing (d): real tombstone TASK_CLEANED routes to VerifyTombstoneAndSettleAction.
    assert (
        store.finalize_task_cleanup_step(
            FinalizeTaskCleanupStepRequest(
                obligation_id=prep_cln.obligation_id, task_id=task_id, cleaned_at=_T0 + timedelta(seconds=20)
            ),
            budget=_budget(items_limit=32),
            actor=worker_drain,
        ).status
        == "completed"
    )
    cleaned_res = store.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=task_id,
            tx_id=TxId("tx-mat-claim"),
            subject_kind=TxSubjectKind.COMMIT_CLAIM,
            mode="execution_reconcile",
            input_digest=dig,
        ),
        actor=worker_drain,
    )
    assert cleaned_res.decision is TxDecisionStatus.TASK_CLEANED
    assert cleaned_res.authority_status is AuthorityStatus.CURRENT
    assert cleaned_res.input_digest == dig
    assert isinstance(route_resolution(may_sent_rec, _to_scoped(cleaned_res)), VerifyTombstoneAndSettleAction)


# ---------------------------------------------------------------------------
# 5. Gate G1 Static Manifest & Lock-Rank Completeness Assertions
# ---------------------------------------------------------------------------


def _scan_lock_rank_enums(subdir: str) -> dict[tuple[str, str], int]:
    """AST-scan every ``*.py`` under ``qexp_v2/<subdir>`` for ``*LockRank(IntEnum)`` declarations."""
    found: dict[tuple[str, str], int] = {}
    for py_path in sorted((QEXP_V2_ROOT / subdir).glob("*.py")):
        rel = f"{subdir}/{py_path.name}"
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in tree.body:
            if not isinstance(node, ast.ClassDef) or not node.name.endswith("LockRank"):
                continue
            assert any(isinstance(base, ast.Name) and base.id == "IntEnum" for base in node.bases), (
                f"{rel}:{node.name} must inherit from IntEnum"
            )
            for stmt in node.body:
                if (
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and isinstance(stmt.value, ast.Constant)
                    and type(stmt.value.value) is int
                ):
                    key = (rel, stmt.targets[0].id)
                    assert key not in found, f"Duplicate lock-rank declaration: {key}"
                    found[key] = stmt.value.value
    return found


def test_gate_g1_manifest_and_lock_rank_completeness() -> None:
    """Independently verify disk modules, production SHARED_LOCK_RANKS, and AST-scanned owner IntEnums."""
    disk_project = {f"project/{p.name}" for p in (QEXP_V2_ROOT / "project").glob("*.py")}
    disk_machine = {f"machine/{p.name}" for p in (QEXP_V2_ROOT / "machine").glob("*.py")}
    manifest_project = {p for p in manifests.LANDED_FILES if p.startswith("project/")}
    manifest_machine = {p for p in manifests.LANDED_FILES if p.startswith("machine/")}
    assert len(disk_project) == 34
    assert len(disk_machine) == 14
    assert disk_project == manifest_project
    assert disk_machine == manifest_machine
    assert not (QEXP_V2_ROOT / "machine" / "locks.py").exists()

    # Authoritative numerical tables per 00-interface-contracts.md §1.1 (15 shared) & §1.2 (10 local).
    expected_shared_map = {
        "SCHEMA": 10,
        "IDEMPOTENCY": 20,
        "DEPENDENCY_GRAPH": 30,
        "GROUP": 40,
        "TASK": 50,
        "GATHER": 60,
        "RANK_AUTHORITY": 65,
        "REGISTRATIONS": 66,
        "MACHINE": 67,
        "PROJECT_CONFIG": 69,
        "OBLIGATIONS": 70,
        "PROGRESS_PROJECTION": 75,
        "SCOPE_ROOT": 80,
        "SCOPE_SHARD": 81,
        "PROJECTION_LEAF": 90,
    }
    expected_local_map = {
        "SCHEDULER_AUTHORITY": 10,
        "AGENT_LIFECYCLE": 15,
        "CONFIG": 20,
        "INVENTORY": 25,
        "REGISTRY": 30,
        "LOCAL_ADMISSION": 40,
        "LAUNCH_GATE": 50,
        "ATTEMPT_CONTROL": 60,
        "NOTIFICATION_POLICY": 70,
        "MAINTENANCE_LOCAL_ELIGIBILITY": 80,
    }

    # Verify ACTUAL production project.locks.SHARED_LOCK_RANKS directly (no reliance on manifest alone).
    assert dict(SHARED_LOCK_RANKS) == expected_shared_map
    assert "JOURNAL_STREAM" not in SHARED_LOCK_RANKS
    assert 95 not in SHARED_LOCK_RANKS.values()

    shared = manifests.EXPECTED_SHARED_LOCK_RANKS
    local = manifests.EXPECTED_LOCAL_LOCK_RANKS
    assert {spec.name: spec.rank for spec in shared} == expected_shared_map
    assert {spec.name: spec.rank for spec in local} == expected_local_map
    assert not any(spec.rank == 95 or spec.name == "JOURNAL_STREAM" for spec in shared)
    assert not any(spec.rank == 18 or spec.name == "IDLE_INSTANCE" for spec in local)

    # AST-scan actual production owner modules for both project/ and machine/ (zero swapped owners or ranks).
    project_ast_ranks = _scan_lock_rank_enums("project")
    machine_ast_ranks = _scan_lock_rank_enums("machine")
    assert not any(rel == "project/locks.py" for rel, _ in project_ast_ranks)

    project_rank_specs = [spec for spec in shared if spec.owner_relpath.startswith("project/")]
    machine_rank_specs = [spec for spec in local if spec.owner_relpath.startswith("machine/")]
    expected_project_ast = {(spec.declaring_relpath, spec.name): spec.rank for spec in project_rank_specs}
    expected_machine_ast = {(spec.declaring_relpath, spec.name): spec.rank for spec in machine_rank_specs}
    assert len(project_rank_specs) == 13
    assert len(machine_rank_specs) == 5
    assert project_ast_ranks == expected_project_ast
    assert machine_ast_ranks == expected_machine_ast
    for spec in (*project_rank_specs, *machine_rank_specs):
        assert spec.declaring_relpath in manifests.LANDED_LOCK_RANK_OWNERS
