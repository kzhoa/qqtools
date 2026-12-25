"""P0 fault-injection invariants for Format-7 project truth, transactions, dependencies, and claims.

Covers all 14 veto redlines (A1-A7, B1-B7) plus S1 through real Format-7
``ProjectStore`` and ``ProjectTruthReader`` instances:

- A1: Phantom win auto-clean & ``CausalVerificationIndeterminateError`` zero-unlink.
- A2: Visibility-before-durability repair & ``CellReadIndeterminate`` / ``UNKNOWN``.
- A3: 16-shard determinism across ``PYTHONHASHSEED``, pre-write ``ScopeFence`` crash,
      lock-free ``scope_fence_seal``, and non-reentrant ``clear_scope_tx``.
- A4: Submission two-way crashes (1A/1B/1C), cancel high-watermarks (H_old/H_new),
      dual-limit pagination, and blob spill.
- A5: Single-slot dependency graph concurrent U->V vs V->U anti-cycle & materialization.
- A6: Gather ``ARMING`` all 3 crash points (3A/3B/3C eligible & cancelled) + gen guard.
- A7: Class A mount qualification gate & AA-03 zero-symlink root normalization.
- B1: Cold-archive ``tx_decisions`` overflow (40+) hot/cold dual lookup & anti-forge.
- B2: Dual-mode ``resolve_or_seal_tx`` routed through ``machine.route_resolution()``.
- B3: 4-state ``ConsumeLaunch`` vs ``Supersede`` / ``CloseUnconsumedLaunch`` & soft cancel.
- B4: 105 consecutive supersessions + historical ``A_1`` settlement.
- B5: ``ReleaseDue`` winning-ref authority, missing/corrupt cold page fail-closed & ACK.
- B6: Tombstone-first cleanup, AD-02 strong ACK, auto-exempt retired peer & ``TASK_CLEANED``.
- B7: Independent lease, zero-lease 4-phase obligation guards, SCHEMA(10) Blob GC & tail.
- S1: End-to-end ``ProjectTruthReader`` under ``storage.read_only_guard()``.
"""

from __future__ import annotations

import dataclasses
import errno
import hashlib
import json
import os
import secrets
import subprocess
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.machine.responsibilities import (
    CloseExistingClaimAction,
    HoldAndReconcileAction,
    LocalResponsibilityRecord,
    LocalResponsibilityState,
    ReleaseClaimOfferAction,
    ResponsibilityExecution,
    ResponsibilityIdentity,
    ResponsibilityResources,
    ResponsibilitySendGate,
    ResponsibilitySettlement,
    RetainProcessAndEvidenceAction,
    ScopedResolution,
    VerifyTombstoneAndSettleAction,
    route_resolution,
)
from qqtools.plugins.qexp.project import (
    DEPENDENCY_SHARD_COUNT,
    MAX_SUBMISSION_PAGE_BYTES,
    MAX_SUBMISSION_PAGE_ITEMS,
    OBSERVATION_SHARD_COUNT,
    REQUIRED_CLASS_A_CHECKS,
    TASK_HOT_DECISIONS_MAX_BYTES,
    TASK_HOT_DECISIONS_MAX_ITEMS,
    TASK_MAX_BYTES,
    ArmGatherRequest,
    AuthorizeLaunchRequest,
    CleanupAckRequest,
    CleanupPrepareRequest,
    ClearScopeTxRequest,
    ClosedAuditProof,
    CloseUnconsumedLaunchRequest,
    CommitClaimRequest,
    CommitHistoricalTerminalRequest,
    CommitObligationStepRequest,
    CommitScopeRebuildRequest,
    CommitTerminalRequest,
    CommitTerminationRequest,
    DependencyCycleError,
    DependencyEditRequest,
    DomainEvent,
    FinalizeSubmissionStepRequest,
    FinalizeTaskCleanupStepRequest,
    GroupCancelStepRequest,
    MountQualificationRecord,
    ProjectLayout,
    ProjectLockManager,
    ProjectReasonCode,
    ProjectStore,
    ProjectTruthReader,
    ReconcileTxRequest,
    RegisterMachineRequest,
    RegistrationRenewRequest,
    ReleaseDueRecord,
    RenewLeaseRequest,
    RetireMachineRequest,
    ScopeTouch,
    SubmissionItemInput,
    SubmissionRequest,
    SupersedeRequest,
    SyncRunningRequest,
    TaskActiveClaim,
    TaskActor,
    TaskAggregate,
    TaskCurrentAttempt,
    TaskUpsertedEvent,
    TxDecisionRecord,
    WorkerRemovalStepRequest,
    dependency_shard_scope_key,
    observation_shard_scope_key,
    ready_owner_scope_key,
    would_create_cycle,
)
from qqtools.plugins.qexp.storage import cas_cell as cas_cell_mod

REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src"

_T0 = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
_T0_STR = "2026-12-21T12:00:00Z"
_MACHINE_A = kernel.MachineName("gpu-01")
_MACHINE_B = kernel.MachineName("gpu-02")
_RUNTIME_A = kernel.RuntimeId("a" * 64)
_RUNTIME_B = kernel.RuntimeId("b" * 64)
_HOST_A = kernel.HostId("host-g1-01")
_HOST_B = kernel.HostId("host-g1-02")
_BOOT = kernel.BootId("11111111-2222-3333-4444-555555555555")
_REG_GEN_A = kernel.Incarnation("c" * 32)
_REG_GEN_B = kernel.Incarnation("d" * 32)
_GROUP = kernel.GroupName("exp-g1")
_GROUP_B = kernel.GroupName("exp-g1-b")
_EPOCH = kernel.Epoch(1)


def _ts(offset_s: int = 0) -> str:
    return kernel.format_utc_seconds(_T0 + timedelta(seconds=offset_s))


def _digest(seed: str) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"seed": seed}))


def _tid(num: int) -> kernel.TaskId:
    return kernel.TaskId(f"g1t{num:09d}")


def _tx_hash(tx_id: str) -> str:
    return hashlib.sha256(tx_id.encode("utf-8")).hexdigest()[:16]


def _clock(now: datetime = _T0, *, obs_id: str | None = None) -> kernel.ClockObservation:
    return kernel.ClockObservation(
        observation_id=obs_id or f"obs-{secrets.token_hex(4)}",
        provider=kernel.ClockProviderKind.CHRONY,
        observed_at=now,
        monotonic_observed_at=time.monotonic(),
        boot_id=_BOOT,
        lower_error_seconds=-0.002,
        upper_error_seconds=0.002,
        max_drift_rate=0.0001,
        provider_margin_seconds=0.001,
    )


def _budget(*, items_limit: int = 64) -> kernel.WorkBudget:
    return kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=items_limit,
            operations_limit=512,
            bytes_limit=1024 * 1024,
            soft_deadline_ms=5000,
            initial_batch_size=min(4, items_limit),
        ),
        clock_ns=time.monotonic_ns,
    )


def _actor(
    principal: kernel.PrincipalKind,
    *,
    machine: kernel.MachineName = _MACHINE_A,
    runtime_id: kernel.RuntimeId | None = _RUNTIME_A,
    registration_generation: kernel.Incarnation | None = _REG_GEN_A,
    executor_epoch: kernel.Epoch | None = _EPOCH,
    delegator: kernel.PrincipalKind | None = None,
    caps: kernel.PrincipalCapabilities | None = None,
) -> kernel.VerifiedActor:
    effective = kernel.effective_capabilities(principal, delegator=delegator) if delegator is not None else None
    granted = (
        caps
        if caps is not None
        else (effective if effective is not None else kernel.PRINCIPAL_CAPABILITY_CEILINGS[principal])
    )
    needs_claim_meta = kernel.PrincipalCapabilities.CLAIM_AND_RENEW in granted
    return kernel.VerifiedActor(
        principal=principal,
        machine_name=machine,
        capabilities=granted,
        delegator=delegator,
        runtime_id=runtime_id if needs_claim_meta or principal is kernel.PrincipalKind.LIVE_AGENT else None,
        executor_epoch=executor_epoch if needs_claim_meta else None,
        registration_generation=registration_generation if needs_claim_meta else None,
    )


class _SpyLockManager(ProjectLockManager):
    """Records every lock acquisition (rank, mode, canonical_path) in order."""

    def __init__(self, layout: ProjectLayout) -> None:
        super().__init__(layout)
        self.events: list[tuple[int, str, str]] = []

    @contextmanager
    def _acquire_guarded(
        self,
        key: storage.LockKey,
        mode: storage.LockMode,
        *,
        blocking: bool,
        create: bool,
    ) -> Iterator[storage.LockAcquisition]:
        self.events.append((key.rank, mode, key.canonical_path))
        with super()._acquire_guarded(key, mode, blocking=blocking, create=create) as acq:
            yield acq


class _RecordingSink:
    def __init__(self, locks: ProjectLockManager | None = None) -> None:
        self.events: list[DomainEvent] = []
        self.locks_held_counts: list[int] = []
        self._locks = locks

    def attach(self, locks: ProjectLockManager) -> None:
        self._locks = locks

    def on_committed_events(self, events: tuple[DomainEvent, ...]) -> None:
        if self._locks is not None:
            self.locks_held_counts.append(len(self._locks.held_locks()))
        self.events.extend(events)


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


def _class_a_cert(shared_root: Path, *, mode: str = "two_endpoint", passed: bool = True) -> MountQualificationRecord:
    checks = tuple((name, passed) for name in sorted(REQUIRED_CLASS_A_CHECKS))
    endpoints = ("host-a", "host-b") if mode == "two_endpoint" else ("host-a", "host-a")
    return MountQualificationRecord(
        qualified=passed and mode == "two_endpoint",
        qualification_mode=mode,  # type: ignore[arg-type]
        class_a_qualified=passed and mode == "two_endpoint",
        canonical_shared_root=os.fspath(shared_root),
        qualified_at=_T0_STR,
        endpoints=endpoints,
        report_digest=_digest(f"qual-{mode}-{passed}"),
        checks=checks,
    )


def _new_store(
    tmp_path: Path,
    *,
    name: str = "shared",
    require_class_a: bool = False,
    spy_locks: bool = False,
    initialize: bool = True,
    register_a: bool = True,
    register_b: bool = False,
) -> tuple[Path, storage.DurableStore, ProjectStore, _RecordingSink, _SpyLockManager | None]:
    root = tmp_path / name
    durable = storage.DurableStore()
    layout = ProjectLayout(root)
    spy = _SpyLockManager(layout) if spy_locks else None
    sink = _RecordingSink()
    store = ProjectStore(
        root,
        storage=durable,
        projection_sink=sink,
        require_class_a_for_multiwriter=require_class_a,
        locks=spy,
        now_fn=lambda: _T0,
    )
    sink.attach(store.locks)
    if initialize:
        cli = _actor(kernel.PrincipalKind.CLI)
        identity = store.initialize_project(actor=cli, updated_at=_T0)
        assert identity.format == 7
        if register_a:
            store.register_machine(
                RegisterMachineRequest(
                    machine_name=_MACHINE_A,
                    runtime_id=_RUNTIME_A,
                    shared_root=root,
                    host_id=_HOST_A,
                    registration_generation=_REG_GEN_A,
                    now_utc=_T0,
                ),
                actor=_actor(kernel.PrincipalKind.LIVE_AGENT),
            )
        if register_b:
            store.register_machine(
                RegisterMachineRequest(
                    machine_name=_MACHINE_B,
                    runtime_id=_RUNTIME_B,
                    shared_root=root,
                    host_id=_HOST_B,
                    registration_generation=_REG_GEN_B,
                    now_utc=_T0,
                ),
                actor=_actor(
                    kernel.PrincipalKind.LIVE_AGENT,
                    machine=_MACHINE_B,
                    runtime_id=_RUNTIME_B,
                    registration_generation=_REG_GEN_B,
                ),
            )
    return root, durable, store, sink, spy


def _submit_tasks(
    store: ProjectStore,
    task_ids: Sequence[kernel.TaskId],
    *,
    group: kernel.GroupName | None = _GROUP,
    create_group: bool = True,
    worker_delta: dict[str, Any] | None = None,
    env: dict[str, str] | None = None,
    depends_map: dict[kernel.TaskId, tuple[kernel.TaskId, ...]] | None = None,
    idem_key: str | None = None,
    offset_s: int = 0,
) -> tuple[kernel.OperationId, tuple[kernel.TaskId, ...]]:
    cli = _actor(kernel.PrincipalKind.CLI)
    items = tuple(
        SubmissionItemInput(
            command=("python", "train.py", f"--id={tid.value}"),
            working_directory="/work",
            lane=kernel.Lane.GPU,
            requested_gpus=1,
            name=f"job-{tid.value}",
            task_id=tid,
            env=env,
            depends_on_task_ids=(depends_map or {}).get(tid, ()),
        )
        for tid in task_ids
    )
    req = SubmissionRequest(
        items=items,
        target_group=group,
        create_group=create_group if group is not None else False,
        worker_delta=worker_delta
        if worker_delta is not None
        else ({_MACHINE_A.value: {"scheduling_role": "primary"}} if group is not None and create_group else {}),
        idempotency_key=idem_key or f"idem-{secrets.token_hex(6)}",
    )
    prepared = store.prepare_submission(req, actor=cli, updated_at=_T0 + timedelta(seconds=offset_s))
    result = store.continue_submission(
        prepared.operation_id,
        kernel.ExpectedRevision(prepared.prepared_rev),
        actor=cli,
        updated_at=_T0 + timedelta(seconds=offset_s + 1),
    )
    return prepared.operation_id, result.task_ids


def _claim_auth_consume(
    store: ProjectStore,
    task_id: kernel.TaskId,
    *,
    acq_id: kernel.AcquisitionId | None = None,
    launch_id: kernel.LaunchId | None = None,
    claim_tx: kernel.TxId | None = None,
    auth_tx: kernel.TxId | None = None,
    do_consume: bool = True,
    offset_s: int = 0,
) -> tuple[kernel.AttemptId, kernel.FencingToken, kernel.AcquisitionId, kernel.LaunchId, kernel.LaunchClaimant]:
    agent = _actor(kernel.PrincipalKind.LIVE_AGENT)
    runner = _actor(kernel.PrincipalKind.RUNNER)
    identity = store.reader.read_project_identity()
    reg = store.reader.read_machine_registration(_MACHINE_A)
    assert reg is not None
    resolved_acq = acq_id or kernel.AcquisitionId(f"acq-{secrets.token_hex(4)}")
    resolved_launch = launch_id or kernel.LaunchId(f"lch-{secrets.token_hex(4)}")
    claim_out = store.commit_claim(
        CommitClaimRequest(
            task_id=task_id,
            tx_id=claim_tx or kernel.TxId(f"tx-claim-{secrets.token_hex(4)}"),
            machine_name=_MACHINE_A,
            acquisition_id=resolved_acq,
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=_clock(_T0),
            lease_ttl_seconds=120.0,
            updated_at=_T0 + timedelta(seconds=offset_s),
        ),
        actor=agent,
    )
    assert claim_out.status == "committed" and claim_out.active_claim is not None
    attempt_id = claim_out.active_claim.attempt_id
    token = claim_out.active_claim.fencing_token
    auth_out = store.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=task_id,
            tx_id=auth_tx or kernel.TxId(f"tx-auth-{secrets.token_hex(4)}"),
            attempt_id=attempt_id,
            fencing_token=token,
            machine_name=_MACHINE_A,
            acquisition_id=resolved_acq,
            launch_id=resolved_launch,
            caller_clock=_clock(_T0),
            updated_at=_T0 + timedelta(seconds=offset_s + 1),
        ),
        actor=agent,
    )
    assert auth_out.status == "authorized", f"authorize_launch failed: {auth_out.reason}"
    claimant = kernel.LaunchClaimant(
        runtime_id=_RUNTIME_A,
        project_id=identity.project_id,
        binding_gen=reg.registration_generation,
        acquisition_id=resolved_acq,
        attempt_id=attempt_id,
        fencing_token=token,
        launch_id=resolved_launch,
        runner_nonce=kernel.Nonce(secrets.token_hex(16)),
        host_id=_HOST_A,
        boot_id=_BOOT,
        pid_ns=4026531836,
        wrapper_pid=12345,
        wrapper_start_ticks=98765,
    )
    if do_consume:
        consume_out = store.consume_launch(claimant, actor=runner, updated_at=_T0 + timedelta(seconds=offset_s + 2))
        assert consume_out.status is kernel.ConsumeLaunchStatus.FIRST_GRANTED
    return attempt_id, token, resolved_acq, resolved_launch, claimant


def _append_task_decision(
    store: ProjectStore,
    task_id: kernel.TaskId,
    *,
    tx_id: kernel.TxId,
    nonce: str | None = None,
    subject_kind: kernel.TxSubjectKind = kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
    summary: dict[str, Any] | None = None,
    offset_s: int = 0,
) -> tuple[TaskAggregate, str]:
    tasks = store._task_store
    tx_engine = store._services().project_tx
    agent = _actor(kernel.PrincipalKind.LIVE_AGENT)
    cur = store.reader.read_task(task_id, ensure_durable=True)
    assert cur is not None and cur.rev is not None
    commit_nonce = nonce or secrets.token_hex(16)

    def _build(current: TaskAggregate | None) -> tuple[TaskAggregate, Any, tuple[()]]:
        assert current is not None and current.rev is not None
        rec = TxDecisionRecord(
            tx_id=tx_id,
            subject_kind=subject_kind,
            op_kind=f"op_{subject_kind.value}",
            outcome="committed",
            commit_nonce=commit_nonce,
            input_digest=_digest(tx_id.value),
            rev=current.rev.value + 1,
            summary=summary or {},
        )
        bounded, pre_commit = tasks.prepare_overflows(
            current,
            tx_id=tx_id,
            add_decisions=(rec,),
            updated_at=_ts(offset_s),
            actor=TaskActor.from_verified(agent),
        )
        return bounded, pre_commit, ()

    res = tasks.publish_task_via_tx(
        tx_engine,
        task_id,
        expected_rev=kernel.ExpectedRevision(cur.rev),
        tx_id=tx_id,
        build_update=_build,
        actor=agent,
        updated_at=_ts(offset_s),
        commit_nonce=commit_nonce,
    )
    assert res.outcome == "won" and res.task is not None
    return res.task, commit_nonce


def _make_responsibility(
    project_id: kernel.ProjectId,
    shared_root: Path,
    task_id: kernel.TaskId,
    tx_id: kernel.TxId,
    *,
    acquisition_id: kernel.AcquisitionId,
    attempt_id: kernel.AttemptId | None = None,
) -> LocalResponsibilityRecord:
    state = LocalResponsibilityState.MAY_HAVE_SENT if attempt_id is None else LocalResponsibilityState.AUTH_PENDING
    return LocalResponsibilityRecord(
        schema_version=2,
        acquisition_id=acquisition_id,
        rev=2,
        state=state,
        capacity_held=True,
        identity=ResponsibilityIdentity(
            runtime_id=_RUNTIME_A,
            project_id=project_id,
            shared_root=os.fspath(shared_root),
            machine_name=_MACHINE_A,
            binding_generation=_REG_GEN_A,
            task_id=task_id,
            group_name=_GROUP,
            attempt_id=attempt_id,
            attempt_number=None if attempt_id is None else attempt_id.attempt_number,
            fencing_token=None if attempt_id is None else kernel.FencingToken(1),
        ),
        resources=ResponsibilityResources(
            lane="gpu",
            gpu_ids=(0,),
            cpu_slots=None,
            admission_role="primary",
            admitted_as_borrow=False,
            borrow_grant_id=None,
            gpu_limit_gpus=1,
            group_worker_set_epoch=None,
            worker_state_epoch=None,
        ),
        send_gate=ResponsibilitySendGate(
            tx_id=tx_id,
            executor_epoch=_EPOCH,
            request_id=kernel.RequestId(f"req-{tx_id.value}"),
            committed_at=_T0_STR,
        ),
        execution=ResponsibilityExecution(
            launch_id=None,
            launch_claimant=None,
            process_identity=None,
            process_created_at=None,
            launch_unverifiable_intent_digest=None,
            launch_unverifiable_reason=None,
            detached_historical=False,
            evidence_dir_created=attempt_id is not None,
            termination_decision_id=None,
            termination_reason=None,
            termination_requested_at=None,
            local_exited_at=None,
            local_exit_proof=None,
        ),
        settlement=ResponsibilitySettlement(
            shared_outcome=None,
            shared_proof_kind=None,
            shared_proof_ref=None,
            shared_proof_digest=None,
            shared_settled_at=None,
            release_due_effect_id=None,
            task_cleaned_tombstone=False,
        ),
        cleanup_receipt=None,
        created_at=_T0_STR,
        updated_at=_T0_STR,
    )


def _to_scoped(res: project.Resolution) -> ScopedResolution:
    return ScopedResolution(
        subject_kind=res.subject_kind,
        task_id=res.task_id,
        tx_id=res.tx_id,
        decision=res.decision,
        authority_status=res.authority_status,
        effect_status=res.effect_status,
        attempt_id=res.attempt_id,
        acquisition_id=res.acquisition_id,
        input_digest=res.input_digest,
        current_disposition=res.current_disposition,
    )


def _attach_consumed_attempt(
    store: ProjectStore,
    task_id: kernel.TaskId,
    attempt_number: int,
    *,
    offset_s: int,
) -> None:
    """Fast helper to attach attempt N >= 2 in consumed starting state via TaskCellStore + ProjectTx."""
    tasks = store._task_store
    tx_engine = store._services().project_tx
    identity = store.reader.read_project_identity()
    agent = _actor(kernel.PrincipalKind.LIVE_AGENT)
    head = store.reader.read_task(task_id, ensure_durable=True)
    assert head is not None and head.rev is not None
    token = max(head.fencing_epoch, attempt_number) + 1
    aid = kernel.AttemptId(task_id, attempt_number)
    launch_id = kernel.LaunchId(f"lch-{attempt_number:04d}")
    acq_id = kernel.AcquisitionId(f"acq-{attempt_number:04d}")
    claim = TaskActiveClaim(
        attempt_id=aid,
        attempt_number=attempt_number,
        fencing_token=kernel.FencingToken(token),
        machine_name=_MACHINE_A,
        runtime_id=_RUNTIME_A,
        registration_generation=_REG_GEN_A,
        acquisition_id=acq_id,
        assigned_gpus=(0,),
        assigned_cpus=0,
        authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
    )
    claimant = kernel.LaunchClaimant(
        runtime_id=_RUNTIME_A,
        project_id=identity.project_id,
        binding_gen=_REG_GEN_A,
        acquisition_id=acq_id,
        attempt_id=aid,
        fencing_token=kernel.FencingToken(token),
        launch_id=launch_id,
        runner_nonce=kernel.Nonce(f"{attempt_number:032x}"),
        host_id=_HOST_A,
        boot_id=_BOOT,
        pid_ns=4026531836,
        wrapper_pid=20000 + attempt_number,
        wrapper_start_ticks=30000 + attempt_number,
    )
    attempt = TaskCurrentAttempt(
        attempt_id=aid,
        attempt_number=attempt_number,
        phase="starting",
        launch_id=launch_id,
        launch_authorized_at=_T0_STR,
        launch_handoff_timeout_seconds=30.0,
        launch_consumed=True,
        launch_claimant=claimant,
        timestamps={"claimed_at": _T0_STR},
    )
    claim_tx = kernel.TxId(f"claim-{attempt_number:04d}")
    nonce = f"{attempt_number + 10000:032x}"
    decision = TxDecisionRecord(
        tx_id=claim_tx,
        subject_kind=kernel.TxSubjectKind.COMMIT_CLAIM,
        op_kind="commit_claim",
        outcome="committed",
        commit_nonce=nonce,
        input_digest=_digest(claim_tx.value),
        rev=head.rev.value + 1,
        summary={"attempt_id": aid.value, "fencing_token": token},
    )
    next_agg, pre_commit = tasks.prepare_overflows(
        head,
        tx_id=claim_tx,
        add_decisions=(decision,),
        updated_at=_ts(offset_s),
        phase="running",
        phase_changed_at=_ts(offset_s),
        fencing_epoch=token,
        next_attempt_number=attempt_number + 1,
        active_claim=claim,
        current_attempt=attempt,
    )
    res = tasks.publish_task_via_tx(
        tx_engine,
        task_id,
        expected_rev=kernel.ExpectedRevision(head.rev),
        tx_id=claim_tx,
        commit_nonce=nonce,
        build_update=lambda _cur: (next_agg, pre_commit, ()),
        actor=agent,
        updated_at=_ts(offset_s),
    )
    assert res.outcome == "won"


def _make_release(task_id: kernel.TaskId, idx: int) -> ReleaseDueRecord:
    return ReleaseDueRecord(
        effect_id=f"rel-{idx:04d}",
        acquisition_id=kernel.AcquisitionId(f"acq-rel-{idx:04d}"),
        machine_name=_MACHINE_A,
        attempt_id=kernel.AttemptId(task_id, idx),
        fencing_token=kernel.FencingToken(idx),
        reason="explicit_supersede",
        source_tx_id=kernel.TxId(f"tx-src-rel-{idx:04d}"),
        source_rev=idx,
        payload_digest=_digest(f"rel-{idx:04d}"),
    )


# ---------------------------------------------------------------------------
# A1: Phantom Win & Indeterminate Verification Zero-Unlink
# ---------------------------------------------------------------------------


def test_a1_phantom_win_and_indeterminate_verification_zero_unlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _root, durable, store, sink, _spy = _new_store(tmp_path)
    task_id = _tid(101)
    _submit_tasks(store, (task_id,))
    tasks = store._task_store
    layout = store.layout
    task_dir = layout.task_dir(task_id)

    # Advance to v20 first so lagged writers can validate v20 before compaction purges v1..v129
    # under the REAL production default no_compact_depth=128.
    cold_tx_id: kernel.TxId | None = None
    cold_nonce: str | None = None
    for idx in range(2, 21):
        tx_id = kernel.TxId(f"a1-tx-{idx:04d}")
        head, nonce = _append_task_decision(store, task_id, tx_id=tx_id, offset_s=idx)
        if idx == 2:
            cold_tx_id = tx_id
            cold_nonce = nonce
    assert cold_tx_id is not None and cold_nonce is not None
    assert head.rev == kernel.Revision(20)

    compact_cell = storage.VersionedCasCell(
        task_dir,
        storage.StagingArea(layout.tmp_dir, "g1-a1", "compact"),
        max_bytes=TASK_MAX_BYTES,
        lock_key=store.locks.task_key(task_id),
    )
    lagged_cell = storage.VersionedCasCell(
        task_dir,
        storage.StagingArea(layout.tmp_dir, "g1-a1", "lagged"),
        max_bytes=TASK_MAX_BYTES,
    )
    assert compact_cell._no_compact_depth == 128
    assert lagged_cell._no_compact_depth == 128
    purged_v21 = task_dir / "v0000000021.json"
    lag_payload = head.to_payload()
    verifier = tasks.build_causal_chain_verifier(task_id)

    # Part 1: Lagged writer validates v20, then head advances to v131 (> 128, overflowing cold archive)
    # and compacts k <= 129 (legitimately purging v20/v21 under default no_compact_depth=128)
    # right before os.link(v21).
    advanced = [False]
    saw_v21_after_link: list[bool] = []
    latest_head: list[TaskAggregate] = [head]

    def _advance_and_compact_before_link(step: str) -> None:
        if step == "before_link" and not advanced[0]:
            advanced[0] = True
            for idx in range(21, 132):
                cur_h, _ = _append_task_decision(
                    store,
                    task_id,
                    tx_id=kernel.TxId(f"a1-tx-{idx:04d}"),
                    offset_s=idx,
                )
                latest_head[0] = cur_h
            comp = compact_cell.compact(max_unlink=256, verify_head_durable=True)
            assert 21 in comp.swept_revs
            assert not purged_v21.exists()
            assert (task_dir / "v0000000131.json").exists()
        elif step == "before_rescan":
            saw_v21_after_link.append(purged_v21.exists())

    lag_tx = kernel.TxId("tx-lagged-phantom-21")
    lag_nonce = secrets.token_hex(16)
    lost = lagged_cell.cas_publish(
        20,
        lag_payload,
        tx_id=lag_tx.value,
        commit_nonce=lag_nonce,
        causal_chain_verifier=verifier,
        io_step_observer=_advance_and_compact_before_link,
    )
    assert advanced[0] is True
    assert saw_v21_after_link == [True], "lagged os.link must physically create purged v21 before verifier runs"
    assert isinstance(lost, storage.Lost)
    assert lost.winner_rev == 131
    assert not purged_v21.exists(), "phantom zombie v21 must be auto-cleaned on Lost"
    assert latest_head[0].rev == kernel.Revision(131)
    assert cold_tx_id.value not in latest_head[0].tx_decisions.hot
    assert latest_head[0].tx_decisions.cold_count > 0
    assert verifier(131, cold_tx_id.value, cold_nonce) is True

    # Part 2: Inject OSError(EIO) reading decisions/<cold_tx>.json while lagged writer links purged v132
    # (exp_rev=131, head advances 131 -> 134 and compacts <= 132 under default no_compact_depth=128).
    orig_read_at = durable.read_bytes_limited_at

    def _eio_on_cold_decision(dir_fd: int, name: str, *args: Any, **kwargs: Any) -> bytes:
        if name == f"{cold_tx_id.value}.json":
            raise OSError(errno.EIO, "simulated EIO on decisions cold archive")
        return orig_read_at(dir_fd, name, *args, **kwargs)

    purged_v132 = task_dir / "v0000000132.json"
    part2_compacted = [False]
    part2_saw_v132: list[bool] = []
    head_134: list[TaskAggregate] = [latest_head[0]]

    def _advance_part2_before_link(step: str) -> None:
        if step == "before_link" and not part2_compacted[0]:
            part2_compacted[0] = True
            for idx in range(132, 135):
                cur_h, _ = _append_task_decision(
                    store,
                    task_id,
                    tx_id=kernel.TxId(f"a1-p2-tx-{idx:04d}"),
                    offset_s=idx,
                )
                head_134[0] = cur_h
            comp2 = compact_cell.compact(max_unlink=64, verify_head_durable=True)
            assert 132 in comp2.swept_revs
            assert not purged_v132.exists()
            assert (task_dir / "v0000000134.json").exists()
        elif step == "before_rescan":
            part2_saw_v132.append(purged_v132.exists())

    monkeypatch.setattr(durable, "read_bytes_limited_at", _eio_on_cold_decision)
    with pytest.raises(storage.CausalVerificationIndeterminateError):
        verifier(131, cold_tx_id.value, cold_nonce)

    unknown = lagged_cell.cas_publish(
        131,
        lag_payload,
        tx_id=cold_tx_id.value,
        commit_nonce=cold_nonce,
        causal_chain_verifier=verifier,
        io_step_observer=_advance_part2_before_link,
    )
    assert part2_compacted[0] is True
    assert part2_saw_v132 == [True], "lagged os.link must physically create purged v132 before verifier runs"
    assert isinstance(unknown, storage.Unknown)
    assert unknown.stage == "verify_unknown"
    assert purged_v132.exists(), "Unknown causal verification MUST NEVER unlink candidate v132!"
    assert not any(ev.tx_id == cold_tx_id for ev in sink.events)

    monkeypatch.setattr(durable, "read_bytes_limited_at", orig_read_at)
    purged_v132.unlink()

    # Part 3: Post-publication causal loss through ProjectTx.run_cell_tx using CURRENT expected_rev=134.
    # build_payload executes and produces BOTH a non-empty TaskUpsertedEvent AND a losing ReleaseDue;
    # a concurrent winner advances 134 -> 137 and compacts <= 135 right before os.link(v135).
    events_before = len(sink.events)
    tx_engine = store._services().project_tx
    racer_cell = storage.VersionedCasCell(
        task_dir,
        storage.StagingArea(layout.tmp_dir, "g1-a1", "racer"),
        max_bytes=TASK_MAX_BYTES,
    )
    assert racer_cell._no_compact_depth == 128
    losing_rel = dataclasses.replace(_make_release(task_id, 77), effect_id="rel-phantom-loss")
    loss_tx = kernel.TxId("tx-a1-post-pub-loss")
    loss_nonce = secrets.token_hex(16)
    cur_134 = store.reader.read_task(task_id, ensure_durable=True)
    assert cur_134 is not None and cur_134.rev == kernel.Revision(134)
    losing_agg, losing_pre = tasks.prepare_overflows(
        cur_134,
        tx_id=loss_tx,
        add_releases=(losing_rel,),
        add_decisions=(
            TxDecisionRecord(
                tx_id=loss_tx,
                subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                op_kind="phantom_release",
                outcome="committed",
                commit_nonce=loss_nonce,
                input_digest=_digest(loss_tx.value),
                rev=135,
            ),
        ),
        updated_at=_ts(160),
    )
    build_called = [False]
    part3_advanced = [False]
    part3_saw_v135: list[bool] = []
    purged_v135 = task_dir / "v0000000135.json"
    orig_cas_publish = compact_cell.cas_publish

    def _wrapped_cas_publish(*args: Any, **kwargs: Any) -> Any:
        def _race_observer(step: str) -> None:
            if step == "before_link" and not part3_advanced[0]:
                part3_advanced[0] = True
                for rev_no in (135, 136, 137):
                    win_tx = kernel.TxId(f"a1-p3-win-{rev_no:04d}")
                    win_nonce = secrets.token_hex(16)
                    win_head = store.reader.read_task(task_id, ensure_durable=True)
                    assert win_head is not None and win_head.rev == kernel.Revision(rev_no - 1)
                    win_agg, win_pre = tasks.prepare_overflows(
                        win_head,
                        tx_id=win_tx,
                        add_decisions=(
                            TxDecisionRecord(
                                tx_id=win_tx,
                                subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                                op_kind="concurrent_winner",
                                outcome="committed",
                                commit_nonce=win_nonce,
                                input_digest=_digest(win_tx.value),
                                rev=rev_no,
                            ),
                        ),
                        updated_at=_ts(60 + rev_no),
                    )
                    win_pre()
                    win_res = racer_cell.cas_publish(
                        rev_no - 1,
                        win_agg.to_payload(),
                        tx_id=win_tx.value,
                        commit_nonce=win_nonce,
                        causal_chain_verifier=verifier,
                    )
                    assert isinstance(win_res, storage.Won)
                comp3 = racer_cell.compact(max_unlink=64, verify_head_durable=True)
                assert 135 in comp3.swept_revs
                assert not purged_v135.exists()
            elif step == "before_rescan":
                part3_saw_v135.append(purged_v135.exists())

        kwargs["io_step_observer"] = _race_observer
        return orig_cas_publish(*args, **kwargs)

    monkeypatch.setattr(compact_cell, "cas_publish", _wrapped_cas_publish)

    def _build_losing(_snap: Any) -> tuple[dict[str, Any], tuple[DomainEvent, ...]]:
        build_called[0] = True
        return (
            losing_agg.to_payload(),
            (
                TaskUpsertedEvent(
                    task_id=task_id,
                    task_rev=kernel.Revision(135),
                    tx_id=loss_tx,
                    previous_ready_owner=ready_owner_scope_key(cur_134.placement, group_name=_GROUP),
                    current_ready_owner=ready_owner_scope_key(cur_134.placement, group_name=_GROUP),
                    entered_terminal=False,
                    snapshot=losing_agg,
                ),
            ),
        )

    res_tx = tx_engine.run_cell_tx(
        locks=(project.LockSpec(store.locks.task_key(task_id), mode="exclusive"),),
        scope_touches=(),
        cell=compact_cell,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(134)),
        tx_id=loss_tx,
        commit_nonce=loss_nonce,
        pre_commit_writes=losing_pre,
        build_payload=_build_losing,
        causal_chain_verifier=verifier,
        updated_at=_ts(160),
    )
    assert build_called[0] is True, "build_payload must actually run (not early-return on stale rev)"
    assert part3_advanced[0] is True
    assert part3_saw_v135 == [True], "ProjectTx losing writer must hit post-link causal loss"
    assert res_tx.outcome == "lost"
    assert not purged_v135.exists()
    assert len(sink.events) == events_before
    assert store.reader.read_release_due(task_id, "rel-phantom-loss", ensure_durable=True) is None


# ---------------------------------------------------------------------------
# A2: Visibility-Before-Durability
# ---------------------------------------------------------------------------


def test_a2_visibility_before_durability_repair_and_indeterminate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _root, _durable, store, _sink, _spy = _new_store(tmp_path)
    task_id = _tid(102)
    _submit_tasks(store, (task_id,))
    task_dir = store.layout.task_dir(task_id)
    v2_path = task_dir / "v0000000002.json"
    agent = _actor(kernel.PrincipalKind.LIVE_AGENT)
    seal_tx = kernel.TxId("tx-a2-seal-visible")
    task_dir_stat = os.lstat(task_dir)
    task_dir_id = (task_dir_stat.st_dev, task_dir_stat.st_ino)

    real_fsync = os.fsync
    real_fsync_dir = cas_cell_mod.fsync_directory

    def _fail_task_dir_os_fsync(fd: int) -> None:
        st = os.fstat(fd)
        if (st.st_dev, st.st_ino) == task_dir_id:
            raise OSError(errno.EIO, "simulated crash before dir fsync")
        real_fsync(fd)

    def _fail_task_dir_fsync(path: Path) -> None:
        if path == task_dir:
            raise OSError(errno.EIO, "simulated crash before dir fsync")
        real_fsync_dir(path)

    # link(v2) succeeds, THEN fsync(task_dir) crashes -> resolve_or_seal_tx / read_latest return UNKNOWN.
    fail_fsync = [False]

    def _fail_task_dir_os_fsync(fd: int) -> None:
        if fail_fsync[0]:
            st = os.fstat(fd)
            if (st.st_dev, st.st_ino) == task_dir_id:
                raise OSError(errno.EIO, "simulated crash before dir fsync")
        real_fsync(fd)

    def _fail_task_dir_fsync(path: Path) -> None:
        if fail_fsync[0] and path == task_dir:
            raise OSError(errno.EIO, "simulated crash before dir fsync")
        real_fsync_dir(path)

    cell = store._task_store.cell(task_id)
    cur = store.reader.read_task(task_id, ensure_durable=True)
    assert cur is not None and cur.rev == kernel.Revision(1)
    seal_nonce = secrets.token_hex(16)
    seal_rec = TxDecisionRecord(
        tx_id=seal_tx,
        subject_kind=kernel.TxSubjectKind.AUTHORIZE_LAUNCH,
        op_kind="seal_authorize_launch",
        outcome="sealed_rejected",
        commit_nonce=seal_nonce,
        input_digest=_digest(seal_tx.value),
        rev=2,
        summary={"mode": "execution_reconcile"},
    )
    bounded, pre_commit = store._task_store.prepare_overflows(
        cur,
        tx_id=seal_tx,
        add_decisions=(seal_rec,),
        updated_at=_T0_STR,
        actor=TaskActor.from_verified(agent),
    )
    pre_commit()

    monkeypatch.setattr(os, "fsync", _fail_task_dir_os_fsync)
    monkeypatch.setattr(cas_cell_mod, "fsync_directory", _fail_task_dir_fsync)
    with store.locks.exclusive(store.locks.task_key(task_id)):
        pub = cell.cas_publish(
            1,
            bounded.to_payload(),
            tx_id=seal_tx.value,
            commit_nonce=seal_nonce,
            causal_chain_verifier=store._task_store.build_causal_chain_verifier(task_id),
            io_step_observer=lambda step: fail_fsync.__setitem__(0, True) if step == "after_link" else None,
        )
    assert isinstance(pub, storage.Unknown) and pub.stage == "post_link"
    assert v2_path.exists()

    # While fsync(dir) still fails, read_latest(ensure_durable=True) MUST return CellReadIndeterminate
    # and resolve_or_seal_tx MUST return EffectStatus.UNKNOWN (blocking authorization).
    indet = cell.read_latest(ensure_durable=True)
    assert isinstance(indet, storage.CellReadIndeterminate)
    unk_again = store.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=task_id,
            tx_id=seal_tx,
            subject_kind=kernel.TxSubjectKind.AUTHORIZE_LAUNCH,
            mode="execution_reconcile",
        ),
        actor=agent,
        updated_at=_T0,
    )
    assert unk_again.effect_status is kernel.EffectStatus.UNKNOWN

    # Restore os.fsync with a spy proving read_latest(ensure_durable=True) repairs fsync(task_dir).
    task_dir_fsync_count = [0]

    def _spy_os_fsync(fd: int) -> None:
        st = os.fstat(fd)
        if (st.st_dev, st.st_ino) == task_dir_id:
            task_dir_fsync_count[0] += 1
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", _spy_os_fsync)
    monkeypatch.setattr(cas_cell_mod, "fsync_directory", real_fsync_dir)
    repaired = cell.read_latest(ensure_durable=True)
    assert isinstance(repaired, storage.CellReadPresent)
    assert repaired.snapshot.rev == 2
    assert repaired.snapshot.prev_digest is not None
    assert task_dir_fsync_count[0] >= 1

    dec = store.reader.read_task_decision(task_id, seal_tx, ensure_durable=True)
    assert dec is not None and dec.outcome == "sealed_rejected"
    proven = store.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=task_id,
            tx_id=seal_tx,
            subject_kind=kernel.TxSubjectKind.AUTHORIZE_LAUNCH,
            mode="execution_reconcile",
        ),
        actor=agent,
        updated_at=_T0,
    )
    assert proven.decision is kernel.TxDecisionStatus.SEALED_REJECTED
    assert proven.effect_status is kernel.EffectStatus.PROVEN_NO_EFFECT


# ---------------------------------------------------------------------------
# A3: Sharding Determinism, Pre-Write ScopeFence Crash & Lock-Free Seal
# ---------------------------------------------------------------------------


def test_a3_sharding_determinism_pre_write_scope_fence_and_lock_free_seal(tmp_path: Path) -> None:
    assert OBSERVATION_SHARD_COUNT == 16
    assert DEPENDENCY_SHARD_COUNT == 16

    # Verify cross-PYTHONHASHSEED determinism in isolated subprocesses.
    probe_code = (
        "import json\n"
        "from qqtools.plugins.qexp import kernel, project\n"
        "tid = kernel.TaskId('g1shard00001')\n"
        "out = {\n"
        "  'obs_shard': project.observation_shard_scope_key(tid).value,\n"
        "  'dep_shard': project.dependency_shard_scope_key(tid).value,\n"
        "  'owner_grp': project.ready_owner_scope_key("
        "kernel.TaskPlacement(kernel.PlacementMode.GROUP), group_name=kernel.GroupName('exp-g1')).value,\n"
        "  'owner_mach': project.ready_owner_scope_key("
        "kernel.TaskPlacement(kernel.PlacementMode.MACHINES, "
        "(kernel.MachineName('gpu-01'), kernel.MachineName('gpu-02')))).value,\n"
        "  'owner_single': project.ready_owner_scope_key("
        "kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (kernel.MachineName('gpu-01'),))).value,\n"
        "  'stable_idx': [kernel.stable_shard_index(k, 16) for k in ('alpha', 'beta', tid.value, 'gpu-01')],\n"
        "}\n"
        "print(json.dumps(out, sort_keys=True))\n"
    )
    base_env = dict(os.environ)
    existing_pp = base_env.get("PYTHONPATH", "")
    base_env["PYTHONPATH"] = f"{SRC_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(SRC_ROOT)
    outputs: list[dict[str, Any]] = []
    for seed in ("0", "42", "99999"):
        env = dict(base_env, PYTHONHASHSEED=seed)
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        outputs.append(json.loads(proc.stdout))
    assert outputs[0] == outputs[1] == outputs[2]
    assert outputs[0]["obs_shard"] == observation_shard_scope_key(kernel.TaskId("g1shard00001")).value
    assert outputs[0]["dep_shard"] == dependency_shard_scope_key(kernel.TaskId("g1shard00001")).value

    # Pre-write ScopeFence crash -> pending_empty is False -> lock-free scope_fence_seal -> clear_scope_tx.
    _root, _durable, store, _sink, spy = _new_store(tmp_path, spy_locks=True)
    assert spy is not None
    task_id = _tid(103)
    _submit_tasks(store, (task_id,))
    task = store.reader.read_task(task_id, ensure_durable=True)
    assert task is not None and task.rev is not None
    obs_key = observation_shard_scope_key(task_id)
    tx_engine = store._services().project_tx
    crash_tx = kernel.TxId("tx-a3-crash-pre-cas")

    def _crash_before_cas() -> None:
        raise RuntimeError("simulated crash after ScopeFence.mark_pending_pre_write")

    with pytest.raises(RuntimeError, match="mark_pending_pre_write"):
        tx_engine.run_cell_tx(
            locks=(project.LockSpec(store.locks.task_key(task_id), mode="exclusive"),),
            scope_touches=(
                ScopeTouch(
                    scope_key=obs_key,
                    entity_kind="task",
                    subject_id=task_id.value,
                    min_source_rev=task.rev.value + 1,
                    op_kind="task_workload_mutation",
                    subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                ),
            ),
            cell=store._task_store.cell(task_id),
            expected_rev=kernel.ExpectedRevision(task.rev),
            tx_id=crash_tx,
            build_payload=lambda _snap: (task.to_payload(), ()),
            pre_commit_writes=_crash_before_cas,
            updated_at=_ts(5),
        )

    store.locks.assert_stack_empty()
    storage.assert_lock_stack_empty()
    fence_before = store.reader.read_scope_fence(obs_key, ensure_durable=True)
    assert fence_before is not None
    assert fence_before.pending_empty is False
    assert crash_tx.value in fence_before.pending

    # With ZERO 80/81 locks held, resolve_or_seal_tx(mode="scope_fence_seal") acquires ONLY 10(SH)->50(EX).
    cli = _actor(kernel.PrincipalKind.CLI)
    spy.events.clear()
    sealed = store.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=task_id,
            tx_id=crash_tx,
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            mode="scope_fence_seal",
        ),
        actor=cli,
        updated_at=_T0 + timedelta(seconds=6),
    )
    assert sealed.decision is kernel.TxDecisionStatus.SEALED_REJECTED
    assert sealed.effect_status is kernel.EffectStatus.PROVEN_NO_EFFECT
    ranks_during_seal = [(rank, mode) for rank, mode, _ in spy.events]
    assert (10, "shared") in ranks_during_seal
    assert (50, "exclusive") in ranks_during_seal
    assert all(rank not in (80, 81) for rank, _, _ in spy.events)
    store.locks.assert_stack_empty()

    # Non-reentrant clear_scope_tx MUST reject calls without held 10(SH)->81(EX) locks.
    all_pending_tx_ids = tuple(kernel.TxId(k) for k in fence_before.pending)
    uncovered_tx_ids = tuple(tid for tid in all_pending_tx_ids if tid != crash_tx)
    clear_req = ClearScopeTxRequest(
        scope_key=obs_key,
        expected_rev=kernel.ExpectedRevision(fence_before.rev),
        tx_id=kernel.TxId("tx-a3-clear-scope"),
        clear_tx_ids=(crash_tx,),
        covered_rev=fence_before.rev.value + 1,
        updated_at=_ts(7),
    )
    with pytest.raises(storage.LockOrderViolationError):
        store.clear_scope_tx(clear_req, actor=cli)

    # Stale expected_rev, partial clear (leaving uncovered tx_ids), and covered_rev bounds all refuse cleanly.
    with store.locks.acquire_specs(
        (
            project.LockSpec(store.locks.schema_key(), mode="shared", create=False),
            project.LockSpec(store.locks.scope_key(obs_key), mode="exclusive"),
        )
    ):
        with pytest.raises(kernel.ConflictError):
            store.clear_scope_tx(
                dataclasses.replace(
                    clear_req,
                    expected_rev=kernel.ExpectedRevision(kernel.Revision(max(0, fence_before.rev.value - 1))),
                ),
                actor=cli,
            )
        partial = store.clear_scope_tx(clear_req, actor=cli)
        assert crash_tx.value not in partial.pending
        assert uncovered_tx_ids, "expected setup pending tx to remain uncovered"
        assert partial.pending_empty is False, "partial clear MUST NOT report pending_empty=True"

        with pytest.raises(kernel.ValidationError):
            store.commit_scope_rebuild(
                CommitScopeRebuildRequest(
                    scope_key=obs_key,
                    expected_rev=kernel.ExpectedRevision(partial.rev),
                    tx_id=kernel.TxId("tx-a3-bad-covered-low"),
                    covered_rev=max(0, partial.covered_rev - 1),
                    clear_tx_ids=uncovered_tx_ids,
                    updated_at=_ts(8),
                ),
                actor=cli,
            )
        with pytest.raises(kernel.ValidationError):
            store.commit_scope_rebuild(
                CommitScopeRebuildRequest(
                    scope_key=obs_key,
                    expected_rev=kernel.ExpectedRevision(partial.rev),
                    tx_id=kernel.TxId("tx-a3-bad-covered-high"),
                    covered_rev=partial.rev.value + 2,
                    clear_tx_ids=uncovered_tx_ids,
                    updated_at=_ts(8),
                ),
                actor=cli,
            )

    # Rank-90 (PROJECTION_LEAF) page publish under 10(SH)->81(EX)->90(EX), release 90 FIRST,
    # then commit_scope_rebuild under still-held 10(SH)->81(EX).
    shard_hex = obs_key.value.split(":", 1)[1]
    proj_leaf_lock = storage.LockKey(
        domain="shared",
        rank=project.SHARED_LOCK_RANKS["PROJECTION_LEAF"],
        path=store.layout.locks_dir / "projections" / "observation" / f"{shard_hex}.lock",
    )
    view_rel = f"indexes/observation/shards/{shard_hex}/view-r{partial.rev.value + 1}.json"
    view_body = {"scope": obs_key.value, "covered_rev": partial.rev.value + 1}
    view_digest = kernel.Digest(storage.canonical_json_digest(view_body))

    spy.events.clear()
    with store.locks.acquire_specs(
        (
            project.LockSpec(store.locks.schema_key(), mode="shared", create=False),
            project.LockSpec(store.locks.scope_key(obs_key), mode="exclusive"),
        )
    ):
        with store.locks.exclusive(proj_leaf_lock, create=True):
            assert [k.rank for k, _ in store.locks.held_locks()] == [10, 81, 90]
            storage.DurableStore().create_if_absent_json(
                store.layout.shared_root / view_rel,
                view_body,
                max_bytes=4096,
            )
        # Rank 90 released BEFORE commit_scope_rebuild!
        assert [k.rank for k, _ in store.locks.held_locks()] == [10, 81]
        rebuilt = store.commit_scope_rebuild(
            CommitScopeRebuildRequest(
                scope_key=obs_key,
                expected_rev=kernel.ExpectedRevision(partial.rev),
                tx_id=kernel.TxId("tx-a3-rebuild-complete"),
                covered_rev=partial.rev.value + 1,
                view_root=view_rel,
                view_root_digest=view_digest,
                clear_tx_ids=uncovered_tx_ids,
                updated_at=_ts(9),
            ),
            actor=cli,
        )
    assert rebuilt.pending_empty is True
    assert rebuilt.view_root == view_rel
    assert rebuilt.view_root_digest == view_digest
    assert [(rank, mode) for rank, mode, _ in spy.events] == [
        (10, "shared"),
        (81, "exclusive"),
        (90, "exclusive"),
    ]
    store.locks.assert_stack_empty()


# ---------------------------------------------------------------------------
# A4: Submission Two-Way Crash & High-Watermark Convergence
# ---------------------------------------------------------------------------


def test_a4_submission_two_way_crash_high_watermark_and_pagination(tmp_path: Path) -> None:
    _root, _durable, store, _sink, _spy = _new_store(tmp_path)
    cli = _actor(kernel.PrincipalKind.CLI)
    sub_service = store._services().submission_service
    pages_store = store._submission_pages
    group_store = store._group_store

    # 1) PREPARED is NOT auto-committed by finalize_submission_step.
    t_unpub = _tid(200)
    prep_unpub = store.prepare_submission(
        SubmissionRequest(
            items=(SubmissionItemInput(command=("echo", "unpub"), working_directory="/work", task_id=t_unpub),),
            target_group=kernel.GroupName("grp-unpub"),
            create_group=True,
            idempotency_key="idem-a4-unpub",
        ),
        actor=cli,
        updated_at=_T0,
    )
    fin_unpub = store.finalize_submission_step(
        FinalizeSubmissionStepRequest(operation_id=prep_unpub.operation_id, updated_at=_ts(1)),
        budget=_budget(items_limit=8),
        actor=cli,
    )
    assert (
        fin_unpub.status != "completed"
        or store.reader.read_submission_manifest(prep_unpub.operation_id).state == "PREPARED"
    )  # type: ignore[union-attr]
    assert store.reader.read_submission_manifest(prep_unpub.operation_id).state == "PREPARED"  # type: ignore[union-attr]
    assert store.reader.read_task(t_unpub) is None

    # 2) Dual-limit pagination (count > 64 + byte limit > 16 KiB) + blob spill (env > 2 KiB).
    big_env = {"BIG_PAYLOAD": "x" * 2500}
    many_ids = tuple(_tid(210 + i) for i in range(MAX_SUBMISSION_PAGE_ITEMS + 6))
    standalone_placement = kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_MACHINE_A,))
    many_items = tuple(
        SubmissionItemInput(
            command=("python", "run.py", f"--idx={i}"),
            working_directory="/work",
            lane=kernel.Lane.GPU,
            requested_gpus=1,
            task_id=tid,
            placement=standalone_placement,
            env=big_env if i == 0 else None,
        )
        for i, tid in enumerate(many_ids)
    )
    op_many = store.prepare_submission(
        SubmissionRequest(items=many_items, idempotency_key="idem-a4-count-split"),
        actor=cli,
        updated_at=_T0,
    )
    manifest_many = store.reader.read_submission_manifest(op_many.operation_id, ensure_durable=True)
    assert manifest_many is not None and manifest_many.page_count >= 2
    pages_many = [
        store.reader.read_submission_page(op_many.operation_id, idx) for idx in range(manifest_many.page_count)
    ]
    assert sum(len(p.items) for p in pages_many) == MAX_SUBMISSION_PAGE_ITEMS + 6
    assert all(
        len(p.items) <= MAX_SUBMISSION_PAGE_ITEMS and p.byte_size <= MAX_SUBMISSION_PAGE_BYTES for p in pages_many
    )
    assert list(store.layout.blobs_dir.glob("*.json"))
    store.continue_submission(
        op_many.operation_id,
        kernel.ExpectedRevision(op_many.prepared_rev),
        actor=cli,
        updated_at=_T0 + timedelta(seconds=1),
    )
    env_read = store.reader.read_task_env(many_ids[0], ensure_durable=True)
    assert env_read is not None and dict(env_read.explicit_env) == big_env

    # Byte-limit pagination: <= 64 items exceeding MAX_SUBMISSION_PAGE_BYTES (16 KiB) still split.
    byte_items = tuple(
        SubmissionItemInput(
            command=("python", "byte_test.py", "a" * 1800),
            working_directory="/work/" + ("d" * 200),
            lane=kernel.Lane.GPU,
            requested_gpus=1,
            task_id=_tid(300 + i),
            placement=standalone_placement,
        )
        for i in range(12)
    )
    op_bytes = store.prepare_submission(
        SubmissionRequest(items=byte_items, idempotency_key="idem-a4-byte-split"),
        actor=cli,
        updated_at=_T0,
    )
    manifest_bytes = store.reader.read_submission_manifest(op_bytes.operation_id, ensure_durable=True)
    assert manifest_bytes is not None and manifest_bytes.page_count >= 2
    p0_bytes = (store.layout.submission_pages_dir(op_bytes.operation_id) / "p000000.json").stat().st_size
    assert p0_bytes <= MAX_SUBMISSION_PAGE_BYTES

    # 3) Breakpoint 1B Branch 1: Won(ABORTED) -> H_old.
    grp_abort = kernel.GroupName("grp-a4-1b-abort")
    _submit_tasks(store, (_tid(401), _tid(402)), group=grp_abort, create_group=True, idem_key="idem-a4-1b-seed")
    h_old = store.reader.read_group(grp_abort, ensure_durable=True).next_seq - 1  # type: ignore[union-attr]
    assert h_old == 2

    prep_1b_a = store.prepare_submission(
        SubmissionRequest(
            items=(
                SubmissionItemInput(command=("echo", "a"), working_directory="/work", task_id=_tid(403)),
                SubmissionItemInput(command=("echo", "b"), working_directory="/work", task_id=_tid(404)),
            ),
            target_group=grp_abort,
            idempotency_key="idem-a4-1b-abort",
        ),
        actor=cli,
        updated_at=_T0 + timedelta(seconds=2),
    )
    with pytest.raises(RuntimeError, match="after_group_pending"):
        sub_service.continue_submission(
            prep_1b_a.operation_id,
            kernel.ExpectedRevision(prep_1b_a.prepared_rev),
            actor=cli,
            updated_at=_T0 + timedelta(seconds=3),
            failpoint=lambda pt: (_ for _ in ()).throw(RuntimeError(pt)) if pt == "after_group_pending" else None,
        )
    assert store.reader.read_group(grp_abort, ensure_durable=True).pending_submission is not None  # type: ignore[union-attr]
    cancel_a = store.begin_group_cancel(
        grp_abort,
        terminate_running=False,
        actor=cli,
        updated_at=_T0 + timedelta(seconds=4),
    )
    assert cancel_a.high_watermark == h_old == 2
    assert cancel_a.group.pending_submission is None
    assert store.reader.read_submission_manifest(prep_1b_a.operation_id, ensure_durable=True).state == "ABORTED"  # type: ignore[union-attr]

    # 4) Breakpoint 1B Branch 2: Lost(COMMITTED) -> H_new.
    grp_win = kernel.GroupName("grp-a4-1b-commit")
    _submit_tasks(store, (_tid(411),), group=grp_win, create_group=True, idem_key="idem-a4-1bc-seed")
    prep_1b_c = store.prepare_submission(
        SubmissionRequest(
            items=(
                SubmissionItemInput(command=("echo", "c"), working_directory="/work", task_id=_tid(412)),
                SubmissionItemInput(command=("echo", "d"), working_directory="/work", task_id=_tid(413)),
            ),
            target_group=grp_win,
            idempotency_key="idem-a4-1bc-race",
        ),
        actor=cli,
        updated_at=_T0 + timedelta(seconds=5),
    )
    with pytest.raises(RuntimeError, match="before_manifest_commit"):
        sub_service.continue_submission(
            prep_1b_c.operation_id,
            kernel.ExpectedRevision(prep_1b_c.prepared_rev),
            actor=cli,
            updated_at=_T0 + timedelta(seconds=6),
            failpoint=lambda pt: (_ for _ in ()).throw(RuntimeError(pt)) if pt == "before_manifest_commit" else None,
        )
    orig_transition = pages_store.transition_manifest_state
    race_fired = [False]

    def _racing_commit(op_id: kernel.OperationId, **kwargs: Any) -> Any:
        if not race_fired[0] and kwargs.get("target_state") == "ABORTED":
            race_fired[0] = True
            orig_transition(
                op_id,
                expected_rev=kwargs["expected_rev"],
                target_state="COMMITTED",
                tx_id=kernel.TxId("tx-race-win-commit"),
                committed_at=_ts(7),
                allocated_rank_range={"start": 100, "end": 101},
                group_seq_range={"seq_start": 2, "seq_end": 3},
                actor=cli,
                updated_at=_ts(7),
            )
        return orig_transition(op_id, **kwargs)

    pages_store.transition_manifest_state = _racing_commit  # type: ignore[method-assign]
    try:
        cancel_c = store.begin_group_cancel(
            grp_win,
            terminate_running=False,
            actor=cli,
            updated_at=_T0 + timedelta(seconds=8),
        )
    finally:
        pages_store.transition_manifest_state = orig_transition  # type: ignore[method-assign]
    assert race_fired[0] is True
    assert cancel_c.high_watermark == 3
    assert cancel_c.group.pending_submission is None
    assert [iv.seq_end for iv in group_store.iter_member_intervals(cancel_c.group, ensure_durable=True)] == [1, 3]

    # 5) Breakpoint 1C: manifest=COMMITTED before Group interval materialization recovers idempotently.
    grp_1c = kernel.GroupName("grp-a4-1c")
    prep_1c = store.prepare_submission(
        SubmissionRequest(
            items=(
                SubmissionItemInput(command=("echo", "x"), working_directory="/work", task_id=_tid(421)),
                SubmissionItemInput(command=("echo", "y"), working_directory="/work", task_id=_tid(422)),
            ),
            target_group=grp_1c,
            create_group=True,
            worker_delta={_MACHINE_A.value: {"scheduling_role": "primary"}},
            idempotency_key="idem-a4-1c",
        ),
        actor=cli,
        updated_at=_T0 + timedelta(seconds=9),
    )
    with pytest.raises(RuntimeError, match="after_manifest_commit"):
        sub_service.continue_submission(
            prep_1c.operation_id,
            kernel.ExpectedRevision(prep_1c.prepared_rev),
            actor=cli,
            updated_at=_T0 + timedelta(seconds=10),
            failpoint=lambda pt: (_ for _ in ()).throw(RuntimeError(pt)) if pt == "after_manifest_commit" else None,
        )
    assert store.reader.read_submission_manifest(prep_1c.operation_id, ensure_durable=True).state == "COMMITTED"  # type: ignore[union-attr]
    assert store.reader.read_group(grp_1c, ensure_durable=True).pending_submission is not None  # type: ignore[union-attr]

    cancel_1c = store.begin_group_cancel(
        grp_1c,
        terminate_running=False,
        actor=cli,
        updated_at=_T0 + timedelta(seconds=11),
    )
    assert cancel_1c.high_watermark == 2
    assert cancel_1c.group.pending_submission is None
    assert len(group_store.iter_member_intervals(cancel_1c.group, ensure_durable=True)) == 1
    replay_1c = store.continue_submission(
        prep_1c.operation_id,
        kernel.ExpectedRevision(prep_1c.prepared_rev),
        actor=cli,
        updated_at=_T0 + timedelta(seconds=12),
    )
    assert replay_1c.replayed is True
    assert len(store.reader.read_group(grp_1c, ensure_durable=True).member_intervals_hot) == 1  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# A5: Single-Slot Dependency Graph Concurrent Anti-Cycle & Materialization
# ---------------------------------------------------------------------------


def test_a5_dependency_graph_concurrent_uv_vu_and_materialization_recovery(tmp_path: Path) -> None:
    _root, durable, store, _sink, _spy = _new_store(tmp_path)
    cli = _actor(kernel.PrincipalKind.CLI)
    agent = _actor(kernel.PrincipalKind.LIVE_AGENT)
    graph = store._services().dependency_graph
    u, v, w, z = _tid(501), _tid(502), _tid(503), _tid(504)
    _submit_tasks(store, (u, v, w, z))

    store.edit_dependencies(DependencyEditRequest(task_id=w, depends_on_task_ids=(z,)), actor=cli)
    base_snap = store.reader.read_dependency_graph(ensure_durable=True)

    # Lock-bypass CAS race: U -> V loses CAS to competing V -> U, rereads durably, raises DependencyCycleError.
    def _compete_v_depends_on_u(expected_rev: int) -> None:
        assert expected_rev == base_snap.graph_rev
        v_shard = f"{project.dependency_shard_index(v):02x}"
        existing = (
            dict(graph._read_shard_entries(base_snap.edge_shards[v_shard], ensure_durable=True))
            if v_shard in base_snap.edge_shards
            else {}
        )
        existing[v.value] = (u,)
        new_rev = expected_rev + 1
        compete_tx = kernel.TxId("dep-a5-compete-vu")
        shard_ref = graph._write_shard_pages(v_shard, existing, rev=new_rev, tx_id=compete_tx)
        tx_ref = graph._write_tx_record(
            graph_rev=new_rev,
            tx_id=compete_tx,
            op_kind="edit_dependencies",
            updates={v.value: (u,)},
            removed_task_ids=(),
            affected_shards=[v_shard, f"{project.dependency_shard_index(u):02x}"],
            created_at=_ts(10),
        )
        next_shards = dict(base_snap.edge_shards)
        next_shards[v_shard] = shard_ref
        payload = {
            "schema_format": 7,
            "kind": "dependency_graph",
            "graph_rev": new_rev,
            "latest_tx_ref": tx_ref.to_dict(),
            "unmaterialized_tx_refs": [tx_ref.to_dict()],
            "edge_pages_root": {"shards": {s: r.to_dict() for s, r in sorted(next_shards.items())}},
            "updated_at": _ts(10),
        }
        cell = graph.cell()
        res = cell.cas_publish(
            expected_rev,
            payload,
            tx_id=compete_tx.value,
            commit_nonce=secrets.token_hex(16),
            causal_chain_verifier=lambda head_rev, _tx, n: cell.verify_hash_chain_membership(head_rev, new_rev, n),
            expected_incarnation=base_snap.cell_incarnation.value if base_snap.cell_incarnation else None,
        )
        assert isinstance(res, storage.Won)

    with pytest.raises(DependencyCycleError):
        graph.edit_dependencies(
            DependencyEditRequest(task_id=u, depends_on_task_ids=(v,), tx_id=kernel.TxId("dep-a5-lose-uv")),
            actor=cli,
            _inject_before_graph_cas=_compete_v_depends_on_u,
        )
    after_race = store.reader.read_dependency_graph(ensure_durable=True)
    edges = graph._read_all_edges(after_race, ensure_durable=True)
    assert edges.get(v.value) == (u,)
    assert u.value not in edges
    assert would_create_cycle(edges, u, [v]) is True

    # Threaded race on fresh pair (u2, v2): strictly 1 winner and 1 DependencyCycleError.
    u2, v2 = _tid(505), _tid(506)
    _submit_tasks(store, (u2, v2), create_group=False)
    barrier = threading.Barrier(2)
    outcomes: dict[str, str] = {}

    def _race(label: str, src: kernel.TaskId, dst: kernel.TaskId) -> None:
        local_store = ProjectStore(
            store.layout.shared_root,
            storage=durable,
            require_class_a_for_multiwriter=False,
        )
        barrier.wait()
        try:
            local_store.edit_dependencies(
                DependencyEditRequest(task_id=src, depends_on_task_ids=(dst,), tx_id=kernel.TxId(f"a5-thr-{label}")),
                actor=cli,
            )
            outcomes[label] = "won"
        except DependencyCycleError:
            outcomes[label] = "cycle"

    t1 = threading.Thread(target=_race, args=("uv", u2, v2))
    t2 = threading.Thread(target=_race, args=("vu", v2, u2))
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)
    assert sorted(outcomes.values()) == ["cycle", "won"], outcomes

    # Crash after graph CAS before Task materialization -> recovers via materialize_pending_dependency_tx.
    c_src, c_dst = _tid(507), _tid(508)
    _submit_tasks(store, (c_src, c_dst), create_group=False)
    with pytest.raises(RuntimeError, match="after_graph_cas"):
        graph.edit_dependencies(
            DependencyEditRequest(task_id=c_src, depends_on_task_ids=(c_dst,), tx_id=kernel.TxId("dep-a5-crash")),
            actor=cli,
            _inject_crash_after_graph_cas=lambda _rev: (_ for _ in ()).throw(RuntimeError("after_graph_cas")),
        )
    assert store.reader.read_task(c_src, ensure_durable=True).depends_on_task_ids == ()  # type: ignore[union-attr]
    assert store.materialize_pending_dependency_tx(actor=agent) >= 1
    assert store.reader.read_task(c_src, ensure_durable=True).depends_on_task_ids == (c_dst,)  # type: ignore[union-attr]
    assert store.reader.read_dependency_graph(ensure_durable=True).unmaterialized_tx_refs == ()
    assert store.materialize_pending_dependency_tx(actor=agent) == 0


# ---------------------------------------------------------------------------
# A6: Gather ARMING All 3 Crash Points & Generation Guard
# ---------------------------------------------------------------------------


def test_a6_gather_arming_all_three_crash_points_and_generation_guard(tmp_path: Path) -> None:
    cli = _actor(kernel.PrincipalKind.CLI)
    agent = _actor(kernel.PrincipalKind.LIVE_AGENT)

    cases = (
        ("after_arming", False, "rolled_back_to_idle", "IDLE"),
        ("after_clear_old", False, "rolled_back_to_idle", "IDLE"),
        ("after_set_new", False, "completed_to_active", "ACTIVE"),
        ("after_set_new", True, "rolled_back_to_idle", "IDLE"),
    )
    for idx, (crash_point, cancel_new, expected_action, expected_phase) in enumerate(cases):
        _root, _durable, store, _sink, _spy = _new_store(tmp_path, name=f"a6-{idx}")
        t_old, t_new = _tid(601), _tid(602)
        _submit_tasks(store, (t_old,), group=_GROUP, create_group=True, idem_key=f"a6-old-{idx}")
        _submit_tasks(store, (t_new,), group=_GROUP_B, create_group=True, idem_key=f"a6-new-{idx}")

        gathers = store._services().gather_store
        store.arm_gather(
            ArmGatherRequest(machine_name=_MACHINE_A, task_id=t_old, gather_id=kernel.GatherId(f"gth-old-{idx}")),
            actor=cli,
            updated_at=_T0,
        )

        gather_scope_key = kernel.ScopeKey(f"ready:gather.{_MACHINE_A.value}")
        old_owner_key = ready_owner_scope_key(kernel.TaskPlacement(kernel.PlacementMode.GROUP), group_name=_GROUP)
        new_owner_key = ready_owner_scope_key(kernel.TaskPlacement(kernel.PlacementMode.GROUP), group_name=_GROUP_B)
        obs_old_key = observation_shard_scope_key(t_old)
        obs_new_key = observation_shard_scope_key(t_new)
        required_scopes = (gather_scope_key, old_owner_key, new_owner_key, obs_old_key, obs_new_key)

        baseline_pending: dict[str, set[str]] = {}
        for sk in required_scopes:
            snap_before = store.reader.read_scope_fence(sk, ensure_durable=True)
            baseline_pending[sk.value] = set() if snap_before is None else set(snap_before.pending)

        added_by_scope: dict[str, set[str]] = {}

        def _fail(point: str) -> None:
            if point == crash_point:
                for sk in required_scopes:
                    snap = store.reader.read_scope_fence(sk, ensure_durable=True)
                    after_ids = set() if snap is None else set(snap.pending)
                    added_by_scope[sk.value] = after_ids - baseline_pending[sk.value]
                raise RuntimeError(f"boom-{point}")

        with pytest.raises(RuntimeError, match=f"boom-{crash_point}"):
            gathers.arm_gather(
                ArmGatherRequest(
                    machine_name=_MACHINE_A,
                    task_id=t_new,
                    gather_id=kernel.GatherId(f"gth-new-{idx}"),
                    replace_existing=True,
                ),
                actor=cli,
                updated_at=_T0,
                failpoint=_fail,
            )

        # Baseline-diff: assert exact per-phase dirtying (only scopes mutated by each phase).
        assert set(added_by_scope) == {sk.value for sk in required_scopes}
        if crash_point == "after_arming":
            expected_dirty = {gather_scope_key.value}
        elif crash_point == "after_clear_old":
            expected_dirty = {gather_scope_key.value, old_owner_key.value, obs_old_key.value}
        else:
            expected_dirty = {sk.value for sk in required_scopes}
        actual_dirty = {sk_val for sk_val, txs in added_by_scope.items() if txs}
        assert actual_dirty == expected_dirty, f"crash_point={crash_point}: {added_by_scope}"
        assert store.reader.read_gather_slot(_MACHINE_A).phase == "ARMING"

        if cancel_new:
            # RT #7: cancelling the new Gather owner auto-releases the ARMING slot to IDLE.
            store.cancel_task(t_new, terminate_running=False, actor=cli, updated_at=_T0 + timedelta(seconds=2))
            assert store.reader.read_gather_slot(_MACHINE_A).phase == "IDLE"
            assert store.reader.read_task(t_old).scheduling.gather is None  # type: ignore[union-attr]
            assert store.reader.read_task(t_new).scheduling.gather is None  # type: ignore[union-attr]
            continue

        # Wrong expected_gather_generation MUST no-op.
        noop = store.reconcile_gather_slot(
            _MACHINE_A,
            now_utc=_T0 + timedelta(seconds=3),
            expected_gather_generation=kernel.Generation(99),
            actor=agent,
        )
        assert noop.action == "noop_generation_mismatch"
        assert store.reader.read_gather_slot(_MACHINE_A).phase == "ARMING"

        # Matching generation recovers cleanly.
        rec = store.reconcile_gather_slot(
            _MACHINE_A,
            now_utc=_T0 + timedelta(seconds=4),
            expected_gather_generation=kernel.Generation(2),
            actor=agent,
        )
        assert rec.action == expected_action
        assert rec.slot.phase == expected_phase
        assert store.reader.read_task(t_old).scheduling.gather is None  # type: ignore[union-attr]
        if expected_phase == "ACTIVE":
            assert store.reader.read_task(t_new).scheduling.gather is not None  # type: ignore[union-attr]
        else:
            assert store.reader.read_task(t_new).scheduling.gather is None  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# A7: Class A Mount Qualification Gate & AA-03 Zero-Symlink Normalization
# ---------------------------------------------------------------------------


def test_a7_class_a_mount_qualification_and_aa03_zero_symlink(tmp_path: Path) -> None:
    root, _durable, store, _sink, spy = _new_store(
        tmp_path,
        name="a7-shared",
        require_class_a=True,
        spy_locks=True,
        register_a=False,
    )
    assert spy is not None
    cli = _actor(kernel.PrincipalKind.CLI)

    # Missing cert fails closed directly at prepare_submission AND leaves zero submission artifacts.
    with pytest.raises(kernel.FailClosedError) as missing_cert_exc:
        store.validate_project_contract(check_multiwriter_qualification=True)
    assert missing_cert_exc.value.code == "mount_unqualified"
    unqual_sub_req = SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=("echo", "hi"),
                working_directory="/work",
                task_id=_tid(701),
                placement=kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_MACHINE_A,)),
            ),
        )
    )
    with pytest.raises(kernel.FailClosedError) as prep_unqual_exc:
        store.prepare_submission(unqual_sub_req, actor=cli, updated_at=_T0)
    assert prep_unqual_exc.value.code == "mount_unqualified"
    assert not store.layout.submissions_dir.exists() or list(store.layout.submissions_dir.iterdir()) == []

    # Single-host simulation with ALL checks=True MUST still be rejected (isolates mode from failed checks).
    with pytest.raises(kernel.ValidationError):
        MountQualificationRecord(
            qualified=True,
            qualification_mode="single_host_simulation",
            class_a_qualified=True,
            canonical_shared_root=os.fspath(root),
            qualified_at=_T0_STR,
            endpoints=("host-a", "host-b"),
            report_digest=_digest("sim-forge-qualified"),
            checks=tuple((name, True) for name in sorted(REQUIRED_CLASS_A_CHECKS)),
        )
    sim_all_pass = MountQualificationRecord(
        qualified=False,
        qualification_mode="single_host_simulation",
        class_a_qualified=False,
        canonical_shared_root=os.fspath(root),
        qualified_at=_T0_STR,
        endpoints=("host-a", "host-b"),
        report_digest=_digest("sim-all-pass"),
        checks=tuple((name, True) for name in sorted(REQUIRED_CLASS_A_CHECKS)),
    )
    store.write_mount_qualification(sim_all_pass, actor=cli)
    with pytest.raises(kernel.FailClosedError) as sim_cert_exc:
        store.validate_project_contract(check_multiwriter_qualification=True)
    assert sim_cert_exc.value.code == "mount_unqualified"
    with pytest.raises(kernel.FailClosedError) as sim_prep_exc:
        store.prepare_submission(unqual_sub_req, actor=cli, updated_at=_T0)
    assert sim_prep_exc.value.code == "mount_unqualified"

    # Valid Class A cert written under PROJECT_CONFIG(69) unblocks multiwriter operations.
    spy.events.clear()
    store.write_mount_qualification(_class_a_cert(root, mode="two_endpoint", passed=True), actor=cli)
    assert (69, "exclusive") in [(r, m) for r, m, _ in spy.events]
    assert store.validate_project_contract(check_multiwriter_qualification=True).format == 7
    prep_ok = store.prepare_submission(unqual_sub_req, actor=cli, updated_at=_T0)
    cont_ok = store.continue_submission(
        prep_ok.operation_id,
        kernel.ExpectedRevision(prep_ok.prepared_rev),
        actor=cli,
        updated_at=_T0,
    )
    assert cont_ok.task_ids == (_tid(701),)
    prepared = store.prepare_submission(
        SubmissionRequest(
            items=(
                SubmissionItemInput(
                    command=("echo", "ok"),
                    working_directory="/work",
                    task_id=_tid(702),
                    placement=kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_MACHINE_A,)),
                ),
            )
        ),
        actor=cli,
        updated_at=_T0,
    )
    assert prepared.prepared_rev == kernel.Revision(1)

    # AA-03: symlinked leaf and intermediate shared_root rejected by initialize_project & register_machine.
    real_dir = tmp_path / "real-a7"
    real_dir.mkdir()
    leaf_link = tmp_path / "leaf-link-a7"
    leaf_link.symlink_to(real_dir)
    mid_link = tmp_path / "mid-link-a7"
    mid_link.symlink_to(real_dir)
    nested_under_link = mid_link / "proj"

    for bad_root in (leaf_link, nested_under_link):
        bad_store = ProjectStore(bad_root, storage=storage.DurableStore(), require_class_a_for_multiwriter=False)
        with pytest.raises(storage.SymlinkRejectedError):
            bad_store.initialize_project(actor=cli, updated_at=_T0)
        with pytest.raises(storage.SymlinkRejectedError):
            store.register_machine(
                RegisterMachineRequest(
                    machine_name=_MACHINE_A,
                    runtime_id=_RUNTIME_A,
                    shared_root=bad_root,
                    host_id=_HOST_A,
                    registration_generation=_REG_GEN_A,
                    now_utc=_T0,
                ),
                actor=_actor(kernel.PrincipalKind.LIVE_AGENT),
            )

    identity = store.reader.read_project_identity()
    assert identity.canonical_shared_root == os.path.realpath(root)
    reg = store.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE_A,
            runtime_id=_RUNTIME_A,
            shared_root=root,
            host_id=_HOST_A,
            registration_generation=_REG_GEN_A,
            now_utc=_T0,
        ),
        actor=_actor(kernel.PrincipalKind.LIVE_AGENT),
    )
    assert reg.canonical_shared_root == os.path.realpath(root)


# ---------------------------------------------------------------------------
# B1: 64+ tx_decisions Cold Archive Overflow & Anti-Forge
# ---------------------------------------------------------------------------


def test_b1_tx_decisions_cold_archive_overflow_and_no_forge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _root, durable, store, _sink, _spy = _new_store(tmp_path)
    task_id = _tid(801)
    _submit_tasks(store, (task_id,))
    agent = _actor(kernel.PrincipalKind.LIVE_AGENT)
    tasks = store._task_store
    layout = store.layout
    decisions_dir = layout.task_decisions_dir(task_id)

    all_kinds = (
        kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
        kernel.TxSubjectKind.COMMIT_CLAIM,
        kernel.TxSubjectKind.AUTHORIZE_LAUNCH,
        kernel.TxSubjectKind.TERMINATION_SIGNAL,
        kernel.TxSubjectKind.TERMINAL_ATTEMPT,
        kernel.TxSubjectKind.HISTORICAL_TERMINAL,
    )
    recorded: list[tuple[kernel.TxId, kernel.TxSubjectKind]] = []
    # Push 66 W+E decisions spanning all 6 TxSubjectKinds (with fat summaries > 4 KiB byte cap).
    for idx in range(66):
        tx_id = kernel.TxId(f"b1-tx-{idx:04d}")
        kind = all_kinds[idx % len(all_kinds)]
        summary = {"blob": "s" * 240} if idx >= 56 else {"idx": idx, "kind": kind.value}
        head, _ = _append_task_decision(store, task_id, tx_id=tx_id, subject_kind=kind, summary=summary, offset_s=idx)
        recorded.append((tx_id, kind))

    # Exercise ALL 3 cold-spill crash points while hot table is full and next append triggers eviction:
    # (a) crash during cold-file creation
    head_before_a = store.reader.read_task(task_id, ensure_durable=True)
    assert head_before_a is not None
    orig_write_imm = tasks._write_immutable_json_idempotent

    def _boom_cold_write(path: Path, payload: Any, **kwargs: Any) -> Any:
        if path.parent == decisions_dir:
            raise OSError(errno.ENOSPC, "simulated cold file write crash")
        return orig_write_imm(path, payload, **kwargs)

    monkeypatch.setattr(tasks, "_write_immutable_json_idempotent", _boom_cold_write)
    with pytest.raises(OSError, match="cold file write crash"):
        _append_task_decision(store, task_id, tx_id=kernel.TxId("b1-crash-a"), offset_s=70)
    monkeypatch.setattr(tasks, "_write_immutable_json_idempotent", orig_write_imm)
    after_a = store.reader.read_task(task_id, ensure_durable=True)
    assert after_a is not None and after_a.rev == head_before_a.rev
    assert after_a.tx_decisions.hot == head_before_a.tx_decisions.hot
    assert after_a.tx_decisions.cold_count == head_before_a.tx_decisions.cold_count
    head, _ = _append_task_decision(store, task_id, tx_id=kernel.TxId("b1-crash-a"), offset_s=71)
    recorded.append((kernel.TxId("b1-crash-a"), kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION))

    # (b) crash during decisions/ directory fsync
    head_before_b = head
    orig_fsync_dir = durable.fsync_directory

    def _boom_decisions_fsync(path: Path, **kwargs: Any) -> None:
        if path == decisions_dir:
            raise OSError(errno.EIO, "simulated decisions dir fsync crash")
        orig_fsync_dir(path, **kwargs)

    monkeypatch.setattr(durable, "fsync_directory", _boom_decisions_fsync)
    with pytest.raises(OSError, match="decisions dir fsync crash"):
        _append_task_decision(store, task_id, tx_id=kernel.TxId("b1-crash-b"), offset_s=72)
    monkeypatch.setattr(durable, "fsync_directory", orig_fsync_dir)
    after_b = store.reader.read_task(task_id, ensure_durable=True)
    assert after_b is not None and after_b.rev == head_before_b.rev
    assert after_b.tx_decisions.cold_count == head_before_b.tx_decisions.cold_count
    head, _ = _append_task_decision(store, task_id, tx_id=kernel.TxId("b1-crash-b"), offset_s=73)
    recorded.append((kernel.TxId("b1-crash-b"), kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION))

    # (c) crash AFTER cold file + index page + fsync(decisions/) completed, BEFORE hot-table shrink CAS!
    # Snapshot pre-crash directory state, winning cold_index_root, and exact evicted tx_id(s).
    head_before_c = head
    tx_c = kernel.TxId("b1-crash-c")
    summary_c = {"pad": "p" * 240}
    planned_c, _ = tasks.prepare_overflows(
        head_before_c,
        tx_id=tx_c,
        add_decisions=(
            TxDecisionRecord(
                tx_id=tx_c,
                subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                op_kind="op_task_workload_mutation",
                outcome="committed",
                commit_nonce="a" * 32,
                input_digest=_digest(tx_c.value),
                rev=head_before_c.rev.value + 1,  # type: ignore[union-attr]
                summary=summary_c,
            ),
        ),
        updated_at=_ts(74),
        actor=TaskActor.from_verified(agent),
    )
    evicted_ids_c = sorted(set(head_before_c.tx_decisions.hot) - set(planned_c.tx_decisions.hot))
    assert evicted_ids_c, "tx_c append must evict at least one hot decision into cold storage"
    expected_evicted_tx = kernel.TxId(evicted_ids_c[0])
    before_files_c = {p.name for p in decisions_dir.iterdir()}
    before_index_files_c = {p.name for p in decisions_dir.glob("idx.*.json")}
    before_cold_root_c = head_before_c.tx_decisions.cold_index_root
    expected_evicted_record = head_before_c.tx_decisions.hot[expected_evicted_tx.value]

    orig_cell_fn = tasks.cell
    task_cell_obj = orig_cell_fn(task_id)
    orig_cas_pub = task_cell_obj.cas_publish

    def _boom_before_shrink(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("simulated crash before hot shrink")

    monkeypatch.setattr(task_cell_obj, "cas_publish", _boom_before_shrink)
    monkeypatch.setattr(tasks, "cell", lambda tid: task_cell_obj if tid == task_id else orig_cell_fn(tid))
    with pytest.raises(RuntimeError, match="crash before hot shrink"):
        _append_task_decision(store, task_id, tx_id=tx_c, summary=summary_c, offset_s=74)
    monkeypatch.setattr(task_cell_obj, "cas_publish", orig_cas_pub)
    monkeypatch.setattr(tasks, "cell", orig_cell_fn)

    after_files_c = {p.name for p in decisions_dir.iterdir()}
    after_index_files_c = {p.name for p in decisions_dir.glob("idx.*.json")}
    assert len(after_files_c) > len(before_files_c)
    assert after_index_files_c - before_index_files_c, "pre-shrink crash must leave unreferenced new cold index page"
    assert layout.task_decision_file(task_id, expected_evicted_tx).is_file()

    after_c = store.reader.read_task(task_id, ensure_durable=True)
    assert after_c is not None and after_c.rev == head_before_c.rev
    assert after_c.tx_decisions.cold_count == head_before_c.tx_decisions.cold_count
    assert after_c.tx_decisions.cold_index_root == before_cold_root_c
    assert expected_evicted_tx.value in after_c.tx_decisions.hot
    assert store.reader.read_task_decision(task_id, tx_c, ensure_durable=True) is None

    # Replay cleanly and confirm expected_evicted_tx is now indexed in cold and retrievable.
    head, _ = _append_task_decision(store, task_id, tx_id=tx_c, summary=summary_c, offset_s=75)
    recorded.append((tx_c, kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION))
    assert expected_evicted_tx.value not in head.tx_decisions.hot
    assert head.tx_decisions.cold_index_root != before_cold_root_c
    assert store.reader.read_task_decision(task_id, expected_evicted_tx, ensure_durable=True) == expected_evicted_record

    assert len(recorded) >= 65
    assert len(head.tx_decisions.hot) <= TASK_HOT_DECISIONS_MAX_ITEMS
    assert (
        storage.encoded_json_size({k: v.to_hot_dict() for k, v in head.tx_decisions.hot.items()})
        <= TASK_HOT_DECISIONS_MAX_BYTES
    )
    assert head.tx_decisions.cold_count >= 35
    assert (store.layout.task_dir(task_id) / f"v{head.rev.value:010d}.json").stat().st_size <= TASK_MAX_BYTES  # type: ignore[union-attr]

    # Orphan unindexed cold decision file has zero authority.
    orphan_tx = kernel.TxId("b1-orphan-cold")
    durable.create_if_absent_json(
        layout.task_decision_file(task_id, orphan_tx),
        TxDecisionRecord(
            tx_id=orphan_tx,
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            op_kind="orphan",
            outcome="committed",
            commit_nonce="f" * 32,
            input_digest=_digest("orphan"),
            rev=999,
        ).to_cold_dict(),
        max_bytes=4096,
    )
    assert store.reader.read_task_decision(task_id, orphan_tx, ensure_durable=True) is None

    # Verify early-cold, mid-cold, late-cold, and hot decisions accurately + anti-forge.
    cold_entries = [(tx, k) for tx, k in recorded if tx.value not in head.tx_decisions.hot]
    hot_entries = [(tx, k) for tx, k in recorded if tx.value in head.tx_decisions.hot]
    assert len(cold_entries) >= 35 and len(hot_entries) >= 1
    samples = [
        cold_entries[0],
        cold_entries[len(cold_entries) // 2],
        cold_entries[-1],
        hot_entries[-1],
    ]
    for target_tx, expected_kind in samples:
        if (target_tx, expected_kind) in cold_entries:
            assert layout.task_decision_file(task_id, target_tx).is_file()
        rec = store.reader.read_task_decision(task_id, target_tx, ensure_durable=True)
        assert rec is not None and rec.outcome == "committed" and rec.subject_kind is expected_kind
        res = store.resolve_or_seal_tx(
            ReconcileTxRequest(
                task_id=task_id,
                tx_id=target_tx,
                subject_kind=expected_kind,
                mode="execution_reconcile",
            ),
            actor=agent,
            updated_at=_T0,
        )
        assert res.decision is kernel.TxDecisionStatus.COMMITTED
        assert res.effect_status is kernel.EffectStatus.COMMITTED
        with pytest.raises(kernel.ConflictError) as exc_info:
            _append_task_decision(store, task_id, tx_id=target_tx, subject_kind=expected_kind, offset_s=100)
        assert exc_info.value.code == "tx_decision_already_exists"


# ---------------------------------------------------------------------------
# B2: Dual-Mode resolve_or_seal_tx & machine.route_resolution()
# ---------------------------------------------------------------------------


def test_b2_dual_mode_resolve_or_seal_and_machine_route_resolution(tmp_path: Path) -> None:
    root, _durable, store, _sink, spy = _new_store(tmp_path, spy_locks=True)
    assert spy is not None
    project_id = store.reader.read_project_identity().project_id
    task_id = _tid(901)
    _submit_tasks(store, (task_id,))
    agent = _actor(kernel.PrincipalKind.LIVE_AGENT)
    cli = _actor(kernel.PrincipalKind.CLI)
    runner = _actor(kernel.PrincipalKind.RUNNER)
    acq_id = kernel.AcquisitionId("acq-b2-1")
    attempt_id = kernel.AttemptId(task_id, 1)

    routing_cases = (
        (kernel.TxSubjectKind.COMMIT_CLAIM, None, ReleaseClaimOfferAction),
        (kernel.TxSubjectKind.AUTHORIZE_LAUNCH, attempt_id, CloseExistingClaimAction),
        (kernel.TxSubjectKind.TERMINATION_SIGNAL, attempt_id, RetainProcessAndEvidenceAction),
        (kernel.TxSubjectKind.TERMINAL_ATTEMPT, attempt_id, RetainProcessAndEvidenceAction),
    )
    for subject_kind, att_id, expected_action in routing_cases:
        tx_id = kernel.TxId(f"b2-seal-{subject_kind.value}")
        res = store.resolve_or_seal_tx(
            ReconcileTxRequest(
                task_id=task_id,
                tx_id=tx_id,
                subject_kind=subject_kind,
                mode="execution_reconcile",
                attempt_id=att_id,
                acquisition_id=acq_id,
            ),
            actor=agent,
            updated_at=_T0,
        )
        assert res.decision is kernel.TxDecisionStatus.SEALED_REJECTED
        assert res.effect_status is kernel.EffectStatus.PROVEN_NO_EFFECT
        action = route_resolution(
            _make_responsibility(project_id, root, task_id, tx_id, acquisition_id=acq_id, attempt_id=att_id),
            _to_scoped(res),
        )
        assert isinstance(action, expected_action)

    # mode="scope_fence_seal" requires ADVANCE_OBLIGATION only (denies RUNNER, allows CLI, zero 80/81 locks).
    with pytest.raises(kernel.CapabilityDeniedError):
        store.resolve_or_seal_tx(
            ReconcileTxRequest(
                task_id=task_id,
                tx_id=kernel.TxId("b2-deny-runner"),
                subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                mode="scope_fence_seal",
            ),
            actor=runner,
        )

    spy.events.clear()
    scope_res = store.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=task_id,
            tx_id=kernel.TxId("b2-scope-seal"),
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            mode="scope_fence_seal",
        ),
        actor=cli,
        updated_at=_T0,
    )
    assert scope_res.decision is kernel.TxDecisionStatus.SEALED_REJECTED
    assert all(rank not in (80, 81) for rank, _, _ in spy.events)
    assert isinstance(
        route_resolution(
            _make_responsibility(project_id, root, task_id, kernel.TxId("b2-scope-seal"), acquisition_id=acq_id),
            _to_scoped(scope_res),
        ),
        HoldAndReconcileAction,
    )


# ---------------------------------------------------------------------------
# B3: 4-State ConsumeLaunch vs Supersede / CloseUnconsumedLaunch & Soft Cancel
# ---------------------------------------------------------------------------


def test_b3_consume_launch_4_states_supersede_close_and_non_terminating_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert len(dataclasses.fields(kernel.LaunchClaimant)) == 13
    assert "host_id" in {f.name for f in dataclasses.fields(kernel.LaunchClaimant)}
    assert {s.value for s in kernel.ConsumeLaunchStatus} == {
        "first_granted",
        "already_consumed",
        "revoked",
        "unknown",
    }

    _root, _durable, store, _sink, _spy = _new_store(tmp_path)
    agent = _actor(kernel.PrincipalKind.LIVE_AGENT)
    cli = _actor(kernel.PrincipalKind.CLI)
    runner = _actor(kernel.PrincipalKind.RUNNER)

    # Task 1: soft cancel (terminate_running=False) does NOT revoke ConsumeLaunch;
    # validate EVERY claim-binding identity field on LaunchClaimant before consumption;
    # then FIRST_GRANTED -> ALREADY_CONSUMED (with different second runner identity).
    t1 = _tid(1001)
    _submit_tasks(store, (t1,))
    attempt_1, tok_1, _acq_1, lch_1, claimant_1 = _claim_auth_consume(store, t1, do_consume=False)
    store.cancel_task(t1, terminate_running=False, actor=cli, updated_at=_T0 + timedelta(seconds=2))

    identity_mutations = (
        ("project_id", kernel.ProjectId("other-proj"), "project_id_mismatch"),
        ("host_id", kernel.HostId("host-wrong-b3"), "host_id_mismatch"),
        ("runtime_id", kernel.RuntimeId("e" * 64), "runtime_id_mismatch"),
        ("binding_gen", kernel.Incarnation("f" * 32), "binding_gen_mismatch"),
        ("launch_id", kernel.LaunchId("lch-wrong-b3"), "launch_id_mismatch"),
    )
    for field_name, bad_value, expected_reason in identity_mutations:
        bad_claimant = dataclasses.replace(claimant_1, **{field_name: bad_value})
        rev_out = store.consume_launch(bad_claimant, actor=runner)
        assert rev_out.status is kernel.ConsumeLaunchStatus.REVOKED, (field_name, rev_out)
        assert rev_out.revocation_proof is not None
        assert rev_out.revocation_proof["reason"] == expected_reason, (field_name, rev_out.revocation_proof)

    first = store.consume_launch(claimant_1, actor=runner, updated_at=_T0 + timedelta(seconds=3))
    assert first.status is kernel.ConsumeLaunchStatus.FIRST_GRANTED

    racer_claimant = dataclasses.replace(
        claimant_1,
        runner_nonce=kernel.Nonce(secrets.token_hex(16)),
        wrapper_pid=54321,
        wrapper_start_ticks=87654,
        boot_id=kernel.BootId("22222222-3333-4444-5555-666666666666"),
        pid_ns=4026539999,
    )
    replay = store.consume_launch(racer_claimant, actor=runner, updated_at=_T0 + timedelta(seconds=4))
    assert replay.status is kernel.ConsumeLaunchStatus.ALREADY_CONSUMED
    assert replay.winner_claimant == claimant_1

    # Injected CellReadIndeterminate -> UNKNOWN.
    orig_read = storage.VersionedCasCell.read_latest
    monkeypatch.setattr(
        storage.VersionedCasCell,
        "read_latest",
        lambda self, *, ensure_durable=False: (
            storage.CellReadIndeterminate("injected_b3")
            if self.cell_dir == store.layout.task_dir(t1)
            else orig_read(self, ensure_durable=ensure_durable)
        ),
    )
    assert store.consume_launch(claimant_1, actor=runner).status is kernel.ConsumeLaunchStatus.UNKNOWN
    monkeypatch.setattr(storage.VersionedCasCell, "read_latest", orig_read)
    assert attempt_1.task_id == t1 and tok_1.value >= 1 and lch_1.value

    # Task 2: supersede_active_attempt when launch_consumed=False -> launch_was_unconsumed=True + ReleaseDue + REVOKED.
    t2 = _tid(1002)
    _submit_tasks(store, (t2,), create_group=False, offset_s=5)
    att_2, tok_2, _acq_2, _lch_2, claimant_2 = _claim_auth_consume(store, t2, do_consume=False, offset_s=6)
    sup = store.supersede_active_attempt(
        SupersedeRequest(
            task_id=t2,
            expected_attempt_id=att_2,
            expected_fencing_token=tok_2,
            tx_id=kernel.TxId("b3-sup-unconsumed"),
            updated_at=_ts(10),
        ),
        actor=cli,
    )
    assert sup.status == "superseded"
    assert sup.launch_was_unconsumed is True
    assert sup.release_due is not None
    assert store.consume_launch(claimant_2, actor=runner).status is kernel.ConsumeLaunchStatus.REVOKED

    # Task 3: close_unconsumed_launch wins first -> ReleaseDue + later consume_launch returns REVOKED.
    t3 = _tid(1003)
    _submit_tasks(store, (t3,), create_group=False, offset_s=12)
    att_3, tok_3, acq_3, lch_3, claimant_3 = _claim_auth_consume(store, t3, do_consume=False, offset_s=13)
    cl_win = store.close_unconsumed_launch(
        CloseUnconsumedLaunchRequest(
            task_id=t3,
            tx_id=kernel.TxId("b3-close-first"),
            attempt_id=att_3,
            fencing_token=tok_3,
            machine_name=_MACHINE_A,
            acquisition_id=acq_3,
            launch_id=lch_3,
            reason="runner_dead_before_consume",
            updated_at=_T0 + timedelta(seconds=16),
        ),
        actor=agent,
    )
    assert cl_win.status == "closed_unconsumed" and cl_win.release_due is not None
    assert store.consume_launch(claimant_3, actor=runner).status is kernel.ConsumeLaunchStatus.REVOKED

    # Task 4: consume_launch wins first -> close_unconsumed_launch returns already_consumed, zero ReleaseDue.
    t4 = _tid(1004)
    _submit_tasks(store, (t4,), create_group=False, offset_s=18)
    att_4, tok_4, acq_4, lch_4, claimant_4 = _claim_auth_consume(store, t4, do_consume=True, offset_s=19)
    cl_lose = store.close_unconsumed_launch(
        CloseUnconsumedLaunchRequest(
            task_id=t4,
            tx_id=kernel.TxId("b3-close-late"),
            attempt_id=att_4,
            fencing_token=tok_4,
            machine_name=_MACHINE_A,
            acquisition_id=acq_4,
            launch_id=lch_4,
            reason="race_lost",
            updated_at=_T0 + timedelta(seconds=23),
        ),
        actor=agent,
    )
    assert cl_lose.status == "already_consumed"
    assert cl_lose.winner_claimant == claimant_4
    assert cl_lose.release_due is None

    # Task 5: REAL concurrent threaded race between close_unconsumed_launch and consume_launch.
    t5 = _tid(1005)
    _submit_tasks(store, (t5,), create_group=False, offset_s=24)
    att_5, tok_5, acq_5, lch_5, claimant_5 = _claim_auth_consume(store, t5, do_consume=False, offset_s=25)
    barrier = threading.Barrier(2)
    race_results: dict[str, str] = {}

    def _run_close() -> None:
        local = ProjectStore(
            store.layout.shared_root,
            storage=storage.DurableStore(),
            require_class_a_for_multiwriter=False,
            now_fn=lambda: _T0,
        )
        barrier.wait()
        out = local.close_unconsumed_launch(
            CloseUnconsumedLaunchRequest(
                task_id=t5,
                tx_id=kernel.TxId("b3-thr-close"),
                attempt_id=att_5,
                fencing_token=tok_5,
                machine_name=_MACHINE_A,
                acquisition_id=acq_5,
                launch_id=lch_5,
                reason="concurrent_race",
                updated_at=_T0 + timedelta(seconds=27),
            ),
            actor=agent,
        )
        race_results["close"] = out.status

    def _run_consume() -> None:
        local = ProjectStore(
            store.layout.shared_root,
            storage=storage.DurableStore(),
            require_class_a_for_multiwriter=False,
            now_fn=lambda: _T0,
        )
        barrier.wait()
        out = local.consume_launch(claimant_5, actor=runner, updated_at=_T0 + timedelta(seconds=27))
        race_results["consume"] = out.status.value

    thr_c = threading.Thread(target=_run_close)
    thr_g = threading.Thread(target=_run_consume)
    thr_c.start()
    thr_g.start()
    thr_c.join(timeout=10)
    thr_g.join(timeout=10)
    assert (race_results["close"], race_results["consume"]) in {
        ("closed_unconsumed", "revoked"),
        ("already_consumed", "first_granted"),
    }, race_results


# ---------------------------------------------------------------------------
# B4: 105 Consecutive Supersessions + Historical A_1 Settlement
# ---------------------------------------------------------------------------


def test_b4_105_consecutive_supersessions_and_historical_a1_settlement(tmp_path: Path) -> None:
    _root, _durable, store, sink, _spy = _new_store(tmp_path)
    cli = _actor(kernel.PrincipalKind.CLI)
    agent = _actor(kernel.PrincipalKind.LIVE_AGENT)
    tid = _tid(1101)
    _submit_tasks(store, (tid,))
    _claim_auth_consume(store, tid, do_consume=True)

    for attempt_no in range(1, 106):
        head = store.reader.read_task(tid, ensure_durable=True)
        assert head is not None and head.active_claim is not None
        sup = store.supersede_active_attempt(
            SupersedeRequest(
                task_id=tid,
                expected_attempt_id=head.active_claim.attempt_id,
                expected_fencing_token=head.active_claim.fencing_token,
                tx_id=kernel.TxId(f"b4-sup-{attempt_no:04d}"),
                updated_at=_ts(attempt_no),
            ),
            actor=cli,
        )
        assert sup.status == "superseded"
        assert sup.launch_was_unconsumed is False
        assert sup.release_due is None
        _attach_consumed_attempt(store, tid, attempt_no + 1, offset_s=attempt_no)

    detached_pages = list(store.layout.task_detached_dir(tid).glob("p*.json"))
    assert len(detached_pages) >= 4
    head_before = store.reader.read_task(tid, ensure_durable=True)
    assert head_before is not None and head_before.rev is not None
    assert (store.layout.task_dir(tid) / f"v{head_before.rev.value:010d}.json").stat().st_size <= TASK_MAX_BYTES
    assert head_before.active_claim is not None and head_before.active_claim.attempt_id == kernel.AttemptId(tid, 106)
    assert len(store._task_store.iter_detached_live_attempts(tid, ensure_durable=True)) == 105

    sink.events.clear()
    hist_tx = kernel.TxId("b4-hist-settle-a1")
    hist_out = store.commit_historical_terminal(
        CommitHistoricalTerminalRequest(
            task_id=tid,
            attempt_id=kernel.AttemptId(tid, 1),
            fencing_token=kernel.FencingToken(1),
            terminal_phase="failed",
            tx_id=hist_tx,
            completed_at=_ts(500),
            exit_code=137,
            reason="late_exit_a1",
        ),
        actor=agent,
    )
    assert hist_out.status == "committed"
    expected_final = f"attempts/{tid.value}/1.final.{_tx_hash(hist_tx.value)}.json"
    assert hist_out.final_archive_ref == expected_final
    assert (store.layout.shared_root / expected_final).is_file()

    remaining = store._task_store.iter_detached_live_attempts(tid, ensure_durable=True)
    assert len(remaining) == 104
    assert all(entry.attempt_id != kernel.AttemptId(tid, 1) for entry in remaining)
    head_after = store.reader.read_task(tid, ensure_durable=True)
    assert head_after is not None
    assert head_after.active_claim == head_before.active_claim
    assert head_after.current_attempt == head_before.current_attempt
    assert head_after.phase == head_before.phase
    assert len(sink.events) == 1
    assert isinstance(sink.events[0], TaskUpsertedEvent)
    assert sink.events[0].entered_terminal is False


# ---------------------------------------------------------------------------
# B5: ReleaseDue Winning-Ref Authority, Missing/Corrupt Fail-Closed & ACK
# ---------------------------------------------------------------------------


def test_b5_release_due_winning_ref_corrupt_missing_fail_closed_and_ack_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _root, _durable, store, _sink, _spy = _new_store(tmp_path)
    agent = _actor(kernel.PrincipalKind.LIVE_AGENT)
    tid = _tid(1201)
    _submit_tasks(store, (tid,))
    tasks = store._task_store
    tx_engine = store._services().project_tx
    releases_dir = store.layout.task_releases_dir(tid)

    cur = store.reader.read_task(tid, ensure_durable=True)
    assert cur is not None and cur.rev is not None
    releases = tuple(_make_release(tid, idx) for idx in range(1, 10))
    orphan_rel = _make_release(tid, 999)

    # Place orphan_rel FIRST so eviction puts it into an actual cold releases/p*.json file on disk.
    loser_tx = kernel.TxId("b5-loser-rel")
    loser_head, loser_pre = tasks.prepare_overflows(
        cur,
        tx_id=loser_tx,
        add_releases=(orphan_rel, *releases),
    )
    assert loser_head.pending_releases.pending_releases_root is not None
    assert all(item.effect_id != "rel-0999" for item in loser_head.pending_releases.hot)

    # Build competing winner referencing ONLY rel-0001..rel-0009, and commit it right before loser links!
    winner_tx = kernel.TxId("b5-win-rel")
    bounded, win_pre = tasks.prepare_overflows(
        cur,
        tx_id=winner_tx,
        add_releases=releases,
    )
    racer_cell = storage.VersionedCasCell(
        store.layout.task_dir(tid),
        storage.StagingArea(store.layout.tmp_dir, "g1-b5", "racer"),
        max_bytes=TASK_MAX_BYTES,
    )
    task_cell_obj = tasks.cell(tid)
    orig_cas_pub = task_cell_obj.cas_publish
    raced = [False]

    def _raced_cas_publish(*args: Any, **kwargs: Any) -> Any:
        def _win_before_link(step: str) -> None:
            if step == "before_link" and not raced[0]:
                raced[0] = True
                win_pre()
                win_out = racer_cell.cas_publish(
                    cur.rev.value,
                    bounded.to_payload(),
                    tx_id=winner_tx.value,
                    commit_nonce=secrets.token_hex(16),
                    causal_chain_verifier=tasks.build_causal_chain_verifier(tid),
                )
                assert isinstance(win_out, storage.Won)

        kwargs["io_step_observer"] = _win_before_link
        return orig_cas_pub(*args, **kwargs)

    monkeypatch.setattr(task_cell_obj, "cas_publish", _raced_cas_publish)
    monkeypatch.setattr(tasks, "cell", lambda target: task_cell_obj if target == tid else orig_cas_pub)
    res = tasks.publish_task_via_tx(
        tx_engine,
        tid,
        expected_rev=kernel.ExpectedRevision(cur.rev),
        tx_id=loser_tx,
        build_update=lambda _c: (loser_head, loser_pre, ()),
        actor=agent,
        updated_at=_ts(5),
    )
    monkeypatch.setattr(task_cell_obj, "cas_publish", orig_cas_pub)
    monkeypatch.delattr(tasks, "cell") if "cell" in tasks.__dict__ else None
    assert raced[0] is True
    assert res.outcome == "lost"

    # Confirm the losing CAS ACTUALLY left an orphan cold release page containing rel-0999 on disk!
    winning_head = store.reader.read_task(tid, ensure_durable=True)
    assert winning_head is not None
    rel_root = winning_head.pending_releases.pending_releases_root
    assert rel_root is not None
    winning_page_name = Path(rel_root.page_ref).name
    orphan_pages = [p for p in releases_dir.glob("p*.json") if p.name != winning_page_name]
    assert orphan_pages, "losing CAS must leave a real orphan cold releases/p*.json file on disk"
    assert any("rel-0999" in p.read_text(encoding="utf-8") for p in orphan_pages)

    # Orphan cold release page has ZERO authority.
    assert store.reader.read_release_due(tid, "rel-0999", ensure_durable=True) is None
    assert all(r.effect_id != "rel-0999" for r in tasks.iter_pending_releases(tid, ensure_durable=True))
    assert store.ack_release_due(tid, "rel-0999", actor=agent, tx_id=kernel.TxId("b5-ack-orphan")).status == "not_found"
    assert store.reader.read_release_due(tid, "rel-0001", ensure_durable=True) == releases[0]

    # Corrupt / delete winning-referenced cold release page -> fail closed (DURABILITY_UNKNOWN).
    page_path = store.layout.task_dir(tid) / rel_root.page_ref
    saved_bytes = page_path.read_bytes()
    page_path.write_bytes(b"{corrupt")
    with pytest.raises(kernel.FailClosedError) as corrupt_exc:
        store.reader.read_release_due(tid, "rel-0001", ensure_durable=True)
    assert corrupt_exc.value.reason == ProjectReasonCode.DURABILITY_UNKNOWN.to_reason_ref()

    page_path.unlink()
    with pytest.raises(kernel.FailClosedError) as missing_exc:
        store.reader.read_release_due(tid, "rel-0001", ensure_durable=True)
    assert missing_exc.value.reason == ProjectReasonCode.DURABILITY_UNKNOWN.to_reason_ref()

    # Restore and verify idempotent ack_release_due + not_found for unknown effect_id.
    page_path.write_bytes(saved_bytes)
    acked = store.ack_release_due(tid, "rel-0001", actor=agent, tx_id=kernel.TxId("b5-ack-1"))
    assert acked.status == "acked"
    assert store.reader.read_release_due(tid, "rel-0001", ensure_durable=True) is None
    replayed = store.ack_release_due(tid, "rel-0001", actor=agent, tx_id=kernel.TxId("b5-ack-2"))
    assert replayed.status == "already_acked"
    missing = store.ack_release_due(tid, "rel-unknown", actor=agent, tx_id=kernel.TxId("b5-ack-missing"))
    assert missing.status == "not_found"


# ---------------------------------------------------------------------------
# B6: Tombstone-First Cleanup, AD-02 Strong Ack & Late TASK_CLEANED
# ---------------------------------------------------------------------------


def test_b6_tombstone_first_cleanup_ad02_strong_ack_and_task_cleaned(tmp_path: Path) -> None:
    _root, _durable, store, _sink, _spy = _new_store(tmp_path, register_a=True, register_b=True)
    cli = _actor(kernel.PrincipalKind.CLI)
    agent_a = _actor(kernel.PrincipalKind.LIVE_AGENT, machine=_MACHINE_A)
    agent_b = _actor(
        kernel.PrincipalKind.LIVE_AGENT,
        machine=_MACHINE_B,
        runtime_id=_RUNTIME_B,
        registration_generation=_REG_GEN_B,
    )

    # Retire gpu-02 (after finite TTL lease expiry) so it is auto-exempted during cleanup preparation.
    store.validate_and_renew_registration(
        RegistrationRenewRequest(
            machine_name=_MACHINE_B,
            runtime_id=_RUNTIME_B,
            registration_generation=_REG_GEN_B,
            lease_ttl_seconds=10.0,
            now_utc=_T0,
        ),
        actor=cli,
    )
    ret_clock = _clock(_T0 + timedelta(days=1))
    store.retire_machine(
        RetireMachineRequest(
            machine_name=_MACHINE_B,
            expected_generation=_REG_GEN_B,
            reason="decommissioned",
            now_utc=_T0 + timedelta(days=1),
            now_monotonic=ret_clock.monotonic_observed_at,
        ),
        reclaimer_clock=ret_clock,
        actor=cli,
    )

    tid = _tid(1301)
    _submit_tasks(store, (tid,))
    attempt_id, token, _acq, _lch, claimant = _claim_auth_consume(store, tid, do_consume=True)
    proc_id = kernel.ProcessIdentity(
        host_id=_HOST_A,
        boot_id=_BOOT,
        pid_ns=claimant.pid_ns,
        wrapper_pid=claimant.wrapper_pid,
        wrapper_start_ticks=claimant.wrapper_start_ticks,
        process_group_id=claimant.wrapper_pid + 1,
        process_group_start_ticks=claimant.wrapper_start_ticks + 1,
    )
    store.sync_running_attempt(
        SyncRunningRequest(
            task_id=tid,
            attempt_id=attempt_id,
            fencing_token=token,
            process_identity=proc_id,
            launch_claimant=claimant,
            running_at=_T0 + timedelta(seconds=3),
        ),
        actor=agent_a,
    )
    store.commit_terminal(
        CommitTerminalRequest(
            task_id=tid,
            attempt_id=attempt_id,
            fencing_token=token,
            terminal_phase="succeeded",
            completed_at=_T0 + timedelta(seconds=4),
            exit_code=0,
            process_identity=proc_id,
        ),
        actor=agent_a,
    )

    prep = store.prepare_task_cleanup(
        CleanupPrepareRequest(
            task_id=tid,
            participating_machines=(_MACHINE_A, _MACHINE_B),
            expected_attempt_ids_by_machine={_MACHINE_A.value: frozenset({attempt_id})},
            due_at=_T0 + timedelta(seconds=5),
        ),
        actor=cli,
    )
    assert prep.required_machines == (_MACHINE_A, _MACHINE_B)
    assert prep.acknowledgements[_MACHINE_B.value]["waived"] is True
    assert prep.acknowledgements[_MACHINE_B.value]["waived_reason"] == "machine_retired"

    # Reject "none_present" both at request construction and bypassed into record_cleanup_ack.
    with pytest.raises(kernel.ValidationError, match="proof_kind"):
        CleanupAckRequest(
            obligation_id=prep.obligation_id,
            task_id=tid,
            machine_name=_MACHINE_A,
            proof_kind="none_present",  # type: ignore[arg-type]
            receipt_id="rcpt-bad",
            receipt_digest=_digest("bad"),
            verified_attempt_ids=frozenset({attempt_id}),
            acknowledged_at=_ts(6),
        )
    bypass = CleanupAckRequest(
        obligation_id=prep.obligation_id,
        task_id=tid,
        machine_name=_MACHINE_A,
        proof_kind="cleanup_receipt",
        receipt_id="rcpt-bypass",
        receipt_digest=_digest("bypass"),
        verified_attempt_ids=frozenset({attempt_id}),
        acknowledged_at=_ts(6),
    )
    object.__setattr__(bypass, "proof_kind", "none_present")
    assert store.record_cleanup_ack(bypass, actor=agent_a).status == "rejected"

    # Reject mismatched actor machine.
    valid_ack = CleanupAckRequest(
        obligation_id=prep.obligation_id,
        task_id=tid,
        machine_name=_MACHINE_A,
        proof_kind="cleanup_receipt",
        receipt_id="rcpt-b6-a",
        receipt_digest=_digest("rcpt-b6-a"),
        verified_attempt_ids=frozenset({attempt_id}),
        acknowledged_at=_ts(6),
    )
    assert store.record_cleanup_ack(valid_ack, actor=agent_b).status == "rejected"
    assert store.record_cleanup_ack(valid_ack, actor=agent_a).status == "recorded"
    assert store.record_cleanup_ack(valid_ack, actor=agent_a).status == "already_recorded"

    # Tombstone-first crash point: tombstone exists while task dir is still intact.
    cleanup_service = store._services().cleanup_service
    with pytest.raises(RuntimeError, match="after_tombstone"):
        cleanup_service.finalize_task_cleanup_step(
            FinalizeTaskCleanupStepRequest(
                obligation_id=prep.obligation_id,
                task_id=tid,
                cleaned_at=_T0 + timedelta(seconds=7),
            ),
            budget=_budget(),
            actor=cli,
            failpoint=lambda stage: (_ for _ in ()).throw(RuntimeError(stage)) if stage == "after_tombstone" else None,
        )
    tomb = store.reader.read_task_tombstone(tid, ensure_durable=True)
    assert tomb is not None and tomb.final_task_rev == prep.final_task_rev
    assert store.layout.task_dir(tid).exists()

    # Resume finalize_task_cleanup_step to completion; verify ScopeFence permanent_delete=True + min_source_rev.
    obs_key = observation_shard_scope_key(tid)
    fin = store.finalize_task_cleanup_step(
        FinalizeTaskCleanupStepRequest(
            obligation_id=prep.obligation_id,
            task_id=tid,
            cleaned_at=_T0 + timedelta(seconds=8),
        ),
        budget=_budget(),
        actor=cli,
    )
    assert fin.status == "completed"
    assert not store.layout.task_dir(tid).exists()
    obs_fence = store.reader.read_scope_fence(obs_key, ensure_durable=True)
    assert obs_fence is not None
    perm_intents = [
        intent
        for intent in obs_fence.pending.values()
        if intent.subject_id == tid.value and intent.op_kind == "task_cleanup"
    ]
    assert perm_intents and all(
        i.permanent_delete is True and i.min_source_rev == prep.final_task_rev.value for i in perm_intents
    )

    # Post-cleanup resolve_or_seal_tx returns TASK_CLEANED (never PROVEN_NO_EFFECT).
    late_res = store.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=tid,
            tx_id=kernel.TxId("b6-late-reconcile"),
            subject_kind=kernel.TxSubjectKind.COMMIT_CLAIM,
            mode="execution_reconcile",
            input_digest=_digest("b6-late-reconcile"),
        ),
        actor=agent_a,
    )
    assert late_res.decision is kernel.TxDecisionStatus.TASK_CLEANED
    assert isinstance(
        route_resolution(
            _make_responsibility(
                store.reader.read_project_identity().project_id,
                store.layout.shared_root,
                tid,
                kernel.TxId("b6-late-reconcile"),
                acquisition_id=kernel.AcquisitionId("acq-b6"),
            ),
            _to_scoped(late_res),
        ),
        VerifyTombstoneAndSettleAction,
    )

    # Resubmitting the same task_id is permanently rejected.
    with pytest.raises(kernel.ConflictError):
        _submit_tasks(store, (tid,), create_group=False, idem_key="idem-b6-resubmit")

    # Also verify ALL 4 independent malformed cleanup evidence negatives:
    # (a) partial attempt coverage, (b) empty receipt_id, (c) invalid/mismatched digest, (d) unregistered machine.
    tid2 = _tid(1302)
    _submit_tasks(store, (tid2,), create_group=False, idem_key="idem-b6-t2")
    a1_id, tok1, _acq1, _lch1, cl1 = _claim_auth_consume(store, tid2, do_consume=True)
    pid1 = kernel.ProcessIdentity(
        host_id=_HOST_A,
        boot_id=_BOOT,
        pid_ns=cl1.pid_ns,
        wrapper_pid=cl1.wrapper_pid,
        wrapper_start_ticks=cl1.wrapper_start_ticks,
        process_group_id=cl1.wrapper_pid + 1,
        process_group_start_ticks=cl1.wrapper_start_ticks + 1,
    )
    store.sync_running_attempt(
        SyncRunningRequest(
            task_id=tid2,
            attempt_id=a1_id,
            fencing_token=tok1,
            process_identity=pid1,
            launch_claimant=cl1,
            running_at=_T0 + timedelta(seconds=9),
        ),
        actor=agent_a,
    )
    store.commit_terminal(
        CommitTerminalRequest(
            task_id=tid2,
            attempt_id=a1_id,
            fencing_token=tok1,
            terminal_phase="failed",
            completed_at=_T0 + timedelta(seconds=9),
            exit_code=1,
            process_identity=pid1,
        ),
        actor=agent_a,
    )
    store.retry_task(tid2, actor=cli, updated_at=_T0 + timedelta(seconds=9))
    a2_id, tok2, _acq2, _lch2, cl2 = _claim_auth_consume(store, tid2, do_consume=True)
    pid2 = dataclasses.replace(pid1, wrapper_pid=cl2.wrapper_pid, wrapper_start_ticks=cl2.wrapper_start_ticks)
    store.sync_running_attempt(
        SyncRunningRequest(
            task_id=tid2,
            attempt_id=a2_id,
            fencing_token=tok2,
            process_identity=pid2,
            launch_claimant=cl2,
            running_at=_T0 + timedelta(seconds=10),
        ),
        actor=agent_a,
    )
    store.commit_terminal(
        CommitTerminalRequest(
            task_id=tid2,
            attempt_id=a2_id,
            fencing_token=tok2,
            terminal_phase="succeeded",
            completed_at=_T0 + timedelta(seconds=10),
            exit_code=0,
            process_identity=pid2,
        ),
        actor=agent_a,
    )

    unreg_machine = kernel.MachineName("gpu-unreg")
    # Cannot waive live eligible machine.
    with pytest.raises(kernel.ConflictError):
        store.prepare_task_cleanup(
            CleanupPrepareRequest(
                task_id=tid2,
                participating_machines=(_MACHINE_A,),
                operator_waived_unregistered_machine={_MACHINE_A.value: "illegal_waive"},
                due_at=_T0 + timedelta(seconds=10),
            ),
            actor=cli,
        )
    # Unregistered machine without waiver MUST remain required (never auto-exempted).
    prep2 = store.prepare_task_cleanup(
        CleanupPrepareRequest(
            task_id=tid2,
            participating_machines=(_MACHINE_A, unreg_machine),
            expected_attempt_ids_by_machine={_MACHINE_A.value: frozenset({a1_id, a2_id})},
            due_at=_T0 + timedelta(seconds=10),
        ),
        actor=cli,
    )
    assert unreg_machine in prep2.required_machines
    # (a) Partial attempt coverage rejected.
    partial_ack = store.record_cleanup_ack(
        CleanupAckRequest(
            obligation_id=prep2.obligation_id,
            task_id=tid2,
            machine_name=_MACHINE_A,
            proof_kind="cleanup_receipt",
            receipt_id="rcpt-b6-partial",
            receipt_digest=_digest("rcpt-b6-partial"),
            verified_attempt_ids=frozenset({a1_id}),
            acknowledged_at=_ts(11),
        ),
        actor=agent_a,
    )
    assert partial_ack.status == "rejected"
    # (b) Empty receipt_id rejected at construction and on bypass.
    with pytest.raises(kernel.ValidationError, match="receipt_id"):
        CleanupAckRequest(
            obligation_id=prep2.obligation_id,
            task_id=tid2,
            machine_name=_MACHINE_A,
            proof_kind="cleanup_receipt",
            receipt_id="   ",
            receipt_digest=_digest("rcpt-b6-empty"),
            verified_attempt_ids=frozenset({a1_id, a2_id}),
            acknowledged_at=_ts(11),
        )
    empty_bypass = CleanupAckRequest(
        obligation_id=prep2.obligation_id,
        task_id=tid2,
        machine_name=_MACHINE_A,
        proof_kind="cleanup_receipt",
        receipt_id="rcpt-placeholder",
        receipt_digest=_digest("rcpt-b6-empty"),
        verified_attempt_ids=frozenset({a1_id, a2_id}),
        acknowledged_at=_ts(11),
    )
    object.__setattr__(empty_bypass, "receipt_id", "")
    assert store.record_cleanup_ack(empty_bypass, actor=agent_a).status == "rejected"
    # (c) Invalid digest rejected by Digest; mismatched replay digest rejected by record_cleanup_ack.
    with pytest.raises(kernel.ValidationError):
        kernel.Digest("not-a-valid-64-hex-digest")
    good_ack2 = CleanupAckRequest(
        obligation_id=prep2.obligation_id,
        task_id=tid2,
        machine_name=_MACHINE_A,
        proof_kind="verified_no_local_residue",
        receipt_id="rcpt-b6-zero",
        receipt_digest=_digest("rcpt-b6-zero"),
        verified_attempt_ids=frozenset({a1_id, a2_id}),
        acknowledged_at=_ts(11),
    )
    ack2 = store.record_cleanup_ack(good_ack2, actor=agent_a)
    assert ack2.status == "recorded" and ack2.all_required_acknowledged is False
    mismatch_digest = dataclasses.replace(good_ack2, receipt_digest=_digest("rcpt-b6-mismatch"))
    assert store.record_cleanup_ack(mismatch_digest, actor=agent_a).status == "rejected"
    # (d) Unregistered machine unacked -> finalize stays waiting (PEER_LOCAL) and rejects spoofed actor.
    assert (
        store.record_cleanup_ack(
            CleanupAckRequest(
                obligation_id=prep2.obligation_id,
                task_id=tid2,
                machine_name=unreg_machine,
                proof_kind="verified_no_local_residue",
                receipt_id="rcpt-unreg",
                receipt_digest=_digest("rcpt-unreg"),
                verified_attempt_ids=frozenset(),
                acknowledged_at=_ts(11),
            ),
            actor=agent_a,
        ).status
        == "rejected"
    )
    wait_unreg = store.finalize_task_cleanup_step(
        FinalizeTaskCleanupStepRequest(obligation_id=prep2.obligation_id, task_id=tid2),
        budget=_budget(),
        actor=cli,
    )
    assert wait_unreg.status == "waiting" and wait_unreg.wait_scope is kernel.WaitScope.PEER_LOCAL

    # Positive guarded waiver path: authorized operator waives unregistered machine -> cleanup completes cleanly!
    tid3 = _tid(1303)
    _submit_tasks(store, (tid3,), create_group=False, idem_key="idem-b6-t3-waive")
    store.cancel_task(tid3, terminate_running=False, actor=cli, updated_at=_T0 + timedelta(seconds=12))
    prep3 = store.prepare_task_cleanup(
        CleanupPrepareRequest(
            task_id=tid3,
            participating_machines=(_MACHINE_A, unreg_machine),
            operator_waived_unregistered_machine={unreg_machine.value: "host_permanently_decommissioned"},
            due_at=_T0 + timedelta(seconds=13),
        ),
        actor=cli,
    )
    assert prep3.required_machines == (_MACHINE_A, unreg_machine)
    assert prep3.acknowledgements[unreg_machine.value]["waived"] is True
    assert prep3.acknowledgements[unreg_machine.value]["waived_reason"] == "operator_waived_unregistered_machine"
    ack3 = store.record_cleanup_ack(
        CleanupAckRequest(
            obligation_id=prep3.obligation_id,
            task_id=tid3,
            machine_name=_MACHINE_A,
            proof_kind="verified_no_local_residue",
            receipt_id="rcpt-b6-waived-ok",
            receipt_digest=_digest("rcpt-b6-waived-ok"),
            verified_attempt_ids=frozenset(),
            acknowledged_at=_ts(14),
        ),
        actor=agent_a,
    )
    assert ack3.status == "recorded" and ack3.all_required_acknowledged is True
    fin3 = store.finalize_task_cleanup_step(
        FinalizeTaskCleanupStepRequest(
            obligation_id=prep3.obligation_id,
            task_id=tid3,
            cleaned_at=_T0 + timedelta(seconds=15),
        ),
        budget=_budget(),
        actor=cli,
    )
    assert fin3.status == "completed"
    assert store.reader.read_task_tombstone(tid3, ensure_durable=True) is not None
    assert not store.layout.task_dir(tid3).exists()


# ---------------------------------------------------------------------------
# B7: Independent Lease, 4-Phase Obligation Guards, Blob GC & Tail Proof
# ---------------------------------------------------------------------------


def test_b7_independent_lease_zero_lease_4phase_obligations_blob_gc_and_tail(tmp_path: Path) -> None:
    _root, _durable, store, _sink, spy = _new_store(tmp_path, spy_locks=True, register_a=True, register_b=True)
    assert spy is not None
    cli = _actor(kernel.PrincipalKind.CLI)
    agent = _actor(kernel.PrincipalKind.LIVE_AGENT)

    # 1) Independent high-frequency lease: ONLY lease.<token>.json changes, Task rev ZERO bump.
    tid = _tid(1401)
    big_env = {"SHARED_BLOB": "z" * 2500}
    _submit_tasks(
        store,
        (tid,),
        env=big_env,
        worker_delta={
            _MACHINE_A.value: {"scheduling_role": "primary"},
            _MACHINE_B.value: {"scheduling_role": "primary"},
        },
        idem_key="idem-b7-1",
    )
    acq_id = kernel.AcquisitionId("acq-b7-lease")
    claim_out = store.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx-b7-claim"),
            machine_name=_MACHINE_A,
            acquisition_id=acq_id,
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=_clock(_T0),
            lease_ttl_seconds=120.0,
            updated_at=_T0,
        ),
        actor=agent,
    )
    assert claim_out.status == "committed" and claim_out.active_claim is not None
    attempt_id = claim_out.active_claim.attempt_id
    token = claim_out.active_claim.fencing_token
    task_before = store.reader.read_task(tid, ensure_durable=True)
    assert task_before is not None and task_before.rev is not None
    versions_before = sorted(p.name for p in store.layout.task_dir(tid).glob("v*.json"))

    initial_lease = store.reader.read_task_lease(tid, token)
    assert initial_lease is not None and initial_lease.lease_seq == 1
    for seq in (1, 2, 3):
        out = store.renew_attempt_lease(
            RenewLeaseRequest(
                task_id=tid,
                attempt_id=attempt_id,
                fencing_token=token,
                machine_name=_MACHINE_A,
                acquisition_id=acq_id,
                clock_observation=_clock(_T0 + timedelta(seconds=seq)),
                lease_ttl_seconds=120.0,
                renewed_at=_T0 + timedelta(seconds=seq),
            ),
            actor=agent,
        )
        assert out.status == "renewed"
        lease = store.reader.read_task_lease(tid, token)
        assert lease is not None and lease.lease_seq == seq + 1

    task_after = store.reader.read_task(tid, ensure_durable=True)
    assert task_after is not None and task_after.rev == task_before.rev
    assert sorted(p.name for p in store.layout.task_dir(tid).glob("v*.json")) == versions_before

    # 2) Zero-lease 4-phase obligation guards (AB-01) isolated on a REAL draining worker_remove obligation.
    wr = store.begin_worker_removal(
        _GROUP,
        _MACHINE_B,
        terminate_running=False,
        actor=cli,
        updated_at=_T0,
    )
    assert wr.group.worker_set[_MACHINE_B.value].state == "draining"

    # Non-empty outbox tail MUST report more=True, confirmed_global_empty=False.
    spy.events.clear()
    tail_busy = store.confirm_outbox_tail(now_utc=_T0 + timedelta(seconds=1), checked_slot=None)
    assert tail_busy.more is True and tail_busy.confirmed_global_empty is False
    assert [(r, m) for r, m, _ in spy.events] == [(10, "shared"), (70, "shared")]

    spy.events.clear()
    selected = store.select_due_obligation(now_utc=_T0 + timedelta(seconds=1))
    assert selected.record is not None and selected.record.obligation_id == wr.obligation_id
    assert [(r, m) for r, m, _ in spy.events] == [(10, "shared"), (70, "shared")]
    store.locks.assert_stack_empty()

    # Isolate EACH worker-removal Phase-2 guard independently (changing strictly ONE variable at a time,
    # with zero Rank-70 held):
    # (a) stale expected_worker_state_epoch ONLY (gpu-02 draining, matching obligation_id)
    spy.events.clear()
    assert (
        store.complete_worker_removal_step(
            WorkerRemovalStepRequest(
                group_name=_GROUP,
                machine_name=_MACHINE_B,
                obligation_id=wr.obligation_id,
                expected_worker_state_epoch=wr.expected_worker_state_epoch + 1,
                terminate_running=False,
            ),
            budget=_budget(items_limit=4),
            actor=agent,
        ).status
        == "noop_stale"
    )
    assert all(r != 70 for r, _, _ in spy.events)
    # (b) mismatched removal_obligation_id ONLY (gpu-02 draining, matching state_epoch)
    spy.events.clear()
    assert (
        store.complete_worker_removal_step(
            WorkerRemovalStepRequest(
                group_name=_GROUP,
                machine_name=_MACHINE_B,
                obligation_id=kernel.OperationId("obl-wrong-id"),
                expected_worker_state_epoch=wr.expected_worker_state_epoch,
                terminate_running=False,
            ),
            budget=_budget(items_limit=4),
            actor=agent,
        ).status
        == "noop_stale"
    )
    assert all(r != 70 for r, _, _ in spy.events)
    # (c) wrong worker state ONLY: isolate worker.state != "draining" with BOTH state_epoch AND
    # removal_obligation_id matching (so deleting the state guard cannot be masked by obligation_id mismatch).
    state_only_group = kernel.GroupName("grp-b7-state-only")
    _submit_tasks(
        store,
        (_tid(1499),),
        group=state_only_group,
        create_group=True,
        worker_delta={
            _MACHINE_A.value: {"scheduling_role": "primary"},
            _MACHINE_B.value: {"scheduling_role": "primary"},
        },
        idem_key="idem-b7-state-only",
    )
    wr_state = store.begin_worker_removal(
        state_only_group,
        _MACHINE_B,
        terminate_running=False,
        actor=cli,
        updated_at=_T0,
    )
    state_cell = project.GroupCellStore(store.layout, storage=_durable, locks=store.locks).cell(state_only_group)
    draining_snap = state_cell.read_latest(ensure_durable=True)
    assert isinstance(draining_snap, storage.CellReadPresent)
    draining_grp = project.GroupAggregate.from_cell_snapshot(draining_snap.snapshot)
    orig_w = draining_grp.worker_set[_MACHINE_B.value]
    assert orig_w.state == "draining"
    assert orig_w.removal_obligation_id == wr_state.obligation_id
    assert orig_w.state_epoch == wr_state.expected_worker_state_epoch
    flipped_worker_objs = {
        **draining_grp.worker_set,
        _MACHINE_B.value: dataclasses.replace(orig_w, state="removing"),
    }
    flipped_digest = project.compute_group_epoch_digest(
        group_name=draining_grp.name,
        dispatch_state=draining_grp.dispatch_state,
        dispatch_epoch=draining_grp.dispatch_epoch,
        worker_set_epoch=draining_grp.worker_set_epoch,
        worker_set=flipped_worker_objs,
        cancellation_barriers=draining_grp.cancellation_barriers,
    )
    flipped_payload = dict(draining_snap.snapshot.payload)
    flipped_payload["worker_set"] = {m: w.to_dict() for m, w in flipped_worker_objs.items()}
    flipped_payload["group_epoch_digest"] = flipped_digest.value
    with store.locks.acquire_specs(
        (
            project.LockSpec(store.locks.schema_key(), mode="shared", create=False),
            project.LockSpec(store.locks.group_key(state_only_group), mode="exclusive"),
        )
    ):
        cas_flip = state_cell.cas_publish(
            expected_rev=draining_snap.snapshot.rev,
            payload=flipped_payload,
            tx_id="tx-b7-flip-state-only",
            commit_nonce="nonce-b7-flip-state",
            causal_chain_verifier=lambda _snap, _tx, _nonce: False,
        )
    assert isinstance(cas_flip, storage.Won)
    spy.events.clear()
    assert (
        store.complete_worker_removal_step(
            WorkerRemovalStepRequest(
                group_name=state_only_group,
                machine_name=_MACHINE_B,
                obligation_id=wr_state.obligation_id,
                expected_worker_state_epoch=wr_state.expected_worker_state_epoch,
                terminate_running=False,
            ),
            budget=_budget(items_limit=4),
            actor=agent,
        ).status
        == "noop_stale"
    )
    assert all(r != 70 for r, _, _ in spy.events)
    # Retire wr_state's obligation so the final empty-tail check sees a clean outbox.
    sel_ws = store.select_due_obligation(
        now_utc=_T0 + timedelta(seconds=1), target_obligation_id=wr_state.obligation_id
    )
    assert sel_ws.record is not None
    assert (
        store.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=sel_ws.record.key,
                tx_id=kernel.TxId("tx-b7-ws-retire"),
                next_state="COMPLETED",
                next_phase="done",
                next_cursor={},
                next_due_at=_ts(2),
                updated_at=_T0 + timedelta(seconds=2),
            ),
            actor=cli,
        ).status
        == "committed"
    )

    # Also verify real draining -> removing completion on _GROUP rejects stale re-invocation with zero Rank-70.
    wr_done = store.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=_GROUP,
            machine_name=_MACHINE_B,
            obligation_id=wr.obligation_id,
            expected_worker_state_epoch=wr.expected_worker_state_epoch,
            terminate_running=False,
            updated_at=_ts(1),
        ),
        budget=_budget(items_limit=4),
        actor=agent,
    )
    assert wr_done.status == "completed"
    grp_after_wr = store.reader.read_group(_GROUP, ensure_durable=True)
    assert grp_after_wr is not None
    w_b_after = grp_after_wr.worker_set.get(_MACHINE_B.value)
    spy.events.clear()
    assert (
        store.complete_worker_removal_step(
            WorkerRemovalStepRequest(
                group_name=_GROUP,
                machine_name=_MACHINE_B,
                obligation_id=wr.obligation_id,
                expected_worker_state_epoch=(
                    wr.expected_worker_state_epoch if w_b_after is None else w_b_after.state_epoch
                ),
                terminate_running=False,
            ),
            budget=_budget(items_limit=4),
            actor=agent,
        ).status
        == "noop_stale"
    )
    assert all(r != 70 for r, _, _ in spy.events)
    # Retire worker-removal obligation via Phase-3 CAS.
    wr_retired = store.commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=selected.record.key,
            tx_id=kernel.TxId("tx-b7-wr-done"),
            next_state="COMPLETED",
            next_phase="done",
            next_cursor={},
            next_due_at=_ts(2),
            updated_at=_T0 + timedelta(seconds=2),
        ),
        actor=cli,
    )
    assert wr_retired.status == "committed"

    # Also check gather_recovery guard with zero rank-70 held.
    spy.events.clear()
    assert (
        store.reconcile_gather_slot(
            _MACHINE_A,
            now_utc=_T0,
            expected_gather_generation=kernel.Generation(99),
            actor=agent,
        ).action
        == "noop_generation_mismatch"
    )
    assert all(r != 70 for r, _, _ in spy.events)

    # Real concurrent Phase-2 / Phase-3 interleaving on a REAL group_cancel obligation with 2 queued tasks:
    tc1, tc2 = _tid(1411), _tid(1412)
    _submit_tasks(store, (tc1, tc2), group=_GROUP_B, create_group=True, idem_key="idem-b7-gc")
    gc = store.begin_group_cancel(_GROUP_B, terminate_running=False, actor=cli, updated_at=_T0 + timedelta(seconds=2))
    sel_gc = store.select_due_obligation(now_utc=_T0 + timedelta(seconds=2), target_obligation_id=gc.obligation_id)
    assert sel_gc.record is not None and sel_gc.record.obligation_id == gc.obligation_id
    gc_key = sel_gc.record.key

    barrier = threading.Barrier(2)
    conc_out: dict[str, Any] = {}

    def _run_phase2_cancel() -> None:
        local = ProjectStore(
            store.layout.shared_root,
            storage=storage.DurableStore(),
            require_class_a_for_multiwriter=False,
            now_fn=lambda: _T0,
        )
        barrier.wait()
        conc_out["p2"] = local.advance_group_cancel_step(
            GroupCancelStepRequest(
                group_name=_GROUP_B,
                obligation_id=gc.obligation_id,
                updated_at=_ts(2),
            ),
            budget=_budget(items_limit=1),
            actor=agent,
        )

    def _run_racing_phase3() -> None:
        local = ProjectStore(
            store.layout.shared_root,
            storage=storage.DurableStore(),
            require_class_a_for_multiwriter=False,
            now_fn=lambda: _T0,
        )
        barrier.wait()
        conc_out["p3_racer"] = local.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=gc_key,
                tx_id=kernel.TxId("tx-b7-racer-step"),
                next_state="PENDING",
                next_phase="scan_raced",
                next_cursor={},
                next_due_at=_ts(2),
                updated_at=_T0 + timedelta(seconds=2),
            ),
            actor=cli,
        )

    thr_p2 = threading.Thread(target=_run_phase2_cancel)
    thr_p3 = threading.Thread(target=_run_racing_phase3)
    thr_p2.start()
    thr_p3.start()
    thr_p2.join(timeout=10)
    thr_p3.join(timeout=10)

    p2_res = conc_out["p2"]
    racer_res = conc_out["p3_racer"]
    assert p2_res.status == "progressed", p2_res
    assert racer_res.status == "committed" and racer_res.record is not None
    # Stale Phase-3 commit from the Phase-2 caller MUST conflict (zero double-apply)!
    stale_step = store.commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=gc_key,
            tx_id=kernel.TxId("tx-b7-stale-loser"),
            next_state="PENDING",
            next_phase="scan_stale",
            next_cursor=p2_res.next_cursor,
            next_due_at=_ts(2),
            updated_at=_T0 + timedelta(seconds=2),
        ),
        actor=cli,
    )
    assert stale_step.status == "conflict"

    # Re-select fresh key: stale cursor against raced cursor is rejected, resuming with cursor=None finishes cleanly.
    sel_gc2 = store.select_due_obligation(now_utc=_T0 + timedelta(seconds=3), target_obligation_id=gc.obligation_id)
    assert sel_gc2.record is not None and sel_gc2.record.key == racer_res.record.key
    with pytest.raises(kernel.ConflictError) as cursor_exc:
        store.advance_group_cancel_step(
            GroupCancelStepRequest(
                group_name=_GROUP_B,
                obligation_id=gc.obligation_id,
                cursor=p2_res.next_cursor,
                updated_at=_ts(3),
            ),
            budget=_budget(items_limit=8),
            actor=agent,
        )
    assert cursor_exc.value.code == "stale_or_mismatched_cursor"
    gc_finish = store.advance_group_cancel_step(
        GroupCancelStepRequest(
            group_name=_GROUP_B,
            obligation_id=gc.obligation_id,
            cursor={},
            updated_at=_ts(3),
        ),
        budget=_budget(items_limit=8),
        actor=agent,
    )
    assert gc_finish.status == "completed"
    # Real COMPLETED cancellation barrier MUST return noop_stale with zero Rank-70 held!
    spy.events.clear()
    assert (
        store.advance_group_cancel_step(
            GroupCancelStepRequest(group_name=_GROUP_B, obligation_id=gc.obligation_id),
            budget=_budget(items_limit=4),
            actor=agent,
        ).status
        == "noop_stale"
    )
    assert all(r != 70 for r, _, _ in spy.events)

    finished = store.commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=sel_gc2.record.key,
            tx_id=kernel.TxId("tx-b7-gc-done"),
            next_state="COMPLETED",
            next_phase="done",
            next_cursor={},
            next_due_at=_ts(3),
            updated_at=_T0 + timedelta(seconds=3),
        ),
        actor=cli,
    )
    assert finished.status == "committed"

    spy.events.clear()
    tail_empty = store.confirm_outbox_tail(now_utc=_T0 + timedelta(seconds=4), checked_slot=None)
    assert tail_empty.more is False and tail_empty.confirmed_global_empty is True
    assert [(r, m) for r, m, _ in spy.events] == [(10, "shared"), (70, "shared")]

    # 3) SCHEMA(10) Blob GC serialization with ISOLATED freshness guards:
    blob_files = list(store.layout.blobs_dir.glob("*.json"))
    assert len(blob_files) == 1
    blob_path = blob_files[0]
    blob_digest = kernel.Digest(blob_path.stem)
    blob_ref = f"blobs/{blob_digest.value}.json"
    # Backdate mtime so utime refresh is strictly observable without sleeping.
    past = time.time() - 10.0
    os.utime(blob_path, (past, past))
    st_before = os.lstat(blob_path)
    sub_stamp_before = storage.directory_stamp(store.layout.submissions_dir)

    spy.events.clear()
    store.prepare_submission(
        SubmissionRequest(
            items=(
                SubmissionItemInput(
                    command=("python", "train.py", f"--id={tid.value}"),
                    working_directory="/work",
                    lane=kernel.Lane.GPU,
                    requested_gpus=1,
                    name=f"job-{tid.value}",
                    task_id=_tid(1402),
                    placement=kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_MACHINE_A,)),
                    env=big_env,
                ),
            ),
            target_group=_GROUP,
            create_group=False,
            idempotency_key="idem-b7-reuse",
        ),
        actor=cli,
        updated_at=_T0 + timedelta(seconds=4),
    )
    assert (10, "shared") in [(r, m) for r, m, _ in spy.events]
    st_after = os.lstat(blob_path)
    assert st_after.st_mtime_ns > st_before.st_mtime_ns
    sub_stamp_after = storage.directory_stamp(store.layout.submissions_dir)
    assert sub_stamp_after != sub_stamp_before

    # (a) Isolate stale submissions_dir_stamp ONLY (expected_stat matches current stat).
    proof_stale_dir = ClosedAuditProof(
        audit_id="audit-b7-stale-dir",
        captured_at=_ts(3),
        submissions_dir_stamp=sub_stamp_before,
        unreferenced_digests=frozenset({blob_digest}),
    )
    spy.events.clear()
    assert (
        store.gc_unreferenced_blob(
            blob_ref,
            audit_proof=proof_stale_dir,
            expected_stat=(st_after.st_dev, st_after.st_ino, st_after.st_ctime_ns),
            expected_submissions_dir_stamp=sub_stamp_before,
            actor=cli,
        )
        is False
    )
    assert (10, "exclusive") in [(r, m) for r, m, _ in spy.events]
    assert blob_path.exists()

    # (b) Isolate fresh utime/ctime_ns ONLY (submissions_dir_stamp matches current dir stamp).
    proof_fresh_dir = ClosedAuditProof(
        audit_id="audit-b7-stale-stat",
        captured_at=_ts(4),
        submissions_dir_stamp=sub_stamp_after,
        unreferenced_digests=frozenset({blob_digest}),
    )
    assert (
        store.gc_unreferenced_blob(
            blob_ref,
            audit_proof=proof_fresh_dir,
            expected_stat=(st_after.st_dev, st_after.st_ino, st_after.st_ctime_ns - 1),
            expected_submissions_dir_stamp=sub_stamp_after,
            actor=cli,
        )
        is False
    )
    assert blob_path.exists()

    # (c) Unreferenced orphan blob with old mtime + matching stat + matching stamp IS deleted; referenced stays.
    orphan_payload = {"orphan": "b7-gc-me"}
    orphan_ref = store._blob_store.put_json(orphan_payload)
    orphan_digest = kernel.Digest(orphan_ref.sha256)
    orphan_path = store.layout.blob_file(orphan_digest)
    os.utime(orphan_path, (past, past))
    orphan_st = os.lstat(orphan_path)
    orphan_proof = ClosedAuditProof(
        audit_id="audit-b7-2",
        captured_at=_ts(5),
        submissions_dir_stamp=sub_stamp_after,
        unreferenced_digests=frozenset({orphan_digest}),
    )
    assert (
        store.gc_unreferenced_blob(
            f"blobs/{orphan_digest.value}.json",
            audit_proof=orphan_proof,
            expected_stat=(orphan_st.st_dev, orphan_st.st_ino, orphan_st.st_ctime_ns),
            expected_submissions_dir_stamp=sub_stamp_after,
            actor=cli,
        )
        is True
    )
    assert not orphan_path.exists()
    assert blob_path.exists()


# ---------------------------------------------------------------------------
# S1: End-to-End ProjectTruthReader under read_only_guard()
# ---------------------------------------------------------------------------


def test_s1_truth_reader_under_read_only_guard_zero_writes_zero_locks(tmp_path: Path) -> None:
    root, _durable, store, _sink, _spy = _new_store(tmp_path)
    cli = _actor(kernel.PrincipalKind.CLI)
    agent = _actor(kernel.PrincipalKind.LIVE_AGENT)
    store.write_mount_qualification(_class_a_cert(root), actor=cli)

    tid1, tid2 = _tid(1501), _tid(1502)
    op_id, _ = _submit_tasks(store, (tid1, tid2), env={"S1_ENV": "x" * 2200}, idem_key="idem-s1")
    attempt_id, token, _acq, _lch, claimant = _claim_auth_consume(store, tid1, do_consume=True)
    store.renew_attempt_lease(
        RenewLeaseRequest(
            task_id=tid1,
            attempt_id=attempt_id,
            fencing_token=token,
            machine_name=_MACHINE_A,
            acquisition_id=claimant.acquisition_id,
            clock_observation=_clock(_T0 + timedelta(seconds=3)),
            lease_ttl_seconds=60.0,
            renewed_at=_T0 + timedelta(seconds=3),
        ),
        actor=agent,
    )
    store.edit_dependencies(DependencyEditRequest(task_id=tid2, depends_on_task_ids=(tid1,)), actor=cli)
    store.arm_gather(
        ArmGatherRequest(machine_name=_MACHINE_A, task_id=tid2, gather_id=kernel.GatherId("gth-s1")),
        actor=cli,
        updated_at=_T0,
    )
    store._obligation_store.enqueue_obligation(
        obligation_id=kernel.OperationId("obl-s1"),
        obligation_kind="closed_gc",
        target_id="audit-s1",
        tx_id=kernel.TxId("tx-s1-obl"),
        due_at=_T0,
        created_at=_T0,
        actor=cli,
    )
    blob_ref = next(store.layout.blobs_dir.glob("*.json"))
    blob_digest = kernel.Digest(blob_ref.stem)
    # Remove one scope lock file to prove read_only_guard never recreates missing lock files.
    missing_scope_key = kernel.ScopeKey("ready:machine.gpu-99")
    missing_lock_path = store.layout.scope_lock_file(missing_scope_key)
    assert not missing_lock_path.exists()

    before = _snapshot_tree(root)
    reader: ProjectTruthReader = store.reader
    with storage.read_only_guard("s1_end_to_end_ro"):
        assert reader.read_project_schema().format == 7
        assert reader.read_project_identity().format == 7
        assert reader.read_mount_qualification() is not None
        assert reader.read_lease_policy() is not None
        assert reader.read_launch_handoff_policy() is not None
        assert reader.read_progress_policy() is not None

        assert reader.read_scope_fence(missing_scope_key) is None
        reader.read_scope_catalog(ensure_durable=True)
        reader.read_scope_vector((observation_shard_scope_key(tid1), missing_scope_key), ensure_durable=True)

        assert reader.read_task(tid1, ensure_durable=True) is not None
        assert reader.read_task_tombstone(tid1, ensure_durable=True) is None
        assert reader.read_task_lease(tid1, token) is not None
        env_spec = reader.read_task_env(tid1, ensure_durable=True)
        assert env_spec is not None and env_spec.explicit_env["S1_ENV"] == "x" * 2200
        assert reader.read_task_decision(tid1, kernel.TxId("tx-s1-missing"), ensure_durable=True) is None
        assert reader.read_release_due(tid1, "rel-none", ensure_durable=True) is None

        assert reader.read_group(_GROUP, ensure_durable=True) is not None
        assert reader.read_submission_manifest(op_id, ensure_durable=True) is not None
        assert len(reader.read_submission_page(op_id, 0).items) == 2

        assert reader.read_dependency_graph(ensure_durable=True).graph_rev >= 1
        assert reader.read_gather_slot(_MACHINE_A, ensure_durable=True).phase == "ACTIVE"
        assert reader.read_rank_authority(ensure_durable=True).max_rank >= 2

        assert reader.read_obligation_item(kernel.OperationId("obl-s1"), ensure_durable=True) is not None
        assert reader.read_obligation_outbox(ensure_durable=True).active_slot_count >= 1

        assert reader.read_machine_record(_MACHINE_A) is not None
        assert reader.read_machine_registration(_MACHINE_A, ensure_durable=True) is not None
        assert reader.read_machine_state(_MACHINE_A, "agent") is None
        assert reader.read_blob(f"blobs/{blob_digest.value}.json", expected_digest=blob_digest)

    assert not missing_lock_path.exists()
    assert _snapshot_tree(root) == before
