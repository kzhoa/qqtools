"""Integration tests for ``qexp_v2.project.execution_claim``."""

from __future__ import annotations

import ast
import os
import threading
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, storage
from qqtools.plugins.qexp.project import execution_claim as claim_mod
from qqtools.plugins.qexp.project.config import REQUIRED_CLASS_A_CHECKS, MountQualificationRecord, ProjectConfigStore
from qqtools.plugins.qexp.project.events import DomainEvent, GatherSlotUpdatedEvent, TaskUpsertedEvent
from qqtools.plugins.qexp.project.execution_claim import (
    AuthorizeLaunchRequest,
    CloseUnconsumedLaunchRequest,
    CommitClaimRequest,
    ExecutionClaimService,
    RenewLeaseRequest,
)
from qqtools.plugins.qexp.project.format import initialize_shared_root
from qqtools.plugins.qexp.project.gather import ArmGatherRequest, GatherStore
from qqtools.plugins.qexp.project.group_cell import CancellationBarrier, GroupCellStore, GroupWorkerEntry
from qqtools.plugins.qexp.project.layout import (
    LEASE_MAX_BYTES,
    ProjectLayout,
    observation_shard_scope_key,
    ready_owner_scope_key,
)
from qqtools.plugins.qexp.project.lease import read_task_lease
from qqtools.plugins.qexp.project.locks import SHARED_LOCK_RANKS, LockSpec, ProjectLockManager
from qqtools.plugins.qexp.project.obligations import ObligationStore
from qqtools.plugins.qexp.project.registration import RegisterMachineRequest, RegistrationStore, RetireMachineRequest
from qqtools.plugins.qexp.project.scope_fence import ScopeFenceStore
from qqtools.plugins.qexp.project.submission_pages import SubmissionPagesStore, SubmissionTaskPlanItem
from qqtools.plugins.qexp.project.task_cell import (
    DetachedAttemptEntry,
    TaskActor,
    TaskAggregate,
    TaskCellStore,
    TaskControlState,
    TaskSchedulingState,
    TaskSpecRef,
    TaskTombstone,
    TxDecisionRecord,
)
from qqtools.plugins.qexp.project.tx import ProjectTx

_UTC = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
_UTC_ISO = "2026-12-21T12:00:00Z"
_PROJECT_ID = kernel.ProjectId("proj-exec-claim")
_MACHINE = kernel.MachineName("gpu-01")
_MACHINE_2 = kernel.MachineName("gpu-02")
_GROUP = kernel.GroupName("exp-claim")
_TASK_1 = kernel.TaskId("000000000001")
_TASK_2 = kernel.TaskId("000000000002")
_RUNTIME = kernel.RuntimeId("a" * 64)
_REG_GEN = kernel.Incarnation("reg-gen-0001")
_ACQ_1 = kernel.AcquisitionId("acq-0001")
_ACQ_2 = kernel.AcquisitionId("acq-0002")
_LAUNCH_1 = kernel.LaunchId("lch-0001")
_LAUNCH_2 = kernel.LaunchId("lch-0002")
_HOST_ID = kernel.HostId("host-abc123")
_BOOT_ID = kernel.BootId("11111111-2222-4333-8444-555555555555")
_NONCE_1 = kernel.Nonce("1" * 32)
_NONCE_2 = kernel.Nonce("2" * 32)


def _clock_obs(obs_id: str = "obs-0001", *, at: datetime = _UTC) -> kernel.ClockObservation:
    return kernel.ClockObservation(
        observation_id=obs_id,
        provider=kernel.ClockProviderKind.CHRONY,
        observed_at=at,
        monotonic_observed_at=10.0,
        boot_id=_BOOT_ID,
        lower_error_seconds=-0.002,
        upper_error_seconds=0.002,
        max_drift_rate=1e-6,
        provider_margin_seconds=0.001,
    )


def _agent_actor(*, machine: kernel.MachineName = _MACHINE, gen: kernel.Incarnation = _REG_GEN) -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.LIVE_AGENT,
        machine_name=machine,
        runtime_id=_RUNTIME,
        executor_epoch=kernel.Epoch(1),
        registration_generation=gen,
    )


def _worker_actor(
    delegator: kernel.PrincipalKind,
    *,
    machine: kernel.MachineName = _MACHINE,
    gen: kernel.Incarnation = _REG_GEN,
) -> kernel.VerifiedActor:
    caps = kernel.effective_capabilities(kernel.PrincipalKind.WORKER, delegator=delegator)
    kwargs: dict[str, Any] = {"delegator": delegator, "machine_name": machine, "capabilities": caps}
    if kernel.PrincipalCapabilities.CLAIM_AND_RENEW in caps:
        kwargs.update(runtime_id=_RUNTIME, executor_epoch=kernel.Epoch(1), registration_generation=gen)
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.WORKER, **kwargs)


def _runner_actor(*, machine: kernel.MachineName = _MACHINE) -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.RUNNER, machine_name=machine)


def _cli_actor(*, machine: kernel.MachineName = _MACHINE) -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=machine)


def _drain_actor(*, machine: kernel.MachineName = _MACHINE) -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI_DRAIN, machine_name=machine)


def _make_claimant(
    task_id: kernel.TaskId,
    attempt_id: kernel.AttemptId,
    fencing_token: kernel.FencingToken,
    launch_id: kernel.LaunchId,
    *,
    acquisition_id: kernel.AcquisitionId = _ACQ_1,
    nonce: kernel.Nonce = _NONCE_1,
    binding_gen: kernel.Incarnation = _REG_GEN,
    project_id: kernel.ProjectId = _PROJECT_ID,
    host_id: kernel.HostId = _HOST_ID,
) -> kernel.LaunchClaimant:
    return kernel.LaunchClaimant(
        runtime_id=_RUNTIME,
        project_id=project_id,
        binding_gen=binding_gen,
        acquisition_id=acquisition_id,
        attempt_id=attempt_id,
        fencing_token=fencing_token,
        launch_id=launch_id,
        runner_nonce=nonce,
        host_id=host_id,
        boot_id=_BOOT_ID,
        pid_ns=4026531836,
        wrapper_pid=12345,
        wrapper_start_ticks=987654,
    )


class _RecordingSink:
    def __init__(self, locks: ProjectLockManager) -> None:
        self._locks = locks
        self.batches: list[tuple[DomainEvent, ...]] = []

    def on_committed_events(self, events: tuple[DomainEvent, ...]) -> None:
        self._locks.assert_stack_empty()
        self.batches.append(events)

    @property
    def flat(self) -> tuple[DomainEvent, ...]:
        return tuple(ev for batch in self.batches for ev in batch)


class _SpyLockHierarchy(storage.LockHierarchy):
    def __init__(self) -> None:
        super().__init__()
        self.acquisitions: list[tuple[storage.LockDomain, int, storage.LockMode, str]] = []
        self.stacks: list[tuple[tuple[storage.LockDomain, int, storage.LockMode, str], ...]] = []

    @contextmanager
    def shared(self, key: storage.LockKey, *, blocking: bool = True, create: bool = False):
        self.acquisitions.append((key.domain, key.rank, "shared", key.canonical_path))
        with super().shared(key, blocking=blocking, create=create) as acq:
            if acq.acquired:
                self.stacks.append(tuple((k.domain, k.rank, m, k.canonical_path) for k, m in self.held_locks()))
            yield acq

    @contextmanager
    def exclusive(self, key: storage.LockKey, *, blocking: bool = True, create: bool = True):
        self.acquisitions.append((key.domain, key.rank, "exclusive", key.canonical_path))
        with super().exclusive(key, blocking=blocking, create=create) as acq:
            if acq.acquired:
                self.stacks.append(tuple((k.domain, k.rank, m, k.canonical_path) for k, m in self.held_locks()))
            yield acq

    def clear(self) -> None:
        self.acquisitions.clear()
        self.stacks.clear()


class _ClaimEnv:
    def __init__(self, shared_root: Path, *, require_class_a: bool = False) -> None:
        self.shared_root = shared_root
        self.layout = ProjectLayout(shared_root)
        self.storage = storage.DurableStore()
        initialize_shared_root(shared_root, storage=self.storage, project_id=_PROJECT_ID, created_at=_UTC)
        self.hierarchy = _SpyLockHierarchy()
        self.locks = ProjectLockManager(self.layout, hierarchy=self.hierarchy)
        self.staging = storage.StagingArea(self.layout.tmp_dir, "test", "claim")
        self.scopes = ScopeFenceStore(self.layout, project_id=_PROJECT_ID, storage=self.storage, locks=self.locks)
        self.sink = _RecordingSink(self.locks)
        self.config = ProjectConfigStore(self.layout, storage=self.storage, locks=self.locks)
        self.tx = ProjectTx(
            self.layout,
            project_id=_PROJECT_ID,
            storage=self.storage,
            locks=self.locks,
            scope_fences=self.scopes,
            config_store=self.config,
            projection_sink=self.sink,
            require_class_a_for_multiwriter=require_class_a,
        )
        self.tasks = TaskCellStore(self.layout, storage=self.storage, locks=self.locks, staging=self.staging)
        self.groups = GroupCellStore(self.layout, storage=self.storage, locks=self.locks, staging=self.staging)
        self.regs = RegistrationStore(self.layout, storage=self.storage, locks=self.locks, staging=self.staging)
        self.obligations = ObligationStore(self.layout, storage=self.storage, locks=self.locks, staging=self.staging)
        self.submissions = SubmissionPagesStore(
            self.layout, storage=self.storage, locks=self.locks, staging=self.staging
        )
        self.gathers = GatherStore(
            self.layout,
            project_id=_PROJECT_ID,
            storage=self.storage,
            locks=self.locks,
            task_store=self.tasks,
            group_store=self.groups,
            registration_store=self.regs,
            scope_fences=self.scopes,
            project_tx=self.tx,
            staging=self.staging,
        )
        self.now_utc: datetime = _UTC + timedelta(seconds=30)
        self.service = ExecutionClaimService(
            self.layout,
            project_id=_PROJECT_ID,
            storage=self.storage,
            locks=self.locks,
            task_store=self.tasks,
            group_store=self.groups,
            gather_store=self.gathers,
            registration_store=self.regs,
            obligation_store=self.obligations,
            scope_fences=self.scopes,
            project_tx=self.tx,
            config_store=self.config,
            submission_pages=self.submissions,
            staging=self.staging,
            now_fn=lambda: self.now_utc,
        )

    def install_class_a_cert(self, *, qualified: bool = True, canonical_shared_root: str | None = None) -> None:
        record = MountQualificationRecord(
            qualified=qualified,
            qualification_mode="two_endpoint",
            class_a_qualified=qualified,
            canonical_shared_root=(
                os.fspath(self.layout.shared_root) if canonical_shared_root is None else canonical_shared_root
            ),
            qualified_at=_UTC_ISO,
            endpoints=("host-a", "host-b"),
            report_digest=kernel.Digest("b" * 64),
            checks=tuple((name, qualified) for name in sorted(REQUIRED_CLASS_A_CHECKS)),
        )
        self.config.write_mount_qualification(record)

    def register_machine(
        self,
        machine: kernel.MachineName = _MACHINE,
        *,
        gen: kernel.Incarnation = _REG_GEN,
        host_id: kernel.HostId | None = _HOST_ID,
    ) -> None:
        self.regs.register_machine(
            RegisterMachineRequest(
                machine_name=machine,
                runtime_id=_RUNTIME,
                shared_root=self.shared_root,
                host_id=host_id,
                registration_generation=gen,
                now_utc=_UTC,
            ),
            actor=_cli_actor(machine=machine),
        )

    def create_group(
        self,
        group: kernel.GroupName = _GROUP,
        *,
        machines: Sequence[kernel.MachineName] = (_MACHINE,),
        dispatch_state: str = "active",
        worker_state: str = "active",
        cancellation_barriers: Sequence[CancellationBarrier] = (),
        completed_high_watermark: int = 0,
    ) -> None:
        workers = {
            m.value: GroupWorkerEntry(
                state=worker_state,  # type: ignore[arg-type]
                scheduling_role="primary",
                gpu_limit_gpus=None,
                state_epoch=1,
            )
            for m in machines
        }
        tx_id = kernel.TxId(f"grp-init-{group.value}")
        payload = self.groups.prepare_group_write(
            group_name=group,
            tx_id=tx_id,
            dispatch_state=dispatch_state,  # type: ignore[arg-type]
            worker_set=workers,
            cancellation_barriers=cancellation_barriers,
            completed_high_watermark=completed_high_watermark,
            updated_at=_UTC,
            actor=_cli_actor(),
        )
        res = self.tx.run_cell_tx(
            locks=(LockSpec(self.locks.group_key(group), mode="exclusive"),),
            scope_touches=(),
            cell=self.groups.cell(group),
            expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
            tx_id=tx_id,
            build_payload=lambda _snap: (payload, ()),
            actor=_cli_actor(),
            updated_at=_UTC,
        )
        assert res.outcome == "won"

    def create_task(
        self,
        task_id: kernel.TaskId = _TASK_1,
        *,
        group_name: kernel.GroupName | None = _GROUP,
        requested_gpus: int = 2,
        placement: kernel.TaskPlacement | None = None,
        phase: str = "queued",
        submission_op_id: kernel.OperationId | None = None,
        depends_on_task_ids: tuple[kernel.TaskId, ...] = (),
        paused: bool = False,
        cleanup_pending: bool = False,
        cancellation_requested_at: str | None = None,
        terminate_running: bool = False,
    ) -> TaskAggregate:
        resolved_placement = (
            placement
            if placement is not None
            else (
                kernel.TaskPlacement(kernel.PlacementMode.GROUP)
                if group_name is not None
                else kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_MACHINE,))
            )
        )
        agg = TaskAggregate(
            task_id=task_id,
            name=f"task-{task_id.value}",
            created_at=_UTC_ISO,
            updated_at=_UTC_ISO,
            phase=phase,  # type: ignore[arg-type]
            phase_changed_at=_UTC_ISO,
            spec_ref=TaskSpecRef(
                lane=kernel.Lane.GPU,
                requested_gpus=requested_gpus,
                requested_cpus=None,
                working_directory="/tmp",
                spec_digest=kernel.Digest("b" * 64),
                inline_spec={"command": ["python", "train.py"]},
            ),
            placement=resolved_placement,
            scheduling=TaskSchedulingState(queue_rank=1, paused=paused, paused_at=_UTC_ISO if paused else None),
            actor=TaskActor.from_verified(_cli_actor()),
            submission_op_id=submission_op_id,
            group_name=group_name,
            group_seq=1 if group_name is not None else None,
            depends_on_task_ids=depends_on_task_ids,
            control=TaskControlState(
                cleanup_pending=cleanup_pending,
                cancellation_requested_at=cancellation_requested_at,
                terminate_running=terminate_running,
            ),
        )
        tx_id = kernel.TxId(f"task-init-{task_id.value}")
        res = self.tx.run_cell_tx(
            locks=(LockSpec(self.locks.task_key(task_id), mode="exclusive"),),
            scope_touches=(),
            cell=self.tasks.cell(task_id),
            expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
            tx_id=tx_id,
            build_payload=lambda _snap: (agg.to_payload(), ()),
            actor=_cli_actor(),
            updated_at=_UTC,
        )
        assert res.outcome == "won"
        loaded = self.tasks.read_task(task_id, ensure_durable=True)
        assert loaded is not None
        return loaded

    def claim_and_authorize(self, task_id: kernel.TaskId = _TASK_1) -> tuple[Any, Any, kernel.LaunchClaimant]:
        claim_res = self.service.commit_claim(
            CommitClaimRequest(
                task_id=task_id,
                tx_id=kernel.TxId("tx-claim-1"),
                machine_name=_MACHINE,
                acquisition_id=_ACQ_1,
                assigned_gpus=(0, 1),
                clock_observation=_clock_obs(),
                lease_ttl_seconds=120.0,
                updated_at=_UTC,
            ),
            actor=_agent_actor(),
        )
        assert claim_res.status == "committed"
        assert claim_res.active_claim is not None
        auth_res = self.service.authorize_launch(
            AuthorizeLaunchRequest(
                task_id=task_id,
                tx_id=kernel.TxId("tx-auth-1"),
                attempt_id=claim_res.active_claim.attempt_id,
                fencing_token=claim_res.active_claim.fencing_token,
                machine_name=_MACHINE,
                acquisition_id=_ACQ_1,
                launch_id=_LAUNCH_1,
                launch_handoff_timeout_seconds=30.0,
                caller_clock=_clock_obs("obs-auth-1", at=_UTC + timedelta(seconds=5)),
                updated_at=_UTC + timedelta(seconds=5),
            ),
            actor=_agent_actor(),
        )
        assert auth_res.status == "authorized"
        claimant = _make_claimant(
            task_id,
            claim_res.active_claim.attempt_id,
            claim_res.active_claim.fencing_token,
            _LAUNCH_1,
        )
        return claim_res, auth_res, claimant


def test_execution_claim_imports_forbid_sibling_tier3c() -> None:
    module_path = Path(claim_mod.__file__)
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    forbidden = {"dependency_graph", "cleanup", "execution_lifecycle"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert "qqtools.plugins.qexp" not in mod
            assert mod not in forbidden
            for alias in node.names:
                assert alias.name not in forbidden
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert "qqtools.plugins.qexp" not in alias.name


def test_full_chain_claim_renew_authorize_consume_and_zero_rank30(tmp_path: Path) -> None:
    env = _ClaimEnv(tmp_path / ".qexp")
    env.register_machine()
    env.create_group()
    env.create_task()
    env.hierarchy.clear()

    # 1. commit_claim
    claim_res = env.service.commit_claim(
        CommitClaimRequest(
            task_id=_TASK_1,
            tx_id=kernel.TxId("tx-claim-full"),
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            assigned_gpus=(0, 1),
            clock_observation=_clock_obs("obs-init"),
            lease_ttl_seconds=120.0,
            updated_at=_UTC,
        ),
        actor=_agent_actor(),
    )
    assert claim_res.status == "committed"
    assert claim_res.task is not None
    assert claim_res.active_claim is not None
    assert claim_res.task.phase == "running"
    assert claim_res.task.fencing_epoch == 1
    assert claim_res.task.next_attempt_number == 2
    assert claim_res.active_claim.fencing_token == kernel.FencingToken(1)
    assert claim_res.active_claim.attempt_id == kernel.AttemptId(_TASK_1, 1)
    assert claim_res.active_claim.authority_mode is kernel.AuthorityMode.BOUNDED_LEASE
    assert claim_res.task.current_attempt is not None
    assert claim_res.task.current_attempt.phase == "claimed"
    assert claim_res.task.current_attempt.launch_consumed is False
    assert claim_res.task.current_attempt.launch_id is None
    assert claim_res.task.current_attempt.launch_claimant is None
    assert claim_res.decision is not None
    assert claim_res.decision.subject_kind is kernel.TxSubjectKind.COMMIT_CLAIM
    assert claim_res.decision.op_kind == "commit_claim"
    assert claim_res.decision.outcome == "committed"
    assert claim_res.lease is not None
    assert claim_res.lease.lease_seq == 1
    assert len(claim_res.lease.encoded_bytes()) <= LEASE_MAX_BYTES

    # Zero DEPENDENCY_GRAPH(30) acquired by commit_claim.
    assert all(rank != SHARED_LOCK_RANKS["DEPENDENCY_GRAPH"] for _dom, rank, _mode, _p in env.hierarchy.acquisitions)
    assert any(rank == SHARED_LOCK_RANKS["GROUP"] for _dom, rank, _mode, _p in env.hierarchy.acquisitions)
    assert any(rank == SHARED_LOCK_RANKS["TASK"] for _dom, rank, _mode, _p in env.hierarchy.acquisitions)
    assert any(rank == SHARED_LOCK_RANKS["MACHINE"] for _dom, rank, _mode, _p in env.hierarchy.acquisitions)
    assert any(rank == SHARED_LOCK_RANKS["SCOPE_SHARD"] for _dom, rank, _mode, _p in env.hierarchy.acquisitions)
    assert len(env.sink.flat) == 1
    assert isinstance(env.sink.flat[0], TaskUpsertedEvent)
    assert env.sink.flat[0].entered_terminal is False

    # Pre-write ScopeFence dirty markers exist.
    owner_fence = env.scopes.read_scope_fence(ready_owner_scope_key(claim_res.task.placement, group_name=_GROUP))
    obs_fence = env.scopes.read_scope_fence(observation_shard_scope_key(_TASK_1))
    assert owner_fence is not None and "tx-claim-full" in owner_fence.pending
    assert obs_fence is not None and "tx-claim-full" in obs_fence.pending

    # 2. Multiple renew_attempt_lease calls keep Task rev strictly unchanged.
    rev_after_claim = claim_res.task.rev
    assert rev_after_claim is not None
    for idx in range(2, 5):
        env.hierarchy.clear()
        renew_res = env.service.renew_attempt_lease(
            RenewLeaseRequest(
                task_id=_TASK_1,
                attempt_id=claim_res.active_claim.attempt_id,
                fencing_token=claim_res.active_claim.fencing_token,
                machine_name=_MACHINE,
                acquisition_id=_ACQ_1,
                clock_observation=_clock_obs(f"obs-renew-{idx}", at=_UTC + timedelta(seconds=idx * 5)),
                lease_ttl_seconds=120.0,
                renewed_at=_UTC + timedelta(seconds=idx * 5),
            ),
            actor=_agent_actor(),
        )
        assert renew_res.status == "renewed"
        assert renew_res.lease is not None
        assert renew_res.lease.lease_seq == idx
        assert len(renew_res.lease.encoded_bytes()) <= LEASE_MAX_BYTES
        assert renew_res.task_rev == rev_after_claim
        assert all(
            rank in {SHARED_LOCK_RANKS["SCHEMA"], SHARED_LOCK_RANKS["TASK"], SHARED_LOCK_RANKS["PROJECT_CONFIG"]}
            for _dom, rank, _mode, _p in env.hierarchy.acquisitions
        )
    assert env.tasks.read_task(_TASK_1, ensure_durable=True).rev == rev_after_claim  # type: ignore[union-attr]
    persisted_lease = read_task_lease(
        env.layout, storage=env.storage, task_id=_TASK_1, fencing_token=kernel.FencingToken(1)
    )
    assert persisted_lease is not None and persisted_lease.lease_seq == 4

    # Non-monotonic explicit lease_seq rejected cleanly.
    bad_seq = env.service.renew_attempt_lease(
        RenewLeaseRequest(
            task_id=_TASK_1,
            attempt_id=claim_res.active_claim.attempt_id,
            fencing_token=claim_res.active_claim.fencing_token,
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            clock_observation=_clock_obs("obs-bad-seq", at=_UTC + timedelta(seconds=25)),
            lease_seq=3,
            lease_ttl_seconds=120.0,
            renewed_at=_UTC + timedelta(seconds=25),
        ),
        actor=_agent_actor(),
    )
    assert bad_seq.status == "conflict"

    # 3. authorize_launch switches to starting / holder_bound.
    auth_res = env.service.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=_TASK_1,
            tx_id=kernel.TxId("tx-auth-full"),
            attempt_id=claim_res.active_claim.attempt_id,
            fencing_token=claim_res.active_claim.fencing_token,
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            launch_id=_LAUNCH_1,
            launch_handoff_timeout_seconds=45.0,
            caller_clock=_clock_obs("obs-auth-full", at=_UTC + timedelta(seconds=30)),
            updated_at=_UTC + timedelta(seconds=30),
        ),
        actor=_agent_actor(),
    )
    assert auth_res.status == "authorized"
    assert auth_res.task is not None and auth_res.task.rev == kernel.Revision(rev_after_claim.value + 1)
    assert auth_res.active_claim is not None
    assert auth_res.active_claim.authority_mode is kernel.AuthorityMode.HOLDER_BOUND
    assert auth_res.active_claim.clock_evidence is None
    assert auth_res.active_claim.initial_lease_expires_at is None
    assert auth_res.task.current_attempt is not None
    assert auth_res.task.current_attempt.phase == "starting"
    assert auth_res.task.current_attempt.launch_id == _LAUNCH_1
    assert auth_res.task.current_attempt.launch_consumed is False
    assert auth_res.decision is not None
    assert auth_res.decision.subject_kind is kernel.TxSubjectKind.AUTHORIZE_LAUNCH
    assert auth_res.decision.op_kind == "authorize_launch"

    # Re-authorizing with a different launch_id is rejected.
    reauth = env.service.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=_TASK_1,
            tx_id=kernel.TxId("tx-auth-other"),
            attempt_id=claim_res.active_claim.attempt_id,
            fencing_token=claim_res.active_claim.fencing_token,
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            launch_id=_LAUNCH_2,
            launch_handoff_timeout_seconds=45.0,
            updated_at=_UTC + timedelta(seconds=31),
        ),
        actor=_agent_actor(),
    )
    assert reauth.status == "rejected"

    # 4. renew_attempt_lease strictly rejected after holder_bound / starting.
    post_auth_renew = env.service.renew_attempt_lease(
        RenewLeaseRequest(
            task_id=_TASK_1,
            attempt_id=claim_res.active_claim.attempt_id,
            fencing_token=claim_res.active_claim.fencing_token,
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            lease_ttl_seconds=120.0,
            renewed_at=_UTC + timedelta(seconds=35),
        ),
        actor=_agent_actor(),
    )
    assert post_auth_renew.status == "rejected"

    # 5. consume_launch: ONLY 10(SH) -> 50(EX) -> 81(EX), zero 30/40/60/local!
    claimant = _make_claimant(_TASK_1, claim_res.active_claim.attempt_id, kernel.FencingToken(1), _LAUNCH_1)
    env.hierarchy.clear()
    first = env.service.consume_launch(
        claimant,
        actor=_runner_actor(),
        updated_at=_UTC + timedelta(seconds=40),
    )
    assert first.status is kernel.ConsumeLaunchStatus.FIRST_GRANTED
    assert first.status.value == "first_granted"
    assert first.winner_claimant == claimant
    assert first.winner_proof is not None
    assert set(first.winner_proof.keys()) == {"cell_incarnation", "rev", "tx_id", "commit_nonce"}
    assert first.task is not None and first.decision is not None
    assert first.winner_proof["cell_incarnation"] == first.task.cell_incarnation.value
    assert first.winner_proof["rev"] == first.task.rev.value
    assert first.winner_proof["tx_id"] == first.decision.tx_id.value
    assert first.winner_proof["commit_nonce"] == first.decision.commit_nonce
    assert first.revocation_proof is None
    assert first.task is not None and first.task.current_attempt is not None
    assert first.task.current_attempt.launch_consumed is True
    assert first.task.current_attempt.launch_claimant == claimant
    assert first.decision is not None
    assert first.decision.op_kind == "consume_launch"

    consume_ranks = {rank for _dom, rank, _mode, _p in env.hierarchy.acquisitions}
    assert all(dom == "shared" for dom, _r, _m, _p in env.hierarchy.acquisitions)
    assert SHARED_LOCK_RANKS["DEPENDENCY_GRAPH"] not in consume_ranks
    assert SHARED_LOCK_RANKS["GROUP"] not in consume_ranks
    assert SHARED_LOCK_RANKS["GATHER"] not in consume_ranks
    assert consume_ranks <= {
        SHARED_LOCK_RANKS["SCHEMA"],
        SHARED_LOCK_RANKS["TASK"],
        SHARED_LOCK_RANKS["SCOPE_SHARD"],
    }

    # Exact same claimant retry after lost reply MUST return already_consumed!
    retry = env.service.consume_launch(
        claimant,
        actor=_runner_actor(),
        updated_at=_UTC + timedelta(seconds=41),
    )
    assert retry.status is kernel.ConsumeLaunchStatus.ALREADY_CONSUMED
    assert retry.status.value == "already_consumed"
    assert retry.winner_claimant == claimant

    # Second distinct runner claimant MUST also return already_consumed with original winner_claimant.
    other_claimant = _make_claimant(
        _TASK_1,
        claim_res.active_claim.attempt_id,
        kernel.FencingToken(1),
        _LAUNCH_1,
        nonce=_NONCE_2,
    )
    second = env.service.consume_launch(
        other_claimant,
        actor=_runner_actor(),
        updated_at=_UTC + timedelta(seconds=42),
    )
    assert second.status is kernel.ConsumeLaunchStatus.ALREADY_CONSUMED
    assert second.winner_claimant == claimant


def test_consume_launch_revoked_and_unknown_and_13_field_claimant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _ClaimEnv(tmp_path / ".qexp")
    env.register_machine()
    env.create_group()
    env.create_task()

    # LaunchClaimant enforces all 13 fields including host_id.
    import dataclasses

    assert len(dataclasses.fields(kernel.LaunchClaimant)) == 13
    assert "host_id" in {f.name for f in dataclasses.fields(kernel.LaunchClaimant)}
    with pytest.raises(kernel.ValidationError):
        _make_claimant(_TASK_1, kernel.AttemptId(_TASK_1, 1), kernel.FencingToken(1), _LAUNCH_1, host_id="bad")  # type: ignore[arg-type]

    # Missing task without tombstone -> unknown (cannot prove revocation).
    missing_claimant = _make_claimant(_TASK_2, kernel.AttemptId(_TASK_2, 1), kernel.FencingToken(1), _LAUNCH_1)
    missing = env.service.consume_launch(missing_claimant, actor=_runner_actor())
    assert missing.status is kernel.ConsumeLaunchStatus.UNKNOWN
    assert missing.revocation_proof is None
    assert missing.reason is not None

    # Active starting attempt with wrong launch_id -> revoked with active_claim_mismatch proof.
    claim_res, auth_res, claimant = env.claim_and_authorize()
    wrong_launch = _make_claimant(_TASK_1, claim_res.active_claim.attempt_id, kernel.FencingToken(1), _LAUNCH_2)
    revoked_mismatch = env.service.consume_launch(wrong_launch, actor=_runner_actor())
    assert revoked_mismatch.status is kernel.ConsumeLaunchStatus.REVOKED
    assert revoked_mismatch.revocation_proof is not None
    assert revoked_mismatch.revocation_proof["proof_kind"] == "active_claim_mismatch"
    assert revoked_mismatch.revocation_proof["reason"] == "launch_id_mismatch"
    assert revoked_mismatch.revocation_proof["active_launch_id"] == _LAUNCH_1.value

    # Wrong project_id -> revoked.
    wrong_proj = _make_claimant(
        _TASK_1,
        claim_res.active_claim.attempt_id,
        kernel.FencingToken(1),
        _LAUNCH_1,
        project_id=kernel.ProjectId("other-project"),
    )
    assert env.service.consume_launch(wrong_proj, actor=_runner_actor()).status is kernel.ConsumeLaunchStatus.REVOKED

    # Tombstoned task -> revoked with tombstone revocation_proof.
    env.tasks.write_tombstone(
        TaskTombstone(
            task_id=_TASK_2,
            cleanup_obligation_id=kernel.OperationId("obl-clean-1"),
            cleaned_at=_UTC_ISO,
            cleaned_by_machine=_MACHINE,
            final_task_rev=kernel.Revision(3),
            required_machines=(_MACHINE,),
            last_attempt_number=1,
            fencing_epoch=2,
        )
    )
    tomb_res = env.service.consume_launch(missing_claimant, actor=_runner_actor())
    assert tomb_res.status is kernel.ConsumeLaunchStatus.REVOKED
    assert tomb_res.revocation_proof is not None
    assert tomb_res.revocation_proof["reason"] == "task_cleaned"
    assert tomb_res.revocation_proof["final_task_rev"] == 3

    # Durability error -> unknown (never grants!).
    orig_read_latest = storage.VersionedCasCell.read_latest

    def _indeterminate(self: storage.VersionedCasCell, *, ensure_durable: bool = False):
        if self.cell_dir == env.layout.task_dir(_TASK_1):
            return storage.CellReadIndeterminate("injected_estale")
        return orig_read_latest(self, ensure_durable=ensure_durable)

    monkeypatch.setattr(storage.VersionedCasCell, "read_latest", _indeterminate)
    unknown_res = env.service.consume_launch(claimant, actor=_runner_actor())
    assert unknown_res.status is kernel.ConsumeLaunchStatus.UNKNOWN
    assert unknown_res.status.value == "unknown"
    assert unknown_res.winner_claimant is None
    assert unknown_res.reason is not None

    # CAS Unknown during consume_launch -> unknown (never grants!).
    monkeypatch.setattr(storage.VersionedCasCell, "read_latest", orig_read_latest)
    orig_cas = storage.VersionedCasCell.cas_publish

    def _cas_unknown(self: storage.VersionedCasCell, *args: Any, **kwargs: Any):
        if self.cell_dir == env.layout.task_dir(_TASK_1):
            return storage.Unknown(stage="verify_unknown", reason="injected_verify_unknown")
        return orig_cas(self, *args, **kwargs)

    monkeypatch.setattr(storage.VersionedCasCell, "cas_publish", _cas_unknown)
    unknown_cas = env.service.consume_launch(claimant, actor=_runner_actor())
    assert unknown_cas.status is kernel.ConsumeLaunchStatus.UNKNOWN
    assert unknown_cas.winner_claimant is None
    assert unknown_cas.reason is not None


def test_replay_idempotency_and_mismatch_conflicts(tmp_path: Path) -> None:
    env = _ClaimEnv(tmp_path / ".qexp")
    env.register_machine()
    env.create_group()
    env.create_task()

    claim_req = CommitClaimRequest(
        task_id=_TASK_1,
        tx_id=kernel.TxId("tx-replay-claim"),
        machine_name=_MACHINE,
        acquisition_id=_ACQ_1,
        assigned_gpus=(0, 1),
        clock_observation=_clock_obs(),
        lease_ttl_seconds=120.0,
        updated_at=_UTC,
    )
    c1 = env.service.commit_claim(claim_req, actor=_agent_actor())
    assert c1.status == "committed"
    c2 = env.service.commit_claim(claim_req, actor=_agent_actor())
    assert c2.status == "replayed"
    assert c2.task is not None and c1.task is not None
    assert c2.task.rev == c1.task.rev
    assert c2.task.fencing_epoch == c1.task.fencing_epoch == 1
    assert c2.decision == c1.decision

    # Mismatched input on same tx_id raises ConflictError.
    with pytest.raises(kernel.ConflictError):
        env.service.commit_claim(replace(claim_req, acquisition_id=_ACQ_2), actor=_agent_actor())

    auth_req = AuthorizeLaunchRequest(
        task_id=_TASK_1,
        tx_id=kernel.TxId("tx-replay-auth"),
        attempt_id=c1.active_claim.attempt_id,  # type: ignore[union-attr]
        fencing_token=c1.active_claim.fencing_token,  # type: ignore[union-attr]
        machine_name=_MACHINE,
        acquisition_id=_ACQ_1,
        launch_id=_LAUNCH_1,
        launch_handoff_timeout_seconds=30.0,
        caller_clock=_clock_obs("obs-replay-auth", at=_UTC + timedelta(seconds=5)),
        updated_at=_UTC + timedelta(seconds=5),
    )
    a1 = env.service.authorize_launch(auth_req, actor=_agent_actor())
    assert a1.status == "authorized"
    a2 = env.service.authorize_launch(auth_req, actor=_agent_actor())
    assert a2.status == "replayed"
    assert a2.task is not None and a1.task is not None and a2.task.rev == a1.task.rev
    with pytest.raises(kernel.ConflictError):
        env.service.authorize_launch(replace(auth_req, launch_id=_LAUNCH_2), actor=_agent_actor())

    close_req = CloseUnconsumedLaunchRequest(
        task_id=_TASK_1,
        tx_id=kernel.TxId("tx-replay-close"),
        attempt_id=c1.active_claim.attempt_id,  # type: ignore[union-attr]
        fencing_token=c1.active_claim.fencing_token,  # type: ignore[union-attr]
        machine_name=_MACHINE,
        acquisition_id=_ACQ_1,
        launch_id=_LAUNCH_1,
        reason="runner_died_before_consume",
        updated_at=_UTC + timedelta(seconds=10),
    )
    cl1 = env.service.close_unconsumed_launch(close_req, actor=_agent_actor())
    assert cl1.status == "closed_unconsumed"
    assert cl1.release_due is not None
    cl2 = env.service.close_unconsumed_launch(close_req, actor=_agent_actor())
    assert cl2.status == "replayed"
    assert cl2.release_due == cl1.release_due
    assert cl2.task is not None and cl1.task is not None and cl2.task.rev == cl1.task.rev
    with pytest.raises(kernel.ConflictError):
        env.service.close_unconsumed_launch(replace(close_req, reason="different_reason"), actor=_agent_actor())


def test_close_unconsumed_vs_consume_race_both_orders(tmp_path: Path) -> None:
    # Order 1: close_unconsumed_launch wins first -> ReleaseDue created, later consume_launch returns REVOKED.
    env1 = _ClaimEnv(tmp_path / "order1" / ".qexp")
    env1.register_machine()
    env1.create_group()
    env1.create_task()
    claim1, _auth1, claimant1 = env1.claim_and_authorize()
    env1.sink.batches.clear()

    close_res = env1.service.close_unconsumed_launch(
        CloseUnconsumedLaunchRequest(
            task_id=_TASK_1,
            tx_id=kernel.TxId("tx-close-first"),
            attempt_id=claim1.active_claim.attempt_id,
            fencing_token=claim1.active_claim.fencing_token,
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            launch_id=_LAUNCH_1,
            reason="pending_only_dead",
            updated_at=_UTC + timedelta(seconds=10),
        ),
        actor=_agent_actor(),
    )
    assert close_res.status == "closed_unconsumed"
    assert close_res.release_due is not None
    assert close_res.task is not None
    assert close_res.task.phase == "failed"
    assert close_res.task.active_claim is None
    assert close_res.task.current_attempt is None
    assert close_res.task.fencing_epoch == 2
    assert close_res.task.last_archive_ref is not None
    assert (env1.layout.shared_root / close_res.task.last_archive_ref.attempt_ref).is_file()
    assert (env1.layout.shared_root / close_res.task.last_archive_ref.claim_ref).is_file()
    assert close_res.decision is not None
    assert close_res.decision.subject_kind is kernel.TxSubjectKind.TERMINAL_ATTEMPT
    assert close_res.decision.summary["launch_was_unconsumed"] is True
    rel = env1.tasks.read_release_due(_TASK_1, close_res.release_due.effect_id, ensure_durable=True)
    assert rel == close_res.release_due
    assert len(env1.sink.flat) == 1
    assert isinstance(env1.sink.flat[0], TaskUpsertedEvent)
    assert env1.sink.flat[0].entered_terminal is True

    late_consume = env1.service.consume_launch(claimant1, actor=_runner_actor())
    assert late_consume.status is kernel.ConsumeLaunchStatus.REVOKED
    assert late_consume.revocation_proof is not None
    assert late_consume.revocation_proof["proof_kind"] == "tx_decision"
    assert late_consume.revocation_proof["launch_was_unconsumed"] is True
    assert late_consume.revocation_proof["decision_op_kind"] == "close_unconsumed"

    # Closing an already closed task returns not_active.
    second_close = env1.service.close_unconsumed_launch(
        CloseUnconsumedLaunchRequest(
            task_id=_TASK_1,
            tx_id=kernel.TxId("tx-close-again"),
            attempt_id=claim1.active_claim.attempt_id,
            fencing_token=claim1.active_claim.fencing_token,
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            launch_id=_LAUNCH_1,
        ),
        actor=_agent_actor(),
    )
    assert second_close.status == "not_active"

    # Order 2: consume_launch wins first -> close_unconsumed_launch returns already_consumed with zero ReleaseDue.
    env2 = _ClaimEnv(tmp_path / "order2" / ".qexp")
    env2.register_machine()
    env2.create_group()
    env2.create_task()
    claim2, _auth2, claimant2 = env2.claim_and_authorize()

    win_consume = env2.service.consume_launch(claimant2, actor=_runner_actor())
    assert win_consume.status is kernel.ConsumeLaunchStatus.FIRST_GRANTED
    rev_before = env2.tasks.read_task(_TASK_1, ensure_durable=True).rev  # type: ignore[union-attr]

    late_close = env2.service.close_unconsumed_launch(
        CloseUnconsumedLaunchRequest(
            task_id=_TASK_1,
            tx_id=kernel.TxId("tx-close-late"),
            attempt_id=claim2.active_claim.attempt_id,
            fencing_token=claim2.active_claim.fencing_token,
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            launch_id=_LAUNCH_1,
        ),
        actor=_agent_actor(),
    )
    assert late_close.status == "already_consumed"
    assert late_close.winner_claimant == claimant2
    assert late_close.release_due is None
    after_task = env2.tasks.read_task(_TASK_1, ensure_durable=True)
    assert after_task is not None
    assert after_task.rev == rev_before
    assert after_task.pending_releases.total_pending_count == 0
    assert after_task.phase == "running"

    # Order 3: terminate_running=True -> close_unconsumed_launch transitions Task to cancelled;
    # authorize_launch rejects when terminate_running=True.
    env3 = _ClaimEnv(tmp_path / "order3" / ".qexp")
    env3.register_machine()
    env3.create_group()
    env3.create_task()
    claim3, _auth3, _claimant3 = env3.claim_and_authorize()
    t3 = env3.tasks.read_task(_TASK_1, ensure_durable=True)
    assert t3 is not None and t3.rev is not None
    term_task = replace(t3, control=replace(t3.control, terminate_running=True))
    env3.tx.run_cell_tx(
        locks=(LockSpec(env3.locks.task_key(_TASK_1), mode="exclusive"),),
        scope_touches=(),
        cell=env3.tasks.cell(_TASK_1),
        expected_rev=kernel.ExpectedRevision(t3.rev),
        tx_id=kernel.TxId("tx-set-term"),
        build_payload=lambda _snap: (term_task.to_payload(), ()),
        actor=_agent_actor(),
        updated_at=_UTC + timedelta(seconds=6),
    )
    cancel_close = env3.service.close_unconsumed_launch(
        CloseUnconsumedLaunchRequest(
            task_id=_TASK_1,
            tx_id=kernel.TxId("tx-close-cancel"),
            attempt_id=claim3.active_claim.attempt_id,
            fencing_token=claim3.active_claim.fencing_token,
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            launch_id=_LAUNCH_1,
            updated_at=_UTC + timedelta(seconds=7),
        ),
        actor=_agent_actor(),
    )
    assert cancel_close.status == "closed_unconsumed"
    assert cancel_close.task is not None and cancel_close.task.phase == "cancelled"

    env4 = _ClaimEnv(tmp_path / "order4" / ".qexp")
    env4.register_machine()
    env4.create_group()
    env4.create_task()
    claim4 = env4.service.commit_claim(
        CommitClaimRequest(
            task_id=_TASK_1,
            tx_id=kernel.TxId("tx-claim-4"),
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            assigned_gpus=(0, 1),
            clock_observation=_clock_obs("obs-4"),
            lease_ttl_seconds=120.0,
            updated_at=_UTC,
        ),
        actor=_agent_actor(),
    )
    assert claim4.status == "committed" and claim4.task is not None and claim4.task.rev is not None
    term4 = replace(claim4.task, control=replace(claim4.task.control, terminate_running=True))
    env4.tx.run_cell_tx(
        locks=(LockSpec(env4.locks.task_key(_TASK_1), mode="exclusive"),),
        scope_touches=(),
        cell=env4.tasks.cell(_TASK_1),
        expected_rev=kernel.ExpectedRevision(claim4.task.rev),
        tx_id=kernel.TxId("tx-term-4"),
        build_payload=lambda _snap: (term4.to_payload(), ()),
        actor=_agent_actor(),
        updated_at=_UTC + timedelta(seconds=2),
    )
    assert (
        env4.service.authorize_launch(
            AuthorizeLaunchRequest(
                task_id=_TASK_1,
                tx_id=kernel.TxId("tx-auth-4"),
                attempt_id=claim4.active_claim.attempt_id,  # type: ignore[union-attr]
                fencing_token=claim4.active_claim.fencing_token,  # type: ignore[union-attr]
                machine_name=_MACHINE,
                acquisition_id=_ACQ_1,
                launch_id=_LAUNCH_1,
                launch_handoff_timeout_seconds=30.0,
                updated_at=_UTC + timedelta(seconds=3),
            ),
            actor=_agent_actor(),
        ).status
        == "rejected"
    )


def test_capability_denial_matrix(tmp_path: Path) -> None:
    env = _ClaimEnv(tmp_path / ".qexp")
    env.register_machine()
    env.create_group()
    env.create_task()
    attempt_id = kernel.AttemptId(_TASK_1, 1)

    claim_req = CommitClaimRequest(
        task_id=_TASK_1,
        tx_id=kernel.TxId("tx-cap-claim"),
        machine_name=_MACHINE,
        acquisition_id=_ACQ_1,
        assigned_gpus=(0, 1),
        clock_observation=_clock_obs(),
    )
    renew_req = RenewLeaseRequest(
        task_id=_TASK_1,
        attempt_id=attempt_id,
        fencing_token=kernel.FencingToken(1),
        machine_name=_MACHINE,
        acquisition_id=_ACQ_1,
        clock_observation=_clock_obs("obs-cap-renew"),
        lease_ttl_seconds=60.0,
    )
    auth_req = AuthorizeLaunchRequest(
        task_id=_TASK_1,
        tx_id=kernel.TxId("tx-cap-auth"),
        attempt_id=attempt_id,
        fencing_token=kernel.FencingToken(1),
        machine_name=_MACHINE,
        acquisition_id=_ACQ_1,
        launch_id=_LAUNCH_1,
        caller_clock=_clock_obs("obs-cap-auth"),
    )
    close_req = CloseUnconsumedLaunchRequest(
        task_id=_TASK_1,
        tx_id=kernel.TxId("tx-cap-close"),
        attempt_id=attempt_id,
        fencing_token=kernel.FencingToken(1),
        machine_name=_MACHINE,
        acquisition_id=_ACQ_1,
        launch_id=_LAUNCH_1,
    )
    claimant = _make_claimant(_TASK_1, attempt_id, kernel.FencingToken(1), _LAUNCH_1)

    for denied_actor in (_runner_actor(), _cli_actor(), _drain_actor(), _worker_actor(kernel.PrincipalKind.CLI_DRAIN)):
        with pytest.raises(kernel.CapabilityDeniedError):
            env.service.commit_claim(claim_req, actor=denied_actor)
        with pytest.raises(kernel.CapabilityDeniedError):
            env.service.renew_attempt_lease(renew_req, actor=denied_actor)
        with pytest.raises(kernel.CapabilityDeniedError):
            env.service.authorize_launch(auth_req, actor=denied_actor)
    for denied_close_actor in (_runner_actor(), _cli_actor()):
        with pytest.raises(kernel.CapabilityDeniedError):
            env.service.close_unconsumed_launch(close_req, actor=denied_close_actor)

    for denied_consumer in (
        _agent_actor(),
        _cli_actor(),
        _drain_actor(),
        _worker_actor(kernel.PrincipalKind.LIVE_AGENT),
        _worker_actor(kernel.PrincipalKind.CLI_DRAIN),
    ):
        with pytest.raises(kernel.CapabilityDeniedError):
            env.service.consume_launch(claimant, actor=denied_consumer)

    # WORKER(LIVE_AGENT) is allowed commit_claim -> authorize_launch, and RUNNER is allowed consume_launch.
    env.now_utc = datetime.now(timezone.utc)
    claim_req = replace(claim_req, clock_observation=_clock_obs(at=env.now_utc))
    auth_req = replace(auth_req, caller_clock=_clock_obs("obs-cap-auth", at=env.now_utc))
    w_actor = _worker_actor(kernel.PrincipalKind.LIVE_AGENT)
    assert env.service.commit_claim(claim_req, actor=w_actor).status == "committed"
    assert env.service.authorize_launch(auth_req, actor=w_actor).status == "authorized"
    assert (
        env.service.consume_launch(claimant, actor=_runner_actor()).status is kernel.ConsumeLaunchStatus.FIRST_GRANTED
    )


def test_commit_claim_blockers_and_gather_overlay_clear(tmp_path: Path) -> None:
    env = _ClaimEnv(tmp_path / ".qexp")
    env.register_machine()
    env.register_machine(_MACHINE_2)
    env.create_group(machines=(_MACHINE, _MACHINE_2))

    # cleanup_pending blocks claim.
    t_clean = env.create_task(kernel.TaskId("000000000011"), cleanup_pending=True)
    res_clean = env.service.commit_claim(
        CommitClaimRequest(
            task_id=t_clean.task_id,
            tx_id=kernel.TxId("tx-blk-clean"),
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            assigned_gpus=(0, 1),
            clock_observation=_clock_obs(),
        ),
        actor=_agent_actor(),
    )
    assert res_clean.status == "rejected"

    # Active task_cleanup obligation blocks claim even when cleanup_pending is False.
    t_obl = env.create_task(kernel.TaskId("000000000012"))
    enq = env.obligations.enqueue_obligation(
        obligation_id=kernel.OperationId("obl-cleanup-12"),
        obligation_kind="task_cleanup",
        target_id=t_obl.task_id.value,
        tx_id=kernel.TxId("tx-enq-12"),
        actor=_cli_actor(),
        draining_eligible=True,
        created_at=_UTC,
    )
    assert enq.status == "committed"
    res_obl = env.service.commit_claim(
        CommitClaimRequest(
            task_id=t_obl.task_id,
            tx_id=kernel.TxId("tx-blk-obl"),
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            assigned_gpus=(0, 1),
            clock_observation=_clock_obs(),
        ),
        actor=_agent_actor(),
    )
    assert res_obl.status == "rejected"

    # Paused and cancelled tasks blocked.
    t_paused = env.create_task(kernel.TaskId("000000000013"), paused=True)
    assert (
        env.service.commit_claim(
            CommitClaimRequest(
                task_id=t_paused.task_id,
                tx_id=kernel.TxId("tx-blk-pause"),
                machine_name=_MACHINE,
                acquisition_id=_ACQ_1,
                assigned_gpus=(0, 1),
                clock_observation=_clock_obs(),
            ),
            actor=_agent_actor(),
        ).status
        == "rejected"
    )
    t_cancelled = env.create_task(kernel.TaskId("000000000014"), cancellation_requested_at=_UTC_ISO)
    assert (
        env.service.commit_claim(
            CommitClaimRequest(
                task_id=t_cancelled.task_id,
                tx_id=kernel.TxId("tx-blk-cancel"),
                machine_name=_MACHINE,
                acquisition_id=_ACQ_1,
                assigned_gpus=(0, 1),
                clock_observation=_clock_obs(),
            ),
            actor=_agent_actor(),
        ).status
        == "rejected"
    )

    # Retired registration blocks claim.
    t_ret = env.create_task(
        kernel.TaskId("000000000015"),
        group_name=None,
        placement=kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_MACHINE_2,)),
    )
    from qqtools.plugins.qexp.project.registration import RegistrationRenewRequest

    env.regs.validate_and_renew_registration(
        RegistrationRenewRequest(
            machine_name=_MACHINE_2,
            runtime_id=_RUNTIME,
            registration_generation=_REG_GEN,
            lease_ttl_seconds=10.0,
            now_utc=_UTC,
        ),
        actor=_cli_actor(machine=_MACHINE_2),
    )
    ret_clock = _clock_obs("obs-ret")
    env.regs.retire_machine(
        RetireMachineRequest(
            machine_name=_MACHINE_2,
            expected_generation=_REG_GEN,
            reason="retired",
            now_utc=_UTC + timedelta(days=1),
            now_monotonic=ret_clock.monotonic_observed_at,
        ),
        reclaimer_clock=ret_clock,
        actor=_cli_actor(machine=_MACHINE_2),
    )
    assert (
        env.service.commit_claim(
            CommitClaimRequest(
                task_id=t_ret.task_id,
                tx_id=kernel.TxId("tx-blk-retired"),
                machine_name=_MACHINE_2,
                acquisition_id=_ACQ_2,
                assigned_gpus=(0, 1),
                clock_observation=_clock_obs("obs-ret-claim"),
            ),
            actor=_agent_actor(machine=_MACHINE_2),
        ).status
        == "rejected"
    )

    # Active Gather overlay cleared when claiming the gathered task; competitor blocked.
    t_gather = env.create_task(kernel.TaskId("000000000016"), requested_gpus=2)
    t_comp = env.create_task(kernel.TaskId("000000000017"), requested_gpus=1)
    armed = env.gathers.arm_gather(
        ArmGatherRequest(machine_name=_MACHINE, task_id=t_gather.task_id),
        actor=_cli_actor(),
    )
    assert armed.status == "armed"
    assert env.gathers.read_gather_slot(_MACHINE).phase == "ACTIVE"
    assert env.tasks.read_task(t_gather.task_id).scheduling.gather is not None  # type: ignore[union-attr]

    # Competitor GPU claim blocked without surplus proof.
    comp_res = env.service.commit_claim(
        CommitClaimRequest(
            task_id=t_comp.task_id,
            tx_id=kernel.TxId("tx-comp-blocked"),
            machine_name=_MACHINE,
            acquisition_id=_ACQ_2,
            assigned_gpus=(0,),
            clock_observation=_clock_obs("obs-comp"),
        ),
        actor=_agent_actor(),
    )
    assert comp_res.status == "rejected"

    # Claiming the gathered task clears both overlay and slot to IDLE and emits GatherSlotUpdatedEvent.
    env.sink.batches.clear()
    env.hierarchy.clear()
    g_claim = env.service.commit_claim(
        CommitClaimRequest(
            task_id=t_gather.task_id,
            tx_id=kernel.TxId("tx-claim-gathered"),
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            assigned_gpus=(0, 1),
            clock_observation=_clock_obs("obs-gclaim"),
            lease_ttl_seconds=120.0,
            updated_at=_UTC,
        ),
        actor=_agent_actor(),
    )
    assert g_claim.status == "committed"
    assert g_claim.task is not None and g_claim.task.scheduling.gather is None
    assert g_claim.gather_slot is not None and g_claim.gather_slot.phase == "IDLE"
    assert env.gathers.read_gather_slot(_MACHINE).phase == "IDLE"
    assert all(rank != SHARED_LOCK_RANKS["DEPENDENCY_GRAPH"] for _dom, rank, _mode, _p in env.hierarchy.acquisitions)
    assert any(rank == SHARED_LOCK_RANKS["GATHER"] for _dom, rank, _mode, _p in env.hierarchy.acquisitions)
    gather_fence = env.scopes.read_scope_fence(kernel.ScopeKey(f"ready:gather.{_MACHINE.value}"))
    assert gather_fence is not None and "tx-claim-gathered" in gather_fence.pending
    assert any(isinstance(ev, GatherSlotUpdatedEvent) and ev.phase == "IDLE" for ev in env.sink.flat)
    assert any(isinstance(ev, TaskUpsertedEvent) and ev.task_id == t_gather.task_id for ev in env.sink.flat)


def _seed_submission(
    env: _ClaimEnv,
    op_id: kernel.OperationId,
    task_id: kernel.TaskId,
    *,
    target_state: str | None = None,
) -> kernel.OperationId:
    item = SubmissionTaskPlanItem(
        task_id=task_id,
        name=f"task-{task_id.value}",
        group_seq_offset=0,
        placement=kernel.TaskPlacement(kernel.PlacementMode.GROUP),
        spec_ref=TaskSpecRef(
            lane=kernel.Lane.GPU,
            requested_gpus=2,
            requested_cpus=None,
            working_directory="/tmp",
            spec_digest=kernel.Digest("b" * 64),
            inline_spec={"command": ["python", "train.py"]},
        ),
    )
    manifest = env.submissions.prepare_pages_and_manifest(
        operation_id=op_id,
        idempotency_key=f"idem-{op_id.value}",
        raw_request_digest=kernel.Digest("c" * 64),
        items=(item,),
        target_group=_GROUP,
        actor=_cli_actor(),
        updated_at=_UTC,
    )
    if target_state is not None:
        env.submissions.transition_manifest_state(
            op_id,
            expected_rev=manifest.rev,
            target_state=target_state,  # type: ignore[arg-type]
            tx_id=kernel.TxId(f"tx-sub-{op_id.value}"),
            committed_at=_UTC if target_state == "COMMITTED" else None,
            aborted_reason="aborted_by_test" if target_state == "ABORTED" else None,
            actor=_cli_actor(),
            updated_at=_UTC,
        )
    return op_id


def test_commit_claim_submission_dependencies_and_registration(tmp_path: Path) -> None:
    env = _ClaimEnv(tmp_path / ".qexp")
    env.create_group(machines=(_MACHINE, _MACHINE_2))

    # P0 #1(c): missing registration (unregistered machine) MUST be rejected.
    t_unreg = env.create_task(kernel.TaskId("000000000021"))
    unreg_res = env.service.commit_claim(
        CommitClaimRequest(
            task_id=t_unreg.task_id,
            tx_id=kernel.TxId("tx-unreg"),
            machine_name=_MACHINE_2,
            acquisition_id=_ACQ_2,
            assigned_gpus=(0, 1),
            clock_observation=_clock_obs("obs-unreg"),
        ),
        actor=_agent_actor(machine=_MACHINE_2),
    )
    assert unreg_res.status == "rejected"
    assert unreg_res.reason is not None and unreg_res.reason.code == "machine_not_registered"

    env.register_machine()

    # P0 #1(a): PREPARED and ABORTED submission drafts rejected; COMMITTED accepted.
    op_prep = _seed_submission(env, kernel.OperationId("sub-prep-1"), kernel.TaskId("000000000022"))
    t_prep = env.create_task(kernel.TaskId("000000000022"), submission_op_id=op_prep)
    prep_res = env.service.commit_claim(
        CommitClaimRequest(
            task_id=t_prep.task_id,
            tx_id=kernel.TxId("tx-sub-prep"),
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            assigned_gpus=(0, 1),
            clock_observation=_clock_obs("obs-prep"),
            updated_at=_UTC,
        ),
        actor=_agent_actor(),
    )
    assert prep_res.status == "rejected"
    assert prep_res.reason is not None and prep_res.reason.code == "submission_not_committed"

    op_abort = _seed_submission(
        env, kernel.OperationId("sub-abort-1"), kernel.TaskId("000000000023"), target_state="ABORTED"
    )
    t_abort = env.create_task(kernel.TaskId("000000000023"), submission_op_id=op_abort)
    abort_res = env.service.commit_claim(
        CommitClaimRequest(
            task_id=t_abort.task_id,
            tx_id=kernel.TxId("tx-sub-abort"),
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            assigned_gpus=(0, 1),
            clock_observation=_clock_obs("obs-abort"),
            updated_at=_UTC,
        ),
        actor=_agent_actor(),
    )
    assert abort_res.status == "rejected"
    assert abort_res.reason is not None and abort_res.reason.code == "submission_aborted"

    op_ok = _seed_submission(
        env, kernel.OperationId("sub-ok-1"), kernel.TaskId("000000000024"), target_state="COMMITTED"
    )
    t_ok = env.create_task(kernel.TaskId("000000000024"), submission_op_id=op_ok)
    ok_res = env.service.commit_claim(
        CommitClaimRequest(
            task_id=t_ok.task_id,
            tx_id=kernel.TxId("tx-sub-ok"),
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            assigned_gpus=(0, 1),
            clock_observation=_clock_obs("obs-ok"),
            updated_at=_UTC,
        ),
        actor=_agent_actor(),
    )
    assert ok_res.status == "committed"

    # P0 #1(b): dependency readiness checked WITHOUT Rank 30 lock acquisition.
    p_queued = env.create_task(kernel.TaskId("000000000031"), phase="queued")
    p_running = env.create_task(kernel.TaskId("000000000032"), phase="running")
    p_failed = env.create_task(kernel.TaskId("000000000033"), phase="failed")
    p_ok = env.create_task(kernel.TaskId("000000000034"), phase="succeeded")
    p_missing = kernel.TaskId("000000000035")

    for idx, prereq_id in enumerate((p_queued.task_id, p_running.task_id, p_failed.task_id, p_missing), start=1):
        dep_task = env.create_task(kernel.TaskId(f"00000000004{idx}"), depends_on_task_ids=(prereq_id,))
        env.hierarchy.clear()
        dep_res = env.service.commit_claim(
            CommitClaimRequest(
                task_id=dep_task.task_id,
                tx_id=kernel.TxId(f"tx-dep-blk-{idx}"),
                machine_name=_MACHINE,
                acquisition_id=_ACQ_1,
                assigned_gpus=(0, 1),
                clock_observation=_clock_obs(f"obs-dep-blk-{idx}"),
                updated_at=_UTC,
            ),
            actor=_agent_actor(),
        )
        assert dep_res.status == "rejected"
        assert dep_res.reason is not None and dep_res.reason.code == "dependency_blocked"
        assert all(rank != SHARED_LOCK_RANKS["DEPENDENCY_GRAPH"] for _d, rank, _m, _p in env.hierarchy.acquisitions)

    # Succeeded prerequisite allows claim with zero Rank 30 acquisition.
    dep_ready = env.create_task(kernel.TaskId("000000000049"), depends_on_task_ids=(p_ok.task_id,))
    env.hierarchy.clear()
    dep_ok = env.service.commit_claim(
        CommitClaimRequest(
            task_id=dep_ready.task_id,
            tx_id=kernel.TxId("tx-dep-ok"),
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            assigned_gpus=(0, 1),
            clock_observation=_clock_obs("obs-dep-ok"),
            updated_at=_UTC,
        ),
        actor=_agent_actor(),
    )
    assert dep_ok.status == "committed"
    assert all(rank != SHARED_LOCK_RANKS["DEPENDENCY_GRAPH"] for _d, rank, _m, _p in env.hierarchy.acquisitions)


def test_authorize_launch_checks_lease_cancel_and_group_barriers(tmp_path: Path) -> None:
    # 1. Expired bounded lease rejected by authorize_launch.
    env1 = _ClaimEnv(tmp_path / "exp" / ".qexp")
    env1.register_machine()
    env1.create_group()
    env1.create_task()
    c1 = env1.service.commit_claim(
        CommitClaimRequest(
            task_id=_TASK_1,
            tx_id=kernel.TxId("tx-exp-claim"),
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            assigned_gpus=(0, 1),
            clock_observation=_clock_obs("obs-exp"),
            lease_ttl_seconds=10.0,
            updated_at=_UTC,
        ),
        actor=_agent_actor(),
    )
    assert c1.status == "committed" and c1.active_claim is not None
    env1.now_utc = _UTC + timedelta(seconds=15)
    exp_auth = env1.service.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=_TASK_1,
            tx_id=kernel.TxId("tx-exp-auth"),
            attempt_id=c1.active_claim.attempt_id,
            fencing_token=c1.active_claim.fencing_token,
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            launch_id=_LAUNCH_1,
            launch_handoff_timeout_seconds=30.0,
            caller_clock=_clock_obs("obs-exp-auth", at=_UTC + timedelta(seconds=15)),
            updated_at=_UTC + timedelta(seconds=15),
        ),
        actor=_agent_actor(),
    )
    assert exp_auth.status == "rejected"
    assert exp_auth.reason is not None and exp_auth.reason.code == "lease_expired"

    # 2. Ordinary non-terminating cancellation blocks NEW authorize_launch while claimed.
    env2 = _ClaimEnv(tmp_path / "cancel_claimed" / ".qexp")
    env2.register_machine()
    env2.create_group()
    env2.create_task()
    c2 = env2.service.commit_claim(
        CommitClaimRequest(
            task_id=_TASK_1,
            tx_id=kernel.TxId("tx-c2-claim"),
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            assigned_gpus=(0, 1),
            clock_observation=_clock_obs("obs-c2"),
            lease_ttl_seconds=120.0,
            updated_at=_UTC,
        ),
        actor=_agent_actor(),
    )
    assert c2.status == "committed" and c2.task is not None and c2.task.rev is not None and c2.active_claim is not None
    cancelled_t2 = replace(c2.task, control=replace(c2.task.control, cancellation_requested_at=_UTC_ISO))
    env2.tx.run_cell_tx(
        locks=(LockSpec(env2.locks.task_key(_TASK_1), mode="exclusive"),),
        scope_touches=(),
        cell=env2.tasks.cell(_TASK_1),
        expected_rev=kernel.ExpectedRevision(c2.task.rev),
        tx_id=kernel.TxId("tx-c2-cancel"),
        build_payload=lambda _snap: (cancelled_t2.to_payload(), ()),
        actor=_agent_actor(),
        updated_at=_UTC + timedelta(seconds=1),
    )
    assert (
        env2.service.authorize_launch(
            AuthorizeLaunchRequest(
                task_id=_TASK_1,
                tx_id=kernel.TxId("tx-c2-auth"),
                attempt_id=c2.active_claim.attempt_id,
                fencing_token=c2.active_claim.fencing_token,
                machine_name=_MACHINE,
                acquisition_id=_ACQ_1,
                launch_id=_LAUNCH_1,
                launch_handoff_timeout_seconds=30.0,
                caller_clock=_clock_obs("obs-c2-auth", at=_UTC + timedelta(seconds=2)),
                updated_at=_UTC + timedelta(seconds=2),
            ),
            actor=_agent_actor(),
        ).status
        == "rejected"
    )

    # 3. Group paused or cancellation barrier covering group_seq blocks authorize_launch.
    env3 = _ClaimEnv(tmp_path / "grp_pause" / ".qexp")
    env3.register_machine()
    env3.create_group()
    env3.create_task()
    c3 = env3.service.commit_claim(
        CommitClaimRequest(
            task_id=_TASK_1,
            tx_id=kernel.TxId("tx-c3-claim"),
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            assigned_gpus=(0, 1),
            clock_observation=_clock_obs("obs-c3"),
            lease_ttl_seconds=120.0,
            updated_at=_UTC,
        ),
        actor=_agent_actor(),
    )
    assert c3.status == "committed" and c3.active_claim is not None
    g3 = env3.groups.read_group(_GROUP, ensure_durable=True)
    assert g3 is not None
    paused_payload = env3.groups.prepare_group_write(
        group_name=_GROUP,
        tx_id=kernel.TxId("tx-g3-pause"),
        dispatch_state="paused",
        dispatch_epoch=g3.dispatch_epoch + 1,
        worker_set_epoch=g3.worker_set_epoch,
        worker_set=g3.worker_set,
        updated_at=_UTC,
        actor=_cli_actor(),
    )
    env3.tx.run_cell_tx(
        locks=(LockSpec(env3.locks.group_key(_GROUP), mode="exclusive"),),
        scope_touches=(),
        cell=env3.groups.cell(_GROUP),
        expected_rev=kernel.ExpectedRevision(g3.rev),
        tx_id=kernel.TxId("tx-g3-pause"),
        build_payload=lambda _snap: (paused_payload, ()),
        actor=_cli_actor(),
        updated_at=_UTC,
    )
    paused_auth = env3.service.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=_TASK_1,
            tx_id=kernel.TxId("tx-c3-auth-paused"),
            attempt_id=c3.active_claim.attempt_id,
            fencing_token=c3.active_claim.fencing_token,
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            launch_id=_LAUNCH_1,
            launch_handoff_timeout_seconds=30.0,
            caller_clock=_clock_obs("obs-c3-paused", at=_UTC + timedelta(seconds=2)),
            updated_at=_UTC + timedelta(seconds=2),
        ),
        actor=_agent_actor(),
    )
    assert paused_auth.status == "rejected"
    assert paused_auth.reason is not None and paused_auth.reason.code == "group_not_active"

    # Resume group with active cancellation barrier covering group_seq=1.
    g3_after = env3.groups.read_group(_GROUP, ensure_durable=True)
    assert g3_after is not None
    barrier_payload = env3.groups.prepare_group_write(
        group_name=_GROUP,
        tx_id=kernel.TxId("tx-g3-barrier"),
        dispatch_state="active",
        dispatch_epoch=g3_after.dispatch_epoch + 1,
        worker_set_epoch=g3_after.worker_set_epoch,
        worker_set=g3_after.worker_set,
        cancellation_barriers=(
            CancellationBarrier(
                obligation_id=kernel.OperationId("obl-gcancel-1"),
                high_watermark=5,
                terminate_running=False,
                state="active",
            ),
        ),
        updated_at=_UTC,
        actor=_cli_actor(),
    )
    env3.tx.run_cell_tx(
        locks=(LockSpec(env3.locks.group_key(_GROUP), mode="exclusive"),),
        scope_touches=(),
        cell=env3.groups.cell(_GROUP),
        expected_rev=kernel.ExpectedRevision(g3_after.rev),
        tx_id=kernel.TxId("tx-g3-barrier"),
        build_payload=lambda _snap: (barrier_payload, ()),
        actor=_cli_actor(),
        updated_at=_UTC,
    )
    bar_auth = env3.service.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=_TASK_1,
            tx_id=kernel.TxId("tx-c3-auth-bar"),
            attempt_id=c3.active_claim.attempt_id,
            fencing_token=c3.active_claim.fencing_token,
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            launch_id=_LAUNCH_1,
            launch_handoff_timeout_seconds=30.0,
            caller_clock=_clock_obs("obs-c3-bar", at=_UTC + timedelta(seconds=3)),
            updated_at=_UTC + timedelta(seconds=3),
        ),
        actor=_agent_actor(),
    )
    assert bar_auth.status == "rejected"
    assert bar_auth.reason is not None and bar_auth.reason.code == "group_cancelled"

    # 4. Already-authorized starting task retains authorization and consume_launch after non-terminating cancel.
    env4 = _ClaimEnv(tmp_path / "cancel_after_auth" / ".qexp")
    env4.register_machine()
    env4.create_group()
    env4.create_task()
    _c4, auth4, claimant4 = env4.claim_and_authorize()
    t4 = env4.tasks.read_task(_TASK_1, ensure_durable=True)
    assert t4 is not None and t4.rev is not None
    env4.tx.run_cell_tx(
        locks=(LockSpec(env4.locks.task_key(_TASK_1), mode="exclusive"),),
        scope_touches=(),
        cell=env4.tasks.cell(_TASK_1),
        expected_rev=kernel.ExpectedRevision(t4.rev),
        tx_id=kernel.TxId("tx-c4-cancel-after"),
        build_payload=lambda _snap: (
            replace(t4, control=replace(t4.control, cancellation_requested_at=_UTC_ISO)).to_payload(),
            (),
        ),
        actor=_agent_actor(),
        updated_at=_UTC + timedelta(seconds=6),
    )
    assert (
        env4.service.authorize_launch(
            AuthorizeLaunchRequest(
                task_id=_TASK_1,
                tx_id=kernel.TxId("tx-auth-1"),
                attempt_id=auth4.active_claim.attempt_id,
                fencing_token=auth4.active_claim.fencing_token,
                machine_name=_MACHINE,
                acquisition_id=_ACQ_1,
                launch_id=_LAUNCH_1,
                launch_handoff_timeout_seconds=30.0,
                caller_clock=_clock_obs("obs-c4-replay", at=_UTC + timedelta(seconds=5)),
                updated_at=_UTC + timedelta(seconds=5),
            ),
            actor=_agent_actor(),
        ).status
        == "replayed"
    )
    assert (
        env4.service.consume_launch(claimant4, actor=_runner_actor()).status is kernel.ConsumeLaunchStatus.FIRST_GRANTED
    )


def test_consume_launch_detached_and_unrelated_decision_evidence(tmp_path: Path) -> None:
    # 1. Consumed attempt later moved into detached_live_attempts MUST return ALREADY_CONSUMED (not REVOKED).
    env1 = _ClaimEnv(tmp_path / "detached" / ".qexp")
    env1.register_machine()
    env1.create_group()
    env1.create_task()
    claim1, _auth1, claimant1 = env1.claim_and_authorize()
    t1 = env1.tasks.read_task(_TASK_1, ensure_durable=True)
    assert t1 is not None and t1.rev is not None
    detached_entry = DetachedAttemptEntry(
        attempt_id=claim1.active_claim.attempt_id,
        attempt_number=1,
        fencing_token=claim1.active_claim.fencing_token,
        machine_name=_MACHINE,
        acquisition_id=_ACQ_1,
        launch_id=_LAUNCH_1,
        superseded_tx_id=kernel.TxId("tx-sup-1"),
        superseded_at=_UTC_ISO,
    )
    bounded1, pre1 = env1.tasks.prepare_overflows(
        t1,
        tx_id=kernel.TxId("tx-sup-1"),
        add_detached=(detached_entry,),
        active_claim=None,
        current_attempt=None,
        fencing_epoch=2,
        updated_at=_UTC + timedelta(seconds=10),
    )
    pre1()
    res1 = env1.tx.run_cell_tx(
        locks=(LockSpec(env1.locks.task_key(_TASK_1), mode="exclusive"),),
        scope_touches=(),
        cell=env1.tasks.cell(_TASK_1),
        expected_rev=kernel.ExpectedRevision(t1.rev),
        tx_id=kernel.TxId("tx-sup-1"),
        build_payload=lambda _snap: (bounded1.to_payload(), ()),
        actor=_agent_actor(),
        updated_at=_UTC + timedelta(seconds=10),
    )
    assert res1.outcome == "won"
    det_consume = env1.service.consume_launch(claimant1, actor=_runner_actor())
    assert det_consume.status is kernel.ConsumeLaunchStatus.ALREADY_CONSUMED
    assert det_consume.winner_proof is not None
    assert det_consume.winner_proof["proof_kind"] == "detached_live_attempt"

    # 2. Unrelated hot decision cannot fabricate a revocation proof -> UNKNOWN.
    env2 = _ClaimEnv(tmp_path / "unrelated" / ".qexp")
    env2.register_machine()
    env2.create_group()
    env2.create_task()
    t2 = env2.tasks.read_task(_TASK_1, ensure_durable=True)
    assert t2 is not None and t2.rev is not None
    unrelated_dec = TxDecisionRecord(
        tx_id=kernel.TxId("tx-unrelated-q"),
        subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
        op_kind="queue_control",
        outcome="committed",
        commit_nonce="0" * 32,
        input_digest=kernel.Digest("d" * 64),
        rev=t2.rev.value + 1,
        summary={"action": "move_back"},
    )
    bounded2, pre2 = env2.tasks.prepare_overflows(
        t2,
        tx_id=unrelated_dec.tx_id,
        add_decisions=(unrelated_dec,),
        updated_at=_UTC + timedelta(seconds=5),
    )
    pre2()
    res2 = env2.tx.run_cell_tx(
        locks=(LockSpec(env2.locks.task_key(_TASK_1), mode="exclusive"),),
        scope_touches=(),
        cell=env2.tasks.cell(_TASK_1),
        expected_rev=kernel.ExpectedRevision(t2.rev),
        tx_id=unrelated_dec.tx_id,
        build_payload=lambda _snap: (bounded2.to_payload(), ()),
        actor=_agent_actor(),
        updated_at=_UTC + timedelta(seconds=5),
    )
    assert res2.outcome == "won"
    stale_claimant = _make_claimant(_TASK_1, kernel.AttemptId(_TASK_1, 1), kernel.FencingToken(1), _LAUNCH_1)
    unk = env2.service.consume_launch(stale_claimant, actor=_runner_actor())
    assert unk.status is kernel.ConsumeLaunchStatus.UNKNOWN
    assert unk.revocation_proof is None


def test_renew_attempt_lease_only_writes_lease_file(tmp_path: Path) -> None:
    env = _ClaimEnv(tmp_path / ".qexp")
    env.register_machine()
    env.create_group()
    env.create_task()
    claim_res = env.service.commit_claim(
        CommitClaimRequest(
            task_id=_TASK_1,
            tx_id=kernel.TxId("tx-claim-only-lease"),
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            assigned_gpus=(0, 1),
            clock_observation=_clock_obs("obs-initial", at=_UTC),
            lease_ttl_seconds=120.0,
            updated_at=_UTC,
        ),
        actor=_agent_actor(),
    )
    assert claim_res.status == "committed" and claim_res.active_claim is not None and claim_res.task is not None
    rev_before = claim_res.task.rev

    def _snapshot_tree(root: Path) -> dict[str, bytes]:
        return {
            path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()
        }

    before = _snapshot_tree(env.shared_root)
    for idx in range(2, 5):
        renew = env.service.renew_attempt_lease(
            RenewLeaseRequest(
                task_id=_TASK_1,
                attempt_id=claim_res.active_claim.attempt_id,
                fencing_token=claim_res.active_claim.fencing_token,
                machine_name=_MACHINE,
                acquisition_id=_ACQ_1,
                clock_observation=_clock_obs(f"obs-no-archive-{idx}", at=_UTC + timedelta(seconds=idx * 5)),
                lease_ttl_seconds=120.0,
                renewed_at=_UTC + timedelta(seconds=idx * 5),
            ),
            actor=_agent_actor(),
        )
        assert renew.status == "renewed"
        assert renew.task_rev == rev_before
    after = _snapshot_tree(env.shared_root)

    changed_paths = {p for p in (before.keys() | after.keys()) if before.get(p) != after.get(p)}
    expected_lease_rel = (
        env.layout.task_lease_file(_TASK_1, claim_res.active_claim.fencing_token)
        .relative_to(env.shared_root)
        .as_posix()
    )
    assert changed_paths == {expected_lease_rel}
    assert not any(p.startswith("clock-observations/") and p not in before for p in after)
    assert env.tasks.read_task(_TASK_1, ensure_durable=True).rev == rev_before  # type: ignore[union-attr]


def test_authorize_launch_lock_delay_uses_in_lock_now(tmp_path: Path) -> None:
    env = _ClaimEnv(tmp_path / ".qexp")
    env.register_machine()
    env.create_group()
    env.create_task()
    env.now_utc = _UTC
    claim_res = env.service.commit_claim(
        CommitClaimRequest(
            task_id=_TASK_1,
            tx_id=kernel.TxId("tx-lockdelay-claim"),
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            assigned_gpus=(0, 1),
            clock_observation=_clock_obs("obs-ld"),
            lease_ttl_seconds=10.0,
            updated_at=_UTC,
        ),
        actor=_agent_actor(),
    )
    assert claim_res.status == "committed" and claim_res.active_claim is not None

    # Lease expires while waiting to acquire TASK(50) lock, even though req.updated_at is pre-expiry.
    orig_exclusive = storage.LockHierarchy.exclusive

    @contextmanager
    def _delayed_exclusive(
        self: storage.LockHierarchy, key: storage.LockKey, *, blocking: bool = True, create: bool = True
    ):
        if key.rank == SHARED_LOCK_RANKS["TASK"]:
            env.now_utc = _UTC + timedelta(seconds=15)
        with orig_exclusive(self, key, blocking=blocking, create=create) as acq:
            yield acq

    env.hierarchy.exclusive = _delayed_exclusive.__get__(env.hierarchy, type(env.hierarchy))  # type: ignore[method-assign]
    env.now_utc = _UTC + timedelta(seconds=2)
    auth_res = env.service.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=_TASK_1,
            tx_id=kernel.TxId("tx-lockdelay-auth"),
            attempt_id=claim_res.active_claim.attempt_id,
            fencing_token=claim_res.active_claim.fencing_token,
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            launch_id=_LAUNCH_1,
            launch_handoff_timeout_seconds=30.0,
            caller_clock=_clock_obs("obs-ld-auth", at=_UTC + timedelta(seconds=2)),
            updated_at=_UTC + timedelta(seconds=2),
        ),
        actor=_agent_actor(),
    )
    assert auth_res.status == "rejected"
    assert auth_res.reason is not None and auth_res.reason.code == "lease_expired"

    # Also test delay occurring AFTER TASK(50) acquisition while acquiring SCOPE_SHARD(81).
    @contextmanager
    def _delayed_scope_exclusive(
        self: storage.LockHierarchy, key: storage.LockKey, *, blocking: bool = True, create: bool = True
    ):
        if key.rank == SHARED_LOCK_RANKS["SCOPE_SHARD"]:
            env.now_utc = _UTC + timedelta(seconds=15)
        with orig_exclusive(self, key, blocking=blocking, create=create) as acq:
            yield acq

    env.hierarchy.exclusive = _delayed_scope_exclusive.__get__(env.hierarchy, type(env.hierarchy))  # type: ignore[method-assign]
    env.now_utc = _UTC + timedelta(seconds=2)
    auth_res_scope = env.service.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=_TASK_1,
            tx_id=kernel.TxId("tx-lockdelay-scope81-auth"),
            attempt_id=claim_res.active_claim.attempt_id,
            fencing_token=claim_res.active_claim.fencing_token,
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            launch_id=_LAUNCH_1,
            launch_handoff_timeout_seconds=30.0,
            caller_clock=_clock_obs("obs-ld-scope81", at=_UTC + timedelta(seconds=2)),
            updated_at=_UTC + timedelta(seconds=2),
        ),
        actor=_agent_actor(),
    )
    assert auth_res_scope.status == "rejected"
    assert auth_res_scope.reason is not None and auth_res_scope.reason.code == "lease_expired"
    env.hierarchy.exclusive = orig_exclusive.__get__(env.hierarchy, type(env.hierarchy))  # type: ignore[method-assign]
    after_scope = env.tasks.read_task(_TASK_1, ensure_durable=True)
    assert after_scope is not None and after_scope.active_claim is not None
    assert after_scope.active_claim.authority_mode is kernel.AuthorityMode.BOUNDED_LEASE


def test_consume_launch_ignores_orphan_archive_and_accepts_winning_last_archive_ref(tmp_path: Path) -> None:
    env = _ClaimEnv(tmp_path / ".qexp")
    env.register_machine()
    env.create_group()
    env.create_task()

    attempt_id = kernel.AttemptId(_TASK_1, 1)
    token = kernel.FencingToken(1)
    claimant = _make_claimant(_TASK_1, attempt_id, token, _LAUNCH_1)

    # P1-4: orphan pre-CAS claim archive with NO winning tx_decision or last_archive_ref MUST return UNKNOWN.
    orphan_payload = {
        "task_id": _TASK_1.value,
        "attempt_id": attempt_id.value,
        "fencing_token": token.value,
        "machine_name": _MACHINE.value,
        "acquisition_id": _ACQ_1.value,
        "launch_consumed": False,
        "launch_was_unconsumed": True,
        "reason": "crashed_before_cas",
    }
    env.tasks.write_claim_archive(_TASK_1, token, kernel.TxId("tx-orphan-close"), orphan_payload)
    orphan_res = env.service.consume_launch(claimant, actor=_runner_actor())
    assert orphan_res.status is kernel.ConsumeLaunchStatus.UNKNOWN
    assert orphan_res.revocation_proof is None

    # Winning last_archive_ref with matching digest and unconsumed evidence returns REVOKED.
    attempt_payload = {
        "task_id": _TASK_1.value,
        "attempt_id": attempt_id.value,
        "attempt_number": 1,
        "fencing_token": token.value,
        "launch_id": _LAUNCH_1.value,
        "launch_consumed": False,
        "launch_was_unconsumed": True,
        "terminal_phase": "failed",
        "closed_tx_id": "tx-winning-arch",
        "closed_at": _UTC.isoformat().replace("+00:00", "Z"),
    }
    winning_claim_payload = {
        **orphan_payload,
        "closed_tx_id": "tx-winning-arch",
        "closed_at": _UTC.isoformat().replace("+00:00", "Z"),
    }
    claim_path = env.tasks.write_claim_archive(_TASK_1, token, kernel.TxId("tx-winning-arch"), winning_claim_payload)
    attempt_path = env.tasks.write_attempt_archive(_TASK_1, 1, kernel.TxId("tx-winning-arch"), attempt_payload)
    attempt_ref = f"attempts/{_TASK_1.value}/{attempt_path.name}"
    claim_ref = f"claims/archive/{_TASK_1.value}/{claim_path.name}"
    archive_digest = kernel.Digest(
        storage.canonical_json_digest(
            {
                "attempt_ref": attempt_ref,
                "claim_ref": claim_ref,
                "attempt_digest": storage.canonical_json_digest(attempt_payload),
                "claim_digest": storage.canonical_json_digest(winning_claim_payload),
            }
        )
    )
    from qqtools.plugins.qexp.project.task_cell import TaskArchiveRef

    t1 = env.tasks.read_task(_TASK_1, ensure_durable=True)
    assert t1 is not None and t1.rev is not None
    linked = replace(
        t1,
        phase="failed",
        last_archive_ref=TaskArchiveRef(attempt_ref=attempt_ref, claim_ref=claim_ref, digest=archive_digest),
    )
    env.tx.run_cell_tx(
        locks=(LockSpec(env.locks.task_key(_TASK_1), mode="exclusive"),),
        scope_touches=(),
        cell=env.tasks.cell(_TASK_1),
        expected_rev=kernel.ExpectedRevision(t1.rev),
        tx_id=kernel.TxId("tx-link-archive"),
        build_payload=lambda _snap: (linked.to_payload(), ()),
        actor=_agent_actor(),
        updated_at=_UTC,
    )
    winning_res = env.service.consume_launch(claimant, actor=_runner_actor())
    assert winning_res.status is kernel.ConsumeLaunchStatus.REVOKED
    assert winning_res.revocation_proof is not None
    assert winning_res.revocation_proof["proof_kind"] == "last_archive_ref"
    assert winning_res.revocation_proof["archive_ref"] == claim_ref


def test_commit_claim_request_rejects_holder_bound() -> None:
    with pytest.raises(kernel.ValidationError) as exc_info:
        CommitClaimRequest(
            task_id=_TASK_1,
            tx_id=kernel.TxId("tx-holder-bound"),
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            assigned_gpus=(0, 1),
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            clock_observation=_clock_obs(),
        )
    assert exc_info.value.code == "claim_requires_bounded_lease"


def test_consume_launch_recognizes_lifecycle_commit_terminal_archive_and_decision(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.project.execution_lifecycle import CommitTerminalRequest, ExecutionLifecycleService

    env = _ClaimEnv(tmp_path / ".qexp")
    env.register_machine()
    env.create_group()
    env.create_task()
    env.now_utc = _UTC

    claim_res = env.service.commit_claim(
        CommitClaimRequest(
            task_id=_TASK_1,
            tx_id=kernel.TxId("tx-interop-claim"),
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            assigned_gpus=(0, 1),
            clock_observation=_clock_obs("obs-interop"),
            lease_ttl_seconds=60.0,
            updated_at=_UTC,
        ),
        actor=_agent_actor(),
    )
    assert claim_res.status == "committed" and claim_res.active_claim is not None
    attempt_id = claim_res.active_claim.attempt_id
    token = claim_res.active_claim.fencing_token

    auth_res = env.service.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=_TASK_1,
            tx_id=kernel.TxId("tx-interop-auth"),
            attempt_id=attempt_id,
            fencing_token=token,
            machine_name=_MACHINE,
            acquisition_id=_ACQ_1,
            launch_id=_LAUNCH_1,
            launch_handoff_timeout_seconds=30.0,
            caller_clock=_clock_obs("obs-interop-auth"),
            updated_at=_UTC + timedelta(seconds=1),
        ),
        actor=_agent_actor(),
    )
    assert auth_res.status == "authorized"

    # Settle the authorized-but-unconsumed attempt via real ExecutionLifecycleService.commit_terminal.
    lifecycle = ExecutionLifecycleService(
        env.layout,
        project_id=_PROJECT_ID,
        storage=env.storage,
        locks=env.locks,
        task_store=env.tasks,
        project_tx=env.tx,
    )
    term_res = lifecycle.commit_terminal(
        CommitTerminalRequest(
            task_id=_TASK_1,
            attempt_id=attempt_id,
            fencing_token=token,
            terminal_phase="failed",
            reason="startup_aborted_before_consume",
            tx_id=kernel.TxId("tx-interop-terminal"),
            completed_at=_UTC + timedelta(seconds=2),
        ),
        actor=_agent_actor(),
    )
    assert term_res.status == "committed" and term_res.task is not None and term_res.task.last_archive_ref is not None

    claimant = _make_claimant(_TASK_1, attempt_id, token, _LAUNCH_1)
    # (1) Direct winning archive verifier accepts the real lifecycle-produced archive & digest.
    verified_ref = env.service._verify_winning_last_archive_revocation(term_res.task, claimant)
    assert verified_ref == term_res.task.last_archive_ref.claim_ref

    # (2) End-to-end consume_launch returns REVOKED cleanly.
    late_consume = env.service.consume_launch(claimant, actor=_runner_actor())
    assert late_consume.status is kernel.ConsumeLaunchStatus.REVOKED
    assert late_consume.revocation_proof is not None


def test_consume_launch_requires_authoritative_host_evidence_without_rank67(tmp_path: Path) -> None:
    """R3 P1 #2: consume_launch fails closed on missing/null/mismatched declaration host_id with zero Rank 67."""
    # (a) Null host_id on machine declaration -> UNKNOWN (never FIRST_GRANTED).
    env_null = _ClaimEnv(tmp_path / "null-host" / ".qexp")
    env_null.register_machine(host_id=None)
    env_null.create_group()
    env_null.create_task()
    _claim_n, _auth_n, claimant_n = env_null.claim_and_authorize()
    env_null.hierarchy.clear()
    out_null = env_null.service.consume_launch(claimant_n, actor=_runner_actor())
    assert out_null.status is kernel.ConsumeLaunchStatus.UNKNOWN
    assert SHARED_LOCK_RANKS["MACHINE"] not in {r for _d, r, _m, _p in env_null.hierarchy.acquisitions}

    # (b) Missing machine declaration file -> UNKNOWN (zero Rank 67).
    env_miss = _ClaimEnv(tmp_path / "missing-decl" / ".qexp")
    env_miss.register_machine(host_id=_HOST_ID)
    env_miss.create_group()
    env_miss.create_task()
    _claim_m, _auth_m, claimant_m = env_miss.claim_and_authorize()
    env_miss.layout.machine_record_file(_MACHINE).unlink()
    env_miss.hierarchy.clear()
    out_miss = env_miss.service.consume_launch(claimant_m, actor=_runner_actor())
    assert out_miss.status is kernel.ConsumeLaunchStatus.UNKNOWN
    assert SHARED_LOCK_RANKS["MACHINE"] not in {r for _d, r, _m, _p in env_miss.hierarchy.acquisitions}

    # (c) Declaration machine_name mismatch -> UNKNOWN (zero Rank 67).
    env_bad = _ClaimEnv(tmp_path / "mismatched-decl" / ".qexp")
    env_bad.register_machine(host_id=_HOST_ID)
    env_bad.create_group()
    env_bad.create_task()
    _claim_b, _auth_b, claimant_b = env_bad.claim_and_authorize()
    decl_path = env_bad.layout.machine_record_file(_MACHINE)
    raw_decl = dict(env_bad.storage.read_json_limited(decl_path, max_bytes=16_384, record_type="machine_declaration"))
    raw_decl["machine_name"] = "gpu-other"
    env_bad.storage.atomic_replace_json(decl_path, raw_decl, max_bytes=16_384)
    env_bad.hierarchy.clear()
    out_bad = env_bad.service.consume_launch(claimant_b, actor=_runner_actor())
    assert out_bad.status is kernel.ConsumeLaunchStatus.UNKNOWN
    assert SHARED_LOCK_RANKS["MACHINE"] not in {r for _d, r, _m, _p in env_bad.hierarchy.acquisitions}

    # (d) Valid declaration with mismatched claimant.host_id -> REVOKED(host_id_mismatch), zero Rank 67.
    env_rev = _ClaimEnv(tmp_path / "revoked-host" / ".qexp")
    env_rev.register_machine(host_id=_HOST_ID)
    env_rev.create_group()
    env_rev.create_task()
    _claim_r, _auth_r, claimant_r = env_rev.claim_and_authorize()
    wrong_host_claimant = replace(claimant_r, host_id=kernel.HostId("host-wrong"))
    env_rev.hierarchy.clear()
    out_rev = env_rev.service.consume_launch(wrong_host_claimant, actor=_runner_actor())
    assert out_rev.status is kernel.ConsumeLaunchStatus.REVOKED
    assert out_rev.revocation_proof is not None
    assert out_rev.revocation_proof["reason"] == "host_id_mismatch"
    assert SHARED_LOCK_RANKS["MACHINE"] not in {r for _d, r, _m, _p in env_rev.hierarchy.acquisitions}


def _assert_consume_lock_trajectory(
    hierarchy: _SpyLockHierarchy,
    *,
    require_rank69: bool,
) -> None:
    forbidden = {
        SHARED_LOCK_RANKS["MACHINE"],
        SHARED_LOCK_RANKS["DEPENDENCY_GRAPH"],
        SHARED_LOCK_RANKS["GROUP"],
        SHARED_LOCK_RANKS["GATHER"],
    }
    allowed = {
        SHARED_LOCK_RANKS["SCHEMA"],
        SHARED_LOCK_RANKS["TASK"],
        SHARED_LOCK_RANKS["PROJECT_CONFIG"],
        SHARED_LOCK_RANKS["SCOPE_SHARD"],
    }
    observed_ranks = {rank for _dom, rank, _mode, _p in hierarchy.acquisitions}
    assert all(dom == "shared" for dom, _r, _m, _p in hierarchy.acquisitions)
    assert observed_ranks <= allowed
    assert observed_ranks.isdisjoint(forbidden)
    if require_rank69:
        assert SHARED_LOCK_RANKS["PROJECT_CONFIG"] in observed_ranks
    for stack in hierarchy.stacks:
        assert all(dom == "shared" for dom, _r, _m, _p in stack)
        order_keys = [(rank, path) for _dom, rank, _mode, path in stack]
        assert order_keys == sorted(order_keys) and len(order_keys) == len(set(order_keys))


def test_consume_launch_class_a_enabled_lock_trajectory_and_rank69(tmp_path: Path) -> None:
    env = _ClaimEnv(tmp_path / ".qexp", require_class_a=True)
    env.install_class_a_cert()
    env.register_machine()
    env.create_group()
    env.create_task()
    _claim_res, _auth_res, claimant = env.claim_and_authorize()

    env.hierarchy.clear()
    out = env.service.consume_launch(claimant, actor=_runner_actor())
    assert out.status is kernel.ConsumeLaunchStatus.FIRST_GRANTED
    assert out.winner_claimant == claimant
    _assert_consume_lock_trajectory(env.hierarchy, require_rank69=True)
    observed_ranks = {rank for _dom, rank, _mode, _p in env.hierarchy.acquisitions}
    assert {
        SHARED_LOCK_RANKS["SCHEMA"],
        SHARED_LOCK_RANKS["TASK"],
        SHARED_LOCK_RANKS["PROJECT_CONFIG"],
        SHARED_LOCK_RANKS["SCOPE_SHARD"],
    } == observed_ranks


def test_consume_launch_class_a_missing_and_invalid_certs_fail_closed(tmp_path: Path) -> None:
    # MountQualificationRecord carries no expiry/TTL field; invalid states cover
    # missing, unqualified (class_a_qualified=False), mismatched root, and corrupt JSON.
    cases = ("missing", "unqualified", "wrong_root", "corrupt")
    for case in cases:
        env = _ClaimEnv(tmp_path / case / ".qexp", require_class_a=True)
        env.install_class_a_cert()
        env.register_machine()
        env.create_group()
        env.create_task()
        _claim_res, _auth_res, claimant = env.claim_and_authorize()

        cert_path = env.layout.mount_qualification_file
        if case == "missing":
            cert_path.unlink()
        elif case == "unqualified":
            env.install_class_a_cert(qualified=False)
        elif case == "wrong_root":
            env.install_class_a_cert(canonical_shared_root=os.fspath(tmp_path / "other-root"))
        else:
            cert_path.write_text("{corrupt", encoding="utf-8")

        env.hierarchy.clear()
        out = env.service.consume_launch(claimant, actor=_runner_actor())
        assert out.status is kernel.ConsumeLaunchStatus.UNKNOWN, case
        assert out.winner_claimant is None, case
        assert out.revocation_proof is None, case
        assert out.reason is not None, case
        _assert_consume_lock_trajectory(env.hierarchy, require_rank69=True)
        task_after = env.tasks.read_task(_TASK_1, ensure_durable=True)
        assert task_after is not None and task_after.current_attempt is not None
        assert task_after.current_attempt.launch_consumed is False, case


def test_consume_launch_class_a_revoked_during_wait_fails_closed(tmp_path: Path) -> None:
    env = _ClaimEnv(tmp_path / ".qexp", require_class_a=True)
    env.install_class_a_cert()
    env.register_machine()
    env.create_group()
    env.create_task()
    _claim_res, _auth_res, claimant = env.claim_and_authorize()

    holder_ready = threading.Event()
    waiting_on_task = threading.Event()
    holder_errors: list[BaseException] = []
    qual_checks_held_ranks: list[tuple[int, ...]] = []
    real_require = env.config.require_multiwriter_qualified

    def _spy_require() -> MountQualificationRecord:
        qual_checks_held_ranks.append(tuple(key.rank for key, _ in env.locks.held_locks()))
        return real_require()

    env.config.require_multiwriter_qualified = _spy_require  # type: ignore[method-assign]

    def _holder() -> None:
        try:
            other_locks = ProjectLockManager(env.layout)
            with other_locks.exclusive(other_locks.task_key(_TASK_1), create=True):
                holder_ready.set()
                assert waiting_on_task.wait(timeout=5.0)

                def _revoke() -> None:
                    rev_locks = ProjectLockManager(env.layout)
                    rev_config = ProjectConfigStore(env.layout, storage=env.storage, locks=rev_locks)
                    revoked = MountQualificationRecord(
                        qualified=False,
                        qualification_mode="two_endpoint",
                        class_a_qualified=False,
                        canonical_shared_root=os.fspath(env.layout.shared_root),
                        qualified_at="2026-12-21T12:00:05Z",
                        endpoints=("host-a", "host-b"),
                        report_digest=kernel.Digest("c" * 64),
                        checks=tuple((name, False) for name in sorted(REQUIRED_CLASS_A_CHECKS)),
                    )
                    rev_config.write_mount_qualification(revoked)

                revoker = threading.Thread(target=_revoke)
                revoker.start()
                revoker.join(timeout=5.0)
                assert not revoker.is_alive()
        except BaseException as exc:
            holder_errors.append(exc)

    class _WaitObserver:
        def on_wait_start(self, key: Any, mode: str) -> None:
            if key.canonical_path == env.locks.task_key(_TASK_1).canonical_path and mode == "exclusive":
                waiting_on_task.set()

        def on_wait_end(self, key: Any, mode: str, acquired: bool, waited_ns: int) -> None:
            return None

    t_holder = threading.Thread(target=_holder)
    t_holder.start()
    assert holder_ready.wait(timeout=5.0)

    env.hierarchy.clear()
    with storage.observe_lock_contention(_WaitObserver()):
        out = env.service.consume_launch(claimant, actor=_runner_actor())

    t_holder.join(timeout=5.0)
    assert not holder_errors, f"holder thread failed: {holder_errors}"
    assert out.status is kernel.ConsumeLaunchStatus.UNKNOWN
    assert out.winner_claimant is None
    assert out.revocation_proof is None
    assert qual_checks_held_ranks == [
        (),
        (
            SHARED_LOCK_RANKS["SCHEMA"],
            SHARED_LOCK_RANKS["TASK"],
            SHARED_LOCK_RANKS["PROJECT_CONFIG"],
            SHARED_LOCK_RANKS["SCOPE_SHARD"],
        ),
    ]
    _assert_consume_lock_trajectory(env.hierarchy, require_rank69=True)
    task_after = env.tasks.read_task(_TASK_1, ensure_durable=True)
    assert task_after is not None and task_after.current_attempt is not None
    assert task_after.current_attempt.launch_consumed is False
