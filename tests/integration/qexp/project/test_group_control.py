"""Integration tests for ``qexp_v2.project.group_control``."""

from __future__ import annotations

import ast
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    AuthorityMode,
    BootId,
    CapabilityDeniedError,
    ConflictError,
    Digest,
    Epoch,
    ExpectedRevision,
    FailClosedError,
    FencingToken,
    GroupName,
    HostId,
    Incarnation,
    Lane,
    LaunchClaimant,
    LaunchId,
    MachineName,
    Nonce,
    OperationId,
    PlacementMode,
    PrincipalKind,
    ProjectId,
    RuntimeId,
    ScopeKey,
    TaskId,
    TaskPlacement,
    TxId,
    VerifiedActor,
    WaitScope,
    WorkBudget,
    WorkBudgetPolicy,
)
from qqtools.plugins.qexp.project import group_cell as group_cell_mod
from qqtools.plugins.qexp.project import group_control as group_control_mod
from qqtools.plugins.qexp.project.blobs import ProjectBlobStore
from qqtools.plugins.qexp.project.dependency_graph import DependencyGraphStore
from qqtools.plugins.qexp.project.events import DomainEvent, GroupUpdatedEvent
from qqtools.plugins.qexp.project.execution_lifecycle import ExecutionLifecycleService
from qqtools.plugins.qexp.project.format import initialize_shared_root
from qqtools.plugins.qexp.project.group_cell import GroupCellStore
from qqtools.plugins.qexp.project.group_control import (
    GroupCancelStarted,
    GroupCancelStepRequest,
    GroupControlService,
    GroupWorkerUpdateRequest,
    WorkerRemovalStarted,
    WorkerRemovalStepRequest,
)
from qqtools.plugins.qexp.project.layout import ProjectLayout
from qqtools.plugins.qexp.project.locks import LockSpec, ProjectLockManager
from qqtools.plugins.qexp.project.obligations import ObligationStore
from qqtools.plugins.qexp.project.rank_authority import RankAuthorityStore
from qqtools.plugins.qexp.project.scope_fence import ScopeFenceStore
from qqtools.plugins.qexp.project.submission import SubmissionItemInput, SubmissionRequest, SubmissionService
from qqtools.plugins.qexp.project.submission_pages import SubmissionPagesStore
from qqtools.plugins.qexp.project.task_cell import (
    TaskActiveClaim,
    TaskActor,
    TaskAggregate,
    TaskCellStore,
    TaskCurrentAttempt,
)
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.storage import DurableStore, Lost

_T0 = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
_T0_STR = "2026-12-21T12:00:00Z"
_PROJECT_ID = ProjectId("proj-group-control")
_GROUP = GroupName("exp-ctrl")
_MACHINE_A = MachineName("gpu-01")
_MACHINE_B = MachineName("gpu-02")
_RUNTIME_A = RuntimeId("a" * 64)
_RUNTIME_B = RuntimeId("b" * 64)
_INC_A = Incarnation("c" * 32)
_CLI_ACTOR = VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=_MACHINE_A)
_CLI_DRAIN_ACTOR = VerifiedActor.for_principal(PrincipalKind.CLI_DRAIN, machine_name=_MACHINE_A)
_RUNNER_ACTOR = VerifiedActor.for_principal(PrincipalKind.RUNNER, machine_name=_MACHINE_A)
_AGENT_ACTOR = VerifiedActor.for_principal(
    PrincipalKind.LIVE_AGENT,
    machine_name=_MACHINE_A,
    runtime_id=_RUNTIME_A,
    executor_epoch=Epoch(1),
    registration_generation=_INC_A,
)


def _ts(offset_seconds: int = 0) -> datetime:
    return _T0 + timedelta(seconds=offset_seconds)


def _budget(items_limit: int = 64, operations_limit: int = 256) -> WorkBudget:
    ticks = [0]

    def _clock_ns() -> int:
        ticks[0] += 1_000
        return ticks[0]

    return WorkBudget(
        WorkBudgetPolicy(
            items_limit=items_limit,
            operations_limit=operations_limit,
            soft_deadline_ms=60_000,
            initial_batch_size=min(4, items_limit),
        ),
        clock_ns=_clock_ns,
    )


def _tree_snapshot(root: Path) -> dict[str, tuple[int, int, int]]:
    snap: dict[str, tuple[int, int, int]] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            full = Path(dirpath) / name
            st = os.lstat(full)
            snap[os.path.relpath(full, root)] = (st.st_ino, st.st_size, st.st_mtime_ns)
    return snap


def _make_item(
    name: str,
    *,
    task_id: TaskId | None = None,
    command: tuple[str, ...] | None = None,
    extra_spec: dict[str, Any] | None = None,
) -> SubmissionItemInput:
    return SubmissionItemInput(
        command=command if command is not None else ("python", "train.py", name),
        working_directory="/work",
        lane=Lane.GPU,
        requested_gpus=1,
        name=name,
        task_id=task_id,
        extra_spec=extra_spec or {},
    )


class _RecordingSink:
    def __init__(self, locks: ProjectLockManager) -> None:
        self._locks = locks
        self.events: list[DomainEvent] = []
        self.stack_empty_checks: list[bool] = []

    def on_committed_events(self, events: tuple[DomainEvent, ...]) -> None:
        self.stack_empty_checks.append(len(self._locks.held_locks()) == 0)
        self.events.extend(events)


class _Harness:
    def __init__(self, tmp_path: Path) -> None:
        self.storage = DurableStore()
        self.root = tmp_path / ".qexp"
        initialize_shared_root(self.root, storage=self.storage, project_id=_PROJECT_ID, created_at=_T0)
        self.layout = ProjectLayout(self.root)
        self.locks = ProjectLockManager(self.layout)
        self.scopes = ScopeFenceStore(self.layout, project_id=_PROJECT_ID, storage=self.storage, locks=self.locks)
        self.blobs = ProjectBlobStore(self.layout, storage=self.storage, locks=self.locks)
        self.ranks = RankAuthorityStore(self.layout, storage=self.storage, locks=self.locks)
        self.tasks = TaskCellStore(self.layout, storage=self.storage, locks=self.locks, blob_store=self.blobs)
        self.groups = GroupCellStore(self.layout, storage=self.storage, locks=self.locks)
        self.obligations = ObligationStore(self.layout, storage=self.storage, locks=self.locks)
        self.pages = SubmissionPagesStore(self.layout, storage=self.storage, locks=self.locks, blob_store=self.blobs)
        self.sink = _RecordingSink(self.locks)
        self.tx = ProjectTx(
            self.layout,
            project_id=_PROJECT_ID,
            storage=self.storage,
            locks=self.locks,
            scope_fences=self.scopes,
            projection_sink=self.sink,
            require_class_a_for_multiwriter=False,
        )
        self.dep_graph = DependencyGraphStore(
            self.layout,
            project_id=_PROJECT_ID,
            storage_store=self.storage,
            locks=self.locks,
            task_store=self.tasks,
            project_tx=self.tx,
        )
        self.submission = SubmissionService(
            self.layout,
            project_id=_PROJECT_ID,
            storage=self.storage,
            locks=self.locks,
            scope_fences=self.scopes,
            blob_store=self.blobs,
            rank_authority=self.ranks,
            task_store=self.tasks,
            group_store=self.groups,
            obligation_store=self.obligations,
            pages_store=self.pages,
            dependency_graph=self.dep_graph,
            project_tx=self.tx,
        )
        self.lifecycle = ExecutionLifecycleService(
            self.layout,
            project_id=_PROJECT_ID,
            storage=self.storage,
            locks=self.locks,
            task_store=self.tasks,
            project_tx=self.tx,
        )
        self.control = GroupControlService(
            self.layout,
            project_id=_PROJECT_ID,
            storage=self.storage,
            locks=self.locks,
            scope_fences=self.scopes,
            group_store=self.groups,
            task_store=self.tasks,
            obligation_store=self.obligations,
            pages_store=self.pages,
            submission_service=self.submission,
            lifecycle_service=self.lifecycle,
            project_tx=self.tx,
        )

    def submit_group(
        self,
        names: list[str],
        *,
        group_name: GroupName = _GROUP,
        create_group: bool = True,
        worker_delta: dict[str, dict[str, object]] | None = None,
        idem_key: str,
        offset_s: int = 0,
        command: tuple[str, ...] | None = None,
        extra_spec_by_name: dict[str, dict[str, Any]] | None = None,
    ) -> tuple[TaskId, ...]:
        req = SubmissionRequest(
            items=tuple(
                _make_item(name, command=command, extra_spec=(extra_spec_by_name or {}).get(name)) for name in names
            ),
            target_group=group_name,
            create_group=create_group,
            worker_delta=worker_delta or {},
            idempotency_key=idem_key,
        )
        prep = self.submission.prepare_submission(req, actor=_CLI_ACTOR, updated_at=_ts(offset_s))
        res = self.submission.continue_submission(
            prep.operation_id,
            ExpectedRevision(prep.prepared_rev),
            actor=_CLI_ACTOR,
            updated_at=_ts(offset_s + 1),
        )
        return res.task_ids

    def rewrite_task(
        self,
        task_id: TaskId,
        *,
        tx_id: str,
        offset_s: int = 2,
        **updates: Any,
    ) -> TaskAggregate:
        cur = self.tasks.read_task(task_id, ensure_durable=True)
        assert cur is not None and cur.rev is not None
        updated = TaskAggregate(
            task_id=cur.task_id,
            name=updates.get("name", cur.name),
            created_at=cur.created_at,
            updated_at=_T0_STR,
            phase=updates.get("phase", cur.phase),
            phase_changed_at=_T0_STR,
            spec_ref=updates.get("spec_ref", cur.spec_ref),
            placement=updates.get("placement", cur.placement),
            scheduling=updates.get("scheduling", cur.scheduling),
            actor=TaskActor.from_verified(_CLI_ACTOR),
            submission_op_id=cur.submission_op_id,
            group_name=updates.get("group_name", cur.group_name),
            group_seq=cur.group_seq,
            phase_reason=updates.get("phase_reason", cur.phase_reason),
            depends_on_task_ids=cur.depends_on_task_ids,
            depends_on_blob_ref=cur.depends_on_blob_ref,
            dependency_graph_rev=cur.dependency_graph_rev,
            control=updates.get("control", cur.control),
            fencing_epoch=updates.get("fencing_epoch", cur.fencing_epoch),
            next_attempt_number=updates.get("next_attempt_number", cur.next_attempt_number),
            active_claim=updates.get("active_claim", cur.active_claim),
            current_attempt=updates.get("current_attempt", cur.current_attempt),
            last_archive_ref=cur.last_archive_ref,
            tx_decisions=cur.tx_decisions,
            detached_live_attempts=updates.get("detached_live_attempts", cur.detached_live_attempts),
            pending_releases=cur.pending_releases,
        )
        res = self.tx.run_cell_tx(
            locks=(LockSpec(self.locks.task_key(task_id), mode="exclusive"),),
            scope_touches=(),
            cell=self.tasks.cell(task_id),
            expected_rev=ExpectedRevision(cur.rev),
            tx_id=TxId(tx_id),
            build_payload=lambda _s: (updated.to_payload(), ()),
            actor=_CLI_ACTOR,
            updated_at=_ts(offset_s),
        )
        assert res.outcome == "won"
        reread = self.tasks.read_task(task_id, ensure_durable=True)
        assert reread is not None
        return reread

    def set_task_active(
        self,
        task_id: TaskId,
        *,
        machine_name: MachineName,
        attempt_number: int = 1,
        fencing_token: int = 1,
        attempt_phase: str = "starting",
        launch_consumed: bool = False,
        launch_id: LaunchId | None = None,
        tx_id: str | None = None,
    ) -> TaskAggregate:
        aid = AttemptId(task_id=task_id, attempt_number=attempt_number)
        token = FencingToken(fencing_token)
        resolved_launch_id = launch_id or LaunchId("e" * 32)
        runtime_id = _RUNTIME_A if machine_name == _MACHINE_A else _RUNTIME_B
        acq_id = AcquisitionId(f"acq-{task_id.value}-{attempt_number}")
        claim = TaskActiveClaim(
            attempt_id=aid,
            attempt_number=attempt_number,
            fencing_token=token,
            machine_name=machine_name,
            runtime_id=runtime_id,
            registration_generation=_INC_A,
            acquisition_id=acq_id,
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=AuthorityMode.HOLDER_BOUND,
            initial_lease_expires_at=None,
        )
        claimant = (
            LaunchClaimant(
                runtime_id=runtime_id,
                project_id=_PROJECT_ID,
                binding_gen=_INC_A,
                acquisition_id=acq_id,
                attempt_id=aid,
                fencing_token=token,
                launch_id=resolved_launch_id,
                runner_nonce=Nonce("d" * 32),
                host_id=HostId("host-1"),
                boot_id=BootId("12345678-1234-5678-1234-567812345678"),
                pid_ns=4026531836,
                wrapper_pid=100,
                wrapper_start_ticks=12345,
            )
            if launch_consumed
            else None
        )
        attempt = TaskCurrentAttempt(
            attempt_id=aid,
            attempt_number=attempt_number,
            phase=attempt_phase,  # type: ignore[arg-type]
            launch_id=resolved_launch_id,
            launch_consumed=launch_consumed,
            launch_claimant=claimant,
            timestamps={"started_at": _T0_STR},
        )
        task_phase = "running" if attempt_phase == "running" else "queued"
        return self.rewrite_task(
            task_id,
            tx_id=tx_id or f"seed-active-{task_id.value}-{attempt_number}",
            phase=task_phase,
            fencing_epoch=fencing_token,
            next_attempt_number=attempt_number + 1,
            active_claim=claim,
            current_attempt=attempt,
        )

    def group_scope_digest(self, group_name: GroupName = _GROUP) -> str | None:
        fence = self.scopes.read_scope_fence(ScopeKey(f"ready:group.{group_name.value}"), ensure_durable=True)
        if fence is None:
            return None
        return fence.domain_meta.get("group_epoch_digest")

    def commit_step(
        self,
        obl_id: OperationId,
        step: Any,
        *,
        tx_id: str,
        offset_s: int = 10,
    ) -> None:
        from qqtools.plugins.qexp.project.obligations import CommitObligationStepRequest

        obl_rec = self.obligations.read_obligation_item(obl_id, ensure_durable=True)
        assert obl_rec is not None
        next_state = (
            "COMPLETED" if step.status == "completed" else ("WAITING" if step.status == "waiting" else "PENDING")
        )
        res = self.obligations.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=obl_rec.key,
                tx_id=TxId(tx_id),
                next_state=next_state,  # type: ignore[arg-type]
                next_phase=step.next_phase or obl_rec.phase,
                next_cursor=step.next_cursor or {},
                next_due_at=step.next_due_at or _ts(offset_s),
                wait_scope=step.wait_scope,
                idle_blocking=step.idle_blocking,
                retirement_proof=step.retirement_proof,
                updated_at=_ts(offset_s),
            ),
            actor=_CLI_ACTOR,
        )
        assert res.status == "committed", f"commit_step failed: {res}"


def test_exports_and_import_hygiene() -> None:
    expected = {
        "GroupCancelStarted",
        "GroupCancelStepRequest",
        "GroupControlService",
        "GroupWorkerUpdateRequest",
        "WorkerRemovalStarted",
        "WorkerRemovalStepRequest",
        "classify_worker_removal_stale_outcome",
    }
    assert set(group_control_mod.__all__) == expected
    assert all(not name.startswith("_") for name in group_control_mod.__all__)

    project_dir = Path(group_control_mod.__file__).parent
    tier_3d_files = (
        project_dir / "group_control.py",
        project_dir / "_group_control_types.py",
        project_dir / "_group_control_tx.py",
        project_dir / "_group_control_scan.py",
        project_dir / "_group_control_cancel.py",
        project_dir / "_group_control_worker_removal.py",
    )
    for source_path in tier_3d_files:
        assert source_path.is_file(), f"Missing Tier 3D module: {source_path}"
        source = source_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(source_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                bases = [ast.unparse(base) for base in node.bases]
                assert "IntEnum" not in bases, f"{source_path.name} must not declare IntEnum {node.name}"
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "qqtools.plugins.qexp." not in mod
                assert "qqtools.plugins.qexp" not in mod
            if isinstance(node, ast.Attribute) and node.attr in {"loads", "dumps", "flock", "resolve"}:
                raise AssertionError(f"Forbidden bare attribute call .{node.attr} in {source_path.name}")


def test_pause_resume_update_workers_and_capability_denials(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    h.submit_group(
        ["t1"],
        worker_delta={_MACHINE_A.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2}},
        idem_key="idem-ctrl-1",
    )
    initial = h.groups.read_group(_GROUP, ensure_durable=True)
    assert initial is not None
    h.sink.events.clear()
    h.sink.stack_empty_checks.clear()

    # Capability denials on CLI_DRAIN, RUNNER, and LIVE_AGENT
    for denied_actor in (_CLI_DRAIN_ACTOR, _RUNNER_ACTOR, _AGENT_ACTOR):
        with pytest.raises(CapabilityDeniedError):
            h.control.pause_group(_GROUP, actor=denied_actor, updated_at=_ts(10))
        with pytest.raises(CapabilityDeniedError):
            h.control.resume_group(_GROUP, actor=denied_actor, updated_at=_ts(10))
        with pytest.raises(CapabilityDeniedError):
            h.control.update_group_workers(
                GroupWorkerUpdateRequest(group_name=_GROUP, worker_updates={_MACHINE_B.value: {}}),
                actor=denied_actor,
                updated_at=_ts(10),
            )
        with pytest.raises(CapabilityDeniedError):
            h.control.begin_group_cancel(_GROUP, terminate_running=False, actor=denied_actor, updated_at=_ts(10))
        with pytest.raises(CapabilityDeniedError):
            h.control.begin_worker_removal(_GROUP, _MACHINE_A, terminate_running=False, actor=denied_actor)

    # Pause group
    paused = h.control.pause_group(_GROUP, actor=_CLI_ACTOR, tx_id=TxId("tx-pause-1"), updated_at=_ts(20))
    assert paused.dispatch_state == "paused"
    assert paused.dispatch_epoch == initial.dispatch_epoch + 1
    assert h.group_scope_digest() == paused.group_epoch_digest.value
    assert len(h.sink.events) == 1
    assert isinstance(h.sink.events[0], GroupUpdatedEvent)
    assert h.sink.events[0].group_epoch_digest == paused.group_epoch_digest
    assert h.sink.events[0].group_rev == paused.rev
    assert h.sink.stack_empty_checks == [True]

    # Pause is idempotent when already paused
    paused_again = h.control.pause_group(_GROUP, actor=_CLI_ACTOR, updated_at=_ts(21))
    assert paused_again.rev == paused.rev
    assert paused_again.dispatch_epoch == paused.dispatch_epoch
    assert len(h.sink.events) == 1

    # Resume group
    resumed = h.control.resume_group(_GROUP, actor=_CLI_ACTOR, tx_id=TxId("tx-resume-1"), updated_at=_ts(22))
    assert resumed.dispatch_state == "active"
    assert resumed.dispatch_epoch == paused.dispatch_epoch + 1
    assert h.group_scope_digest() == resumed.group_epoch_digest.value
    assert len(h.sink.events) == 2

    # Update workers: add gpu-02, update gpu-01 gpu_limit_gpus
    updated = h.control.update_group_workers(
        GroupWorkerUpdateRequest(
            group_name=_GROUP,
            worker_updates={
                _MACHINE_A.value: {"gpu_limit_gpus": 4},
                _MACHINE_B.value: {"scheduling_role": "borrow", "gpu_limit_gpus": 1},
            },
            tx_id=TxId("tx-workers-1"),
        ),
        actor=_CLI_ACTOR,
        updated_at=_ts(25),
    )
    assert updated.worker_set_epoch == resumed.worker_set_epoch + 1
    assert updated.worker_set[_MACHINE_A.value].gpu_limit_gpus == 4
    assert updated.worker_set[_MACHINE_B.value].scheduling_role == "borrow"
    assert h.group_scope_digest() == updated.group_epoch_digest.value
    assert isinstance(h.sink.events[-1], GroupUpdatedEvent)
    assert h.sink.stack_empty_checks[-1] is True

    # P1 #6: Direct deletion of active worker is rejected
    with pytest.raises(ConflictError):
        h.control.update_group_workers(
            GroupWorkerUpdateRequest(group_name=_GROUP, worker_updates={_MACHINE_B.value: None}),
            actor=_CLI_ACTOR,
            updated_at=_ts(28),
        )

    # P1 #6: Draining worker is completely immutable (no delete, reactivate, gpu_limit, or role edits)
    started = h.control.begin_worker_removal(_GROUP, _MACHINE_B, terminate_running=False, actor=_CLI_ACTOR)
    draining_epoch = started.group.worker_set[_MACHINE_B.value].state_epoch
    assert started.group.worker_set[_MACHINE_B.value].state == "draining"
    for bad_update in (
        None,
        {"state": "active"},
        {"gpu_limit_gpus": 8},
        {"scheduling_role": "primary"},
    ):
        with pytest.raises(ConflictError):
            h.control.update_group_workers(
                GroupWorkerUpdateRequest(group_name=_GROUP, worker_updates={_MACHINE_B.value: bad_update}),
                actor=_CLI_ACTOR,
                updated_at=_ts(30),
            )
    still_draining = h.groups.read_group(_GROUP, ensure_durable=True)
    assert still_draining is not None
    assert still_draining.worker_set[_MACHINE_B.value].state_epoch == draining_epoch

    # Complete removal transitions draining -> removing (preserving entry with bumped state_epoch)
    done = h.control.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=_GROUP,
            machine_name=_MACHINE_B,
            obligation_id=started.obligation_id,
            expected_worker_state_epoch=draining_epoch,
            terminate_running=False,
            updated_at=_ts(32),
        ),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    assert done.status == "completed"
    removing_group = h.groups.read_group(_GROUP, ensure_durable=True)
    assert removing_group is not None
    removing_entry = removing_group.worker_set[_MACHINE_B.value]
    assert removing_entry.state == "removing"
    assert removing_entry.removal_obligation_id is None
    assert removing_entry.state_epoch == draining_epoch + 1

    # Re-adding a removing worker transitions removing -> active with bumped state_epoch
    readded = h.control.update_group_workers(
        GroupWorkerUpdateRequest(
            group_name=_GROUP,
            worker_updates={_MACHINE_B.value: {"state": "active", "gpu_limit_gpus": 2}},
        ),
        actor=_CLI_ACTOR,
        updated_at=_ts(34),
    )
    assert readded.worker_set[_MACHINE_B.value].state == "active"
    assert readded.worker_set[_MACHINE_B.value].state_epoch == removing_entry.state_epoch + 1

    # Purge a removing worker via None deletion
    started2 = h.control.begin_worker_removal(_GROUP, _MACHINE_B, terminate_running=False, actor=_CLI_ACTOR)
    done2 = h.control.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=_GROUP,
            machine_name=_MACHINE_B,
            obligation_id=started2.obligation_id,
            expected_worker_state_epoch=started2.expected_worker_state_epoch,
            updated_at=_ts(36),
        ),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    assert done2.status == "completed"
    purged = h.control.update_group_workers(
        GroupWorkerUpdateRequest(group_name=_GROUP, worker_updates={_MACHINE_B.value: None}),
        actor=_CLI_ACTOR,
        updated_at=_ts(38),
    )
    assert _MACHINE_B.value not in purged.worker_set


def test_begin_group_cancel_breakpoint_1b_prepared_aborted(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    h.submit_group(["old-1", "old-2"], idem_key="idem-1b-old", offset_s=0)
    old_group = h.groups.read_group(_GROUP, ensure_durable=True)
    assert old_group is not None
    h_old = old_group.next_seq - 1
    assert h_old == 2

    prep = h.submission.prepare_submission(
        SubmissionRequest(
            items=(_make_item("new-1"), _make_item("new-2")),
            target_group=_GROUP,
            create_group=False,
            idempotency_key="idem-1b-abort",
        ),
        actor=_CLI_ACTOR,
        updated_at=_ts(10),
    )

    def _crash_after_pending(point: str) -> None:
        if point == "after_group_pending":
            raise RuntimeError("simulated crash after group pending")

    with pytest.raises(RuntimeError, match="simulated crash"):
        h.submission.continue_submission(
            prep.operation_id,
            ExpectedRevision(prep.prepared_rev),
            actor=_CLI_ACTOR,
            updated_at=_ts(11),
            failpoint=_crash_after_pending,
        )

    started = h.control.begin_group_cancel(_GROUP, terminate_running=False, actor=_CLI_ACTOR, updated_at=_ts(15))
    assert isinstance(started, GroupCancelStarted)
    assert started.high_watermark == h_old
    assert started.group.pending_submission is None
    assert h.pages.read_manifest(prep.operation_id, ensure_durable=True).state == "ABORTED"  # type: ignore[union-attr]
    assert h.group_scope_digest() == started.group.group_epoch_digest.value
    assert h.obligations.read_obligation_item(started.obligation_id, ensure_durable=True) is not None


def test_begin_group_cancel_breakpoint_1b_committed_won_first(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    h.submit_group(["old-1"], idem_key="idem-1b-c-old", offset_s=0)
    prep = h.submission.prepare_submission(
        SubmissionRequest(
            items=(_make_item("new-1"), _make_item("new-2")),
            target_group=_GROUP,
            create_group=False,
            idempotency_key="idem-1b-c-new",
        ),
        actor=_CLI_ACTOR,
        updated_at=_ts(10),
    )

    def _crash_after_commit(point: str) -> None:
        if point == "after_manifest_commit":
            raise RuntimeError("simulated crash after manifest commit")

    with pytest.raises(RuntimeError, match="simulated crash"):
        h.submission.continue_submission(
            prep.operation_id,
            ExpectedRevision(prep.prepared_rev),
            actor=_CLI_ACTOR,
            updated_at=_ts(11),
            failpoint=_crash_after_commit,
        )

    pending_group = h.groups.read_group(_GROUP, ensure_durable=True)
    assert pending_group is not None and pending_group.pending_submission is not None
    h_new = pending_group.pending_submission.seq_end
    assert h_new == 3

    started = h.control.begin_group_cancel(_GROUP, terminate_running=True, actor=_CLI_ACTOR, updated_at=_ts(20))
    assert started.high_watermark == h_new
    assert started.group.pending_submission is None
    intervals = h.groups.iter_member_intervals(started.group, ensure_durable=True)
    assert any(iv.op_id == prep.operation_id and iv.seq_end == h_new for iv in intervals)


def test_begin_group_cancel_indeterminate_pending_fails_closed(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    h.submit_group(["old-1"], idem_key="idem-1b-missing", offset_s=0)
    prep = h.submission.prepare_submission(
        SubmissionRequest(
            items=(_make_item("new-1"),),
            target_group=_GROUP,
            create_group=False,
            idempotency_key="idem-1b-missing-2",
        ),
        actor=_CLI_ACTOR,
        updated_at=_ts(10),
    )

    def _crash_after_pending(point: str) -> None:
        if point == "after_group_pending":
            raise RuntimeError("crash")

    with pytest.raises(RuntimeError):
        h.submission.continue_submission(
            prep.operation_id,
            ExpectedRevision(prep.prepared_rev),
            actor=_CLI_ACTOR,
            updated_at=_ts(11),
            failpoint=_crash_after_pending,
        )

    manifest_dir = h.layout.submission_manifest_dir(prep.operation_id)
    for child in list(manifest_dir.iterdir()):
        child.unlink()

    with pytest.raises(FailClosedError):
        h.control.begin_group_cancel(_GROUP, terminate_running=False, actor=_CLI_ACTOR, updated_at=_ts(15))

    group_after = h.groups.read_group(_GROUP, ensure_durable=True)
    assert group_after is not None
    assert group_after.cancellation_barriers == ()
    assert group_after.pending_submission is not None


def test_begin_group_cancel_replay_after_completion_and_with_pending_prepared(tmp_path: Path) -> None:
    """P1 #4: Replay checks active/retired obligation before reconciling pending_submission or opening barrier."""
    h = _Harness(tmp_path)
    (t_old,) = h.submit_group(["old-1"], idem_key="idem-replay-1", offset_s=0)
    obl_id = OperationId("obl-gcancel-replay-001")

    started = h.control.begin_group_cancel(
        _GROUP, terminate_running=False, actor=_CLI_ACTOR, obligation_id=obl_id, updated_at=_ts(5)
    )
    assert started.high_watermark == 1

    # Replay while active + newer PREPARED submission pending must NOT abort the PREPARED submission!
    prep = h.submission.prepare_submission(
        SubmissionRequest(
            items=(_make_item("newer-1"),),
            target_group=_GROUP,
            create_group=False,
            idempotency_key="idem-replay-pending",
        ),
        actor=_CLI_ACTOR,
        updated_at=_ts(8),
    )

    def _crash_after_pending(point: str) -> None:
        if point == "after_group_pending":
            raise RuntimeError("crash")

    with pytest.raises(RuntimeError):
        h.submission.continue_submission(
            prep.operation_id,
            ExpectedRevision(prep.prepared_rev),
            actor=_CLI_ACTOR,
            updated_at=_ts(9),
            failpoint=_crash_after_pending,
        )

    replayed_active = h.control.begin_group_cancel(
        _GROUP, terminate_running=False, actor=_CLI_ACTOR, obligation_id=obl_id, updated_at=_ts(10)
    )
    assert replayed_active.replayed is True
    assert replayed_active.high_watermark == 1
    assert h.pages.read_manifest(prep.operation_id, ensure_durable=True).state == "PREPARED"  # type: ignore[union-attr]

    # Finish the newer submission and complete the original cancellation obligation (retiring it)
    h.submission.continue_submission(
        prep.operation_id,
        ExpectedRevision(prep.prepared_rev),
        actor=_CLI_ACTOR,
        updated_at=_ts(12),
    )
    step = h.control.advance_group_cancel_step(
        GroupCancelStepRequest(group_name=_GROUP, obligation_id=obl_id, updated_at=_ts(14)),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    assert step.status == "completed"
    # Retire obligation to retired/ archive just like ObligationRunner Phase 3 does
    obl_rec = h.obligations.read_obligation_item(obl_id, ensure_durable=True)
    assert obl_rec is not None
    from qqtools.plugins.qexp.project.obligations import CommitObligationStepRequest

    ret = h.obligations.commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=obl_rec.key,
            tx_id=TxId("tx-retire-gcancel-replay"),
            next_state="COMPLETED",
            next_phase="done",
            next_cursor=step.next_cursor or {},
            next_due_at="2026-12-21T12:00:20Z",
            retirement_proof=step.retirement_proof,
            updated_at=_ts(15),
        ),
        actor=_CLI_ACTOR,
    )
    assert ret.status == "committed"

    # Replaying AFTER completion returns original H=1 and creates NO orphan barrier!
    (t_newer,) = h.submit_group(["after-done"], create_group=False, idem_key="idem-replay-after", offset_s=16)
    replayed_done = h.control.begin_group_cancel(
        _GROUP, terminate_running=False, actor=_CLI_ACTOR, obligation_id=obl_id, updated_at=_ts(20)
    )
    assert replayed_done.replayed is True
    assert replayed_done.high_watermark == 1
    grp_after = h.groups.read_group(_GROUP, ensure_durable=True)
    assert grp_after is not None and grp_after.cancellation_barriers == ()
    assert h.tasks.read_task(t_old, ensure_durable=True).phase == "cancelled"  # type: ignore[union-attr]
    assert h.tasks.read_task(t_newer, ensure_durable=True).phase == "queued"  # type: ignore[union-attr]

    # Conflicting terminate_running on replay raises ConflictError
    with pytest.raises(ConflictError):
        h.control.begin_group_cancel(
            _GROUP, terminate_running=True, actor=_CLI_ACTOR, obligation_id=obl_id, updated_at=_ts(21)
        )


def test_begin_cancel_and_worker_removal_crash_recovery_before_enqueue(tmp_path: Path) -> None:
    """P1 #5: Crash after Group CAS and before enqueue recovers exact (H, terminate_running) on retry."""
    h = _Harness(tmp_path)
    h.submit_group(
        ["t1"],
        worker_delta={_MACHINE_A.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2}},
        idem_key="idem-crash-rec",
    )

    def _crash(point: str) -> None:
        if point == "after_group_cas_before_enqueue":
            raise RuntimeError("crash before enqueue")

    # group_cancel crash + retry recovery
    gc_obl = OperationId("obl-gcancel-crash-001")
    with pytest.raises(RuntimeError, match="crash before enqueue"):
        h.control.begin_group_cancel(
            _GROUP,
            terminate_running=True,
            actor=_CLI_ACTOR,
            obligation_id=gc_obl,
            updated_at=_ts(10),
            failpoint=_crash,
        )
    assert h.obligations.read_obligation_item(gc_obl, ensure_durable=True) is None
    recovered_gc = h.control.begin_group_cancel(
        _GROUP, terminate_running=True, actor=_CLI_ACTOR, obligation_id=gc_obl, updated_at=_ts(12)
    )
    assert recovered_gc.replayed is True
    assert recovered_gc.high_watermark == 1
    assert recovered_gc.terminate_running is True
    gc_item = h.obligations.read_obligation_item(gc_obl, ensure_durable=True)
    assert gc_item is not None and gc_item.payload["terminate_running"] is True

    # worker_remove crash + retry recovery (preserving terminate_running=True from durable intent!)
    wr_obl = OperationId("obl-wrem-crash-001")
    with pytest.raises(RuntimeError, match="crash before enqueue"):
        h.control.begin_worker_removal(
            _GROUP,
            _MACHINE_A,
            terminate_running=True,
            actor=_CLI_ACTOR,
            obligation_id=wr_obl,
            updated_at=_ts(15),
            failpoint=_crash,
        )
    assert h.obligations.read_obligation_item(wr_obl, ensure_durable=True) is None
    # Retrying with conflicting terminate_running fails cleanly
    with pytest.raises(ConflictError):
        h.control.begin_worker_removal(
            _GROUP,
            _MACHINE_A,
            terminate_running=False,
            actor=_CLI_ACTOR,
            obligation_id=wr_obl,
            updated_at=_ts(16),
        )
    # Retrying with matching or omitted obligation_id recovers intent & enqueues obligation
    recovered_wr = h.control.begin_worker_removal(
        _GROUP,
        _MACHINE_A,
        terminate_running=False,
        actor=_CLI_ACTOR,
        updated_at=_ts(17),
    )
    assert recovered_wr.replayed is True
    assert recovered_wr.obligation_id == wr_obl
    assert recovered_wr.terminate_running is True
    wr_item = h.obligations.read_obligation_item(wr_obl, ensure_durable=True)
    assert wr_item is not None and wr_item.payload["terminate_running"] is True


def test_worker_removal_wraps_back_to_earliest_active_after_later_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1 #1: Preserving earliest_active across a later CAS retry prevents premature removal."""
    from qqtools.plugins.qexp.project.task_cell import DetachedAttemptEntry, DetachedAttemptsState

    h = _Harness(tmp_path)
    t_a, t_b = h.submit_group(
        ["detached-a", "retry-b"],
        worker_delta={
            _MACHINE_A.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
            _MACHINE_B.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
        },
        idem_key="idem-p1-1-wrap",
    )
    # t_a has an unsettled detached attempt on gpu-02
    detached_entry = DetachedAttemptEntry(
        attempt_id=AttemptId(task_id=t_a, attempt_number=1),
        attempt_number=1,
        fencing_token=FencingToken(1),
        machine_name=_MACHINE_B,
        acquisition_id=AcquisitionId(f"acq-det-{t_a.value}"),
        launch_id=LaunchId("a" * 32),
        superseded_tx_id=TxId("tx-sup-a"),
        superseded_at=_T0_STR,
        settled_ref=None,
    )
    h.rewrite_task(
        t_a,
        tx_id="tx-seed-det-a",
        detached_live_attempts=DetachedAttemptsState(hot=(detached_entry,)),
    )
    # t_b has an active claim on gpu-02
    h.set_task_active(t_b, machine_name=_MACHINE_B, attempt_phase="running", launch_consumed=True)

    started = h.control.begin_worker_removal(
        _GROUP, _MACHINE_B, terminate_running=True, actor=_CLI_ACTOR, updated_at=_ts(5)
    )

    # Force Task B to exhaust cancellation retries via Lost
    orig_cell = h.tasks.cell
    fail_b = {"active": True}

    class _AlwaysLostCell:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def cas_publish(self, *args: Any, **kwargs: Any) -> Any:
            if fail_b["active"]:
                return Lost(winner_rev=99, winner_tx_id="tx-racer")
            return self._inner.cas_publish(*args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    monkeypatch.setattr(h.tasks, "cell", lambda tid: _AlwaysLostCell(orig_cell(tid)) if tid == t_b else orig_cell(tid))

    step1 = h.control.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=_GROUP,
            machine_name=_MACHINE_B,
            obligation_id=started.obligation_id,
            expected_worker_state_epoch=started.expected_worker_state_epoch,
            terminate_running=True,
            updated_at=_ts(10),
        ),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    assert step1.status == "progressed"
    assert step1.next_cursor is not None
    assert step1.next_cursor["item_index"] == 1
    assert step1.next_cursor["earliest_active"] is not None
    assert step1.next_cursor["earliest_active"]["item_index"] == 0
    h.commit_step(started.obligation_id, step1, tx_id="tx-wrap-s1", offset_s=11)

    # Settle Task B while Task A is STILL unsettled
    fail_b["active"] = False
    monkeypatch.setattr(h.tasks, "cell", orig_cell)
    h.rewrite_task(
        t_b,
        tx_id="tx-settle-b",
        offset_s=12,
        phase="cancelled",
        active_claim=None,
        current_attempt=None,
    )

    # Step 2 finishes scanning past B, MUST wrap back to A (not complete!)
    step2 = h.control.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=_GROUP,
            machine_name=_MACHINE_B,
            obligation_id=started.obligation_id,
            expected_worker_state_epoch=started.expected_worker_state_epoch,
            terminate_running=True,
            cursor=step1.next_cursor,
            updated_at=_ts(15),
        ),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    assert step2.status == "waiting"
    assert step2.next_cursor is not None
    assert step2.next_cursor["item_index"] == 0
    assert h.groups.read_group(_GROUP, ensure_durable=True).worker_set[_MACHINE_B.value].state == "draining"  # type: ignore[union-attr]
    h.commit_step(started.obligation_id, step2, tx_id="tx-wrap-s2", offset_s=16)

    # Settle Task A -> now completes and transitions gpu-02 to removing
    h.rewrite_task(
        t_a,
        tx_id="tx-settle-a",
        offset_s=18,
        detached_live_attempts=DetachedAttemptsState(hot=()),
    )
    step3 = h.control.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=_GROUP,
            machine_name=_MACHINE_B,
            obligation_id=started.obligation_id,
            expected_worker_state_epoch=started.expected_worker_state_epoch,
            terminate_running=True,
            cursor=step2.next_cursor,
            updated_at=_ts(20),
        ),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    if step3.status == "waiting":
        h.commit_step(started.obligation_id, step3, tx_id="tx-wrap-s3-rescan", offset_s=21)
        step3 = h.control.complete_worker_removal_step(
            WorkerRemovalStepRequest(
                group_name=_GROUP,
                machine_name=_MACHINE_B,
                obligation_id=started.obligation_id,
                expected_worker_state_epoch=started.expected_worker_state_epoch,
                terminate_running=True,
                cursor=step3.next_cursor or {},
                updated_at=_ts(22),
            ),
            budget=_budget(items_limit=10),
            actor=_CLI_ACTOR,
        )
    assert step3.status == "completed"
    assert h.groups.read_group(_GROUP, ensure_durable=True).worker_set[_MACHINE_B.value].state == "removing"  # type: ignore[union-attr]


def test_begin_cancel_and_worker_removal_recover_from_fresh_store_without_obligation_id(tmp_path: Path) -> None:
    """P1 #2: Fresh service calling with obligation_id=None heals unlinked barrier without orphans."""
    h = _Harness(tmp_path)
    h.submit_group(
        ["t1"],
        worker_delta={_MACHINE_A.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2}},
        idem_key="idem-p1-2-fresh",
    )

    def _crash(point: str) -> None:
        if point == "after_group_cas_before_enqueue":
            raise RuntimeError("crash before enqueue")

    with pytest.raises(RuntimeError, match="crash before enqueue"):
        h.control.begin_group_cancel(
            _GROUP,
            terminate_running=True,
            actor=_CLI_ACTOR,
            obligation_id=None,
            updated_at=_ts(5),
            failpoint=_crash,
        )
    crashed_grp = h.groups.read_group(_GROUP, ensure_durable=True)
    assert crashed_grp is not None and len(crashed_grp.cancellation_barriers) == 1
    orig_barrier = crashed_grp.cancellation_barriers[0]
    assert h.obligations.read_obligation_item(orig_barrier.obligation_id, ensure_durable=True) is None

    # Construct a brand-new GroupControlService (simulating fresh process/store)
    fresh_control = GroupControlService(
        h.layout,
        project_id=_PROJECT_ID,
        storage=h.storage,
        require_class_a_for_multiwriter=False,
    )
    recovered_gc = fresh_control.begin_group_cancel(
        _GROUP,
        terminate_running=True,
        actor=_CLI_ACTOR,
        obligation_id=None,
        updated_at=_ts(6),
    )
    assert recovered_gc.replayed is True
    assert recovered_gc.obligation_id == orig_barrier.obligation_id
    assert recovered_gc.high_watermark == orig_barrier.high_watermark
    assert len(recovered_gc.group.cancellation_barriers) == 1
    healed_obl = h.obligations.read_obligation_item(orig_barrier.obligation_id, ensure_durable=True)
    assert healed_obl is not None and healed_obl.payload["terminate_running"] is True

    # Fresh-service obligation_id=None recovery for begin_worker_removal
    with pytest.raises(RuntimeError, match="crash before enqueue"):
        h.control.begin_worker_removal(
            _GROUP,
            _MACHINE_A,
            terminate_running=True,
            actor=_CLI_ACTOR,
            obligation_id=None,
            updated_at=_ts(8),
            failpoint=_crash,
        )
    draining_grp = h.groups.read_group(_GROUP, ensure_durable=True)
    assert draining_grp is not None
    orig_wr_obl = draining_grp.worker_set[_MACHINE_A.value].removal_obligation_id
    assert orig_wr_obl is not None
    assert h.obligations.read_obligation_item(orig_wr_obl, ensure_durable=True) is None

    recovered_wr = fresh_control.begin_worker_removal(
        _GROUP,
        _MACHINE_A,
        terminate_running=False,
        actor=_CLI_ACTOR,
        obligation_id=None,
        updated_at=_ts(9),
    )
    assert recovered_wr.replayed is True
    assert recovered_wr.obligation_id == orig_wr_obl
    assert recovered_wr.terminate_running is True
    wr_obl = h.obligations.read_obligation_item(orig_wr_obl, ensure_durable=True)
    assert wr_obl is not None and wr_obl.payload["terminate_running"] is True


def test_concurrent_begin_group_cancel_replay_never_aborts_newer_prepared_submission(tmp_path: Path) -> None:
    """P1 #3: Concurrent same-ID replay entering after retirement + new PREPARED S2 never aborts S2."""
    from qqtools.plugins.qexp.project.obligations import CommitObligationStepRequest

    h = _Harness(tmp_path)
    h.submit_group(["s1"], idem_key="idem-p1-3-s1", offset_s=0)
    obl_id = OperationId("obl-gcancel-race-001")
    s2_op: list[OperationId] = []

    def _interleave(point: str) -> None:
        if point != "before_cancel_attempt":
            return
        # Caller 1 establishes and retires obl_id
        h.control.begin_group_cancel(
            _GROUP, terminate_running=False, actor=_CLI_ACTOR, obligation_id=obl_id, updated_at=_ts(2)
        )
        step = h.control.advance_group_cancel_step(
            GroupCancelStepRequest(group_name=_GROUP, obligation_id=obl_id, updated_at=_ts(3)),
            budget=_budget(items_limit=10),
            actor=_CLI_ACTOR,
        )
        assert step.status == "completed"
        obl_rec = h.obligations.read_obligation_item(obl_id, ensure_durable=True)
        assert obl_rec is not None
        h.obligations.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=obl_rec.key,
                tx_id=TxId("tx-retire-race-p1-3"),
                next_state="COMPLETED",
                next_phase="done",
                next_cursor=step.next_cursor or {},
                next_due_at="2026-12-21T12:00:10Z",
                retirement_proof=step.retirement_proof,
                updated_at=_ts(4),
            ),
            actor=_CLI_ACTOR,
        )
        # Newer PREPARED submission S2 attaches to the group
        prep2 = h.submission.prepare_submission(
            SubmissionRequest(
                items=(_make_item("s2-task"),),
                target_group=_GROUP,
                create_group=False,
                idempotency_key="idem-p1-3-s2",
            ),
            actor=_CLI_ACTOR,
            updated_at=_ts(5),
        )
        s2_op.append(prep2.operation_id)

        def _crash_after_pending(p: str) -> None:
            if p == "after_group_pending":
                raise RuntimeError("crash")

        with pytest.raises(RuntimeError):
            h.submission.continue_submission(
                prep2.operation_id,
                ExpectedRevision(prep2.prepared_rev),
                actor=_CLI_ACTOR,
                updated_at=_ts(6),
                failpoint=_crash_after_pending,
            )

    # Caller 2 resumes after Caller 1 finished and S2 attached
    caller2 = h.control.begin_group_cancel(
        _GROUP,
        terminate_running=False,
        actor=_CLI_ACTOR,
        obligation_id=obl_id,
        updated_at=_ts(10),
        failpoint=_interleave,
    )
    assert caller2.replayed is True
    assert caller2.high_watermark == 1
    assert s2_op and h.pages.read_manifest(s2_op[0], ensure_durable=True).state == "PREPARED"  # type: ignore[union-attr]


def test_concurrent_begin_worker_removal_adopts_winning_durable_intent(tmp_path: Path) -> None:
    """P1 #4: Concurrent caller omitting obligation_id adopts winner's durable intent; missing intent fails closed."""
    h = _Harness(tmp_path)
    h.submit_group(
        ["t1"],
        worker_delta={_MACHINE_A.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2}},
        idem_key="idem-p1-4-race",
    )

    def _crash(point: str) -> None:
        if point == "after_group_cas_before_enqueue":
            raise RuntimeError("crash before enqueue")

    # Caller A (terminate_running=False) wins Group CAS and crashes before enqueue
    with pytest.raises(RuntimeError, match="crash before enqueue"):
        h.control.begin_worker_removal(
            _GROUP,
            _MACHINE_A,
            terminate_running=False,
            actor=_CLI_ACTOR,
            obligation_id=None,
            updated_at=_ts(5),
            failpoint=_crash,
        )
    grp = h.groups.read_group(_GROUP, ensure_durable=True)
    assert grp is not None
    winner_obl_id = grp.worker_set[_MACHINE_A.value].removal_obligation_id
    assert winner_obl_id is not None

    # Caller B (obligation_id=None, terminate_running=True) adopts winner's durable terminate_running=False!
    caller_b = h.control.begin_worker_removal(
        _GROUP,
        _MACHINE_A,
        terminate_running=True,
        actor=_CLI_ACTOR,
        obligation_id=None,
        updated_at=_ts(7),
    )
    assert caller_b.replayed is True
    assert caller_b.obligation_id == winner_obl_id
    assert caller_b.terminate_running is False
    obl_item = h.obligations.read_obligation_item(winner_obl_id, ensure_durable=True)
    assert obl_item is not None and obl_item.payload["terminate_running"] is False

    # Missing durable intent file fails closed and is never recreated!
    intent_path = h.layout.obligations_dir / "intents" / f"{winner_obl_id.value}.json"
    assert intent_path.exists()
    assert not (h.layout.group_dir(_GROUP) / f"removal-intent.{winner_obl_id.value}.json").exists()
    intent_path.unlink()
    with pytest.raises(FailClosedError) as exc_missing:
        h.control.begin_worker_removal(
            _GROUP,
            _MACHINE_A,
            terminate_running=False,
            actor=_CLI_ACTOR,
            obligation_id=None,
            updated_at=_ts(8),
        )
    assert exc_missing.value.code == "missing_obligation_intent"
    assert not intent_path.exists()


def test_complete_worker_removal_rejects_policy_mismatch_both_directions(tmp_path: Path) -> None:
    """P1 #5: Phase-2 complete_worker_removal_step enforces authoritative terminate_running policy."""
    h = _Harness(tmp_path)
    (t1,) = h.submit_group(
        ["pol-task"],
        worker_delta={
            _MACHINE_A.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
            _MACHINE_B.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
        },
        idem_key="idem-p1-5",
    )
    h.set_task_active(t1, machine_name=_MACHINE_B, attempt_phase="running", launch_consumed=True)

    # Direction 1: started False, Phase 2 requests True -> rejected, ZERO termination intent!
    started_a = h.control.begin_worker_removal(
        _GROUP, _MACHINE_A, terminate_running=False, actor=_CLI_ACTOR, updated_at=_ts(5)
    )
    with pytest.raises(ConflictError, match="terminate_running"):
        h.control.complete_worker_removal_step(
            WorkerRemovalStepRequest(
                group_name=_GROUP,
                machine_name=_MACHINE_A,
                obligation_id=started_a.obligation_id,
                expected_worker_state_epoch=started_a.expected_worker_state_epoch,
                terminate_running=True,
                updated_at=_ts(6),
            ),
            budget=_budget(items_limit=10),
            actor=_CLI_ACTOR,
        )
    assert h.tasks.read_task(t1, ensure_durable=True).control.cancellation_requested_at is None  # type: ignore[union-attr]

    # Direction 2: started True, Phase 2 requests False -> rejected, ZERO mutation!
    started_b = h.control.begin_worker_removal(
        _GROUP, _MACHINE_B, terminate_running=True, actor=_CLI_ACTOR, updated_at=_ts(8)
    )
    with pytest.raises(ConflictError, match="terminate_running"):
        h.control.complete_worker_removal_step(
            WorkerRemovalStepRequest(
                group_name=_GROUP,
                machine_name=_MACHINE_B,
                obligation_id=started_b.obligation_id,
                expected_worker_state_epoch=started_b.expected_worker_state_epoch,
                terminate_running=False,
                updated_at=_ts(9),
            ),
            budget=_budget(items_limit=10),
            actor=_CLI_ACTOR,
        )
    assert h.tasks.read_task(t1, ensure_durable=True).control.cancellation_requested_at is None  # type: ignore[union-attr]


def test_lazy_traversal_rejects_tampered_direct_page_and_plan_root_digest(tmp_path: Path) -> None:
    """P1 #6: Tampered direct submission page fails closed before any task mutation."""
    import json

    h = _Harness(tmp_path)
    (t1,) = h.submit_group(["verify-me"], idem_key="idem-p1-6-verify", offset_s=0)
    group = h.groups.read_group(_GROUP, ensure_durable=True)
    assert group is not None
    op_id = group.member_intervals_hot[0].op_id
    page_path = h.layout.submission_pages_dir(op_id) / "p000000.json"
    doc = json.loads(page_path.read_text(encoding="utf-8"))
    doc["items"][0]["name"] = "tampered-name"
    page_path.write_text(json.dumps(doc), encoding="utf-8")

    started = h.control.begin_group_cancel(_GROUP, terminate_running=False, actor=_CLI_ACTOR, updated_at=_ts(5))
    with pytest.raises(FailClosedError):
        h.control.advance_group_cancel_step(
            GroupCancelStepRequest(group_name=_GROUP, obligation_id=started.obligation_id, updated_at=_ts(6)),
            budget=_budget(items_limit=10),
            actor=_CLI_ACTOR,
        )
    assert h.tasks.read_task(t1, ensure_durable=True).phase == "queued"  # type: ignore[union-attr]


def test_indexed_over_64_pages_bounded_single_path_and_byte_accounting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2 #7: >64-page indexed submission traverses single-path index nodes with WorkBudget byte accounting."""
    from qqtools.plugins.qexp.project.group_cell import GroupMemberInterval
    from qqtools.plugins.qexp.project.submission_pages import SubmissionTaskPlanItem
    from qqtools.plugins.qexp.project.task_cell import TaskSpecRef

    h = _Harness(tmp_path)
    h.submit_group(["seed"], idem_key="idem-p2-7-seed", offset_s=0)

    op_id = OperationId("sub_indexed_70")
    raw_items: list[SubmissionTaskPlanItem] = []
    for i in range(500):
        tid = TaskId.from_entropy((i + 10_000).to_bytes(8, "big"))
        inline_spec = {"command": ["python", "train.py"], "pad": "p" * 1850}
        from qqtools.plugins.qexp.storage import canonical_json_digest

        spec_ref = TaskSpecRef(
            lane=Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/work",
            spec_digest=Digest(canonical_json_digest(inline_spec)),
            inline_spec=inline_spec,
        )
        raw_items.append(
            SubmissionTaskPlanItem(
                task_id=tid,
                name=f"idx-{i:03d}",
                group_seq_offset=i,
                placement=TaskPlacement(mode=PlacementMode.GROUP, machines=()),
                spec_ref=spec_ref,
                rank_offset=i,
            )
        )
    manifest = h.pages.prepare_pages_and_manifest(
        operation_id=op_id,
        idempotency_key="idem-indexed-70",
        raw_request_digest=Digest("4" * 64),
        items=raw_items,
        target_group=_GROUP,
        updated_at=_ts(2),
    )
    assert manifest.page_count > 64
    committed = h.pages.transition_manifest_state(
        op_id,
        expected_rev=1,
        target_state="COMMITTED",
        tx_id=TxId("tx-commit-idx-70"),
        committed_at=_ts(3),
        actor=_CLI_ACTOR,
        updated_at=_ts(3),
    )
    grp = h.groups.read_group(_GROUP, ensure_durable=True)
    assert grp is not None
    iv = GroupMemberInterval(
        seq_start=2,
        seq_end=501,
        op_id=op_id,
        page_count=committed.page_count,
        plan_root_digest=committed.plan_root_digest,
    )
    payload = h.groups.append_member_interval(grp, iv, tx_id=TxId("tx-append-idx-70"), actor=_CLI_ACTOR)
    pub = h.tx.run_cell_tx(
        locks=(LockSpec(h.locks.group_key(_GROUP), mode="exclusive"),),
        scope_touches=(),
        cell=h.groups.cell(_GROUP),
        expected_rev=ExpectedRevision(grp.rev),
        tx_id=TxId("tx-append-idx-70"),
        build_payload=lambda _s: (payload, ()),
        actor=_CLI_ACTOR,
        updated_at=_ts(4),
    )
    assert pub.outcome == "won"

    started = h.control.begin_group_cancel(_GROUP, terminate_running=False, actor=_CLI_ACTOR, updated_at=_ts(5))

    # Legitimately advance past interval 0 (seed task) and commit the authoritative cursor first.
    step0 = h.control.advance_group_cancel_step(
        GroupCancelStepRequest(
            group_name=_GROUP,
            obligation_id=started.obligation_id,
            updated_at=_ts(5),
        ),
        budget=_budget(items_limit=1, operations_limit=10),
        actor=_CLI_ACTOR,
    )
    assert step0.status == "progressed"
    assert step0.next_cursor is not None
    assert step0.next_cursor["interval_index"] == 1
    h.commit_step(started.obligation_id, step0, tx_id="tx-idx-step0", offset_s=5)

    orig_read_index_node = h.pages.read_index_node
    index_reads: list[str] = []

    def _counting_index_node(oid: Any, rel_ref: str = "pages/index.json", **kwargs: Any) -> Any:
        index_reads.append(rel_ref)
        return orig_read_index_node(oid, rel_ref, **kwargs)

    monkeypatch.setattr(h.pages, "read_index_node", _counting_index_node)

    # Now at the indexed interval (interval_index=1) with a tiny ops_limit=2, items_limit=1 budget
    b1 = _budget(items_limit=1, operations_limit=2)
    step = h.control.advance_group_cancel_step(
        GroupCancelStepRequest(
            group_name=_GROUP,
            obligation_id=started.obligation_id,
            cursor=step0.next_cursor,
            updated_at=_ts(6),
        ),
        budget=b1,
        actor=_CLI_ACTOR,
    )
    assert step.status == "progressed"
    # At most 1 index node read in a single operations_limit=2 step (never sibling shards!)
    assert len(index_reads) <= 1
    assert b1.snapshot().bytes_consumed > 0
    h.commit_step(started.obligation_id, step, tx_id="tx-idx-step1", offset_s=6)

    # Continue until resolved_page_ref is cached -> proves strictly monotonic progress at ops_limit=2!
    cur = step.next_cursor or {}
    for step_idx in range(10):
        b_step = _budget(items_limit=1, operations_limit=2)
        next_step = h.control.advance_group_cancel_step(
            GroupCancelStepRequest(
                group_name=_GROUP,
                obligation_id=started.obligation_id,
                cursor=cur,
                updated_at=_ts(7 + step_idx),
            ),
            budget=b_step,
            actor=_CLI_ACTOR,
        )
        assert b_step.snapshot().bytes_consumed > 0
        nxt = next_step.next_cursor or {}
        assert nxt != cur
        h.commit_step(started.obligation_id, next_step, tx_id=f"tx-idx-loop-{step_idx}", offset_s=7 + step_idx)
        cur = nxt
        if cur.get("item_index", 0) >= 1:
            break
    assert cur.get("item_index", 0) >= 1


def test_worker_removal_bounded_detached_page_traversal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P2 #7: Multi-page detached attempt chain is traversed one page at a time with byte accounting."""
    from qqtools.plugins.qexp.project.task_cell import DetachedAttemptEntry, DetachedAttemptsState

    h = _Harness(tmp_path)
    (t1,) = h.submit_group(
        ["det-task"],
        worker_delta={
            _MACHINE_A.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
            _MACHINE_B.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
        },
        idem_key="idem-p2-7-det",
    )
    # Build > 36 detached entries (all settled except the oldest on gpu-02) to spill >= 2 cold pages
    cur = h.tasks.read_task(t1, ensure_durable=True)
    assert cur is not None and cur.rev is not None
    entries = [
        DetachedAttemptEntry(
            attempt_id=AttemptId(task_id=t1, attempt_number=i + 1),
            attempt_number=i + 1,
            fencing_token=FencingToken(i + 1),
            machine_name=_MACHINE_B if i == 0 else _MACHINE_A,
            acquisition_id=AcquisitionId(f"acq-d-{i:03d}"),
            launch_id=LaunchId(f"{i:032x}"),
            superseded_tx_id=TxId(f"tx-det-{i:03d}"),
            superseded_at=_T0_STR,
            settled_ref=None if i == 0 else f"attempts/{t1.value}/{i + 1}.final.done.json",
        )
        for i in range(40)
    ]
    bounded, pre_commit = h.tasks.prepare_overflows(
        cur,
        tx_id=TxId("tx-det-spill-all"),
        add_detached=entries,
        updated_at=_ts(2),
    )
    assert bounded.detached_live_attempts.detached_attempts_root is not None
    res = h.tx.run_cell_tx(
        locks=(LockSpec(h.locks.task_key(t1), mode="exclusive"),),
        scope_touches=(),
        cell=h.tasks.cell(t1),
        expected_rev=ExpectedRevision(cur.rev),
        tx_id=TxId("tx-det-spill-all"),
        build_payload=lambda _s: (bounded.to_payload(), ()),
        pre_commit_writes=pre_commit,
        actor=_CLI_ACTOR,
        updated_at=_ts(2),
    )
    assert res.outcome == "won"

    started = h.control.begin_worker_removal(
        _GROUP, _MACHINE_B, terminate_running=False, actor=_CLI_ACTOR, updated_at=_ts(5)
    )
    orig_read_det = h.tasks.read_detached_attempts_page
    det_reads: list[str] = []

    def _counting_det(tid: Any, page_ref: str, **kwargs: Any) -> Any:
        det_reads.append(page_ref)
        return orig_read_det(tid, page_ref, **kwargs)

    monkeypatch.setattr(h.tasks, "read_detached_attempts_page", _counting_det)

    # First step with operations_limit=4 reads manifest (1) + submission page (1) + task head (1) + 1 detached page (1)
    b1 = _budget(items_limit=1, operations_limit=4)
    step1 = h.control.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=_GROUP,
            machine_name=_MACHINE_B,
            obligation_id=started.obligation_id,
            expected_worker_state_epoch=started.expected_worker_state_epoch,
            terminate_running=False,
            updated_at=_ts(6),
        ),
        budget=b1,
        actor=_CLI_ACTOR,
    )
    assert len(det_reads) == 1
    assert b1.snapshot().bytes_consumed > 0
    assert step1.status in {"progressed", "waiting"}

    # R4 P1 #1: Run through EVERY committed slice until waiting; worker MUST remain draining (NOT removing)!
    h.commit_step(started.obligation_id, step1, tx_id="tx-det-s1", offset_s=7)
    last_step = step1
    for step_idx in range(10):
        if last_step.status == "waiting":
            break
        last_step = h.control.complete_worker_removal_step(
            WorkerRemovalStepRequest(
                group_name=_GROUP,
                machine_name=_MACHINE_B,
                obligation_id=started.obligation_id,
                expected_worker_state_epoch=started.expected_worker_state_epoch,
                terminate_running=False,
                updated_at=_ts(8 + step_idx),
            ),
            budget=_budget(items_limit=1, operations_limit=4),
            actor=_CLI_ACTOR,
        )
        assert last_step.status != "completed", "Premature completion while final detached attempt is unsettled!"
        h.commit_step(started.obligation_id, last_step, tx_id=f"tx-det-loop-{step_idx}", offset_s=8 + step_idx)
    assert last_step.status == "waiting"
    assert h.groups.read_group(_GROUP, ensure_durable=True).worker_set[_MACHINE_B.value].state == "draining"  # type: ignore[union-attr]

    # Settle the oldest detached attempt (now on disk as cold page) and verify completion -> removing!
    cur_t = h.tasks.read_task(t1, ensure_durable=True)
    assert cur_t is not None and cur_t.rev is not None
    settled_entries = [
        DetachedAttemptEntry(
            attempt_id=AttemptId(task_id=t1, attempt_number=i + 1),
            attempt_number=i + 1,
            fencing_token=FencingToken(i + 1),
            machine_name=_MACHINE_B if i == 0 else _MACHINE_A,
            acquisition_id=AcquisitionId(f"acq-d-{i:03d}"),
            launch_id=LaunchId(f"{i:032x}"),
            superseded_tx_id=TxId(f"tx-det-s-{i:03d}"),
            superseded_at=_T0_STR,
            settled_ref=f"attempts/{t1.value}/{i + 1}.final.done.json",
        )
        for i in range(40)
    ]
    cleared_task = TaskAggregate(
        task_id=cur_t.task_id,
        name=cur_t.name,
        created_at=cur_t.created_at,
        updated_at=_T0_STR,
        phase=cur_t.phase,
        phase_changed_at=_T0_STR,
        spec_ref=cur_t.spec_ref,
        placement=cur_t.placement,
        scheduling=cur_t.scheduling,
        actor=TaskActor.from_verified(_CLI_ACTOR),
        submission_op_id=cur_t.submission_op_id,
        group_name=cur_t.group_name,
        group_seq=cur_t.group_seq,
        phase_reason=cur_t.phase_reason,
        depends_on_task_ids=cur_t.depends_on_task_ids,
        depends_on_blob_ref=cur_t.depends_on_blob_ref,
        dependency_graph_rev=cur_t.dependency_graph_rev,
        control=cur_t.control,
        fencing_epoch=cur_t.fencing_epoch,
        next_attempt_number=cur_t.next_attempt_number,
        active_claim=cur_t.active_claim,
        current_attempt=cur_t.current_attempt,
        last_archive_ref=cur_t.last_archive_ref,
        tx_decisions=cur_t.tx_decisions,
        detached_live_attempts=DetachedAttemptsState(hot=()),
        pending_releases=cur_t.pending_releases,
    )
    del settled_entries
    res_settle = h.tx.run_cell_tx(
        locks=(LockSpec(h.locks.task_key(t1), mode="exclusive"),),
        scope_touches=(),
        cell=h.tasks.cell(t1),
        expected_rev=ExpectedRevision(cur_t.rev),
        tx_id=TxId("tx-det-settle-final"),
        build_payload=lambda _s: (cleared_task.to_payload(), ()),
        actor=_CLI_ACTOR,
        updated_at=_ts(25),
    )
    assert res_settle.outcome == "won"
    done_step = h.control.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=_GROUP,
            machine_name=_MACHINE_B,
            obligation_id=started.obligation_id,
            expected_worker_state_epoch=started.expected_worker_state_epoch,
            terminate_running=False,
            updated_at=_ts(26),
        ),
        budget=_budget(items_limit=10, operations_limit=20),
        actor=_CLI_ACTOR,
    )
    assert done_step.status == "completed"
    assert h.groups.read_group(_GROUP, ensure_durable=True).worker_set[_MACHINE_B.value].state == "removing"  # type: ignore[union-attr]


def test_small_work_budget_validation_and_monotonic_progress(tmp_path: Path) -> None:
    """P2 #8: Reject operations_limit<2 / undersized bytes_limit; strictly progress with (items=1, ops=2)."""
    from qqtools.plugins.qexp.kernel import ValidationError

    h = _Harness(tmp_path)
    t1, t2 = h.submit_group(["sm-1", "sm-2"], idem_key="idem-p2-8", offset_s=0)
    started = h.control.begin_group_cancel(_GROUP, terminate_running=False, actor=_CLI_ACTOR, updated_at=_ts(5))

    with pytest.raises(ValidationError, match="operations_limit"):
        h.control.advance_group_cancel_step(
            GroupCancelStepRequest(group_name=_GROUP, obligation_id=started.obligation_id, updated_at=_ts(6)),
            budget=_budget(items_limit=1, operations_limit=1),
            actor=_CLI_ACTOR,
        )

    tiny_bytes_budget = WorkBudget(
        WorkBudgetPolicy(
            items_limit=1,
            operations_limit=2,
            bytes_limit=10,
            soft_deadline_ms=60_000,
            initial_batch_size=1,
        ),
        clock_ns=lambda: 1_000,
    )
    with pytest.raises(ValidationError, match="bytes_limit"):
        h.control.advance_group_cancel_step(
            GroupCancelStepRequest(group_name=_GROUP, obligation_id=started.obligation_id, updated_at=_ts(6)),
            budget=tiny_bytes_budget,
            actor=_CLI_ACTOR,
        )

    cur: dict[str, Any] = {}
    for step_idx in range(10):
        step = h.control.advance_group_cancel_step(
            GroupCancelStepRequest(
                group_name=_GROUP,
                obligation_id=started.obligation_id,
                cursor=cur,
                updated_at=_ts(7 + step_idx),
            ),
            budget=_budget(items_limit=1, operations_limit=2),
            actor=_CLI_ACTOR,
        )
        h.commit_step(started.obligation_id, step, tx_id=f"tx-sm-{step_idx}", offset_s=7 + step_idx)
        if step.status == "completed":
            break
        nxt = dict(step.next_cursor or {})
        assert nxt != cur
        cur = nxt
    else:
        raise AssertionError("Did not complete with (items_limit=1, operations_limit=2)")

    assert h.tasks.read_task(t1, ensure_durable=True).phase == "cancelled"  # type: ignore[union-attr]
    assert h.tasks.read_task(t2, ensure_durable=True).phase == "cancelled"  # type: ignore[union-attr]


def test_advance_group_cancel_step_budget_cold_intervals_and_ab01_guard(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    t_queued, t_starting, t_running = h.submit_group(["q1", "s1", "r1"], idem_key="idem-adv-1", offset_s=0)
    launch_id = LaunchId("f" * 32)
    h.set_task_active(
        t_starting, machine_name=_MACHINE_A, attempt_phase="starting", launch_consumed=False, launch_id=launch_id
    )
    h.set_task_active(t_running, machine_name=_MACHINE_B, attempt_phase="running", launch_consumed=True)

    started = h.control.begin_group_cancel(_GROUP, terminate_running=False, actor=_CLI_ACTOR, updated_at=_ts(10))
    assert started.high_watermark == 3

    # Step through with bounded items_limit=1
    step1 = h.control.advance_group_cancel_step(
        GroupCancelStepRequest(group_name=_GROUP, obligation_id=started.obligation_id, updated_at=_ts(11)),
        budget=_budget(items_limit=1),
        actor=_CLI_ACTOR,
    )
    assert step1.status == "progressed"
    assert h.tasks.read_task(t_queued, ensure_durable=True).phase == "cancelled"  # type: ignore[union-attr]
    assert h.tasks.read_task(t_starting, ensure_durable=True).control.cancellation_requested_at is None  # type: ignore[union-attr]
    h.commit_step(started.obligation_id, step1, tx_id="tx-adv-s1", offset_s=11)

    step2 = h.control.advance_group_cancel_step(
        GroupCancelStepRequest(
            group_name=_GROUP,
            obligation_id=started.obligation_id,
            cursor=step1.next_cursor or {},
            updated_at=_ts(12),
        ),
        budget=_budget(items_limit=1),
        actor=_CLI_ACTOR,
    )
    assert step2.status == "progressed"
    t_s_after = h.tasks.read_task(t_starting, ensure_durable=True)
    assert t_s_after is not None
    assert t_s_after.phase == "queued"
    assert t_s_after.active_claim is not None
    assert t_s_after.current_attempt is not None
    assert t_s_after.current_attempt.phase == "starting"
    assert t_s_after.current_attempt.launch_id == launch_id
    assert t_s_after.control.cancellation_requested_at is not None
    assert t_s_after.control.terminate_running is False
    h.commit_step(started.obligation_id, step2, tx_id="tx-adv-s2", offset_s=12)

    step3 = h.control.advance_group_cancel_step(
        GroupCancelStepRequest(
            group_name=_GROUP,
            obligation_id=started.obligation_id,
            cursor=step2.next_cursor or {},
            updated_at=_ts(13),
        ),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    assert step3.status == "completed"
    t_r_after = h.tasks.read_task(t_running, ensure_durable=True)
    assert t_r_after is not None and t_r_after.control.cancellation_requested_at is not None
    assert t_r_after.control.terminate_running is False

    done_group = h.groups.read_group(_GROUP, ensure_durable=True)
    assert done_group is not None
    assert done_group.cancellation_barriers == ()
    assert done_group.completed_high_watermark == 3
    assert h.group_scope_digest() == done_group.group_epoch_digest.value

    # AB-01 guard: replaying completed/missing barrier produces ZERO Task or ScopeFence mutations
    snap_before = _tree_snapshot(h.root)
    noop_completed = h.control.advance_group_cancel_step(
        GroupCancelStepRequest(group_name=_GROUP, obligation_id=started.obligation_id, updated_at=_ts(20)),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    assert noop_completed.status == "noop_stale"
    noop_missing = h.control.advance_group_cancel_step(
        GroupCancelStepRequest(group_name=_GROUP, obligation_id=OperationId("obl-unknown-999"), updated_at=_ts(21)),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    assert noop_missing.status == "noop_stale"
    assert _tree_snapshot(h.root) == snap_before


def test_advance_group_cancel_retries_on_owner_change_and_cas_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1 #3: Owner-scope change and CAS Lost MUST retry and NEVER skip an uncancelled member."""
    h = _Harness(tmp_path)
    (t1,) = h.submit_group(["retry-me"], idem_key="idem-cas-retry", offset_s=0)
    started = h.control.begin_group_cancel(_GROUP, terminate_running=False, actor=_CLI_ACTOR, updated_at=_ts(5))

    # Inject (1) owner-scope change once, then (2) Task CAS Lost once, before succeeding!
    orig_read_task = h.tasks.read_task
    orig_cell = h.tasks.cell
    state = {"owner_flipped": False, "cas_lost": False}

    def _flip_owner_once(task_id: TaskId, *, ensure_durable: bool = False) -> TaskAggregate | None:
        task = orig_read_task(task_id, ensure_durable=ensure_durable)
        if (
            task is not None
            and task_id == t1
            and not state["owner_flipped"]
            and any(k.rank == 50 for k, _ in h.locks.held_locks())
        ):
            state["owner_flipped"] = True
            # Return a snapshot with a different ready owner so cur_owner != owner_scope triggers retry!
            return TaskAggregate(
                task_id=task.task_id,
                name=task.name,
                created_at=task.created_at,
                updated_at=task.updated_at,
                phase=task.phase,
                phase_changed_at=task.phase_changed_at,
                spec_ref=task.spec_ref,
                placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE_A,)),
                scheduling=task.scheduling,
                actor=task.actor,
                submission_op_id=task.submission_op_id,
                group_name=task.group_name,
                group_seq=task.group_seq,
                phase_reason=task.phase_reason,
                depends_on_task_ids=task.depends_on_task_ids,
                depends_on_blob_ref=task.depends_on_blob_ref,
                dependency_graph_rev=task.dependency_graph_rev,
                control=task.control,
                fencing_epoch=task.fencing_epoch,
                next_attempt_number=task.next_attempt_number,
                active_claim=task.active_claim,
                current_attempt=task.current_attempt,
                last_archive_ref=task.last_archive_ref,
                tx_decisions=task.tx_decisions,
                detached_live_attempts=task.detached_live_attempts,
                pending_releases=task.pending_releases,
                rev=task.rev,
                cell_incarnation=task.cell_incarnation,
            )
        return task

    class _FlakyCell:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def cas_publish(self, *args: Any, **kwargs: Any) -> Any:
            if not state["cas_lost"]:
                state["cas_lost"] = True
                return Lost(winner_rev=99, winner_tx_id="tx-racer")
            return self._inner.cas_publish(*args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    monkeypatch.setattr(h.tasks, "read_task", _flip_owner_once)
    monkeypatch.setattr(h.tasks, "cell", lambda tid: _FlakyCell(orig_cell(tid)))

    step = h.control.advance_group_cancel_step(
        GroupCancelStepRequest(group_name=_GROUP, obligation_id=started.obligation_id, updated_at=_ts(10)),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    assert state["owner_flipped"] is True
    assert state["cas_lost"] is True
    assert step.status == "completed"
    t_after = orig_read_task(t1, ensure_durable=True)
    assert t_after is not None and t_after.phase == "cancelled"


def test_advance_group_cancel_traverses_cold_interval_pages(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    task_ids: list[TaskId] = []
    for idx in range(34):
        created = h.submit_group(
            [f"cold-{idx:02d}"],
            create_group=(idx == 0),
            idem_key=f"idem-cold-{idx:02d}",
            offset_s=idx,
        )
        task_ids.extend(created)
    group = h.groups.read_group(_GROUP, ensure_durable=True)
    assert group is not None and group.intervals_root is not None

    started = h.control.begin_group_cancel(_GROUP, terminate_running=False, actor=_CLI_ACTOR, updated_at=_ts(100))
    assert started.high_watermark == 34
    step = h.control.advance_group_cancel_step(
        GroupCancelStepRequest(group_name=_GROUP, obligation_id=started.obligation_id, updated_at=_ts(101)),
        budget=_budget(items_limit=100, operations_limit=200),
        actor=_CLI_ACTOR,
    )
    assert step.status == "completed"
    for tid in task_ids:
        t = h.tasks.read_task(tid, ensure_durable=True)
        assert t is not None and t.phase == "cancelled"


def test_worker_removal_revalidates_claim_identity_before_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1 #2: Replacing gpu-02's attempt with gpu-01 between scan and TASK(50, EX) MUST NOT cancel gpu-01."""
    h = _Harness(tmp_path)
    (t1,) = h.submit_group(
        ["race-task"],
        worker_delta={
            _MACHINE_A.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
            _MACHINE_B.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
        },
        idem_key="idem-wrem-race",
    )
    h.set_task_active(
        t1,
        machine_name=_MACHINE_B,
        attempt_number=1,
        fencing_token=1,
        attempt_phase="running",
        launch_consumed=True,
    )
    started = h.control.begin_worker_removal(
        _GROUP, _MACHINE_B, terminate_running=True, actor=_CLI_ACTOR, updated_at=_ts(10)
    )

    orig_read_task = h.tasks.read_task
    replaced = {"done": False}

    def _swap_claim_during_scan(task_id: TaskId, *, ensure_durable: bool = False) -> TaskAggregate | None:
        snap = orig_read_task(task_id, ensure_durable=ensure_durable)
        if (
            task_id == t1
            and not replaced["done"]
            and any(k.rank == 40 for k, _ in h.locks.held_locks())
            and any(k.rank == 50 for k, _ in h.locks.held_locks())
            and snap is not None
        ):
            replaced["done"] = True
            # Simulate intervening settlement + retry on gpu-01 (attempt 2, fencing_token 2)
            replacement_claim = TaskActiveClaim(
                attempt_id=AttemptId(task_id=t1, attempt_number=2),
                attempt_number=2,
                fencing_token=FencingToken(2),
                machine_name=_MACHINE_A,
                runtime_id=_RUNTIME_A,
                registration_generation=_INC_A,
                acquisition_id=AcquisitionId(f"acq-repl-{t1.value}"),
                assigned_gpus=(0,),
                assigned_cpus=0,
                authority_mode=AuthorityMode.HOLDER_BOUND,
            )
            return TaskAggregate(
                task_id=snap.task_id,
                name=snap.name,
                created_at=snap.created_at,
                updated_at=snap.updated_at,
                phase=snap.phase,
                phase_changed_at=snap.phase_changed_at,
                spec_ref=snap.spec_ref,
                placement=snap.placement,
                scheduling=snap.scheduling,
                actor=snap.actor,
                submission_op_id=snap.submission_op_id,
                group_name=snap.group_name,
                group_seq=snap.group_seq,
                phase_reason=snap.phase_reason,
                depends_on_task_ids=snap.depends_on_task_ids,
                depends_on_blob_ref=snap.depends_on_blob_ref,
                dependency_graph_rev=snap.dependency_graph_rev,
                control=snap.control,
                fencing_epoch=2,
                next_attempt_number=3,
                active_claim=replacement_claim,
                current_attempt=TaskCurrentAttempt(
                    attempt_id=replacement_claim.attempt_id,
                    attempt_number=2,
                    phase="starting",
                    launch_id=LaunchId("a" * 32),
                    launch_consumed=False,
                ),
                last_archive_ref=snap.last_archive_ref,
                tx_decisions=snap.tx_decisions,
                detached_live_attempts=snap.detached_live_attempts,
                pending_releases=snap.pending_releases,
                rev=snap.rev,
                cell_incarnation=snap.cell_incarnation,
            )
        return snap

    monkeypatch.setattr(h.tasks, "read_task", _swap_claim_during_scan)
    step = h.control.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=_GROUP,
            machine_name=_MACHINE_B,
            obligation_id=started.obligation_id,
            expected_worker_state_epoch=started.expected_worker_state_epoch,
            terminate_running=True,
            updated_at=_ts(15),
        ),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    assert replaced["done"] is True
    assert step.status == "waiting"
    # Replacement task was NOT cancelled!
    t_after = orig_read_task(t1, ensure_durable=True)
    assert t_after is not None
    assert t_after.control.cancellation_requested_at is None
    assert t_after.control.terminate_running is False


def test_worker_removal_wait_drain_complete_and_ab01_guards(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    (t_active,) = h.submit_group(
        ["w1"],
        worker_delta={
            _MACHINE_A.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
            _MACHINE_B.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
        },
        idem_key="idem-wrem-1",
    )
    h.set_task_active(t_active, machine_name=_MACHINE_B, attempt_phase="running", launch_consumed=True)

    started = h.control.begin_worker_removal(
        _GROUP, _MACHINE_B, terminate_running=True, actor=_CLI_ACTOR, updated_at=_ts(10)
    )
    assert isinstance(started, WorkerRemovalStarted)
    assert started.group.worker_set[_MACHINE_B.value].state == "draining"
    assert started.group.worker_set[_MACHINE_B.value].removal_obligation_id == started.obligation_id
    assert h.group_scope_digest() == started.group.group_epoch_digest.value

    waiting = h.control.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=_GROUP,
            machine_name=_MACHINE_B,
            obligation_id=started.obligation_id,
            expected_worker_state_epoch=started.expected_worker_state_epoch,
            terminate_running=True,
            updated_at=_ts(15),
        ),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    assert waiting.status == "waiting"
    assert waiting.wait_scope is WaitScope.PEER_LOCAL
    assert waiting.idle_blocking is False
    t_after_wait = h.tasks.read_task(t_active, ensure_durable=True)
    assert t_after_wait is not None
    assert t_after_wait.control.terminate_running is True
    assert t_after_wait.control.cancellation_requested_at is not None

    # AB-01 guard checks BEFORE draining produce ZERO writes
    snap_before_ab01 = _tree_snapshot(h.root)
    assert (
        h.control.complete_worker_removal_step(
            WorkerRemovalStepRequest(
                group_name=_GROUP,
                machine_name=_MACHINE_B,
                obligation_id=OperationId("obl-stale-999"),
                expected_worker_state_epoch=started.expected_worker_state_epoch,
                terminate_running=True,
                updated_at=_ts(16),
            ),
            budget=_budget(items_limit=10),
            actor=_CLI_ACTOR,
        ).status
        == "noop_stale"
    )
    assert (
        h.control.complete_worker_removal_step(
            WorkerRemovalStepRequest(
                group_name=_GROUP,
                machine_name=_MACHINE_B,
                obligation_id=started.obligation_id,
                expected_worker_state_epoch=started.expected_worker_state_epoch + 1,
                terminate_running=True,
                updated_at=_ts(17),
            ),
            budget=_budget(items_limit=10),
            actor=_CLI_ACTOR,
        ).status
        == "noop_stale"
    )
    assert (
        h.control.complete_worker_removal_step(
            WorkerRemovalStepRequest(
                group_name=_GROUP,
                machine_name=_MACHINE_A,
                obligation_id=started.obligation_id,
                expected_worker_state_epoch=0,
                terminate_running=False,
                updated_at=_ts(18),
            ),
            budget=_budget(items_limit=10),
            actor=_CLI_ACTOR,
        ).status
        == "noop_stale"
    )
    assert _tree_snapshot(h.root) == snap_before_ab01

    # Clear active attempt by settling to cancelled
    h.rewrite_task(
        t_active,
        tx_id="tx-settle-wrem-1",
        offset_s=20,
        phase="cancelled",
        phase_reason="drained",
        fencing_epoch=2,
        active_claim=None,
        current_attempt=None,
    )

    h.commit_step(started.obligation_id, waiting, tx_id="tx-wrem-wait-1", offset_s=21)
    h.sink.events.clear()
    completed = h.control.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=_GROUP,
            machine_name=_MACHINE_B,
            obligation_id=started.obligation_id,
            expected_worker_state_epoch=started.expected_worker_state_epoch,
            terminate_running=True,
            cursor=waiting.next_cursor or {},
            updated_at=_ts(25),
        ),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    if completed.status == "waiting":
        h.commit_step(started.obligation_id, completed, tx_id="tx-wrem-rescan-1", offset_s=26)
        completed = h.control.complete_worker_removal_step(
            WorkerRemovalStepRequest(
                group_name=_GROUP,
                machine_name=_MACHINE_B,
                obligation_id=started.obligation_id,
                expected_worker_state_epoch=started.expected_worker_state_epoch,
                terminate_running=True,
                cursor=completed.next_cursor or {},
                updated_at=_ts(27),
            ),
            budget=_budget(items_limit=10),
            actor=_CLI_ACTOR,
        )
    assert completed.status == "completed"
    final_group = h.groups.read_group(_GROUP, ensure_durable=True)
    assert final_group is not None
    assert final_group.worker_set[_MACHINE_B.value].state == "removing"
    assert final_group.worker_set[_MACHINE_B.value].removal_obligation_id is None
    assert final_group.worker_set_epoch == started.group.worker_set_epoch + 1
    assert h.group_scope_digest() == final_group.group_epoch_digest.value
    assert any(isinstance(ev, GroupUpdatedEvent) and ev.group_rev == final_group.rev for ev in h.sink.events)

    # Re-running after transition to removing is an idempotent AB-01 no-op with ZERO writes
    snap_after_done = _tree_snapshot(h.root)
    after_done = h.control.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=_GROUP,
            machine_name=_MACHINE_B,
            obligation_id=started.obligation_id,
            expected_worker_state_epoch=started.expected_worker_state_epoch,
            terminate_running=True,
            updated_at=_ts(30),
        ),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    assert after_done.status == "noop_stale"
    assert _tree_snapshot(h.root) == snap_after_done


def test_group_writers_reconcile_committed_pending_submission(tmp_path: Path) -> None:
    """P1 #7: update_group_workers and begin_worker_removal materialize COMMITTED pending_submission first."""
    h = _Harness(tmp_path)
    h.submit_group(
        ["base-1"],
        worker_delta={_MACHINE_A.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2}},
        idem_key="idem-p7-base",
    )

    prep = h.submission.prepare_submission(
        SubmissionRequest(
            items=(_make_item("committed-1"),),
            target_group=_GROUP,
            create_group=False,
            worker_delta={_MACHINE_B.value: {"scheduling_role": "primary", "gpu_limit_gpus": 1}},
            idempotency_key="idem-p7-committed",
        ),
        actor=_CLI_ACTOR,
        updated_at=_ts(5),
    )

    def _crash_after_commit(point: str) -> None:
        if point == "after_manifest_commit":
            raise RuntimeError("crash after manifest commit")

    with pytest.raises(RuntimeError):
        h.submission.continue_submission(
            prep.operation_id,
            ExpectedRevision(prep.prepared_rev),
            actor=_CLI_ACTOR,
            updated_at=_ts(6),
            failpoint=_crash_after_commit,
        )

    assert h.groups.read_group(_GROUP, ensure_durable=True).pending_submission is not None  # type: ignore[union-attr]
    # update_group_workers materializes committed pending_submission (adding gpu-02) BEFORE updating gpu-02!
    updated = h.control.update_group_workers(
        GroupWorkerUpdateRequest(group_name=_GROUP, worker_updates={_MACHINE_B.value: {"gpu_limit_gpus": 3}}),
        actor=_CLI_ACTOR,
        updated_at=_ts(10),
    )
    assert updated.pending_submission is None
    assert updated.worker_set[_MACHINE_B.value].gpu_limit_gpus == 3
    assert any(iv.op_id == prep.operation_id for iv in h.groups.iter_member_intervals(updated, ensure_durable=True))


def test_group_writers_preserve_prepared_pending_submission(tmp_path: Path) -> None:
    """P1 #7: non-cancel writers MUST leave PREPARED pending_submission untouched."""
    h = _Harness(tmp_path)
    h.submit_group(["base-1"], idem_key="idem-p7-prep-base")
    prep = h.submission.prepare_submission(
        SubmissionRequest(
            items=(_make_item("prep-1"),),
            target_group=_GROUP,
            create_group=False,
            idempotency_key="idem-p7-prep-new",
        ),
        actor=_CLI_ACTOR,
        updated_at=_ts(5),
    )

    def _crash_after_pending(point: str) -> None:
        if point == "after_group_pending":
            raise RuntimeError("crash after pending")

    with pytest.raises(RuntimeError):
        h.submission.continue_submission(
            prep.operation_id,
            ExpectedRevision(prep.prepared_rev),
            actor=_CLI_ACTOR,
            updated_at=_ts(6),
            failpoint=_crash_after_pending,
        )

    paused = h.control.pause_group(_GROUP, actor=_CLI_ACTOR, updated_at=_ts(10))
    assert paused.dispatch_state == "paused"
    assert paused.pending_submission is not None
    assert h.pages.read_manifest(prep.operation_id, ensure_durable=True).state == "PREPARED"  # type: ignore[union-attr]


def test_advance_group_cancel_lazy_multipage_submission_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P2 #8: Multi-page submission reads are strictly bounded by WorkBudget per step."""
    h = _Harness(tmp_path)
    # 19 byte-packed tasks span 4 uneven submission pages ([6, 6, 6, 1]).
    packed_cmd = ("python", "run.py", "a" * 1800)
    names = [f"mp-{idx:03d}" for idx in range(19)]
    tids = h.submit_group(names, idem_key="idem-multipage", offset_s=0, command=packed_cmd)
    group = h.groups.read_group(_GROUP, ensure_durable=True)
    assert group is not None
    interval = group.member_intervals_hot[0]
    assert interval.page_count == 4
    manifest = h.pages.read_manifest(interval.op_id, ensure_durable=True)
    assert manifest is not None
    assert [page.item_count for page in manifest.pages] == [6, 6, 6, 1]

    started = h.control.begin_group_cancel(_GROUP, terminate_running=False, actor=_CLI_ACTOR, updated_at=_ts(10))

    orig_read_page = h.pages.read_page
    reads_this_step: list[int] = []

    def _counting_read_page(op_id: Any, page_ref: Any, **kwargs: Any) -> Any:
        reads_this_step.append(page_ref.page_index if hasattr(page_ref, "page_index") else page_ref)
        return orig_read_page(op_id, page_ref, **kwargs)

    monkeypatch.setattr(h.pages, "read_page", _counting_read_page)

    # First step with items_limit=4 (non-divisible by page size 6) must read ONLY page 0!
    step1 = h.control.advance_group_cancel_step(
        GroupCancelStepRequest(group_name=_GROUP, obligation_id=started.obligation_id, updated_at=_ts(11)),
        budget=_budget(items_limit=4, operations_limit=8),
        actor=_CLI_ACTOR,
    )
    assert step1.status == "progressed"
    assert reads_this_step == [0]
    h.commit_step(started.obligation_id, step1, tx_id="tx-mp-step-1", offset_s=11)

    # Finish remaining tasks with non-divisible items_limit=4 so cursors cross page boundaries mid-page.
    cursor = step1.next_cursor or {}
    steps = 1
    saw_cross_page_step = False
    while True:
        reads_this_step.clear()
        step = h.control.advance_group_cancel_step(
            GroupCancelStepRequest(
                group_name=_GROUP,
                obligation_id=started.obligation_id,
                cursor=cursor,
                updated_at=_ts(12 + steps),
            ),
            budget=_budget(items_limit=4, operations_limit=64),
            actor=_CLI_ACTOR,
        )
        if len(set(reads_this_step)) >= 2:
            saw_cross_page_step = True
        steps += 1
        h.commit_step(started.obligation_id, step, tx_id=f"tx-mp-step-{steps}", offset_s=12 + steps)
        if step.status == "completed":
            break
        cursor = step.next_cursor or {}
        assert steps < 20

    assert saw_cross_page_step is True
    assert steps >= 5
    assert h.tasks.read_task(tids[0], ensure_durable=True).phase == "cancelled"  # type: ignore[union-attr]
    assert h.tasks.read_task(tids[-1], ensure_durable=True).phase == "cancelled"  # type: ignore[union-attr]


def test_r3_p1_1_cold_interval_progress_with_ops_2_and_tight_bytes_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3 P1 #1: Cold-interval cancel & worker removal complete monotonically at ops_limit=2 and tight bytes_limit."""
    monkeypatch.setattr(group_cell_mod, "GROUP_HOT_INTERVALS_MAX_ITEMS", 2)
    h_cancel = _Harness(tmp_path / "cancel")
    task_ids: list[TaskId] = []
    for idx in range(5):
        created = h_cancel.submit_group(
            [f"rc-{idx:02d}"],
            create_group=(idx == 0),
            idem_key=f"idem-r3-cold-{idx:02d}",
            offset_s=idx,
        )
        task_ids.extend(created)
    group = h_cancel.groups.read_group(_GROUP, ensure_durable=True)
    assert group is not None and group.intervals_root is not None

    started = h_cancel.control.begin_group_cancel(
        _GROUP, terminate_running=False, actor=_CLI_ACTOR, updated_at=_ts(100)
    )
    cur: dict[str, Any] = {}
    for step_idx in range(400):
        step = h_cancel.control.advance_group_cancel_step(
            GroupCancelStepRequest(
                group_name=_GROUP,
                obligation_id=started.obligation_id,
                cursor=cur,
                updated_at=_ts(101 + step_idx),
            ),
            budget=_budget(items_limit=1, operations_limit=2),
            actor=_CLI_ACTOR,
        )
        h_cancel.commit_step(started.obligation_id, step, tx_id=f"tx-r3-ops2-{step_idx}", offset_s=101 + step_idx)
        if step.status == "completed":
            break
        nxt = dict(step.next_cursor or {})
        assert nxt != cur
        cur = nxt
    else:
        raise AssertionError("Cold-interval cancel stalled with (items_limit=1, operations_limit=2)")
    assert all(h_cancel.tasks.read_task(tid, ensure_durable=True).phase == "cancelled" for tid in task_ids)  # type: ignore[union-attr]

    # Tight single-file bytes_limit: fits submission page OR task head individually, NOT both together!
    h_bytes = _Harness(tmp_path / "bytes")
    (tb1, tb2) = h_bytes.submit_group(["tb-1", "tb-2"], idem_key="idem-r3-bytes", offset_s=0)
    started_b = h_bytes.control.begin_group_cancel(_GROUP, terminate_running=False, actor=_CLI_ACTOR, updated_at=_ts(5))
    grp_b = h_bytes.groups.read_group(_GROUP, ensure_durable=True)
    assert grp_b is not None
    op_id_b = grp_b.member_intervals_hot[0].op_id
    man_b = h_bytes.pages.read_manifest(op_id_b, ensure_durable=True)
    assert man_b is not None
    sub_sz = (h_bytes.layout.submission_dir(op_id_b) / man_b.pages[0].ref).stat().st_size
    task_sz = max(
        (h_bytes.layout.task_dir(tb1) / "v0000000001.json").stat().st_size,
        (h_bytes.layout.task_dir(tb2) / "v0000000001.json").stat().st_size,
    )
    tight_limit = max(sub_sz, task_sz) + 64
    assert tight_limit < sub_sz + task_sz
    assert tight_limit < 2 * task_sz
    cur_b: dict[str, Any] = {}
    saw_pending_task_id = False
    for step_idx in range(30):
        b_tight = WorkBudget(
            WorkBudgetPolicy(
                items_limit=1,
                operations_limit=4,
                bytes_limit=tight_limit,
                soft_deadline_ms=60_000,
                initial_batch_size=1,
            ),
            clock_ns=lambda: 1_000,
        )
        step = h_bytes.control.advance_group_cancel_step(
            GroupCancelStepRequest(
                group_name=_GROUP,
                obligation_id=started_b.obligation_id,
                cursor=cur_b,
                updated_at=_ts(6 + step_idx),
            ),
            budget=b_tight,
            actor=_CLI_ACTOR,
        )
        h_bytes.commit_step(started_b.obligation_id, step, tx_id=f"tx-r3-bytes-{step_idx}", offset_s=6 + step_idx)
        if step.status == "completed":
            break
        nxt_b = dict(step.next_cursor or {})
        if nxt_b.get("pending_task_id") is not None:
            saw_pending_task_id = True
        assert nxt_b != cur_b
        cur_b = nxt_b
    else:
        raise AssertionError("Cancel stalled with tight single-file bytes_limit")
    assert saw_pending_task_id is True
    assert h_bytes.tasks.read_task(tb1, ensure_durable=True).phase == "cancelled"  # type: ignore[union-attr]
    assert h_bytes.tasks.read_task(tb2, ensure_durable=True).phase == "cancelled"  # type: ignore[union-attr]

    # Cold-interval worker removal at (items_limit=1, operations_limit=2)
    h_wr = _Harness(tmp_path / "wrem")
    for idx in range(5):
        h_wr.submit_group(
            [f"rw-{idx:02d}"],
            create_group=(idx == 0),
            worker_delta=(
                {
                    _MACHINE_A.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
                    _MACHINE_B.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
                }
                if idx == 0
                else None
            ),
            idem_key=f"idem-r3-wr-{idx:02d}",
            offset_s=idx,
        )
    assert h_wr.groups.read_group(_GROUP, ensure_durable=True).intervals_root is not None  # type: ignore[union-attr]
    ws = h_wr.control.begin_worker_removal(
        _GROUP, _MACHINE_B, terminate_running=False, actor=_CLI_ACTOR, updated_at=_ts(100)
    )
    cur_w: dict[str, Any] = {}
    for step_idx in range(400):
        step = h_wr.control.complete_worker_removal_step(
            WorkerRemovalStepRequest(
                group_name=_GROUP,
                machine_name=_MACHINE_B,
                obligation_id=ws.obligation_id,
                expected_worker_state_epoch=ws.expected_worker_state_epoch,
                terminate_running=False,
                cursor=cur_w,
                updated_at=_ts(101 + step_idx),
            ),
            budget=_budget(items_limit=1, operations_limit=2),
            actor=_CLI_ACTOR,
        )
        h_wr.commit_step(ws.obligation_id, step, tx_id=f"tx-r3-wr-ops2-{step_idx}", offset_s=101 + step_idx)
        if step.status == "completed":
            break
        nxt_w = dict(step.next_cursor or {})
        assert nxt_w != cur_w
        cur_w = nxt_w
    else:
        raise AssertionError("Cold-interval worker removal stalled with (items_limit=1, operations_limit=2)")
    assert h_wr.groups.read_group(_GROUP, ensure_durable=True).worker_set[_MACHINE_B.value].state == "removing"  # type: ignore[union-attr]


def test_r3_p1_4_concurrent_begin_worker_removal_replay_never_redrains_readded_worker(tmp_path: Path) -> None:
    """R3 P1 #4: Delayed same-ID begin_worker_removal replay MUST NOT re-drain a newly re-added active worker."""
    h = _Harness(tmp_path)
    h.submit_group(
        ["rw-task"],
        worker_delta={
            _MACHINE_A.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
            _MACHINE_B.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
        },
        idem_key="idem-r3-p1-4",
    )
    obl_id = OperationId("obl-wrem-race-r3")
    interleaved = {"done": False}

    def _interleave(point: str) -> None:
        if point == "before_worker_removal_attempt" and not interleaved["done"]:
            interleaved["done"] = True
            # Caller A starts, completes, and retires obl_id
            started_a = h.control.begin_worker_removal(
                _GROUP,
                _MACHINE_B,
                terminate_running=False,
                actor=_CLI_ACTOR,
                obligation_id=obl_id,
                updated_at=_ts(5),
            )
            step_a = h.control.complete_worker_removal_step(
                WorkerRemovalStepRequest(
                    group_name=_GROUP,
                    machine_name=_MACHINE_B,
                    obligation_id=obl_id,
                    expected_worker_state_epoch=started_a.expected_worker_state_epoch,
                    terminate_running=False,
                    updated_at=_ts(6),
                ),
                budget=_budget(items_limit=10),
                actor=_CLI_ACTOR,
            )
            assert step_a.status == "completed"
            h.commit_step(obl_id, step_a, tx_id="tx-r3-p1-4-retire", offset_s=7)
            # Worker is re-added as a new active generation (removing -> active)
            h.control.update_group_workers(
                GroupWorkerUpdateRequest(
                    group_name=_GROUP,
                    worker_updates={
                        _MACHINE_B.value: {"state": "active", "scheduling_role": "primary", "gpu_limit_gpus": 2}
                    },
                ),
                actor=_CLI_ACTOR,
                updated_at=_ts(8),
            )

    # Caller B resumes after interleave: MUST return replayed=True and leave newly active worker untouched!
    res_b = h.control.begin_worker_removal(
        _GROUP,
        _MACHINE_B,
        terminate_running=False,
        actor=_CLI_ACTOR,
        obligation_id=obl_id,
        updated_at=_ts(10),
        failpoint=_interleave,
    )
    assert interleaved["done"] is True
    assert res_b.replayed is True
    grp = h.groups.read_group(_GROUP, ensure_durable=True)
    assert grp is not None
    w = grp.worker_set[_MACHINE_B.value]
    assert w.state == "active"
    assert w.removal_obligation_id is None


def test_r3_p2_5_stat_eio_fails_closed_unreserved_byte_excess_and_budgeted_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3 P2 #5: EIO fails closed; excess bytes charged explicitly; retries stop cleanly on budget exhaustion."""
    import errno
    import os

    from qqtools.plugins.qexp.kernel import FailClosedError
    from qqtools.plugins.qexp.project import _group_control_scan as gc_scan_mod

    h = _Harness(tmp_path)
    (t1,) = h.submit_group(["eio-task"], idem_key="idem-r3-p2-5", offset_s=0)
    started = h.control.begin_group_cancel(_GROUP, terminate_running=False, actor=_CLI_ACTOR, updated_at=_ts(5))

    # 1. Unexpected OSError(EIO) in _file_size_or_zero and _latest_version_file_size fails closed!
    orig_lstat = os.lstat

    def _eio_lstat(path: Any, *args: Any, **kwargs: Any) -> Any:
        if "pages" in str(path) and str(path).endswith(".json"):
            raise OSError(errno.EIO, "simulated EIO")
        return orig_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", _eio_lstat)
    with pytest.raises(FailClosedError) as exc_lstat:
        h.control.advance_group_cancel_step(
            GroupCancelStepRequest(group_name=_GROUP, obligation_id=started.obligation_id, updated_at=_ts(6)),
            budget=_budget(items_limit=10),
            actor=_CLI_ACTOR,
        )
    assert exc_lstat.value.code == "file_stat_failed"
    monkeypatch.setattr(os, "lstat", orig_lstat)

    orig_scandir = os.scandir

    def _eio_scandir(path: Any) -> Any:
        if t1.value in str(path):
            raise OSError(errno.EIO, "simulated scandir EIO")
        return orig_scandir(path)

    monkeypatch.setattr(os, "scandir", _eio_scandir)
    with pytest.raises(FailClosedError) as exc_scandir:
        gc_scan_mod._latest_version_file_size(h.layout.task_dir(t1))
    assert exc_scandir.value.code == "cell_stat_failed"
    monkeypatch.setattr(os, "scandir", orig_scandir)

    # 2. _commit_read never conceals excess actual bytes!
    b_excess = WorkBudget(
        WorkBudgetPolicy(
            items_limit=4,
            operations_limit=10,
            bytes_limit=10_000,
            soft_deadline_ms=60_000,
            initial_batch_size=1,
        ),
        clock_ns=lambda: 1_000,
    )
    res_ex = b_excess.reserve(max_operations=1, max_bytes=100, allow_first_overrun=True)
    assert res_ex is not None
    gc_scan_mod._commit_read(b_excess, res_ex, 275)
    assert b_excess.snapshot().bytes_consumed == 275

    # 3. Budgeted retries during member task cancellation stop cleanly with "budget_exhausted" (zero unbudgeted retry!)
    orig_cell = h.tasks.cell
    cas_calls = {"n": 0}

    class _AlwaysLostCell:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def cas_publish(self, *args: Any, **kwargs: Any) -> Any:
            cas_calls["n"] += 1
            from qqtools.plugins.qexp.storage import Lost

            return Lost(winner_rev=99, winner_tx_id="tx-racer")

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    monkeypatch.setattr(h.tasks, "cell", lambda tid: _AlwaysLostCell(orig_cell(tid)) if tid == t1 else orig_cell(tid))
    # manifest(1) + page(1) + unlocked pre-read(1) + initial locked attempt 0(1) = 4 ops -> retry MUST NOT run!
    b_retry = _budget(items_limit=1, operations_limit=4)
    step_retry = h.control.advance_group_cancel_step(
        GroupCancelStepRequest(group_name=_GROUP, obligation_id=started.obligation_id, updated_at=_ts(7)),
        budget=b_retry,
        actor=_CLI_ACTOR,
    )
    assert step_retry.status == "progressed"
    assert cas_calls["n"] == 1
    assert h.tasks.read_task(t1, ensure_durable=True).phase == "queued"  # type: ignore[union-attr]


def test_r3_p2_6_cursor_binding_rejects_forged_stale_and_mismatched_cursors(tmp_path: Path) -> None:
    """R3 P2 #6: Reject forged initial cursors, stale cursors, and mismatched obligation/group/generation bindings."""
    h = _Harness(tmp_path)
    t1, t2 = h.submit_group(["cb-1", "cb-2"], idem_key="idem-r3-p2-6", offset_s=0)
    started = h.control.begin_group_cancel(_GROUP, terminate_running=False, actor=_CLI_ACTOR, updated_at=_ts(5))

    # 1. Forged initial cursor with out-of-range interval_index=999 rejected!
    with pytest.raises(ConflictError) as exc_oob:
        h.control.advance_group_cancel_step(
            GroupCancelStepRequest(
                group_name=_GROUP,
                obligation_id=started.obligation_id,
                cursor={"interval_source": "hot", "interval_index": 999, "page_index": 0, "item_index": 0},
                updated_at=_ts(6),
            ),
            budget=_budget(items_limit=10),
            actor=_CLI_ACTOR,
        )
    assert exc_oob.value.code == "stale_or_mismatched_cursor"

    # 2. Forged manifest_verified=True + bogus resolved_page_ref rejected!
    with pytest.raises(ConflictError) as exc_forged:
        h.control.advance_group_cancel_step(
            GroupCancelStepRequest(
                group_name=_GROUP,
                obligation_id=started.obligation_id,
                cursor={
                    "interval_source": "hot",
                    "interval_index": 0,
                    "page_index": 0,
                    "item_index": 0,
                    "manifest_verified": True,
                    "resolved_page_ref": {
                        "ref": "pages/p000000.json",
                        "digest": "0" * 64,
                        "page_index": 0,
                        "item_count": 1,
                    },
                },
                updated_at=_ts(6),
            ),
            budget=_budget(items_limit=10),
            actor=_CLI_ACTOR,
        )
    assert exc_forged.value.code == "stale_or_mismatched_cursor"

    # 3. Mismatched obligation_id / group_name / generation rejected!
    for bad_field, bad_val in (
        ("obligation_id", "obl-wrong-id"),
        ("group_name", "other-group"),
        ("generation", started.high_watermark + 99),
    ):
        with pytest.raises(ConflictError) as exc_bind:
            h.control.advance_group_cancel_step(
                GroupCancelStepRequest(
                    group_name=_GROUP,
                    obligation_id=started.obligation_id,
                    cursor={
                        "interval_source": "hot",
                        "interval_index": 0,
                        "page_index": 0,
                        "item_index": 0,
                        bad_field: bad_val,
                    },
                    updated_at=_ts(6),
                ),
                budget=_budget(items_limit=10),
                actor=_CLI_ACTOR,
            )
        assert exc_bind.value.code == "cursor_generation_mismatch"

    # 4. Stale cursor (step 0 cursor passed after step 1 committed) rejected!
    step1 = h.control.advance_group_cancel_step(
        GroupCancelStepRequest(group_name=_GROUP, obligation_id=started.obligation_id, updated_at=_ts(7)),
        budget=_budget(items_limit=1),
        actor=_CLI_ACTOR,
    )
    assert step1.status == "progressed"
    h.commit_step(started.obligation_id, step1, tx_id="tx-r3-p2-6-s1", offset_s=8)
    with pytest.raises(ConflictError) as exc_stale:
        h.control.advance_group_cancel_step(
            GroupCancelStepRequest(
                group_name=_GROUP,
                obligation_id=started.obligation_id,
                cursor={
                    "interval_source": "hot",
                    "interval_index": 0,
                    "page_index": 0,
                    "item_index": 0,
                    "obligation_id": started.obligation_id.value,
                    "group_name": _GROUP.value,
                    "generation": started.high_watermark,
                },
                updated_at=_ts(9),
            ),
            budget=_budget(items_limit=10),
            actor=_CLI_ACTOR,
        )
    assert exc_stale.value.code == "stale_or_mismatched_cursor"

    # Barrier is still active and t2 is still queued (never skipped!)
    assert h.tasks.read_task(t1, ensure_durable=True).phase == "cancelled"  # type: ignore[union-attr]
    assert h.tasks.read_task(t2, ensure_durable=True).phase == "queued"  # type: ignore[union-attr]
    grp = h.groups.read_group(_GROUP, ensure_durable=True)
    assert grp is not None and len(grp.cancellation_barriers) == 1


def test_r4_p1_2_cross_group_and_cross_kind_obligation_id_collisions(tmp_path: Path) -> None:
    """R4 P1 #2: Project-wide atomic intent claim blocks cross-group and cross-kind obligation_id collisions."""
    h = _Harness(tmp_path)
    grp_b = GroupName("group-beta")
    h.submit_group(
        ["a1"],
        group_name=_GROUP,
        worker_delta={_MACHINE_A.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2}},
        idem_key="idem-r4-p1-2-a",
        offset_s=0,
    )
    h.submit_group(
        ["b1"],
        group_name=grp_b,
        worker_delta={_MACHINE_B.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2}},
        idem_key="idem-r4-p1-2-b",
        offset_s=2,
    )

    def _pause_before_enqueue(point: str) -> None:
        if point == "after_group_cas_before_enqueue":
            raise RuntimeError("paused before enqueue")

    # 1. Cross-group collision while winner is paused between Group CAS and enqueue,
    #    AND losing grp_b has a PREPARED pending_submission that MUST remain completely untouched (R5 P1 #1)!
    prep_b = h.submission.prepare_submission(
        SubmissionRequest(
            items=(_make_item("b-prepared"),),
            target_group=grp_b,
            create_group=False,
            idempotency_key="idem-r5-p1-1-prep-b",
        ),
        actor=_CLI_ACTOR,
        updated_at=_ts(3),
    )

    def _crash_after_pending(point: str) -> None:
        if point == "after_group_pending":
            raise RuntimeError("crash after group pending")

    with pytest.raises(RuntimeError, match="crash after group pending"):
        h.submission.continue_submission(
            prep_b.operation_id,
            ExpectedRevision(prep_b.prepared_rev),
            actor=_CLI_ACTOR,
            updated_at=_ts(4),
            failpoint=_crash_after_pending,
        )
    grp_b_before = h.groups.read_group(grp_b, ensure_durable=True)
    assert grp_b_before is not None and grp_b_before.pending_submission is not None
    fence_b_before = h.scopes.read_scope_fence(ScopeKey(f"ready:group.{grp_b.value}"), ensure_durable=True)

    shared_obl = OperationId("obl-shared-cross-grp")
    with pytest.raises(RuntimeError, match="paused before enqueue"):
        h.control.begin_group_cancel(
            _GROUP,
            terminate_running=False,
            actor=_CLI_ACTOR,
            obligation_id=shared_obl,
            updated_at=_ts(5),
            failpoint=_pause_before_enqueue,
        )
    with pytest.raises(ConflictError) as exc_cg:
        h.control.begin_group_cancel(
            grp_b,
            terminate_running=False,
            actor=_CLI_ACTOR,
            obligation_id=shared_obl,
            updated_at=_ts(6),
        )
    assert exc_cg.value.code == "obligation_id_conflict"
    grp_b_after = h.groups.read_group(grp_b, ensure_durable=True)
    assert grp_b_after is not None
    assert grp_b_after.cancellation_barriers == ()
    assert grp_b_after.rev == grp_b_before.rev
    assert h.pages.read_manifest(prep_b.operation_id, ensure_durable=True).state == "PREPARED"  # type: ignore[union-attr]
    fence_b_after = h.scopes.read_scope_fence(ScopeKey(f"ready:group.{grp_b.value}"), ensure_durable=True)
    assert fence_b_after == fence_b_before

    # 2. Cross-kind collision (group_cancel claimed shared_obl, worker_remove tries same id on grp_b)
    with pytest.raises(ConflictError) as exc_ck:
        h.control.begin_worker_removal(
            grp_b,
            _MACHINE_B,
            terminate_running=False,
            actor=_CLI_ACTOR,
            obligation_id=shared_obl,
            updated_at=_ts(7),
        )
    assert exc_ck.value.code == "obligation_id_conflict"
    assert h.groups.read_group(grp_b, ensure_durable=True).worker_set[_MACHINE_B.value].state == "active"  # type: ignore[union-attr]

    # 3. Reverse cross-kind collision (worker_remove wins before enqueue, group_cancel rejected cleanly)
    shared_wr = OperationId("obl-shared-wr-first")
    with pytest.raises(RuntimeError, match="paused before enqueue"):
        h.control.begin_worker_removal(
            grp_b,
            _MACHINE_B,
            terminate_running=False,
            actor=_CLI_ACTOR,
            obligation_id=shared_wr,
            updated_at=_ts(8),
            failpoint=_pause_before_enqueue,
        )
    with pytest.raises(ConflictError) as exc_rev:
        h.control.begin_group_cancel(
            _GROUP,
            terminate_running=False,
            actor=_CLI_ACTOR,
            obligation_id=shared_wr,
            updated_at=_ts(9),
        )
    assert exc_rev.value.code == "obligation_id_conflict"
    assert len(h.groups.read_group(_GROUP, ensure_durable=True).cancellation_barriers) == 1  # type: ignore[union-attr]


def test_r4_p1_3_persisted_cursor_identity_and_locked_task_membership(tmp_path: Path) -> None:
    """R4 P1 #3 + R5 P1 #2: Complete bindings, HMAC authenticity, strict bounds, and locked task membership."""
    from qqtools.plugins.qexp.project import _group_control_types as gc_types_mod
    from qqtools.plugins.qexp.project.obligations import CommitObligationStepRequest

    h = _Harness(tmp_path)
    grp_b = GroupName("group-foreign")
    (t_a1, t_a2) = h.submit_group(["a1", "a2"], group_name=_GROUP, idem_key="idem-r4-p1-3-a", offset_s=0)
    (t_foreign,) = h.submit_group(["f1"], group_name=grp_b, idem_key="idem-r4-p1-3-f", offset_s=2)

    started = h.control.begin_group_cancel(_GROUP, terminate_running=False, actor=_CLI_ACTOR, updated_at=_ts(5))
    mac_key = h.control._rt.read_obligation_hmac_key(started.obligation_id)
    assert mac_key is not None
    grp = h.groups.read_group(_GROUP, ensure_durable=True)
    assert grp is not None
    iv0 = grp.member_intervals_hot[0]

    def _persist(tx_id: str, cursor_doc: dict[str, Any], offset_s: int) -> None:
        obl_cur = h.obligations.read_obligation_item(started.obligation_id, ensure_durable=True)
        assert obl_cur is not None
        res = h.obligations.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=obl_cur.key,
                tx_id=TxId(tx_id),
                next_state="PENDING",
                next_phase=obl_cur.phase,
                next_cursor=cursor_doc,
                next_due_at=_ts(offset_s),
                updated_at=_ts(offset_s),
            ),
            actor=_CLI_ACTOR,
        )
        assert res.status == "committed"

    def _sign(cursor_doc: dict[str, Any]) -> dict[str, Any]:
        parsed = gc_types_mod._parse_scan_cursor(cursor_doc)
        return parsed.to_dict(mac_key=mac_key)

    # 1. Missing identity binding field (obligation_id omitted) -> cursor_binding_incomplete
    _persist(
        "tx-r5-missing-bind",
        {
            "interval_source": "hot",
            "interval_index": 0,
            "page_index": 0,
            "item_index": 0,
            "group_name": _GROUP.value,
            "generation": started.high_watermark,
        },
        6,
    )
    with pytest.raises(ConflictError) as exc_inc:
        h.control.advance_group_cancel_step(
            GroupCancelStepRequest(group_name=_GROUP, obligation_id=started.obligation_id, updated_at=_ts(7)),
            budget=_budget(items_limit=10),
            actor=_CLI_ACTOR,
        )
    assert exc_inc.value.code == "cursor_binding_incomplete"

    # 2. Wrong group_name -> cursor_generation_mismatch
    _persist(
        "tx-r4-bad-cursor-1",
        {
            "interval_source": "hot",
            "interval_index": 0,
            "page_index": 0,
            "item_index": 0,
            "obligation_id": started.obligation_id.value,
            "group_name": "wrong-group",
            "generation": started.high_watermark,
        },
        8,
    )
    with pytest.raises(ConflictError) as exc_bad_persisted:
        h.control.advance_group_cancel_step(
            GroupCancelStepRequest(group_name=_GROUP, obligation_id=started.obligation_id, updated_at=_ts(9)),
            budget=_budget(items_limit=10),
            actor=_CLI_ACTOR,
        )
    assert exc_bad_persisted.value.code == "cursor_generation_mismatch"

    # 3. Forged cursors without valid HMAC (task 2 at item_index=0, oversized item_index=99, fabricated seq > HWM)
    for idx, crafted in enumerate(
        (
            {
                "interval_source": "hot",
                "interval_index": 0,
                "interval_op_id": iv0.op_id.value,
                "page_index": 0,
                "item_index": 0,
                "pending_task_id": t_a2.value,
                "pending_task_seq": 2,
                "pending_page_item_count": 1,
                "obligation_id": started.obligation_id.value,
                "group_name": _GROUP.value,
                "generation": started.high_watermark,
            },
            {
                "interval_source": "hot",
                "interval_index": 0,
                "interval_op_id": iv0.op_id.value,
                "page_index": 0,
                "item_index": 99,
                "obligation_id": started.obligation_id.value,
                "group_name": _GROUP.value,
                "generation": started.high_watermark,
            },
            {
                "interval_source": "hot",
                "interval_index": 0,
                "interval_op_id": iv0.op_id.value,
                "page_index": 0,
                "item_index": 0,
                "pending_task_id": t_a1.value,
                "pending_task_seq": started.high_watermark + 100,
                "pending_page_item_count": 2,
                "obligation_id": started.obligation_id.value,
                "group_name": _GROUP.value,
                "generation": started.high_watermark,
            },
        )
    ):
        _persist(f"tx-r5-forged-mac-{idx}", crafted, 10 + idx)
        with pytest.raises(ConflictError) as exc_mac:
            h.control.advance_group_cancel_step(
                GroupCancelStepRequest(group_name=_GROUP, obligation_id=started.obligation_id, updated_at=_ts(20)),
                budget=_budget(items_limit=10),
                actor=_CLI_ACTOR,
            )
        assert exc_mac.value.code == "invalid_cursor_mac"

    # 4. Defense-in-depth (even WITH valid HMAC): oversized item_index=99 rejected with invalid_cursor_position
    _persist(
        "tx-r5-signed-oob",
        _sign(
            {
                "interval_source": "hot",
                "interval_index": 0,
                "interval_op_id": iv0.op_id.value,
                "page_index": 0,
                "item_index": 99,
                "obligation_id": started.obligation_id.value,
                "group_name": _GROUP.value,
                "generation": started.high_watermark,
            }
        ),
        22,
    )
    with pytest.raises(ConflictError) as exc_oob_pos:
        h.control.advance_group_cancel_step(
            GroupCancelStepRequest(group_name=_GROUP, obligation_id=started.obligation_id, updated_at=_ts(23)),
            budget=_budget(items_limit=10),
            actor=_CLI_ACTOR,
        )
    assert exc_oob_pos.value.code == "invalid_cursor_position"

    # 5. Defense-in-depth (even WITH valid HMAC): foreign pending_task_id rejected with cursor_task_membership_mismatch
    _persist(
        "tx-r4-bad-cursor-2",
        _sign(
            {
                "interval_source": "hot",
                "interval_index": 0,
                "interval_op_id": iv0.op_id.value,
                "page_index": 0,
                "item_index": 0,
                "pending_task_id": t_foreign.value,
                "pending_task_seq": 1,
                "pending_page_item_count": 2,
                "obligation_id": started.obligation_id.value,
                "group_name": _GROUP.value,
                "generation": started.high_watermark,
            }
        ),
        24,
    )
    with pytest.raises(ConflictError) as exc_foreign:
        h.control.advance_group_cancel_step(
            GroupCancelStepRequest(group_name=_GROUP, obligation_id=started.obligation_id, updated_at=_ts(25)),
            budget=_budget(items_limit=10),
            actor=_CLI_ACTOR,
        )
    assert exc_foreign.value.code == "cursor_task_membership_mismatch"
    assert h.tasks.read_task(t_a1, ensure_durable=True).phase == "queued"  # type: ignore[union-attr]
    assert h.tasks.read_task(t_a2, ensure_durable=True).phase == "queued"  # type: ignore[union-attr]
    assert h.tasks.read_task(t_foreign, ensure_durable=True).phase == "queued"  # type: ignore[union-attr]


def test_r4_p2_4_accumulated_task_read_bytes_on_cancel_and_claim_change_reread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R4 P2 #4: bytes_consumed accumulates (+=) ALL task-head reads instead of max()."""
    from qqtools.plugins.qexp.project import _group_control_scan as gc_scan_mod

    # 1. Cancel path (2 task reads: unlocked head + locked cur_task)
    h1 = _Harness(tmp_path / "cancel")
    (t1,) = h1.submit_group(["sum-c"], idem_key="idem-r4-p2-4-c", offset_s=0)
    started_c = h1.control.begin_group_cancel(_GROUP, terminate_running=False, actor=_CLI_ACTOR, updated_at=_ts(5))
    orig_read_task_c = h1.tasks.read_task
    task_read_bytes_c: list[int] = []

    def _counting_read_c(tid: Any, **kwargs: Any) -> Any:
        if tid == t1:
            task_read_bytes_c.append(gc_scan_mod._latest_version_file_size(h1.layout.task_dir(t1)))
        return orig_read_task_c(tid, **kwargs)

    monkeypatch.setattr(h1.tasks, "read_task", _counting_read_c)
    b_c = _budget(items_limit=10, operations_limit=20)
    step_c = h1.control.advance_group_cancel_step(
        GroupCancelStepRequest(group_name=_GROUP, obligation_id=started_c.obligation_id, updated_at=_ts(6)),
        budget=b_c,
        actor=_CLI_ACTOR,
    )
    assert step_c.status == "completed"
    assert len(task_read_bytes_c) == 2
    assert b_c.snapshot().bytes_consumed >= sum(task_read_bytes_c)

    # 2. Worker-removal ownership-change reread path (initial read + locked read + claim_changed reread)
    h2 = _Harness(tmp_path / "wrem")
    (t2,) = h2.submit_group(
        ["sum-w"],
        worker_delta={
            _MACHINE_A.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
            _MACHINE_B.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
        },
        idem_key="idem-r4-p2-4-w",
        offset_s=0,
    )
    h2.set_task_active(t2, machine_name=_MACHINE_B, attempt_number=1, fencing_token=1, attempt_phase="running")
    ws = h2.control.begin_worker_removal(
        _GROUP, _MACHINE_B, terminate_running=True, actor=_CLI_ACTOR, updated_at=_ts(5)
    )
    orig_read_task_w = h2.tasks.read_task
    orig_read_budgeted_w = h2.control._scanner.read_task_budgeted
    task_read_bytes_w: list[int] = []
    race_state = {"calls": 0, "swapped": False, "in_swap": False}

    def _counting_read_w(tid: Any, **kwargs: Any) -> Any:
        if tid == t2 and not race_state["in_swap"]:
            race_state["calls"] += 1
            task_read_bytes_w.append(gc_scan_mod._latest_version_file_size(h2.layout.task_dir(t2)))
        return orig_read_task_w(tid, **kwargs)

    def _swap_after_initial_read_w(tid: Any, **kwargs: Any) -> Any:
        out = orig_read_budgeted_w(tid, **kwargs)
        if tid == t2 and not race_state["swapped"]:
            race_state["swapped"] = True
            race_state["in_swap"] = True
            try:
                h2.set_task_active(
                    t2,
                    machine_name=_MACHINE_A,
                    attempt_number=2,
                    fencing_token=2,
                    attempt_phase="running",
                    tx_id="tx-r4-swap-owner",
                )
            finally:
                race_state["in_swap"] = False
        return out

    monkeypatch.setattr(h2.tasks, "read_task", _counting_read_w)
    monkeypatch.setattr(h2.control._scanner, "read_task_budgeted", _swap_after_initial_read_w)
    b_w = _budget(items_limit=10, operations_limit=20)
    step_w = h2.control.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=_GROUP,
            machine_name=_MACHINE_B,
            obligation_id=ws.obligation_id,
            expected_worker_state_epoch=ws.expected_worker_state_epoch,
            terminate_running=True,
            updated_at=_ts(6),
        ),
        budget=b_w,
        actor=_CLI_ACTOR,
    )
    assert race_state["swapped"] is True
    assert step_w.status == "completed"
    assert len(task_read_bytes_w) >= 3
    assert b_w.snapshot().bytes_consumed >= sum(task_read_bytes_w)


def test_r4_p2_5_begin_worker_removal_reconciles_committed_pending_before_lookup(tmp_path: Path) -> None:
    """R4 P2 #5: begin_worker_removal reconciles COMMITTED pending_submission BEFORE checking worker membership."""
    h = _Harness(tmp_path)
    h.submit_group(
        ["base-1"],
        worker_delta={_MACHINE_A.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2}},
        idem_key="idem-r4-p2-5-base",
        offset_s=0,
    )
    prep = h.submission.prepare_submission(
        SubmissionRequest(
            items=(_make_item("new-w-task"),),
            target_group=_GROUP,
            create_group=False,
            worker_delta={_MACHINE_B.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2}},
            idempotency_key="idem-r4-p2-5-new-worker",
        ),
        actor=_CLI_ACTOR,
        updated_at=_ts(5),
    )

    def _crash_after_commit(point: str) -> None:
        if point == "after_manifest_commit":
            raise RuntimeError("crash after manifest commit")

    with pytest.raises(RuntimeError, match="crash after manifest commit"):
        h.submission.continue_submission(
            prep.operation_id,
            ExpectedRevision(prep.prepared_rev),
            actor=_CLI_ACTOR,
            updated_at=_ts(6),
            failpoint=_crash_after_commit,
        )

    grp_before = h.groups.read_group(_GROUP, ensure_durable=True)
    assert grp_before is not None
    assert _MACHINE_B.value not in grp_before.worker_set
    assert grp_before.pending_submission is not None

    started = h.control.begin_worker_removal(
        _GROUP, _MACHINE_B, terminate_running=False, actor=_CLI_ACTOR, updated_at=_ts(10)
    )
    grp_after = h.groups.read_group(_GROUP, ensure_durable=True)
    assert grp_after is not None
    assert grp_after.pending_submission is None
    assert grp_after.worker_set[_MACHINE_B.value].state == "draining"
    assert started.obligation_id == grp_after.worker_set[_MACHINE_B.value].removal_obligation_id


def test_r5_p2_3_4_single_file_bytes_limit_worker_removal_and_cas_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R5 P2 #3/#4: Single-file bytes_limit completes worker removal, claim_changed, and CAS retry without overrun."""
    from qqtools.plugins.qexp.project import _group_control_scan as gc_scan_mod
    from qqtools.plugins.qexp.storage import Lost

    # 1. Worker removal with active-claim termination at single-file bytes_limit
    h_wr = _Harness(tmp_path / "wr_tight")
    (tw,) = h_wr.submit_group(
        ["tw-active"],
        worker_delta={
            _MACHINE_A.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
            _MACHINE_B.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
        },
        idem_key="idem-r5-p2-3-wr",
        offset_s=0,
    )
    h_wr.set_task_active(tw, machine_name=_MACHINE_B, attempt_number=1, fencing_token=1, attempt_phase="running")
    ws = h_wr.control.begin_worker_removal(
        _GROUP, _MACHINE_B, terminate_running=True, actor=_CLI_ACTOR, updated_at=_ts(5)
    )
    grp_w = h_wr.groups.read_group(_GROUP, ensure_durable=True)
    assert grp_w is not None
    op_w = grp_w.member_intervals_hot[0].op_id
    man_w = h_wr.pages.read_manifest(op_w, ensure_durable=True)
    assert man_w is not None
    sub_sz_w = (h_wr.layout.submission_dir(op_w) / man_w.pages[0].ref).stat().st_size
    task_sz_w = gc_scan_mod._latest_version_file_size(h_wr.layout.task_dir(tw))
    tight_w = max(sub_sz_w, task_sz_w) + 64
    assert tight_w < sub_sz_w + task_sz_w
    assert tight_w < 2 * task_sz_w

    saw_staged_claim = False
    last_w = None
    for step_idx in range(15):
        b_w = WorkBudget(
            WorkBudgetPolicy(
                items_limit=1,
                operations_limit=4,
                bytes_limit=tight_w,
                soft_deadline_ms=60_000,
                initial_batch_size=1,
            ),
            clock_ns=lambda: 1_000,
        )
        last_w = h_wr.control.complete_worker_removal_step(
            WorkerRemovalStepRequest(
                group_name=_GROUP,
                machine_name=_MACHINE_B,
                obligation_id=ws.obligation_id,
                expected_worker_state_epoch=ws.expected_worker_state_epoch,
                terminate_running=True,
                updated_at=_ts(6 + step_idx),
            ),
            budget=b_w,
            actor=_CLI_ACTOR,
        )
        if last_w.next_cursor and last_w.next_cursor.get("staged_claim_machine") == _MACHINE_B.value:
            saw_staged_claim = True
        h_wr.commit_step(ws.obligation_id, last_w, tx_id=f"tx-r5-wr-t-{step_idx}", offset_s=6 + step_idx)
        if last_w.status == "waiting":
            break
    assert saw_staged_claim is True
    assert last_w is not None and last_w.status == "waiting"
    tw_after = h_wr.tasks.read_task(tw, ensure_durable=True)
    assert tw_after is not None and tw_after.control.terminate_running is True

    # 2. Worker removal claim_changed at single-file bytes_limit (no unreserved reread!)
    h_cc = _Harness(tmp_path / "wr_cc")
    (tcc,) = h_cc.submit_group(
        ["tw-cc"],
        worker_delta={
            _MACHINE_A.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
            _MACHINE_B.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
        },
        idem_key="idem-r5-p2-4-cc",
        offset_s=0,
    )
    h_cc.set_task_active(tcc, machine_name=_MACHINE_B, attempt_number=1, fencing_token=1, attempt_phase="running")
    ws_cc = h_cc.control.begin_worker_removal(
        _GROUP, _MACHINE_B, terminate_running=True, actor=_CLI_ACTOR, updated_at=_ts(5)
    )
    grp_cc = h_cc.groups.read_group(_GROUP, ensure_durable=True)
    assert grp_cc is not None
    op_cc = grp_cc.member_intervals_hot[0].op_id
    man_cc = h_cc.pages.read_manifest(op_cc, ensure_durable=True)
    assert man_cc is not None
    sub_sz_cc = (h_cc.layout.submission_dir(op_cc) / man_cc.pages[0].ref).stat().st_size
    task_sz_cc = gc_scan_mod._latest_version_file_size(h_cc.layout.task_dir(tcc))
    tight_cc = max(sub_sz_cc, task_sz_cc) + 64
    orig_read_budgeted_cc = h_cc.control._scanner.read_task_budgeted
    swapped_cc = {"done": False}

    def _swap_cc(tid: Any, **kwargs: Any) -> Any:
        out = orig_read_budgeted_cc(tid, **kwargs)
        if tid == tcc and not swapped_cc["done"]:
            swapped_cc["done"] = True
            h_cc.set_task_active(
                tcc,
                machine_name=_MACHINE_A,
                attempt_number=2,
                fencing_token=2,
                attempt_phase="running",
                tx_id="tx-r5-cc-swap",
            )
        return out

    monkeypatch.setattr(h_cc.control._scanner, "read_task_budgeted", _swap_cc)
    for step_idx in range(15):
        b_cc = WorkBudget(
            WorkBudgetPolicy(
                items_limit=1,
                operations_limit=4,
                bytes_limit=tight_cc + 128,
                soft_deadline_ms=60_000,
                initial_batch_size=1,
            ),
            clock_ns=lambda: 1_000,
        )
        step_cc = h_cc.control.complete_worker_removal_step(
            WorkerRemovalStepRequest(
                group_name=_GROUP,
                machine_name=_MACHINE_B,
                obligation_id=ws_cc.obligation_id,
                expected_worker_state_epoch=ws_cc.expected_worker_state_epoch,
                terminate_running=True,
                updated_at=_ts(6 + step_idx),
            ),
            budget=b_cc,
            actor=_CLI_ACTOR,
        )
        h_cc.commit_step(ws_cc.obligation_id, step_cc, tx_id=f"tx-r5-cc-{step_idx}", offset_s=6 + step_idx)
        if step_cc.status == "completed":
            break
    else:
        raise AssertionError("claim_changed under tight bytes_limit did not complete")
    assert h_cc.groups.read_group(_GROUP, ensure_durable=True).worker_set[_MACHINE_B.value].state == "removing"  # type: ignore[union-attr]

    # 3. Cancellation CAS retry under single-file bytes_limit (clean yield on Lost, then completes)
    h_cr = _Harness(tmp_path / "cancel_retry")
    (tcr,) = h_cr.submit_group(["cr-1"], idem_key="idem-r5-p2-4-cr", offset_s=0)
    sc = h_cr.control.begin_group_cancel(_GROUP, terminate_running=False, actor=_CLI_ACTOR, updated_at=_ts(5))
    grp_cr = h_cr.groups.read_group(_GROUP, ensure_durable=True)
    assert grp_cr is not None
    op_cr = grp_cr.member_intervals_hot[0].op_id
    man_cr = h_cr.pages.read_manifest(op_cr, ensure_durable=True)
    assert man_cr is not None
    sub_sz_cr = (h_cr.layout.submission_dir(op_cr) / man_cr.pages[0].ref).stat().st_size
    task_sz_cr = gc_scan_mod._latest_version_file_size(h_cr.layout.task_dir(tcr))
    tight_cr = max(sub_sz_cr, task_sz_cr) + 64
    orig_cell_cr = h_cr.tasks.cell
    lost_once = {"lost": False}

    class _LoseOnceCell:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def cas_publish(self, *args: Any, **kwargs: Any) -> Any:
            if not lost_once["lost"]:
                lost_once["lost"] = True
                return Lost(winner_rev=99, winner_tx_id="tx-racer")
            return self._inner.cas_publish(*args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    monkeypatch.setattr(
        h_cr.tasks, "cell", lambda tid: _LoseOnceCell(orig_cell_cr(tid)) if tid == tcr else orig_cell_cr(tid)
    )
    for step_idx in range(15):
        b_cr = WorkBudget(
            WorkBudgetPolicy(
                items_limit=1,
                operations_limit=4,
                bytes_limit=tight_cr,
                soft_deadline_ms=60_000,
                initial_batch_size=1,
            ),
            clock_ns=lambda: 1_000,
        )
        step_cr = h_cr.control.advance_group_cancel_step(
            GroupCancelStepRequest(group_name=_GROUP, obligation_id=sc.obligation_id, updated_at=_ts(6 + step_idx)),
            budget=b_cr,
            actor=_CLI_ACTOR,
        )
        h_cr.commit_step(sc.obligation_id, step_cr, tx_id=f"tx-r5-cr-{step_idx}", offset_s=6 + step_idx)
        if step_cr.status == "completed":
            break
    else:
        raise AssertionError("CAS retry under single-file bytes_limit did not complete")
    assert lost_once["lost"] is True
    assert h_cr.tasks.read_task(tcr, ensure_durable=True).phase == "cancelled"  # type: ignore[union-attr]


def test_r6_p1_revision_bound_tx_id_after_competing_task_revision_advance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R6 P1: Competing task revision advance leaving a pending ScopeFence intent must NOT cause scope_tx_intent_conflict."""
    from qqtools.plugins.qexp.storage import Lost

    h = _Harness(tmp_path)
    (t1,) = h.submit_group(["rev-race"], idem_key="idem-r6-p1", offset_s=0)
    started = h.control.begin_group_cancel(_GROUP, terminate_running=False, actor=_CLI_ACTOR, updated_at=_ts(5))

    orig_cell = h.tasks.cell
    state = {"lost_once": False, "first_tx_id": None, "second_tx_id": None}

    class _RaceCell:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def cas_publish(self, expected_rev: int, payload: Any, **kwargs: Any) -> Any:
            if not state["lost_once"]:
                state["lost_once"] = True
                state["first_tx_id"] = kwargs.get("tx_id")
                # Return Lost simulating a competing writer having written rev 2 while our first tx_id
                # already marked a pending ScopeFence intent at min_source_rev=2.
                return Lost(winner_rev=2, winner_tx_id="tx-competing-rev2")
            state["second_tx_id"] = kwargs.get("tx_id")
            return self._inner.cas_publish(expected_rev, payload, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    monkeypatch.setattr(h.tasks, "cell", lambda tid: _RaceCell(orig_cell(tid)) if tid == t1 else orig_cell(tid))
    step1 = h.control.advance_group_cancel_step(
        GroupCancelStepRequest(group_name=_GROUP, obligation_id=started.obligation_id, updated_at=_ts(6)),
        budget=_budget(items_limit=1, operations_limit=4),
        actor=_CLI_ACTOR,
    )
    assert state["lost_once"] is True
    assert state["first_tx_id"] is not None
    assert step1.status == "progressed"
    h.commit_step(started.obligation_id, step1, tx_id="tx-r6-p1-s1", offset_s=7)

    # Restore cell and genuinely advance task rev 1 -> rev 2 (so next cancel targets rev 2 -> rev 3!)
    monkeypatch.setattr(h.tasks, "cell", orig_cell)
    h.rewrite_task(t1, tx_id="tx-competing-rev2", offset_s=8, phase_reason="competing-update")
    assert h.tasks.read_task(t1, ensure_durable=True).rev.value == 2  # type: ignore[union-attr]

    monkeypatch.setattr(h.tasks, "cell", lambda tid: _RaceCell(orig_cell(tid)) if tid == t1 else orig_cell(tid))
    step2 = h.control.advance_group_cancel_step(
        GroupCancelStepRequest(group_name=_GROUP, obligation_id=started.obligation_id, updated_at=_ts(9)),
        budget=_budget(items_limit=10, operations_limit=20),
        actor=_CLI_ACTOR,
    )
    assert step2.status == "completed"
    assert state["second_tx_id"] is not None
    assert state["second_tx_id"] != state["first_tx_id"]
    assert h.tasks.read_task(t1, ensure_durable=True).phase == "cancelled"  # type: ignore[union-attr]


def test_r6_p2_1_locked_byte_revalidation_aborts_before_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R6 P2 #1: Task growth between pre-read and TASK(50, EX) aborts BEFORE mutation with ZERO InvariantViolationError."""
    from qqtools.plugins.qexp.project import _group_control_scan as gc_scan_mod

    h = _Harness(tmp_path)
    (t1,) = h.submit_group(["grow-task"], idem_key="idem-r6-p2-1", offset_s=0)
    started = h.control.begin_group_cancel(_GROUP, terminate_running=False, actor=_CLI_ACTOR, updated_at=_ts(5))
    grp = h.groups.read_group(_GROUP, ensure_durable=True)
    assert grp is not None
    op_id = grp.member_intervals_hot[0].op_id
    man = h.pages.read_manifest(op_id, ensure_durable=True)
    assert man is not None
    sub_sz = (h.layout.submission_dir(op_id) / man.pages[0].ref).stat().st_size
    task_sz = gc_scan_mod._latest_version_file_size(h.layout.task_dir(t1))

    # Give just enough room for manifest + page + task head, NOT for a +2000-byte competing growth!
    step_limit = sub_sz + task_sz + 128
    orig_read_group = h.groups.read_group
    orig_read_task = h.tasks.read_task
    grew = {"calls": 0, "done": False, "locked_read_called": False}

    def _grow_before_locked_read(gname: Any, **kwargs: Any) -> Any:
        res = orig_read_group(gname, **kwargs)
        grew["calls"] += 1
        # Call 1 is the AB-01 header guard; call 2 is inside _action under TASK(50, EX) right before the size check!
        if grew["calls"] == 2 and not grew["done"]:
            grew["done"] = True
            v2_path = h.layout.task_dir(t1) / "v0000000002.json"
            v1_path = h.layout.task_dir(t1) / "v0000000001.json"
            v2_path.write_bytes(v1_path.read_bytes() + (b" " * 2000))
        return res

    def _spy_read_task(tid: Any, **kwargs: Any) -> Any:
        if tid == t1 and grew["done"]:
            grew["locked_read_called"] = True
        return orig_read_task(tid, **kwargs)

    # Step 1 caches pending_task_id; step 2 caches staged_owner_scope (both under single-file bytes_limit).
    step_cur = None
    for idx in range(3):
        b_stage = WorkBudget(
            WorkBudgetPolicy(
                items_limit=1,
                operations_limit=4,
                bytes_limit=max(sub_sz, task_sz) + 64,
                soft_deadline_ms=60_000,
                initial_batch_size=1,
            ),
            clock_ns=lambda: 1_000,
        )
        step_cur = h.control.advance_group_cancel_step(
            GroupCancelStepRequest(group_name=_GROUP, obligation_id=started.obligation_id, updated_at=_ts(6 + idx)),
            budget=b_stage,
            actor=_CLI_ACTOR,
        )
        assert step_cur.status == "progressed"
        h.commit_step(started.obligation_id, step_cur, tx_id=f"tx-r6-p2-1-s{idx}", offset_s=6 + idx)
        if step_cur.next_cursor and step_cur.next_cursor.get("staged_owner_scope") is not None:
            break
    assert step_cur is not None and step_cur.next_cursor is not None
    assert step_cur.next_cursor.get("staged_owner_scope") is not None

    # R7 P2 #1: Grow task file under TASK(50, EX) BEFORE the size check:
    # must NOT call read_task, must release reservation (0 phantom bytes/ops!), and ZERO mutation!
    monkeypatch.setattr(h.groups, "read_group", _grow_before_locked_read)
    monkeypatch.setattr(h.tasks, "read_task", _spy_read_task)
    b_locked = WorkBudget(
        WorkBudgetPolicy(
            items_limit=1,
            operations_limit=4,
            bytes_limit=step_limit,
            soft_deadline_ms=60_000,
            initial_batch_size=1,
        ),
        clock_ns=lambda: 1_000,
    )
    pre_res = b_locked.reserve(max_operations=1, max_bytes=sub_sz, allow_first_overrun=True)
    assert pre_res is not None
    pre_res.commit(actual_operations=1, actual_bytes=sub_sz)
    step_abort = h.control.advance_group_cancel_step(
        GroupCancelStepRequest(group_name=_GROUP, obligation_id=started.obligation_id, updated_at=_ts(8)),
        budget=b_locked,
        actor=_CLI_ACTOR,
    )
    assert grew["done"] is True
    assert grew["locked_read_called"] is False
    assert step_abort.status == "waiting"
    # ZERO phantom bytes/ops charged when aborted BEFORE reading under lock!
    assert b_locked.snapshot().bytes_consumed == sub_sz
    assert b_locked.snapshot().operations_consumed == 1
    assert not (h.layout.task_dir(t1) / "v0000000003.json").exists()


def test_r7_p2_1_unlocked_planning_and_claim_change_reread_growth_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R7 P2 #1: Growth during unlocked planning read or claim_changed reread yields cleanly (no InvariantViolationError)."""
    from qqtools.plugins.qexp.project import _group_control_scan as gc_scan_mod

    # 1. Unlocked planning read growth inside advance_group_cancel_step
    h1 = _Harness(tmp_path / "plan_growth")
    (t1,) = h1.submit_group(["pg-1"], idem_key="idem-r7-pg", offset_s=0)
    sc = h1.control.begin_group_cancel(_GROUP, terminate_running=False, actor=_CLI_ACTOR, updated_at=_ts(5))
    grp1 = h1.groups.read_group(_GROUP, ensure_durable=True)
    assert grp1 is not None
    op1 = grp1.member_intervals_hot[0].op_id
    man1 = h1.pages.read_manifest(op1, ensure_durable=True)
    assert man1 is not None
    sub_sz1 = (h1.layout.submission_dir(op1) / man1.pages[0].ref).stat().st_size
    task_sz1 = gc_scan_mod._latest_version_file_size(h1.layout.task_dir(t1))

    orig_read_task1 = h1.tasks.read_task
    orig_reserve_read = gc_scan_mod._reserve_read
    grew1 = {"done": False, "read_called_after_growth": False}

    def _reserve_and_grow_plan(budget: Any, raw_bytes: int, *, allow_first_overrun: bool) -> Any:
        res = orig_reserve_read(budget, raw_bytes, allow_first_overrun=allow_first_overrun)
        if res is not None and raw_bytes == task_sz1 and not grew1["done"]:
            grew1["done"] = True
            # Concurrent writer publishes a larger revision AFTER reservation and BEFORE TASK(50, SH) read selection!
            v2 = h1.layout.task_dir(t1) / "v0000000002.json"
            v1 = h1.layout.task_dir(t1) / "v0000000001.json"
            v2.write_bytes(v1.read_bytes() + (b" " * 2000))
        return res

    def _spy_read_task1(tid: Any, **kwargs: Any) -> Any:
        if tid == t1 and grew1["done"]:
            grew1["read_called_after_growth"] = True
        return orig_read_task1(tid, **kwargs)

    # Cache pending_task_id first under single-file bytes_limit
    b1_s = WorkBudget(
        WorkBudgetPolicy(
            items_limit=1,
            operations_limit=4,
            bytes_limit=max(sub_sz1, task_sz1) + 64,
            soft_deadline_ms=60_000,
            initial_batch_size=1,
        ),
        clock_ns=lambda: 1_000,
    )
    s1 = h1.control.advance_group_cancel_step(
        GroupCancelStepRequest(group_name=_GROUP, obligation_id=sc.obligation_id, updated_at=_ts(6)),
        budget=b1_s,
        actor=_CLI_ACTOR,
    )
    assert s1.status == "progressed"
    h1.commit_step(sc.obligation_id, s1, tx_id="tx-r7-pg-s1", offset_s=7)

    monkeypatch.setattr(gc_scan_mod, "_reserve_read", _reserve_and_grow_plan)
    monkeypatch.setattr(h1.tasks, "read_task", _spy_read_task1)
    b1 = WorkBudget(
        WorkBudgetPolicy(
            items_limit=1,
            operations_limit=4,
            bytes_limit=sub_sz1 + task_sz1 + 128,
            soft_deadline_ms=60_000,
            initial_batch_size=1,
        ),
        clock_ns=lambda: 1_000,
    )
    pre1 = b1.reserve(max_operations=1, max_bytes=sub_sz1, allow_first_overrun=True)
    assert pre1 is not None
    pre1.commit(actual_operations=1, actual_bytes=sub_sz1)
    s1_abort = h1.control.advance_group_cancel_step(
        GroupCancelStepRequest(group_name=_GROUP, obligation_id=sc.obligation_id, updated_at=_ts(8)),
        budget=b1,
        actor=_CLI_ACTOR,
    )
    monkeypatch.setattr(gc_scan_mod, "_reserve_read", orig_reserve_read)
    assert grew1["done"] is True
    assert grew1["read_called_after_growth"] is False
    assert b1.snapshot().bytes_consumed == sub_sz1
    assert b1.snapshot().operations_consumed == 1
    assert s1_abort.status == "waiting"
    assert not (h1.layout.task_dir(t1) / "v0000000003.json").exists()

    # 2. claim_changed reread growth inside complete_worker_removal_step (growth between reserve and read selection)
    h2 = _Harness(tmp_path / "rr_growth")
    (t2,) = h2.submit_group(
        ["rr-1"],
        worker_delta={
            _MACHINE_A.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
            _MACHINE_B.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
        },
        idem_key="idem-r7-rr",
        offset_s=0,
    )
    h2.set_task_active(t2, machine_name=_MACHINE_B, attempt_number=1, fencing_token=1, attempt_phase="running")
    ws = h2.control.begin_worker_removal(
        _GROUP, _MACHINE_B, terminate_running=True, actor=_CLI_ACTOR, updated_at=_ts(5)
    )
    grp2 = h2.groups.read_group(_GROUP, ensure_durable=True)
    assert grp2 is not None
    op2 = grp2.member_intervals_hot[0].op_id
    man2 = h2.pages.read_manifest(op2, ensure_durable=True)
    assert man2 is not None
    sub_sz2 = (h2.layout.submission_dir(op2) / man2.pages[0].ref).stat().st_size
    task_sz2 = gc_scan_mod._latest_version_file_size(h2.layout.task_dir(t2))

    orig_read_task2 = h2.tasks.read_task
    orig_read_budgeted2 = h2.control._scanner.read_task_budgeted
    rr_state = {
        "swapped": False,
        "in_swap": False,
        "grew": False,
        "reread_called_after_growth": False,
        "reserve_after_swap": 0,
    }

    def _spy_read_task2(tid: Any, **kwargs: Any) -> Any:
        if tid == t2 and not rr_state["in_swap"] and rr_state["grew"]:
            rr_state["reread_called_after_growth"] = True
        return orig_read_task2(tid, **kwargs)

    def _swap_after_first_read2(tid: Any, **kwargs: Any) -> Any:
        out = orig_read_budgeted2(tid, **kwargs)
        if tid == t2 and not rr_state["swapped"]:
            rr_state["swapped"] = True
            rr_state["in_swap"] = True
            try:
                h2.set_task_active(
                    t2,
                    machine_name=_MACHINE_A,
                    attempt_number=2,
                    fencing_token=2,
                    attempt_phase="running",
                    tx_id="tx-r7-rr-swap",
                )
            finally:
                rr_state["in_swap"] = False
        return out

    def _reserve_and_grow_reread(budget: Any, raw_bytes: int, *, allow_first_overrun: bool) -> Any:
        res = orig_reserve_read(budget, raw_bytes, allow_first_overrun=allow_first_overrun)
        if res is not None and rr_state["swapped"] and not rr_state["grew"]:
            rr_state["reserve_after_swap"] += 1
            # 1st reserve after swap is locked publish; 2nd reserve after swap is the claim_changed reread!
            if rr_state["reserve_after_swap"] == 2:
                rr_state["grew"] = True
                v4 = h2.layout.task_dir(t2) / "v0000000004.json"
                v3 = h2.layout.task_dir(t2) / "v0000000003.json"
                v4.write_bytes(v3.read_bytes() + (b" " * 2000))
        return res

    monkeypatch.setattr(h2.tasks, "read_task", _spy_read_task2)
    monkeypatch.setattr(h2.control._scanner, "read_task_budgeted", _swap_after_first_read2)
    monkeypatch.setattr(gc_scan_mod, "_reserve_read", _reserve_and_grow_reread)
    man_sz2 = gc_scan_mod._latest_version_file_size(h2.layout.submission_manifest_dir(op2))
    # Fits manifest + page + 3 normal task reads, NOT a +2000-byte competing growth during reread!
    b2 = WorkBudget(
        WorkBudgetPolicy(
            items_limit=1,
            operations_limit=6,
            bytes_limit=man_sz2 + sub_sz2 + 3 * task_sz2 + 512,
            soft_deadline_ms=60_000,
            initial_batch_size=1,
        ),
        clock_ns=lambda: 1_000,
    )
    s2 = h2.control.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=_GROUP,
            machine_name=_MACHINE_B,
            obligation_id=ws.obligation_id,
            expected_worker_state_epoch=ws.expected_worker_state_epoch,
            terminate_running=True,
            updated_at=_ts(6),
        ),
        budget=b2,
        actor=_CLI_ACTOR,
    )
    monkeypatch.setattr(gc_scan_mod, "_reserve_read", orig_reserve_read)
    assert rr_state["swapped"] is True
    assert rr_state["grew"] is True
    assert rr_state["reread_called_after_growth"] is False
    assert rr_state["grew"] is True
    assert s2.status == "progressed"
    assert s2.next_cursor is not None and s2.next_cursor.get("pending_task_id") == t2.value
    assert h2.groups.read_group(_GROUP, ensure_durable=True).worker_set[_MACHINE_B.value].state == "draining"  # type: ignore[union-attr]


def test_r6_p2_2_missing_obligation_intent_fails_closed_on_empty_cursor(tmp_path: Path) -> None:
    """R6 P2 #2: Missing obligations/intents/<obl_id>.json fails closed immediately even on empty cursor."""
    from qqtools.plugins.qexp.kernel import FailClosedError

    h = _Harness(tmp_path)
    (t1,) = h.submit_group(
        ["missing-intent"],
        worker_delta={
            _MACHINE_A.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
            _MACHINE_B.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
        },
        idem_key="idem-r6-p2-2",
        offset_s=0,
    )
    # 1. group_cancel
    sc = h.control.begin_group_cancel(_GROUP, terminate_running=False, actor=_CLI_ACTOR, updated_at=_ts(5))
    gc_intent = h.layout.obligations_dir / "intents" / f"{sc.obligation_id.value}.json"
    assert gc_intent.exists()
    gc_intent.unlink()
    with pytest.raises(FailClosedError) as exc_gc:
        h.control.advance_group_cancel_step(
            GroupCancelStepRequest(group_name=_GROUP, obligation_id=sc.obligation_id, updated_at=_ts(6)),
            budget=_budget(items_limit=10),
            actor=_CLI_ACTOR,
        )
    assert exc_gc.value.code == "missing_obligation_intent"
    assert h.tasks.read_task(t1, ensure_durable=True).phase == "queued"  # type: ignore[union-attr]

    # 2. worker_remove with a COMMITTED pending_submission (R7 P2 #2): MUST fail closed BEFORE reconciling!
    ws = h.control.begin_worker_removal(
        _GROUP, _MACHINE_B, terminate_running=False, actor=_CLI_ACTOR, updated_at=_ts(7)
    )
    prep_c = h.submission.prepare_submission(
        SubmissionRequest(
            items=(_make_item("pending-committed-no-intent"),),
            target_group=_GROUP,
            create_group=False,
            idempotency_key="idem-r7-p2-2-committed",
        ),
        actor=_CLI_ACTOR,
        updated_at=_ts(8),
    )

    def _crash_after_commit(point: str) -> None:
        if point == "after_manifest_commit":
            raise RuntimeError("crash after manifest commit")

    with pytest.raises(RuntimeError, match="crash after manifest commit"):
        h.submission.continue_submission(
            prep_c.operation_id,
            ExpectedRevision(prep_c.prepared_rev),
            actor=_CLI_ACTOR,
            updated_at=_ts(9),
            failpoint=_crash_after_commit,
        )
    grp_before_wr = h.groups.read_group(_GROUP, ensure_durable=True)
    assert grp_before_wr is not None and grp_before_wr.pending_submission is not None
    fence_before_wr = h.scopes.read_scope_fence(ScopeKey(f"ready:group.{_GROUP.value}"), ensure_durable=True)

    wr_intent = h.layout.obligations_dir / "intents" / f"{ws.obligation_id.value}.json"
    assert wr_intent.exists()
    wr_intent.unlink()
    with pytest.raises(FailClosedError) as exc_wr:
        h.control.complete_worker_removal_step(
            WorkerRemovalStepRequest(
                group_name=_GROUP,
                machine_name=_MACHINE_B,
                obligation_id=ws.obligation_id,
                expected_worker_state_epoch=ws.expected_worker_state_epoch,
                terminate_running=False,
                updated_at=_ts(10),
            ),
            budget=_budget(items_limit=10),
            actor=_CLI_ACTOR,
        )
    assert exc_wr.value.code == "missing_obligation_intent"
    grp_after_wr = h.groups.read_group(_GROUP, ensure_durable=True)
    assert grp_after_wr is not None
    assert grp_after_wr.rev == grp_before_wr.rev
    assert grp_after_wr.pending_submission == grp_before_wr.pending_submission
    assert grp_after_wr.worker_set[_MACHINE_B.value].state == "draining"
    assert h.scopes.read_scope_fence(ScopeKey(f"ready:group.{_GROUP.value}"), ensure_durable=True) == fence_before_wr


def test_claim_obligation_intent_eexist_ensures_durability_and_strict_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S2-B: AlreadyExistsError takeover runs ensure_file_and_parent_durable and enforces full intent schema."""
    import json

    from qqtools.plugins.qexp.kernel import FailClosedError, Generation, format_utc_seconds

    h = _Harness(tmp_path)
    obl_id = OperationId("obl-intent-eexist")
    first_key = h.control._rt.claim_obligation_intent(
        obl_id,
        obligation_kind="worker_remove",
        group_name=_GROUP,
        machine_name=_MACHINE_A,
        terminate_running=False,
        created_at=format_utc_seconds(_ts(0)),
        fence=None,
    )
    intent_path = h.layout.obligations_dir / "intents" / f"{obl_id.value}.json"
    durable_calls: list[Path] = []
    orig_durable = h.storage.ensure_file_and_parent_durable

    def _track_durable(path: Path, *, max_bytes: int | None = None, **kwargs: Any) -> Any:
        durable_calls.append(path)
        return (
            orig_durable(path, max_bytes=max_bytes, **kwargs) if max_bytes is not None else orig_durable(path, **kwargs)
        )

    monkeypatch.setattr(h.storage, "ensure_file_and_parent_durable", _track_durable)
    takeover_key = h.control._rt.claim_obligation_intent(
        obl_id,
        obligation_kind="worker_remove",
        group_name=_GROUP,
        machine_name=_MACHINE_A,
        terminate_running=False,
        created_at=format_utc_seconds(_ts(1)),
        fence=None,
    )
    assert takeover_key == first_key
    assert intent_path in durable_calls

    # Non-bool terminate_running (int subclass) fails closed on takeover and read.
    bad_doc = json.loads(intent_path.read_text(encoding="utf-8"))
    bad_doc["terminate_running"] = 0
    intent_path.write_text(json.dumps(bad_doc), encoding="utf-8")
    with pytest.raises(FailClosedError) as exc_bool:
        h.control._rt.claim_obligation_intent(
            obl_id,
            obligation_kind="worker_remove",
            group_name=_GROUP,
            machine_name=_MACHINE_A,
            terminate_running=False,
            created_at=format_utc_seconds(_ts(2)),
            fence=None,
        )
    assert exc_bool.value.code == "corrupt_obligation_intent"

    # Non-hex cursor_hmac_key fails closed on takeover too.
    bad_hex_doc = dict(bad_doc, terminate_running=False, cursor_hmac_key="z" * 64)
    intent_path.write_text(json.dumps(bad_hex_doc), encoding="utf-8")
    with pytest.raises(FailClosedError) as exc_hex:
        h.control._rt.claim_obligation_intent(
            obl_id,
            obligation_kind="worker_remove",
            group_name=_GROUP,
            machine_name=_MACHINE_A,
            terminate_running=False,
            created_at=format_utc_seconds(_ts(3)),
            fence=None,
        )
    assert exc_hex.value.code == "corrupt_obligation_intent"

    # Non-object JSON shapes, unknown keys, missing created_at, and non-UTC created_at all fail closed.
    valid_doc = dict(bad_doc, terminate_running=False)
    malformed_payloads: list[object] = [
        ["not", "an", "object"],
        "scalar-intent",
        dict(valid_doc, unexpected_extra=True),
        {k: v for k, v in valid_doc.items() if k != "created_at"},
        dict(valid_doc, created_at="not-a-timestamp"),
        dict(valid_doc, created_at="2026-12-21T12:00:00+02:00"),
    ]
    for malformed in malformed_payloads:
        intent_path.write_text(json.dumps(malformed), encoding="utf-8")
        with pytest.raises(FailClosedError) as exc_read:
            h.control._rt.read_obligation_intent(obl_id)
        assert exc_read.value.code == "corrupt_obligation_intent"
        with pytest.raises(FailClosedError) as exc_claim:
            h.control._rt.claim_obligation_intent(
                obl_id,
                obligation_kind="worker_remove",
                group_name=_GROUP,
                machine_name=_MACHINE_A,
                terminate_running=False,
                created_at=format_utc_seconds(_ts(4)),
                fence=None,
            )
        assert exc_claim.value.code == "corrupt_obligation_intent"

    # Direct generation lookup on read_retired_obligation never calls Path.iterdir().
    retired_dir = h.layout.obligation_retired_dir
    retired_dir.mkdir(parents=True, exist_ok=True)
    obl_ret = OperationId("obl-ret-o1")
    (retired_dir / f"{obl_ret.value}.2.json").write_text(
        json.dumps({"obligation_id": obl_ret.value, "generation": 2, "obligation_kind": "group_cancel"}),
        encoding="utf-8",
    )
    orig_iterdir = Path.iterdir

    def _forbid_retired_iterdir(self: Path):
        if self == retired_dir:
            raise AssertionError("retired_dir.iterdir() must never be called")
        return orig_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", _forbid_retired_iterdir)
    assert h.control._rt.read_retired_obligation(obl_ret) is None
    loaded = h.control._rt.read_retired_obligation(obl_ret, generation=Generation(2))
    assert loaded is not None and loaded["generation"] == 2

    # Mismatched generation inside retired file fails closed.
    obl_bad_ret = OperationId("obl-ret-bad")
    (retired_dir / f"{obl_bad_ret.value}.1.json").write_text(
        json.dumps({"obligation_id": obl_bad_ret.value, "generation": 9}),
        encoding="utf-8",
    )
    with pytest.raises(FailClosedError) as exc_ret:
        h.control._rt.read_retired_obligation(obl_bad_ret)
    assert exc_ret.value.code == "corrupt_obligation_retired"


def test_complete_worker_removal_validates_single_intent_before_pending_reconcile(tmp_path: Path) -> None:
    """S2-B: Phase-2 complete_worker_removal_step rejects corrupt single intent before reconciling pending_submission."""
    import json

    from qqtools.plugins.qexp.kernel import FailClosedError

    h = _Harness(tmp_path)
    h.submit_group(
        ["single-intent-phase2"],
        worker_delta={
            _MACHINE_A.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
            _MACHINE_B.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
        },
        idem_key="idem-s2b-phase2",
        offset_s=0,
    )
    ws = h.control.begin_worker_removal(
        _GROUP, _MACHINE_B, terminate_running=False, actor=_CLI_ACTOR, updated_at=_ts(5)
    )
    assert not (h.layout.group_dir(_GROUP) / f"removal-intent.{ws.obligation_id.value}.json").exists()
    prep = h.submission.prepare_submission(
        SubmissionRequest(
            items=(_make_item("pending-s2b"),),
            target_group=_GROUP,
            create_group=False,
            idempotency_key="idem-s2b-pending",
        ),
        actor=_CLI_ACTOR,
        updated_at=_ts(6),
    )

    def _crash_after_commit(point: str) -> None:
        if point == "after_manifest_commit":
            raise RuntimeError("crash after manifest commit")

    with pytest.raises(RuntimeError, match="crash after manifest commit"):
        h.submission.continue_submission(
            prep.operation_id,
            ExpectedRevision(prep.prepared_rev),
            actor=_CLI_ACTOR,
            updated_at=_ts(7),
            failpoint=_crash_after_commit,
        )
    grp_before = h.groups.read_group(_GROUP, ensure_durable=True)
    assert grp_before is not None and grp_before.pending_submission is not None

    intent_path = h.layout.obligations_dir / "intents" / f"{ws.obligation_id.value}.json"
    bad_doc = json.loads(intent_path.read_text(encoding="utf-8"))
    bad_doc["terminate_running"] = 0  # int, not bool
    intent_path.write_text(json.dumps(bad_doc), encoding="utf-8")

    with pytest.raises(FailClosedError) as exc:
        h.control.complete_worker_removal_step(
            WorkerRemovalStepRequest(
                group_name=_GROUP,
                machine_name=_MACHINE_B,
                obligation_id=ws.obligation_id,
                expected_worker_state_epoch=ws.expected_worker_state_epoch,
                terminate_running=False,
                updated_at=_ts(8),
            ),
            budget=_budget(items_limit=10),
            actor=_CLI_ACTOR,
        )
    assert exc.value.code == "corrupt_obligation_intent"
    grp_after = h.groups.read_group(_GROUP, ensure_durable=True)
    assert grp_after is not None
    assert grp_after.rev == grp_before.rev
    assert grp_after.pending_submission == grp_before.pending_submission


def test_same_group_interleaved_group_cancel_and_worker_removal(tmp_path: Path) -> None:
    """Interleaved group_cancel + worker_removal on the same Group maintain independent epochs and clean completion."""
    h = _Harness(tmp_path)
    t1, t2, t3 = h.submit_group(
        ["interleave-1", "interleave-2", "interleave-3"],
        worker_delta={
            _MACHINE_A.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
            _MACHINE_B.value: {"scheduling_role": "primary", "gpu_limit_gpus": 2},
        },
        idem_key="idem-interleave-cancel-wrem",
        offset_s=0,
    )
    h.set_task_active(t1, machine_name=_MACHINE_B, attempt_number=1, fencing_token=1, attempt_phase="running")
    h.set_task_active(t2, machine_name=_MACHINE_A, attempt_number=1, fencing_token=1, attempt_phase="running")

    grp_init = h.groups.read_group(_GROUP, ensure_durable=True)
    assert grp_init is not None

    # Open both obligations on the same Group: group_cancel (terminate_running=False) + worker_removal (terminate_running=True).
    cancel_started = h.control.begin_group_cancel(
        _GROUP,
        terminate_running=False,
        actor=_CLI_ACTOR,
        updated_at=_ts(5),
    )
    assert cancel_started.high_watermark == 3
    assert cancel_started.group.dispatch_epoch == grp_init.dispatch_epoch + 1
    assert cancel_started.group.worker_set_epoch == grp_init.worker_set_epoch
    assert h.group_scope_digest() == cancel_started.group.group_epoch_digest.value

    wrem_started = h.control.begin_worker_removal(
        _GROUP,
        _MACHINE_B,
        terminate_running=True,
        actor=_CLI_ACTOR,
        updated_at=_ts(6),
    )
    assert wrem_started.group.dispatch_epoch == cancel_started.group.dispatch_epoch
    assert wrem_started.group.worker_set_epoch == cancel_started.group.worker_set_epoch + 1
    assert len(wrem_started.group.cancellation_barriers) == 1
    assert wrem_started.group.cancellation_barriers[0].state == "active"
    assert wrem_started.group.worker_set[_MACHINE_B.value].state == "draining"
    assert h.group_scope_digest() == wrem_started.group.group_epoch_digest.value

    # Interleave bounded steps (items_limit=1) across both obligations on the same Group.
    cancel_done = False
    wrem_waited = False
    step_idx = 0
    for round_idx in range(12):
        if not cancel_done:
            step_idx += 1
            c_step = h.control.advance_group_cancel_step(
                GroupCancelStepRequest(
                    group_name=_GROUP,
                    obligation_id=cancel_started.obligation_id,
                    updated_at=_ts(10 + step_idx),
                ),
                budget=_budget(items_limit=1),
                actor=_CLI_ACTOR,
            )
            h.commit_step(
                cancel_started.obligation_id,
                c_step,
                tx_id=f"tx-interleave-cancel-{round_idx}",
                offset_s=10 + step_idx,
            )
            if c_step.status == "completed":
                cancel_done = True

        if not wrem_waited:
            step_idx += 1
            w_step = h.control.complete_worker_removal_step(
                WorkerRemovalStepRequest(
                    group_name=_GROUP,
                    machine_name=_MACHINE_B,
                    obligation_id=wrem_started.obligation_id,
                    expected_worker_state_epoch=wrem_started.expected_worker_state_epoch,
                    terminate_running=True,
                    updated_at=_ts(10 + step_idx),
                ),
                budget=_budget(items_limit=1),
                actor=_CLI_ACTOR,
            )
            h.commit_step(
                wrem_started.obligation_id,
                w_step,
                tx_id=f"tx-interleave-wrem-{round_idx}",
                offset_s=10 + step_idx,
            )
            if w_step.status == "waiting":
                wrem_waited = True

        if cancel_done and wrem_waited:
            break

    assert cancel_done is True
    assert wrem_waited is True

    # Group cancel completed its barrier while worker_removal kept _MACHINE_B draining with terminate_running=True on t1.
    grp_mid = h.groups.read_group(_GROUP, ensure_durable=True)
    assert grp_mid is not None
    assert grp_mid.dispatch_epoch == cancel_started.group.dispatch_epoch + 1
    assert grp_mid.worker_set_epoch == wrem_started.group.worker_set_epoch
    assert grp_mid.worker_set[_MACHINE_B.value].state == "draining"
    assert h.group_scope_digest() == grp_mid.group_epoch_digest.value

    t1_mid = h.tasks.read_task(t1, ensure_durable=True)
    t2_mid = h.tasks.read_task(t2, ensure_durable=True)
    t3_mid = h.tasks.read_task(t3, ensure_durable=True)
    assert t1_mid is not None and t1_mid.control.terminate_running is True
    assert t2_mid is not None and t2_mid.control.cancellation_requested_at is not None
    assert t2_mid.control.terminate_running is False
    assert t3_mid is not None and t3_mid.phase == "cancelled"

    # Once t1 settles on _MACHINE_B, worker_removal completes cleanly and transitions _MACHINE_B -> removing.
    h.rewrite_task(
        t1,
        tx_id="tx-interleave-t1-settled",
        offset_s=50,
        phase="cancelled",
        active_claim=None,
        current_attempt=None,
    )
    w_final = h.control.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=_GROUP,
            machine_name=_MACHINE_B,
            obligation_id=wrem_started.obligation_id,
            expected_worker_state_epoch=wrem_started.expected_worker_state_epoch,
            terminate_running=True,
            updated_at=_ts(55),
        ),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    if w_final.status == "waiting":
        h.commit_step(wrem_started.obligation_id, w_final, tx_id="tx-interleave-wrem-rescan", offset_s=56)
        w_final = h.control.complete_worker_removal_step(
            WorkerRemovalStepRequest(
                group_name=_GROUP,
                machine_name=_MACHINE_B,
                obligation_id=wrem_started.obligation_id,
                expected_worker_state_epoch=wrem_started.expected_worker_state_epoch,
                terminate_running=True,
                cursor=w_final.next_cursor or {},
                updated_at=_ts(57),
            ),
            budget=_budget(items_limit=10),
            actor=_CLI_ACTOR,
        )
    assert w_final.status == "completed"
    h.commit_step(wrem_started.obligation_id, w_final, tx_id="tx-interleave-wrem-final", offset_s=58)

    grp_final = h.groups.read_group(_GROUP, ensure_durable=True)
    assert grp_final is not None
    assert grp_final.dispatch_epoch == grp_mid.dispatch_epoch
    assert grp_final.worker_set_epoch == grp_mid.worker_set_epoch + 1
    assert grp_final.worker_set[_MACHINE_B.value].state == "removing"
    assert grp_final.worker_set[_MACHINE_B.value].state_epoch == wrem_started.expected_worker_state_epoch + 1
    assert h.group_scope_digest() == grp_final.group_epoch_digest.value

    # Stale Phase-2 calls for both completed obligations return noop_stale with zero mutations.
    stale_cancel = h.control.advance_group_cancel_step(
        GroupCancelStepRequest(group_name=_GROUP, obligation_id=cancel_started.obligation_id, updated_at=_ts(60)),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    stale_wrem = h.control.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=_GROUP,
            machine_name=_MACHINE_B,
            obligation_id=wrem_started.obligation_id,
            expected_worker_state_epoch=wrem_started.expected_worker_state_epoch,
            terminate_running=True,
            updated_at=_ts(61),
        ),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    assert stale_cancel.status == "noop_stale"
    assert stale_wrem.status == "noop_stale"
    assert h.groups.read_group(_GROUP, ensure_durable=True) == grp_final


@pytest.mark.parametrize("overflow_intent", [False, True])
def test_a6_single_call_retry_after_scan_refuses_removing_and_catches_stranded_task(
    tmp_path: Path, overflow_intent: bool
) -> None:
    """A-6: real production retry_task crash replay (hot or overflow pending intent) aborts removing and rescans."""
    from qqtools.plugins.qexp.kernel import TxSubjectKind
    from qqtools.plugins.qexp.project.execution_lifecycle import CommitTerminalRequest
    from qqtools.plugins.qexp.project.scope_fence import SCOPE_PENDING_MAX_ITEMS, ScopeTouch

    h = _Harness(tmp_path)
    (t1,) = h.submit_group(
        ["a6-single-1"],
        worker_delta={
            _MACHINE_A.value: {"scheduling_role": "primary", "gpu_limit_gpus": 4},
            _MACHINE_B.value: {"scheduling_role": "primary", "gpu_limit_gpus": 4},
        },
        idem_key="idem-a6-single",
        offset_s=0,
    )
    # Pin t1 exclusively to _MACHINE_A, run attempt 1, and commit a real failed terminal archive pair.
    h.rewrite_task(
        t1,
        tx_id="tx-a6-pin-t1",
        offset_s=1,
        placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE_A,)),
    )
    active = h.set_task_active(
        t1, machine_name=_MACHINE_A, attempt_number=1, fencing_token=1, attempt_phase="running", launch_consumed=True
    )
    assert active.active_claim is not None
    agent_a = VerifiedActor.for_principal(
        PrincipalKind.LIVE_AGENT,
        machine_name=_MACHINE_A,
        runtime_id=_RUNTIME_A,
        registration_generation=_INC_A,
        executor_epoch=Epoch(1),
    )
    term_out = h.lifecycle.commit_terminal(
        CommitTerminalRequest(
            task_id=t1,
            attempt_id=active.active_claim.attempt_id,
            fencing_token=active.active_claim.fencing_token,
            terminal_phase="failed",
            exit_code=1,
            completed_at=_ts(2),
            tx_id=TxId("tx-a6-fail-t1"),
        ),
        actor=agent_a,
    )
    failed_head = term_out.task
    assert failed_head.phase == "failed" and failed_head.rev is not None

    # Pre-register the EXACT pending intent that retry_task(tx_id="tx-a6-retry-t1") will produce,
    # BEFORE the worker-removal scan starts (simulating a crash between ScopeFence mark and Task CAS).
    scope_key = ScopeKey(f"ready:group.{_GROUP.value}")
    retry_tx = TxId("tx-a6-retry-t1")
    retry_touch = ScopeTouch(
        scope_key=scope_key,
        entity_kind="task",
        subject_kind=TxSubjectKind.TASK_WORKLOAD_MUTATION,
        subject_id=t1.value,
        min_source_rev=failed_head.rev.value + 1,
        op_kind="retry",
    )
    with h.locks.acquire_specs(
        (
            LockSpec(h.locks.schema_key(), mode="shared", create=False),
            LockSpec(h.locks.scope_key(scope_key), mode="exclusive"),
        )
    ):
        pre_snap = h.control._rt.deps.scope_fences.mark_pending_pre_write(  # noqa: SLF001
            retry_touch,
            tx_id=retry_tx,
            updated_at=_ts(2),
            actor=_CLI_ACTOR,
            bump_on_existing=True,
        )
        if overflow_intent:
            # Push tx-a6-retry-t1 out of the hot dict and into ScopeFence overflow pages.
            for idx in range(SCOPE_PENDING_MAX_ITEMS + 2):
                pre_snap = h.control._rt.deps.scope_fences.mark_pending_pre_write(  # noqa: SLF001
                    ScopeTouch(
                        scope_key=scope_key,
                        entity_kind="task",
                        subject_kind=TxSubjectKind.TASK_WORKLOAD_MUTATION,
                        subject_id=t1.value,
                        min_source_rev=1,
                        op_kind="noop_pad",
                    ),
                    tx_id=TxId(f"tx-a6-pad-{idx:03d}"),
                    updated_at=_ts(3 + idx),
                    actor=_CLI_ACTOR,
                    bump_on_existing=True,
                )
            assert retry_tx.value not in pre_snap.pending
            assert pre_snap.overflow_count > 0
    rev_before = pre_snap.rev.value

    started = h.control.begin_worker_removal(_GROUP, _MACHINE_A, terminate_running=False, actor=_CLI_ACTOR)

    # Inside the SAME complete_worker_removal_step call right after t1 is read as failed,
    # invoke the REAL production ExecutionLifecycleService.retry_task(..., tx_id=retry_tx)!
    # Removing bump_on_existing=True from ProjectTx._mark_scope_fences causes this test to FAIL.
    orig_read = h.control._scanner.read_task_budgeted  # noqa: SLF001
    injected = {"done": False, "rev_after": 0}

    def _read_then_retry(task_id: TaskId, **kwargs: Any) -> Any:
        out = orig_read(task_id, **kwargs)
        if task_id == t1 and not injected["done"]:
            injected["done"] = True
            retried = h.lifecycle.retry_task(
                t1,
                actor=_CLI_ACTOR,
                tx_id=retry_tx,
                updated_at=_ts(100),
            )
            assert retried.phase == "queued"
            post_snap = h.control._rt.deps.scope_fences.read_scope_fence(scope_key, ensure_durable=True)  # noqa: SLF001
            assert post_snap is not None
            injected["rev_after"] = post_snap.rev.value
        return out

    h.control._scanner.read_task_budgeted = _read_then_retry  # type: ignore[method-assign]  # noqa: SLF001
    try:
        first_res = h.control.complete_worker_removal_step(
            WorkerRemovalStepRequest(
                group_name=_GROUP,
                machine_name=_MACHINE_A,
                obligation_id=started.obligation_id,
                expected_worker_state_epoch=started.expected_worker_state_epoch,
                terminate_running=False,
                updated_at=_ts(101),
            ),
            budget=_budget(items_limit=10),
            actor=_CLI_ACTOR,
        )
    finally:
        h.control._scanner.read_task_budgeted = orig_read  # type: ignore[method-assign]  # noqa: SLF001

    assert injected["done"] is True
    # begin_worker_removal bumps rev once (+1); real retry_task replay MUST bump it at least once more (+2 total).
    assert injected["rev_after"] >= rev_before + 2
    assert first_res.status == "waiting"
    assert first_res.reason is not None and first_res.reason.code == "cas_conflict"
    assert first_res.payload_updates == {"blocking_task_ids": ()}
    grp_after_first = h.groups.read_group(_GROUP, ensure_durable=True)
    assert grp_after_first is not None
    assert grp_after_first.worker_set[_MACHINE_A.value].state == "draining"
    assert first_res.next_cursor is not None
    assert first_res.next_cursor.get("scan_baseline") is not None
    h.commit_step(started.obligation_id, first_res, tx_id="tx-a6-step-1", offset_s=102)

    # Next bounded rescan catches t1 as a stranded queued task.
    second_res = h.control.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=_GROUP,
            machine_name=_MACHINE_A,
            obligation_id=started.obligation_id,
            expected_worker_state_epoch=started.expected_worker_state_epoch,
            terminate_running=False,
            cursor=dict(first_res.next_cursor),
            updated_at=_ts(103),
        ),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    assert second_res.status == "waiting"
    assert second_res.payload_updates is not None
    assert second_res.payload_updates.get("blocking_task_ids") == (t1.value,)
    h.commit_step(started.obligation_id, second_res, tx_id="tx-a6-step-2", offset_s=104)

    # Once t1 is cancelled/resolved, the removal wraps cleanly from earliest_active and converges to removing.
    h.rewrite_task(
        t1, tx_id="tx-a6-cancel-t1", offset_s=105, phase="cancelled", active_claim=None, current_attempt=None
    )
    wrap_res = h.control.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=_GROUP,
            machine_name=_MACHINE_A,
            obligation_id=started.obligation_id,
            expected_worker_state_epoch=started.expected_worker_state_epoch,
            terminate_running=False,
            cursor=dict(second_res.next_cursor or {}),
            updated_at=_ts(106),
        ),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    assert wrap_res.status == "waiting"
    h.commit_step(started.obligation_id, wrap_res, tx_id="tx-a6-step-3", offset_s=107)
    final_res = h.control.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=_GROUP,
            machine_name=_MACHINE_A,
            obligation_id=started.obligation_id,
            expected_worker_state_epoch=started.expected_worker_state_epoch,
            terminate_running=False,
            cursor=dict(wrap_res.next_cursor or {}),
            updated_at=_ts(108),
        ),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    assert final_res.status == "completed"
    grp_final = h.groups.read_group(_GROUP, ensure_durable=True)
    assert grp_final is not None
    assert grp_final.worker_set[_MACHINE_A.value].state == "removing"


def test_a6_cross_page_retry_and_gpu_limit_change_trigger_rescan(tmp_path: Path) -> None:
    """A-6: reducing gpu_limit_gpus after scanning a 2-GPU task t1 invalidates baseline and forces rescan."""
    h = _Harness(tmp_path)
    t1, t2 = h.submit_group(
        ["a6-cross-1", "a6-cross-2"],
        worker_delta={
            _MACHINE_A.value: {"scheduling_role": "primary", "gpu_limit_gpus": 4},
            _MACHINE_B.value: {"scheduling_role": "primary", "gpu_limit_gpus": 4},
        },
        idem_key="idem-a6-cross",
        offset_s=0,
    )
    # t1 is ALREADY queued and needs 2 GPUs (eligible on _MACHINE_B with gpu_limit_gpus=4 during step 1).
    t1_snap = h.tasks.read_task(t1, ensure_durable=True)
    assert t1_snap is not None
    h.rewrite_task(
        t1,
        tx_id="tx-a6c-gpu-t1",
        offset_s=2,
        spec_ref=t1_snap.spec_ref.__class__(
            **{
                **{k: getattr(t1_snap.spec_ref, k) for k in t1_snap.spec_ref.__slots__},
                "lane": Lane.GPU,
                "requested_gpus": 2,
            }
        ),
    )
    h.rewrite_task(t2, tx_id="tx-a6c-fail-t2", offset_s=2, phase="failed", active_claim=None, current_attempt=None)

    started = h.control.begin_worker_removal(_GROUP, _MACHINE_A, terminate_running=False, actor=_CLI_ACTOR)

    # Step 1 scans t1 (queued 2-GPU, eligible on m2=4) with budget=1 and yields a cursor carrying scan_baseline.
    step1 = h.control.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=_GROUP,
            machine_name=_MACHINE_A,
            obligation_id=started.obligation_id,
            expected_worker_state_epoch=started.expected_worker_state_epoch,
            terminate_running=False,
            updated_at=_ts(3),
        ),
        budget=_budget(items_limit=1),
        actor=_CLI_ACTOR,
    )
    assert step1.status == "progressed"
    assert step1.next_cursor is not None
    assert step1.next_cursor.get("scan_baseline") is not None
    h.commit_step(started.obligation_id, step1, tx_id="tx-a6c-step-1", offset_s=4)

    # Between page 1 and page 2: reduce m2 gpu_limit_gpus so already-scanned t1 (2 GPUs) becomes stranded!
    h.control.update_group_workers(
        GroupWorkerUpdateRequest(group_name=_GROUP, worker_updates={_MACHINE_B.value: {"gpu_limit_gpus": 1}}),
        actor=_CLI_ACTOR,
        updated_at=_ts(5),
    )

    # Step 2 scans t2 (failed), hits final commit, detects baseline drift (CAS_CONFLICT),
    # refuses removing, and returns a reset cursor with empty blocking_task_ids.
    step2 = h.control.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=_GROUP,
            machine_name=_MACHINE_A,
            obligation_id=started.obligation_id,
            expected_worker_state_epoch=started.expected_worker_state_epoch,
            terminate_running=False,
            cursor=dict(step1.next_cursor),
            updated_at=_ts(6),
        ),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    assert step2.status == "waiting"
    assert step2.reason is not None and step2.reason.code == "cas_conflict"
    assert step2.payload_updates == {"blocking_task_ids": ()}
    assert step2.next_cursor is not None
    assert step2.next_cursor.get("item_index") == 0
    grp_mid = h.groups.read_group(_GROUP, ensure_durable=True)
    assert grp_mid is not None and grp_mid.worker_set[_MACHINE_A.value].state == "draining"
    h.commit_step(started.obligation_id, step2, tx_id="tx-a6c-step-2", offset_s=7)

    # Step 3 rescans and catches t1 as stranded under the reduced gpu_limit_gpus=1 policy.
    step3 = h.control.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=_GROUP,
            machine_name=_MACHINE_A,
            obligation_id=started.obligation_id,
            expected_worker_state_epoch=started.expected_worker_state_epoch,
            terminate_running=False,
            cursor=dict(step2.next_cursor),
            updated_at=_ts(8),
        ),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    assert step3.status == "waiting"
    assert step3.payload_updates is not None
    assert step3.payload_updates.get("blocking_task_ids") == (t1.value,)


def test_a6_earliest_active_wrap_preserves_scan_baseline_and_catches_retried_task(tmp_path: Path) -> None:
    """A-6: wrapping to earliest_active MUST preserve scan_baseline so an earlier retried task is not missed."""
    from qqtools.plugins.qexp.kernel import TxSubjectKind
    from qqtools.plugins.qexp.project.scope_fence import ScopeTouch

    h = _Harness(tmp_path)
    t_a, t_b = h.submit_group(
        ["a6-wrap-a", "a6-wrap-b"],
        worker_delta={
            _MACHINE_A.value: {"scheduling_role": "primary", "gpu_limit_gpus": 4},
            _MACHINE_B.value: {"scheduling_role": "primary", "gpu_limit_gpus": 4},
        },
        idem_key="idem-a6-wrap",
        offset_s=0,
    )
    h.rewrite_task(
        t_a,
        tx_id="tx-a6w-fail-a",
        offset_s=2,
        phase="failed",
        placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE_A,)),
        active_claim=None,
        current_attempt=None,
    )
    h.set_task_active(t_b, machine_name=_MACHINE_A, attempt_number=1, fencing_token=1, attempt_phase="running")

    started = h.control.begin_worker_removal(_GROUP, _MACHINE_A, terminate_running=False, actor=_CLI_ACTOR)

    # Pass 1: scans t_a (failed), sees t_b (active on _MACHINE_A), wraps to earliest_active=t_b WITH scan_baseline.
    pass1 = h.control.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=_GROUP,
            machine_name=_MACHINE_A,
            obligation_id=started.obligation_id,
            expected_worker_state_epoch=started.expected_worker_state_epoch,
            terminate_running=False,
            updated_at=_ts(3),
        ),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    assert pass1.status == "waiting"
    assert pass1.next_cursor is not None
    assert pass1.next_cursor.get("item_index") == 1
    assert pass1.next_cursor.get("scan_baseline") is not None
    h.commit_step(started.obligation_id, pass1, tx_id="tx-a6w-step-1", offset_s=4)

    # Retry t_a (failed -> queued) and bump ready:group.<name>, then finish t_b.
    scope_key = ScopeKey(f"ready:group.{_GROUP.value}")
    h.rewrite_task(t_a, tx_id="tx-a6w-retry-a", offset_s=5, phase="queued", active_claim=None, current_attempt=None)
    with h.locks.acquire_specs(
        (
            LockSpec(h.locks.schema_key(), mode="shared", create=False),
            LockSpec(h.locks.scope_key(scope_key), mode="exclusive"),
        )
    ):
        h.control._rt.deps.scope_fences.mark_pending_pre_write(  # noqa: SLF001
            ScopeTouch(
                scope_key=scope_key,
                entity_kind="task",
                subject_kind=TxSubjectKind.TASK_WORKLOAD_MUTATION,
                subject_id=t_a.value,
                min_source_rev=3,
                op_kind="retry",
            ),
            tx_id=TxId("tx-a6w-retry-a"),
            updated_at=_ts(5),
            actor=_CLI_ACTOR,
            bump_on_existing=True,
        )
    h.rewrite_task(t_b, tx_id="tx-a6w-done-b", offset_s=6, phase="succeeded", active_claim=None, current_attempt=None)

    # Pass 2 resumes at t_b (now succeeded), reaches final commit, MUST detect drift against preserved scan_baseline!
    pass2 = h.control.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=_GROUP,
            machine_name=_MACHINE_A,
            obligation_id=started.obligation_id,
            expected_worker_state_epoch=started.expected_worker_state_epoch,
            terminate_running=False,
            cursor=dict(pass1.next_cursor),
            updated_at=_ts(7),
        ),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    assert pass2.status == "waiting"
    assert pass2.reason is not None and pass2.reason.code == "cas_conflict"
    grp_mid = h.groups.read_group(_GROUP, ensure_durable=True)
    assert grp_mid is not None and grp_mid.worker_set[_MACHINE_A.value].state == "draining"
    h.commit_step(started.obligation_id, pass2, tx_id="tx-a6w-step-2", offset_s=8)

    # Pass 3 rescans from index 0 and catches retried t_a as stranded!
    pass3 = h.control.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=_GROUP,
            machine_name=_MACHINE_A,
            obligation_id=started.obligation_id,
            expected_worker_state_epoch=started.expected_worker_state_epoch,
            terminate_running=False,
            cursor=dict(pass2.next_cursor or {}),
            updated_at=_ts(9),
        ),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    assert pass3.status == "waiting"
    assert pass3.payload_updates is not None
    assert pass3.payload_updates.get("blocking_task_ids") == (t_a.value,)


def test_a6_legacy_signed_cursor_without_baseline_verifies_and_restarts(tmp_path: Path) -> None:
    """A-6: pre-change raw HMAC-signed cursors omitting 'scan_baseline' verify cleanly for both families."""
    import hashlib
    import hmac

    from qqtools.plugins.qexp import storage as st_mod
    from qqtools.plugins.qexp.project.obligations import CommitObligationStepRequest

    def _raw_legacy_signed_cursor(
        *,
        obligation_id: str,
        group_name: str,
        generation: int,
        item_index: int,
        mac_key: str,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "interval_source": "hot",
            "interval_page_ref": None,
            "interval_page_digest": None,
            "interval_index": 0,
            "interval_op_id": None,
            "page_index": 0,
            "item_index": item_index,
            "resolved_interval": None,
            "pending_task_id": None,
            "pending_task_seq": None,
            "pending_page_item_count": 0,
            "manifest_verified": False,
            "manifest_index_ref": None,
            "manifest_index_digest": None,
            "resolved_page_ref": None,
            "index_stack": [],
            "index_leaves_seen": 0,
            "index_leaf_ref": None,
            "index_leaf_digest": None,
            "index_leaf_start_page": 0,
            "index_leaf_count": 0,
            "detached_page_ref": None,
            "detached_page_digest": None,
            "earliest_active": None,
            "staged_task_rev": None,
            "staged_task_incarnation": None,
            "staged_owner_scope": None,
            "staged_claim_machine": None,
            "staged_claim_attempt_id": None,
            "staged_claim_fencing_token": None,
            "obligation_id": obligation_id,
            "group_name": group_name,
            "generation": generation,
        }
        assert "scan_baseline" not in body
        mac = hmac.new(
            bytes.fromhex(mac_key),
            st_mod.canonical_json_bytes(body, record_type="cursor_mac_body"),
            hashlib.sha256,
        ).hexdigest()
        return {**body, "cursor_mac": mac}

    h = _Harness(tmp_path)
    t1, t2 = h.submit_group(
        ["a6-leg-1", "a6-leg-2"],
        worker_delta={
            _MACHINE_A.value: {"scheduling_role": "primary", "gpu_limit_gpus": 4},
            _MACHINE_B.value: {"scheduling_role": "primary", "gpu_limit_gpus": 4},
        },
        idem_key="idem-a6-legacy",
        offset_s=0,
    )
    # 1. Verify raw pre-change group_cancel signed cursor verifies and resumes cleanly at item_index=1.
    cancel_started = h.control.begin_group_cancel(_GROUP, terminate_running=False, actor=_CLI_ACTOR, updated_at=_ts(1))
    cancel_mac_key = h.control._rt.read_obligation_hmac_key(cancel_started.obligation_id)  # noqa: SLF001
    assert cancel_mac_key is not None
    legacy_cancel_cursor = _raw_legacy_signed_cursor(
        obligation_id=cancel_started.obligation_id.value,
        group_name=_GROUP.value,
        generation=cancel_started.high_watermark,
        item_index=1,
        mac_key=cancel_mac_key,
    )
    cancel_obl = h.obligations.read_obligation_item(cancel_started.obligation_id, ensure_durable=True)
    assert cancel_obl is not None
    h.obligations.commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=cancel_obl.key,
            tx_id=TxId("tx-a6l-seed-legacy-cancel"),
            next_state="PENDING",
            next_phase="scan_intervals",
            next_cursor=legacy_cancel_cursor,
            next_due_at=_ts(2),
        ),
        actor=_CLI_ACTOR,
    )
    cancel_res = h.control.advance_group_cancel_step(
        GroupCancelStepRequest(
            group_name=_GROUP,
            obligation_id=cancel_started.obligation_id,
            cursor=legacy_cancel_cursor,
            updated_at=_ts(2),
        ),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    assert cancel_res.status == "completed"

    # 2. Verify raw pre-change worker_remove signed cursor verifies cleanly AND restarts from item_index=0.
    h.rewrite_task(
        t1,
        tx_id="tx-a6l-pin-t1",
        offset_s=3,
        phase="queued",
        placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE_A,)),
        active_claim=None,
        current_attempt=None,
    )
    h.rewrite_task(t2, tx_id="tx-a6l-fail-t2", offset_s=3, phase="failed", active_claim=None, current_attempt=None)

    started = h.control.begin_worker_removal(_GROUP, _MACHINE_A, terminate_running=False, actor=_CLI_ACTOR)
    mac_key = h.control._rt.read_obligation_hmac_key(started.obligation_id)  # noqa: SLF001
    assert mac_key is not None
    legacy_cursor = _raw_legacy_signed_cursor(
        obligation_id=started.obligation_id.value,
        group_name=_GROUP.value,
        generation=started.expected_worker_state_epoch,
        item_index=1,
        mac_key=mac_key,
    )

    obl = h.obligations.read_obligation_item(started.obligation_id, ensure_durable=True)
    assert obl is not None
    h.obligations.commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=obl.key,
            tx_id=TxId("tx-a6l-seed-legacy"),
            next_state="PENDING",
            next_phase="drain_worker",
            next_cursor=legacy_cursor,
            next_due_at=_ts(4),
        ),
        actor=_CLI_ACTOR,
    )

    # First step verifies legacy HMAC cleanly, refuses to attach a baseline to item_index=1, and restarts at index 0.
    step1 = h.control.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=_GROUP,
            machine_name=_MACHINE_A,
            obligation_id=started.obligation_id,
            expected_worker_state_epoch=started.expected_worker_state_epoch,
            terminate_running=False,
            cursor=legacy_cursor,
            updated_at=_ts(5),
        ),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    assert step1.status == "waiting"
    assert step1.reason is not None and step1.reason.code == "cas_conflict"
    assert step1.next_cursor is not None
    assert step1.next_cursor.get("item_index") == 0
    assert step1.next_cursor.get("scan_baseline") is not None
    h.commit_step(started.obligation_id, step1, tx_id="tx-a6l-step-1", offset_s=6)

    # Second step scans from index 0 and catches t1!
    step2 = h.control.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=_GROUP,
            machine_name=_MACHINE_A,
            obligation_id=started.obligation_id,
            expected_worker_state_epoch=started.expected_worker_state_epoch,
            terminate_running=False,
            cursor=dict(step1.next_cursor),
            updated_at=_ts(7),
        ),
        budget=_budget(items_limit=10),
        actor=_CLI_ACTOR,
    )
    assert step2.status == "waiting"
    assert step2.payload_updates is not None
    assert step2.payload_updates.get("blocking_task_ids") == (t1.value,)
