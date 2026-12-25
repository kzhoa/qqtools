"""Integration tests for ``qexp_v2.project.submission``."""

from __future__ import annotations

import ast
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.kernel import (
    PRINCIPAL_CAPABILITY_CEILINGS,
    CapabilityDeniedError,
    ConflictError,
    Digest,
    Epoch,
    ExpectedRevision,
    GroupName,
    Incarnation,
    Lane,
    MachineName,
    OperationId,
    PlacementMode,
    PrincipalCapabilities,
    PrincipalKind,
    ProgressScope,
    ProjectId,
    ReasonRef,
    Revision,
    RuntimeId,
    ScopeKey,
    TaskId,
    TaskPlacement,
    TxId,
    ValidationError,
    VerifiedActor,
    WorkBudget,
    WorkBudgetPolicy,
)
from qqtools.plugins.qexp.project import submission as submission_mod
from qqtools.plugins.qexp.project.blobs import ProjectBlobStore
from qqtools.plugins.qexp.project.dependency_graph import DependencyCycleError, DependencyGraphStore
from qqtools.plugins.qexp.project.events import (
    DomainEvent,
    GroupUpdatedEvent,
    ProjectReasonCode,
    ScopeCatalogChangedEvent,
    SubmissionCommittedEvent,
    TaskUpsertedEvent,
    project_reason,
)
from qqtools.plugins.qexp.project.format import initialize_shared_root
from qqtools.plugins.qexp.project.group_cell import GroupCellStore
from qqtools.plugins.qexp.project.layout import ProjectLayout, observation_shard_scope_key, ready_owner_scope_key
from qqtools.plugins.qexp.project.locks import SHARED_LOCK_RANKS, ProjectLockManager
from qqtools.plugins.qexp.project.obligations import ObligationStore
from qqtools.plugins.qexp.project.rank_authority import RankAuthorityStore
from qqtools.plugins.qexp.project.registration import RegisterMachineRequest, RegistrationStore
from qqtools.plugins.qexp.project.scope_fence import ScopeFenceStore
from qqtools.plugins.qexp.project.submission import (
    FinalizeSubmissionStepRequest,
    PreparedSubmission,
    ReconciledPendingSubmission,
    SubmissionAbortResult,
    SubmissionItemInput,
    SubmissionPreview,
    SubmissionRequest,
    SubmissionResult,
    SubmissionService,
)
from qqtools.plugins.qexp.project.submission_pages import SubmissionPagesStore, compute_idempotency_key_digest
from qqtools.plugins.qexp.project.task_cell import TaskCellStore, TaskTombstone
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.storage import DurableStore, read_only_guard

_T0 = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
_PROJECT_ID = ProjectId("proj-submission")
_MACHINE_A = MachineName("gpu-01")
_MACHINE_B = MachineName("gpu-02")
_GROUP = GroupName("exp-sub")
_RUNTIME_ID = RuntimeId("a" * 64)
_INC = Incarnation("b" * 32)
_CLI_ACTOR = VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=_MACHINE_A)
_CLI_DRAIN_ACTOR = VerifiedActor.for_principal(PrincipalKind.CLI_DRAIN, machine_name=_MACHINE_A)
_RUNNER_ACTOR = VerifiedActor.for_principal(PrincipalKind.RUNNER, machine_name=_MACHINE_A)
_AGENT_ACTOR = VerifiedActor.for_principal(
    PrincipalKind.LIVE_AGENT,
    machine_name=_MACHINE_A,
    runtime_id=_RUNTIME_ID,
    executor_epoch=Epoch(1),
    registration_generation=_INC,
)


def _ts(offset_seconds: int = 0) -> datetime:
    return _T0 + timedelta(seconds=offset_seconds)


def _tid(seed: int) -> TaskId:
    return TaskId.from_entropy(seed.to_bytes(8, "big"))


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


class _RecordingSink:
    def __init__(self, locks: ProjectLockManager) -> None:
        self._locks = locks
        self.events: list[DomainEvent] = []
        self.stack_empty_checks: list[bool] = []

    def on_committed_events(self, events: tuple[DomainEvent, ...]) -> None:
        self.stack_empty_checks.append(len(self._locks.held_locks()) == 0)
        self.events.extend(events)


class _Harness:
    def __init__(self, tmp_path: Path, *, require_class_a: bool = False) -> None:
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
            require_class_a_for_multiwriter=require_class_a,
        )
        self.config = self.tx.config_store
        self.dep_graph = DependencyGraphStore(
            self.layout,
            project_id=_PROJECT_ID,
            storage_store=self.storage,
            locks=self.locks,
            task_store=self.tasks,
            project_tx=self.tx,
        )
        self.service = SubmissionService(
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
        self.registrations = RegistrationStore(
            self.layout,
            storage=self.storage,
            locks=self.locks,
        )
        for idx, mach in enumerate((_MACHINE_A, _MACHINE_B), start=1):
            rid = RuntimeId(f"{idx:064x}")
            gen = Incarnation(f"gen-{mach.value}-1")
            reg_actor = VerifiedActor(
                principal=PrincipalKind.CLI,
                machine_name=mach,
                runtime_id=rid,
                registration_generation=gen,
                capabilities=PRINCIPAL_CAPABILITY_CEILINGS[PrincipalKind.CLI],
            )
            self.registrations.register_machine(
                RegisterMachineRequest(
                    machine_name=mach,
                    runtime_id=rid,
                    shared_root=self.root,
                    registration_generation=gen,
                    now_utc=_T0,
                ),
                actor=reg_actor,
            )
        self.sink.events.clear()


def _gpu_item(
    seed: int,
    *,
    command: tuple[str, ...] = ("python", "train.py"),
    name: str | None = None,
    placement: TaskPlacement | None = None,
    depends_on: tuple[TaskId, ...] = (),
    env: dict[str, str] | None = None,
) -> SubmissionItemInput:
    return SubmissionItemInput(
        command=command,
        working_directory="/work/exp",
        lane=Lane.GPU,
        requested_gpus=1,
        name=name,
        task_id=_tid(seed),
        env=env,
        placement=placement,
        depends_on_task_ids=depends_on,
    )


def _seed_tombstone(h: _Harness, task_id: TaskId) -> None:
    tombstone = TaskTombstone(
        task_id=task_id,
        cleanup_obligation_id=OperationId("obl-cleanup-seed"),
        cleaned_at="2026-12-21T12:00:00Z",
        cleaned_by_machine=_MACHINE_A,
        final_task_rev=Revision(1),
        required_machines=(_MACHINE_A,),
        last_attempt_number=0,
        fencing_epoch=0,
    )
    h.tasks.write_tombstone(tombstone)


def _raise_bp(name: str) -> None:
    raise RuntimeError(f"failpoint:{name}")


# ---------------------------------------------------------------------------
# 0. Exports & static import hygiene
# ---------------------------------------------------------------------------


def test_exports_and_no_tier3c_imports() -> None:
    expected = {
        "SubmissionItemInput",
        "SubmissionRequest",
        "SubmissionPreview",
        "PreparedSubmission",
        "SubmissionResult",
        "SubmissionAbortResult",
        "FinalizeSubmissionStepRequest",
        "ReconciledPendingSubmission",
        "SubmissionService",
    }
    assert set(submission_mod.__all__) == expected
    assert all(not name.startswith("_") for name in submission_mod.__all__)

    source_path = Path(submission_mod.__file__ or "")
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            assert "cleanup" not in node.module
            assert "execution_claim" not in node.module
            assert "execution_lifecycle" not in node.module
            assert "reconcile" not in node.module
            assert "queue_controls" not in node.module
            assert "group_control" not in node.module
            assert "qqtools.plugins.qexp." not in node.module
            assert "qqtools.plugins.qexp." not in node.module
            if node.module.startswith("qqtools"):
                assert node.level >= 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "json"
                assert alias.name != "fcntl"


# ---------------------------------------------------------------------------
# 1. Two-step preview -> prepare -> continue (standalone & grouped)
# ---------------------------------------------------------------------------


def test_preview_prepare_continue_standalone_and_grouped(tmp_path: Path) -> None:
    h = _Harness(tmp_path)

    # Standalone submission with oversized env triggering blob spill.
    t1, t2 = _tid(1), _tid(2)
    standalone_req = SubmissionRequest(
        items=(
            _gpu_item(
                1,
                command=("python", "train.py", "--config", "configs/resnet50.yaml"),
                placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE_A,)),
                env={"BIG_PAYLOAD": "x" * 2400},
            ),
            _gpu_item(
                2,
                name="eval-job",
                placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE_B,)),
                depends_on=(t1,),
            ),
        ),
        position_intent="back",
        idempotency_key="standalone-k1",
    )

    # Preview under read_only_guard() does ZERO disk writes and normalizes name/env/blobs.
    before_snap = _tree_snapshot(h.root)
    with read_only_guard():
        preview = h.service.preview_submission(standalone_req, actor=_CLI_ACTOR)
    assert isinstance(preview, SubmissionPreview)
    assert _tree_snapshot(h.root) == before_snap
    assert preview.blob_spill_count == 1
    assert preview.items[0].name == "train-resnet50"
    assert preview.items[1].name == "eval-job"
    assert preview.has_dependency_cycle is False
    assert preview.tombstoned_task_ids == ()
    assert preview.existing_task_ids == ()
    assert set(preview.ready_owner_scopes) == {
        ScopeKey("ready:machine.gpu-01"),
        ScopeKey("ready:machine.gpu-02"),
    }

    # Reserved/sensitive env rejected in preview without writing anything.
    bad_env_req = SubmissionRequest(
        items=(
            _gpu_item(
                99,
                placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE_A,)),
                env={"HF_TOKEN": "secret"},
            ),
        )
    )
    with pytest.raises(ValidationError, match="sensitive"):
        h.service.preview_submission(bad_env_req, actor=_CLI_ACTOR)
    assert _tree_snapshot(h.root) == before_snap

    # Prepare standalone: touches ZERO Task or Group cells, holds SCHEMA(10, SH) + IDEMPOTENCY(20, EX).
    observed_prepare_locks: list[tuple[tuple[int, str], ...]] = []
    orig_put_json = h.blobs.put_json

    def _spy_put_json(payload: Any, *, mutation_fence: Any = None) -> Any:
        observed_prepare_locks.append(tuple((k.rank, m) for k, m in h.locks.held_locks()))
        return orig_put_json(payload, mutation_fence=mutation_fence)

    h.blobs.put_json = _spy_put_json  # type: ignore[method-assign]
    prepared = h.service.prepare_submission(standalone_req, actor=_CLI_ACTOR, updated_at=_ts(1))
    h.blobs.put_json = orig_put_json  # type: ignore[method-assign]

    assert isinstance(prepared, PreparedSubmission)
    assert prepared.reused_existing is False
    assert prepared.manifest.state == "PREPARED"
    assert prepared.prepared_rev == Revision(1)
    assert h.tasks.read_task(t1) is None
    assert h.tasks.read_task(t2) is None
    assert observed_prepare_locks
    assert all(
        (SHARED_LOCK_RANKS["SCHEMA"], "shared") in entry and (SHARED_LOCK_RANKS["IDEMPOTENCY"], "exclusive") in entry
        for entry in observed_prepare_locks
    )

    # Continue standalone: allocates ranks, writes tasks, registers dep edge, commits manifest, emits events.
    result = h.service.continue_submission(
        prepared.operation_id,
        ExpectedRevision(prepared.prepared_rev),
        actor=_CLI_ACTOR,
        updated_at=_ts(2),
    )
    assert isinstance(result, SubmissionResult)
    assert result.status == "committed"
    assert result.replayed is False
    assert result.allocated_rank_range == {"start": 1, "end": 2}
    assert result.dependency_graph_rev == 1
    assert result.group_name is None

    task1 = h.tasks.read_task(t1, ensure_durable=True)
    task2 = h.tasks.read_task(t2, ensure_durable=True)
    assert task1 is not None and task1.scheduling.queue_rank == 1
    assert task1.spec_ref.blob_ref is not None
    assert task2 is not None and task2.scheduling.queue_rank == 2
    assert task2.depends_on_task_ids == (t1,)
    assert h.dep_graph.has_live_dependents(t1) is True

    # Scopes marked dirty & events dispatched with empty lock stack.
    assert h.scopes.read_scope_fence(ScopeKey("ready:catalog")) is not None
    assert h.scopes.read_scope_fence(ready_owner_scope_key(task1.placement)) is not None
    assert h.scopes.read_scope_fence(observation_shard_scope_key(t1)) is not None
    assert all(h.sink.stack_empty_checks)
    assert any(
        isinstance(e, SubmissionCommittedEvent) and e.operation_id == prepared.operation_id for e in h.sink.events
    )
    assert any(isinstance(e, TaskUpsertedEvent) and e.task_id == t1 and not e.entered_terminal for e in h.sink.events)
    assert any(isinstance(e, ScopeCatalogChangedEvent) for e in h.sink.events)

    # Grouped submission with create_group=True, worker_delta, position_intent="front", and cross-sub dependency.
    t3, t4 = _tid(3), _tid(4)
    group_req = SubmissionRequest(
        items=(
            _gpu_item(3, depends_on=(t2,)),
            _gpu_item(4, depends_on=(t3,)),
        ),
        target_group=_GROUP,
        create_group=True,
        worker_delta={_MACHINE_A.value: {"role": "primary", "gpu_limit_gpus": 2}},
        position_intent="front",
    )
    gp = h.service.prepare_submission(group_req, actor=_CLI_ACTOR, updated_at=_ts(3))
    # PREPARED MUST NOT create group or tasks!
    assert h.groups.read_group(_GROUP) is None
    assert h.tasks.read_task(t3) is None

    gr = h.service.continue_submission(
        gp.operation_id,
        ExpectedRevision(gp.prepared_rev),
        actor=_CLI_ACTOR,
        updated_at=_ts(4),
    )
    assert gr.status == "committed"
    assert gr.allocated_rank_range == {"start": -1, "end": 0}
    assert gr.group_seq_range == {"seq_start": 1, "seq_end": 2}
    task4 = h.tasks.read_task(t4, ensure_durable=True)
    assert task4 is not None and task4.depends_on_task_ids == (t3,)
    group = h.groups.read_group(_GROUP, ensure_durable=True)
    assert group is not None
    assert group.pending_submission is None
    assert group.next_seq == 3
    assert len(group.member_intervals_hot) == 1
    assert group.member_intervals_hot[0].seq_start == 1
    assert group.member_intervals_hot[0].seq_end == 2
    assert _MACHINE_A.value in group.worker_set
    assert group.worker_set[_MACHINE_A.value].gpu_limit_gpus == 2

    group_scope = h.scopes.read_scope_fence(ScopeKey(f"ready:group.{_GROUP.value}"))
    assert group_scope is not None
    assert group_scope.domain_meta["group_epoch_digest"] == group.group_epoch_digest.value
    assert any(isinstance(e, GroupUpdatedEvent) and e.group_name == _GROUP for e in h.sink.events)

    # Confirm cycle detected before manifest flips to COMMITTED (intra-batch cycle).
    t5, t6 = _tid(5), _tid(6)
    cyc_req = SubmissionRequest(
        items=(
            _gpu_item(
                5, placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE_A,)), depends_on=(t6,)
            ),
            _gpu_item(
                6, placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE_A,)), depends_on=(t5,)
            ),
        )
    )
    with read_only_guard():
        cyc_preview = h.service.preview_submission(cyc_req, actor=_CLI_ACTOR)
    assert cyc_preview.has_dependency_cycle is True
    cp = h.service.prepare_submission(cyc_req, actor=_CLI_ACTOR, updated_at=_ts(5))
    with pytest.raises(DependencyCycleError):
        h.service.continue_submission(
            cp.operation_id, ExpectedRevision(cp.prepared_rev), actor=_CLI_ACTOR, updated_at=_ts(6)
        )
    cyc_manifest = h.pages.read_manifest(cp.operation_id, ensure_durable=True)
    assert cyc_manifest is not None and cyc_manifest.state == "PREPARED"


# ---------------------------------------------------------------------------
# 2. PREPARED is NEVER auto-committed
# ---------------------------------------------------------------------------


def test_prepared_never_auto_committed(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    req = SubmissionRequest(
        items=(_gpu_item(10),),
        target_group=_GROUP,
        create_group=True,
    )
    prep = h.service.prepare_submission(req, actor=_CLI_ACTOR, updated_at=_ts(1))

    # finalize_submission_step on PREPARED returns waiting / ProgressScope.NONE without mutating.
    step = h.service.finalize_submission_step(
        FinalizeSubmissionStepRequest(operation_id=prep.operation_id, updated_at=_ts(2)),
        budget=_budget(),
        actor=_CLI_ACTOR,
    )
    assert step.status == "waiting"
    assert step.next_cursor is not None
    assert step.next_cursor["progress_scope"] == ProgressScope.NONE.value
    assert step.next_cursor["manifest_state"] == "PREPARED"
    manifest_after = h.pages.read_manifest(prep.operation_id, ensure_durable=True)
    assert manifest_after is not None and manifest_after.state == "PREPARED"
    assert h.groups.read_group(_GROUP) is None
    assert h.tasks.read_task(_tid(10)) is None

    # Push into Breakpoint 1B so Group.pending_submission points to PREPARED.
    with pytest.raises(RuntimeError, match="failpoint:after_group_pending"):
        h.service.continue_submission(
            prep.operation_id,
            ExpectedRevision(prep.prepared_rev),
            actor=_CLI_ACTOR,
            updated_at=_ts(3),
            failpoint=lambda name: _raise_bp(name) if name == "after_group_pending" else None,
        )

    with pytest.raises(ConflictError) as exc_info:
        h.service.reconcile_group_pending_submission(
            _GROUP, actor=_CLI_ACTOR, abort_if_prepared=False, updated_at=_ts(4)
        )
    assert exc_info.value.code == "group_pending_submission_prepared"
    group_after = h.groups.read_group(_GROUP, ensure_durable=True)
    assert group_after is not None and group_after.pending_submission is not None
    assert group_after.pending_submission.op_id == prep.operation_id
    manifest_still = h.pages.read_manifest(prep.operation_id, ensure_durable=True)
    assert manifest_still is not None and manifest_still.state == "PREPARED"


# ---------------------------------------------------------------------------
# 3. abort_submission CAS ABORTED vs already_committed
# ---------------------------------------------------------------------------


def test_abort_submission_prepared_and_after_commit(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    req1 = SubmissionRequest(
        items=(_gpu_item(20, placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE_A,))),)
    )
    prep1 = h.service.prepare_submission(req1, actor=_CLI_ACTOR, updated_at=_ts(1))

    aborted = h.service.abort_submission(
        prep1.operation_id,
        ExpectedRevision(prep1.prepared_rev),
        reason=ReasonRef(namespace="cli", code="user_cancelled"),
        actor=_CLI_ACTOR,
        updated_at=_ts(2),
    )
    assert isinstance(aborted, SubmissionAbortResult)
    assert aborted.status == "aborted"
    assert aborted.manifest.state == "ABORTED"
    assert aborted.manifest.aborted_reason == "cli:user_cancelled"

    # Idempotent repeat abort.
    aborted2 = h.service.abort_submission(
        prep1.operation_id,
        ExpectedRevision(prep1.prepared_rev),
        reason=ReasonRef(namespace="cli", code="user_cancelled"),
        actor=_CLI_ACTOR,
        updated_at=_ts(3),
    )
    assert aborted2.status == "aborted"

    # Subsequent continue_submission is blocked!
    with pytest.raises(ConflictError) as exc_info:
        h.service.continue_submission(
            prep1.operation_id, ExpectedRevision(prep1.prepared_rev), actor=_CLI_ACTOR, updated_at=_ts(4)
        )
    assert exc_info.value.code == "submission_aborted"

    # abort_submission AFTER COMMITTED returns already_committed without reversing commit.
    req2 = SubmissionRequest(
        items=(_gpu_item(21, placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE_A,))),)
    )
    prep2 = h.service.prepare_submission(req2, actor=_CLI_ACTOR, updated_at=_ts(5))
    committed = h.service.continue_submission(
        prep2.operation_id, ExpectedRevision(prep2.prepared_rev), actor=_CLI_ACTOR, updated_at=_ts(6)
    )
    assert committed.status == "committed"

    abort_after = h.service.abort_submission(
        prep2.operation_id,
        ExpectedRevision(prep2.prepared_rev),
        reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
        actor=_CLI_ACTOR,
        updated_at=_ts(7),
    )
    assert abort_after.status == "already_committed"
    assert abort_after.manifest.state == "COMMITTED"
    assert h.tasks.read_task(_tid(21)) is not None


# ---------------------------------------------------------------------------
# 4. Breakpoint 1B: abort wins H_old vs commit wins H_new
# ---------------------------------------------------------------------------


def test_breakpoint_1b_abort_wins_and_cleans_drafts(tmp_path: Path) -> None:
    h = _Harness(tmp_path)

    # Seed group with 1 committed task so H_old == 1.
    seed_req = SubmissionRequest(items=(_gpu_item(30),), target_group=_GROUP, create_group=True)
    seed_p = h.service.prepare_submission(seed_req, actor=_CLI_ACTOR, updated_at=_ts(1))
    h.service.continue_submission(
        seed_p.operation_id, ExpectedRevision(seed_p.prepared_rev), actor=_CLI_ACTOR, updated_at=_ts(2)
    )
    assert h.groups.read_group(_GROUP).next_seq == 2  # type: ignore[union-attr]

    # Second submission writes Group.pending_submission([2, 3]), draft tasks + dep edge, then crashes before manifest commit!
    t31, t32 = _tid(31), _tid(32)
    req2 = SubmissionRequest(
        items=(_gpu_item(31), _gpu_item(32, depends_on=(t31,))),
        target_group=_GROUP,
    )
    p2 = h.service.prepare_submission(req2, actor=_CLI_ACTOR, updated_at=_ts(3))
    with pytest.raises(RuntimeError, match="failpoint:before_manifest_commit"):
        h.service.continue_submission(
            p2.operation_id,
            ExpectedRevision(p2.prepared_rev),
            actor=_CLI_ACTOR,
            updated_at=_ts(4),
            failpoint=lambda name: _raise_bp(name) if name == "before_manifest_commit" else None,
        )
    assert h.tasks.read_task(t31) is not None
    assert h.tasks.read_task(t32) is not None
    assert h.dep_graph.has_live_dependents(t31) is True
    assert h.groups.read_group(_GROUP).pending_submission is not None  # type: ignore[union-attr]

    # Reconcile with abort_if_prepared=True wins ABORTED -> H_old == 1 + enqueues submission_finalize.
    rec = h.service.reconcile_group_pending_submission(
        _GROUP,
        actor=_CLI_ACTOR,
        abort_if_prepared=True,
        reason=ReasonRef(namespace="cli", code="cancel_group"),
        updated_at=_ts(5),
    )
    assert isinstance(rec, ReconciledPendingSubmission)
    assert rec.outcome == "aborted_prepared"
    assert rec.high_watermark == 1
    assert rec.group.pending_submission is None
    assert rec.group.next_seq == 2
    assert rec.obligation_id is not None
    assert h.obligations.has_active_obligation("submission_finalize", p2.operation_id.value) is True
    assert h.pages.read_manifest(p2.operation_id).state == "ABORTED"  # type: ignore[union-attr]

    # Bounded finalize_submission_step cleans draft tasks + dep edges across two budget slices!
    step1 = h.service.finalize_submission_step(
        FinalizeSubmissionStepRequest(operation_id=p2.operation_id, obligation_id=rec.obligation_id, updated_at=_ts(6)),
        budget=_budget(items_limit=1),
        actor=_CLI_ACTOR,
    )
    assert step1.status == "progressed"
    assert step1.next_cursor is not None and step1.next_cursor["offset"] == 1

    step2 = h.service.finalize_submission_step(
        FinalizeSubmissionStepRequest(
            operation_id=p2.operation_id,
            obligation_id=rec.obligation_id,
            cursor=step1.next_cursor,
            updated_at=_ts(7),
        ),
        budget=_budget(items_limit=4),
        actor=_CLI_ACTOR,
    )
    assert step2.status == "completed"
    assert h.tasks.read_task(t31) is None
    assert h.tasks.read_task(t32) is None
    assert h.dep_graph.has_live_dependents(t31) is False
    # Lock files must remain untouched!
    assert h.layout.task_lock_file(t31).exists()
    assert h.layout.task_lock_file(t32).exists()


def test_breakpoint_1b_commit_wins_race_yields_h_new(tmp_path: Path) -> None:
    h = _Harness(tmp_path)

    # Seed group with H_old == 1.
    seed_p = h.service.prepare_submission(
        SubmissionRequest(items=(_gpu_item(40),), target_group=_GROUP, create_group=True),
        actor=_CLI_ACTOR,
        updated_at=_ts(1),
    )
    h.service.continue_submission(
        seed_p.operation_id, ExpectedRevision(seed_p.prepared_rev), actor=_CLI_ACTOR, updated_at=_ts(2)
    )

    req2 = SubmissionRequest(
        items=(_gpu_item(41), _gpu_item(42)),
        target_group=_GROUP,
        worker_delta={_MACHINE_B.value: {"role": "borrow", "gpu_limit_gpus": 1}},
    )
    p2 = h.service.prepare_submission(req2, actor=_CLI_ACTOR, updated_at=_ts(3))
    with pytest.raises(RuntimeError, match="failpoint:before_manifest_commit"):
        h.service.continue_submission(
            p2.operation_id,
            ExpectedRevision(p2.prepared_rev),
            actor=_CLI_ACTOR,
            updated_at=_ts(4),
            failpoint=lambda name: _raise_bp(name) if name == "before_manifest_commit" else None,
        )

    # Inject a racing COMMITTED transition right before reconcile attempts ABORTED CAS.
    orig_transition = h.pages.transition_manifest_state
    race_fired = [False]

    def _racing_transition(op_id: OperationId, **kwargs: Any) -> Any:
        if not race_fired[0] and kwargs.get("target_state") == "ABORTED":
            race_fired[0] = True
            orig_transition(
                op_id,
                expected_rev=kwargs["expected_rev"],
                target_state="COMMITTED",
                tx_id=TxId("race-winner-commit"),
                committed_at=_ts(5),
                allocated_rank_range={"start": 2, "end": 3},
                group_seq_range={"seq_start": 2, "seq_end": 3},
                actor=_CLI_ACTOR,
                updated_at=_ts(5),
            )
        return orig_transition(op_id, **kwargs)

    h.pages.transition_manifest_state = _racing_transition  # type: ignore[method-assign]
    rec = h.service.reconcile_group_pending_submission(
        _GROUP, actor=_CLI_ACTOR, abort_if_prepared=True, updated_at=_ts(6)
    )
    h.pages.transition_manifest_state = orig_transition  # type: ignore[method-assign]

    assert race_fired[0] is True
    assert rec.outcome == "materialized_committed"
    assert rec.high_watermark == 3
    assert rec.group.pending_submission is None
    assert [iv.seq_end for iv in h.groups.iter_member_intervals(rec.group)] == [1, 3]
    assert _MACHINE_B.value in rec.group.worker_set


# ---------------------------------------------------------------------------
# 5. Breakpoint 1C: after_manifest_commit recovery
# ---------------------------------------------------------------------------


def test_breakpoint_1c_reconcile_and_finalize_materialize_idempotently(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    req = SubmissionRequest(
        items=(_gpu_item(50), _gpu_item(51)),
        target_group=_GROUP,
        create_group=True,
        worker_delta={_MACHINE_A.value: {"role": "primary"}},
    )
    prep = h.service.prepare_submission(req, actor=_CLI_ACTOR, updated_at=_ts(1))
    with pytest.raises(RuntimeError, match="failpoint:after_manifest_commit"):
        h.service.continue_submission(
            prep.operation_id,
            ExpectedRevision(prep.prepared_rev),
            actor=_CLI_ACTOR,
            updated_at=_ts(2),
            failpoint=lambda name: _raise_bp(name) if name == "after_manifest_commit" else None,
        )
    assert h.pages.read_manifest(prep.operation_id).state == "COMMITTED"  # type: ignore[union-attr]
    assert h.groups.read_group(_GROUP).pending_submission is not None  # type: ignore[union-attr]

    rec = h.service.reconcile_group_pending_submission(_GROUP, actor=_CLI_ACTOR, updated_at=_ts(3))
    assert rec.outcome == "materialized_committed"
    assert rec.high_watermark == 2
    assert rec.group.pending_submission is None
    assert len(rec.group.member_intervals_hot) == 1
    assert _MACHINE_A.value in rec.group.worker_set

    # Subsequent finalize_submission_step and continue_submission replay cleanly with no duplicates.
    fin = h.service.finalize_submission_step(
        FinalizeSubmissionStepRequest(operation_id=prep.operation_id, updated_at=_ts(4)),
        budget=_budget(),
        actor=_CLI_ACTOR,
    )
    assert fin.status == "completed"
    replay = h.service.continue_submission(
        prep.operation_id, ExpectedRevision(prep.prepared_rev), actor=_CLI_ACTOR, updated_at=_ts(5)
    )
    assert replay.replayed is True
    assert len(h.groups.read_group(_GROUP).member_intervals_hot) == 1  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# 6. Tombstone, idempotency, capabilities, and Rank 65 leaf rule
# ---------------------------------------------------------------------------


def test_tombstone_idempotency_capabilities_and_rank65_leaf(tmp_path: Path) -> None:
    h = _Harness(tmp_path)

    # Tombstoned task_id rejected in preview (reported) and prepare (ConflictError).
    tomb_id = _tid(60)
    _seed_tombstone(h, tomb_id)
    tomb_req = SubmissionRequest(
        items=(_gpu_item(60, placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE_A,))),)
    )
    with read_only_guard():
        prev = h.service.preview_submission(tomb_req, actor=_CLI_ACTOR)
    assert prev.tombstoned_task_ids == (tomb_id,)
    with pytest.raises(ConflictError) as exc_info:
        h.service.prepare_submission(tomb_req, actor=_CLI_ACTOR, updated_at=_ts(1))
    assert exc_info.value.code == "task_id_tombstoned"

    # Idempotency key reuse vs mismatch conflict.
    idem_req = SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=("python", "run.py"),
                working_directory="/work/exp",
                placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE_A,)),
            ),
        ),
        idempotency_key="idem-reuse-key",
    )
    p1 = h.service.prepare_submission(idem_req, actor=_CLI_ACTOR, updated_at=_ts(2))
    p2 = h.service.prepare_submission(idem_req, actor=_CLI_ACTOR, updated_at=_ts(3))
    assert p2.reused_existing is True
    assert p2.operation_id == p1.operation_id
    assert h.pages.read_idempotency_binding(compute_idempotency_key_digest("idem-reuse-key")) is not None

    mismatch_req = SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=("python", "other.py"),
                working_directory="/work/exp",
                placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE_A,)),
            ),
        ),
        idempotency_key="idem-reuse-key",
    )
    with pytest.raises(ConflictError) as exc_mismatch:
        h.service.prepare_submission(mismatch_req, actor=_CLI_ACTOR, updated_at=_ts(4))
    assert exc_mismatch.value.code == "idempotency_key_conflict"

    # Continuing p1 then retrying prepare with same idempotency_key still reuses p1!
    res = h.service.continue_submission(
        p1.operation_id, ExpectedRevision(p1.prepared_rev), actor=_CLI_ACTOR, updated_at=_ts(5)
    )
    p3 = h.service.prepare_submission(idem_req, actor=_CLI_ACTOR, updated_at=_ts(6))
    assert p3.reused_existing is True
    assert p3.operation_id == p1.operation_id
    assert p3.manifest.state == "COMMITTED"

    # Existing live task: preview reports it; prepare does not read Task cells; continue rejects it.
    dup_live = SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=("python", "run.py"),
                working_directory="/work/exp",
                task_id=res.task_ids[0],
                placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE_A,)),
            ),
        )
    )
    with read_only_guard():
        dup_prev = h.service.preview_submission(dup_live, actor=_CLI_ACTOR)
    assert dup_prev.existing_task_ids == (res.task_ids[0],)
    dup_prep = h.service.prepare_submission(dup_live, actor=_CLI_ACTOR, updated_at=_ts(7))
    with pytest.raises(ConflictError) as exc_dup:
        h.service.continue_submission(
            dup_prep.operation_id, ExpectedRevision(dup_prep.prepared_rev), actor=_CLI_ACTOR, updated_at=_ts(7)
        )
    assert exc_dup.value.code == "task_already_exists"

    # Capability denials for RUNNER and CLI_DRAIN.
    for denied in (_RUNNER_ACTOR, _CLI_DRAIN_ACTOR):
        if PrincipalCapabilities.OBSERVE not in denied.capabilities:
            with pytest.raises(CapabilityDeniedError):
                h.service.preview_submission(idem_req, actor=denied)
        with pytest.raises(CapabilityDeniedError):
            h.service.prepare_submission(idem_req, actor=denied)
        with pytest.raises(CapabilityDeniedError):
            h.service.continue_submission(p1.operation_id, ExpectedRevision(Revision(1)), actor=denied)
        with pytest.raises(CapabilityDeniedError):
            h.service.abort_submission(
                p1.operation_id,
                ExpectedRevision(Revision(1)),
                reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
                actor=denied,
            )
        with pytest.raises(CapabilityDeniedError):
            h.service.finalize_submission_step(
                FinalizeSubmissionStepRequest(operation_id=p1.operation_id),
                budget=_budget(),
                actor=denied,
            )
    with pytest.raises(CapabilityDeniedError):
        h.service.reconcile_group_pending_submission(_GROUP, actor=_RUNNER_ACTOR)

    # Verify Rank 65 is released completely before acquiring 30/40/50/70/80/81 during grouped+dep submission.
    rank_history: list[tuple[int, ...]] = []
    orig_acquire = h.locks.acquire_specs

    def _spy_acquire(specs: Any) -> Any:
        ranks = tuple(sorted(spec.key.rank for spec in specs))
        rank_history.append(ranks)
        assert not (
            SHARED_LOCK_RANKS["RANK_AUTHORITY"] in ranks and any(r >= SHARED_LOCK_RANKS["OBLIGATIONS"] for r in ranks)
        )
        return orig_acquire(specs)

    h.locks.acquire_specs = _spy_acquire  # type: ignore[method-assign]
    r65_req = SubmissionRequest(
        items=(_gpu_item(70, depends_on=(res.task_ids[0],)),),
        target_group=_GROUP,
        create_group=True,
    )
    r65_p = h.service.prepare_submission(r65_req, actor=_CLI_ACTOR, updated_at=_ts(8))
    h.service.continue_submission(
        r65_p.operation_id, ExpectedRevision(r65_p.prepared_rev), actor=_CLI_ACTOR, updated_at=_ts(9)
    )
    h.locks.acquire_specs = orig_acquire  # type: ignore[method-assign]
    assert h.locks.held_locks() == ()
    assert any(SHARED_LOCK_RANKS["DEPENDENCY_GRAPH"] in ranks for ranks in rank_history)
    assert any(SHARED_LOCK_RANKS["GROUP"] in ranks for ranks in rank_history)
    assert any(SHARED_LOCK_RANKS["TASK"] in ranks for ranks in rank_history)

    # LIVE_AGENT has ADVANCE_OBLIGATION so finalize_submission_step succeeds for it on COMMITTED manifest.
    agent_fin = h.service.finalize_submission_step(
        FinalizeSubmissionStepRequest(operation_id=r65_p.operation_id, updated_at=_ts(10)),
        budget=_budget(),
        actor=_AGENT_ACTOR,
    )
    assert agent_fin.status == "completed"


# ---------------------------------------------------------------------------
# 7. Astra R1 regressions: P1 (#3) zombie continue & P2 (#10) zero cell reads in prepare
# ---------------------------------------------------------------------------


def test_zombie_continue_after_group_pending_abort_and_finalize_creates_no_drafts_or_edges(tmp_path: Path) -> None:
    h = _Harness(tmp_path)

    # Seed group with 1 committed task (H_old == 1).
    seed_p = h.service.prepare_submission(
        SubmissionRequest(items=(_gpu_item(80),), target_group=_GROUP, create_group=True),
        actor=_CLI_ACTOR,
        updated_at=_ts(1),
    )
    h.service.continue_submission(
        seed_p.operation_id, ExpectedRevision(seed_p.prepared_rev), actor=_CLI_ACTOR, updated_at=_ts(2)
    )
    graph_rev_before = h.dep_graph.read_dependency_graph(ensure_durable=True).graph_rev

    # Prepare grouped submission with intra-batch dependency edge.
    t81, t82 = _tid(81), _tid(82)
    zombie_req = SubmissionRequest(
        items=(_gpu_item(81), _gpu_item(82, depends_on=(t81,))),
        target_group=_GROUP,
    )
    zombie_p = h.service.prepare_submission(zombie_req, actor=_CLI_ACTOR, updated_at=_ts(3))
    abort_and_finalize_ran = [False]

    def _abort_and_finalize_at_bp(name: str) -> None:
        if name != "after_group_pending":
            return
        abort_and_finalize_ran[0] = True
        rec = h.service.reconcile_group_pending_submission(
            _GROUP,
            actor=_CLI_ACTOR,
            abort_if_prepared=True,
            reason=ReasonRef(namespace="cli", code="cancel_before_drafts"),
            updated_at=_ts(4),
        )
        assert rec.outcome == "aborted_prepared"
        assert rec.high_watermark == 1
        assert rec.obligation_id is not None
        fin = h.service.finalize_submission_step(
            FinalizeSubmissionStepRequest(
                operation_id=zombie_p.operation_id,
                obligation_id=rec.obligation_id,
                updated_at=_ts(5),
            ),
            budget=_budget(),
            actor=_CLI_ACTOR,
        )
        assert fin.status == "completed"
        # Returning normally resumes the suspended zombie continue_submission!

    with pytest.raises(ConflictError) as exc_info:
        h.service.continue_submission(
            zombie_p.operation_id,
            ExpectedRevision(zombie_p.prepared_rev),
            actor=_CLI_ACTOR,
            updated_at=_ts(6),
            failpoint=_abort_and_finalize_at_bp,
        )
    assert abort_and_finalize_ran[0] is True
    assert exc_info.value.code == "submission_aborted"
    assert h.tasks.read_task(t81) is None
    assert h.tasks.read_task(t82) is None
    assert h.dep_graph.read_dependency_graph(ensure_durable=True).graph_rev == graph_rev_before
    assert h.dep_graph.has_live_dependents(t81) is False
    assert h.pages.read_manifest(zombie_p.operation_id, ensure_durable=True).state == "ABORTED"  # type: ignore[union-attr]
    group_after = h.groups.read_group(_GROUP, ensure_durable=True)
    assert group_after is not None and group_after.pending_submission is None and group_after.next_seq == 2


def test_prepare_submission_does_not_read_group_or_task_cells(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    read_task_calls: list[TaskId] = []
    read_group_calls: list[GroupName] = []
    orig_read_task = h.tasks.read_task
    orig_read_group = h.groups.read_group

    def _spy_read_task(task_id: TaskId, *, ensure_durable: bool = False) -> Any:
        read_task_calls.append(task_id)
        return orig_read_task(task_id, ensure_durable=ensure_durable)

    def _spy_read_group(group_name: GroupName | str, *, ensure_durable: bool = False) -> Any:
        read_group_calls.append(group_name if type(group_name) is GroupName else GroupName(group_name))
        return orig_read_group(group_name, ensure_durable=ensure_durable)

    h.tasks.read_task = _spy_read_task  # type: ignore[method-assign]
    h.groups.read_group = _spy_read_group  # type: ignore[method-assign]
    try:
        # Even targeting a non-existent group with create_group=False must NOT read Group or Task cells in prepare.
        missing_group_req = SubmissionRequest(
            items=(_gpu_item(90),),
            target_group=GroupName("missing-group"),
            create_group=False,
        )
        prep = h.service.prepare_submission(missing_group_req, actor=_CLI_ACTOR, updated_at=_ts(1))
        assert prep.manifest.state == "PREPARED"
        assert read_task_calls == []
        assert read_group_calls == []

        # Tombstone check still triggers without reading Task or Group cells.
        tomb_id = _tid(91)
        _seed_tombstone(h, tomb_id)
        tomb_req = SubmissionRequest(
            items=(_gpu_item(91, placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE_A,))),)
        )
        with pytest.raises(ConflictError) as exc_info:
            h.service.prepare_submission(tomb_req, actor=_CLI_ACTOR, updated_at=_ts(2))
        assert exc_info.value.code == "task_id_tombstoned"
        assert read_task_calls == []
        assert read_group_calls == []
    finally:
        h.tasks.read_task = orig_read_task  # type: ignore[method-assign]
        h.groups.read_group = orig_read_group  # type: ignore[method-assign]

    # Missing group is still rejected in continue_submission.
    with pytest.raises(ConflictError) as exc_group:
        h.service.continue_submission(
            prep.operation_id, ExpectedRevision(prep.prepared_rev), actor=_CLI_ACTOR, updated_at=_ts(3)
        )
    assert exc_group.value.code == "group_not_found"


# ---------------------------------------------------------------------------
# 8. Astra R2 regressions: P1-1 ownership check before dep removal & P1-2 standalone abort finalize
# ---------------------------------------------------------------------------


def test_aborted_colliding_submission_preserves_existing_task_and_deps(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    base_id, dep_id = _tid(101), _tid(102)
    placement = TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE_A,))

    # Commit legitimate base -> dep tasks and dependency edge.
    orig_prep = h.service.prepare_submission(
        SubmissionRequest(
            items=(
                _gpu_item(101, placement=placement),
                _gpu_item(102, placement=placement, depends_on=(base_id,)),
            )
        ),
        actor=_CLI_ACTOR,
        updated_at=_ts(1),
    )
    orig_res = h.service.continue_submission(
        orig_prep.operation_id,
        ExpectedRevision(orig_prep.prepared_rev),
        actor=_CLI_ACTOR,
        updated_at=_ts(2),
    )
    assert orig_res.status == "committed"
    assert h.dep_graph.list_dependents(base_id) == (dep_id,)
    orig_dep_task = h.tasks.read_task(dep_id, ensure_durable=True)
    assert orig_dep_task is not None and orig_dep_task.submission_op_id == orig_prep.operation_id
    graph_rev_before = h.dep_graph.read_dependency_graph(ensure_durable=True).graph_rev

    # Prepare, abort, and finalize a colliding submission reusing dep_id with depends_on=(base_id,).
    colliding_prep = h.service.prepare_submission(
        SubmissionRequest(items=(_gpu_item(102, placement=placement, depends_on=(base_id,)),)),
        actor=_CLI_ACTOR,
        updated_at=_ts(3),
    )
    aborted = h.service.abort_submission(
        colliding_prep.operation_id,
        ExpectedRevision(colliding_prep.prepared_rev),
        reason=ReasonRef(namespace="cli", code="collision_abort"),
        actor=_CLI_ACTOR,
        updated_at=_ts(4),
    )
    assert aborted.status == "aborted"
    assert aborted.obligation_id is not None

    fin = h.service.finalize_submission_step(
        FinalizeSubmissionStepRequest(
            operation_id=colliding_prep.operation_id,
            obligation_id=aborted.obligation_id,
            updated_at=_ts(5),
        ),
        budget=_budget(),
        actor=_CLI_ACTOR,
    )
    assert fin.status == "completed"
    assert fin.retirement_proof is not None and fin.retirement_proof["cleaned_draft_tasks"] == 0

    # Legitimate existing Task AND its dependency edge remain 100% untouched.
    dep_after = h.tasks.read_task(dep_id, ensure_durable=True)
    assert dep_after == orig_dep_task
    assert h.dep_graph.has_live_dependents(base_id) is True
    assert h.dep_graph.list_dependents(base_id) == (dep_id,)
    assert h.dep_graph.read_dependency_graph(ensure_durable=True).graph_rev == graph_rev_before


def test_standalone_abort_unconditionally_enqueues_finalize(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    placement = TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE_A,))

    # Case A: No draft visible yet at abort time (simulates in-flight race).
    prep_no_draft = h.service.prepare_submission(
        SubmissionRequest(items=(_gpu_item(110, placement=placement),)),
        actor=_CLI_ACTOR,
        updated_at=_ts(1),
    )
    assert h.tasks.read_task(_tid(110)) is None
    aborted_a = h.service.abort_submission(
        prep_no_draft.operation_id,
        ExpectedRevision(prep_no_draft.prepared_rev),
        reason=ReasonRef(namespace="cli", code="abort_no_draft"),
        actor=_CLI_ACTOR,
        updated_at=_ts(2),
    )
    assert aborted_a.status == "aborted"
    assert aborted_a.obligation_id is not None
    assert h.obligations.has_active_obligation("submission_finalize", prep_no_draft.operation_id.value) is True
    fin_a = h.service.finalize_submission_step(
        FinalizeSubmissionStepRequest(
            operation_id=prep_no_draft.operation_id,
            obligation_id=aborted_a.obligation_id,
            updated_at=_ts(3),
        ),
        budget=_budget(),
        actor=_CLI_ACTOR,
    )
    assert fin_a.status == "completed"

    # Case B: Standalone submission with page_count > 4 and draft tasks present on disk.
    big_items = tuple(_gpu_item(200 + i, placement=placement, env={"PAD": "p" * 1700}) for i in range(42))
    prep_big = h.service.prepare_submission(
        SubmissionRequest(items=big_items),
        actor=_CLI_ACTOR,
        updated_at=_ts(4),
    )
    assert prep_big.manifest.page_count > 4

    with pytest.raises(RuntimeError, match="failpoint:before_manifest_commit"):
        h.service.continue_submission(
            prep_big.operation_id,
            ExpectedRevision(prep_big.prepared_rev),
            actor=_CLI_ACTOR,
            updated_at=_ts(5),
            failpoint=lambda name: _raise_bp(name) if name == "before_manifest_commit" else None,
        )
    assert h.tasks.read_task(_tid(200)) is not None

    aborted_b = h.service.abort_submission(
        prep_big.operation_id,
        ExpectedRevision(prep_big.prepared_rev),
        reason=ReasonRef(namespace="cli", code="abort_multipage"),
        actor=_CLI_ACTOR,
        updated_at=_ts(6),
    )
    assert aborted_b.status == "aborted"
    assert aborted_b.obligation_id is not None
    assert h.obligations.has_active_obligation("submission_finalize", prep_big.operation_id.value) is True

    fin_b = h.service.finalize_submission_step(
        FinalizeSubmissionStepRequest(
            operation_id=prep_big.operation_id,
            obligation_id=aborted_b.obligation_id,
            updated_at=_ts(7),
        ),
        budget=_budget(items_limit=64, operations_limit=256),
        actor=_CLI_ACTOR,
    )
    assert fin_b.status == "completed"
    assert fin_b.retirement_proof is not None and fin_b.retirement_proof["cleaned_draft_tasks"] == 42
    assert h.tasks.read_task(_tid(200)) is None
    assert h.tasks.read_task(_tid(241)) is None


def test_prepare_submission_holds_project_config_lock_through_publication(tmp_path: Path) -> None:
    """R3 P1 #3: prepare_submission retains PROJECT_CONFIG(69, SH) through page/manifest/idempotency writes."""
    import threading

    from qqtools.plugins.qexp.kernel import FailClosedError
    from qqtools.plugins.qexp.project.config import MountQualificationRecord, ProjectConfigStore

    h = _Harness(tmp_path / "class-a-lock", require_class_a=True)
    canon_root = os.path.realpath(h.root)
    cert_ok = MountQualificationRecord(
        qualified=True,
        qualification_mode="two_endpoint",
        class_a_qualified=True,
        canonical_shared_root=canon_root,
        qualified_at="2026-12-21T12:00:00Z",
        endpoints=("gpu-01", "gpu-02"),
        report_digest=Digest("1" * 64),
        checks={
            "atomic_link_excl": True,
            "class_a_exclusive_isolation": True,
            "flock_cross_endpoint_mutex": True,
            "flock_handoff_visibility": True,
            "fsync_durability_path": True,
        },
    )
    h.config.write_mount_qualification(cert_ok)

    def _item(tid: TaskId) -> SubmissionItemInput:
        return SubmissionItemInput(
            task_id=tid,
            name=f"task-{tid.value[-6:]}",
            command=("python3", "-c", "print(1)"),
            working_directory="/tmp",
            placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE_A,)),
        )

    in_publish = threading.Event()
    release_publish = threading.Event()
    writer_acquired = threading.Event()
    writer_errors: list[BaseException] = []

    orig_prepare_pages = h.pages.prepare_pages_and_manifest

    def _wrapped_prepare_pages(*args: Any, **kwargs: Any) -> Any:
        held_ranks = {key.rank for key, _mode in h.locks.held_locks()}
        assert SHARED_LOCK_RANKS["PROJECT_CONFIG"] in held_ranks
        in_publish.set()
        assert release_publish.wait(timeout=5.0)
        return orig_prepare_pages(*args, **kwargs)

    orig_bind_idem = h.pages.bind_idempotency_key
    idem_held_config: list[bool] = []

    def _wrapped_bind_idem(*args: Any, **kwargs: Any) -> Any:
        held_ranks = {key.rank for key, _mode in h.locks.held_locks()}
        idem_held_config.append(SHARED_LOCK_RANKS["PROJECT_CONFIG"] in held_ranks)
        return orig_bind_idem(*args, **kwargs)

    h.pages.prepare_pages_and_manifest = _wrapped_prepare_pages  # type: ignore[method-assign]
    h.pages.bind_idempotency_key = _wrapped_bind_idem  # type: ignore[method-assign]

    def _replace_cert() -> None:
        try:
            other_cfg = ProjectConfigStore(h.layout, storage=h.storage, locks=ProjectLockManager(h.layout))
            cert_bad = MountQualificationRecord(
                qualified=False,
                qualification_mode="single_host_simulation",
                class_a_qualified=False,
                canonical_shared_root=canon_root,
                qualified_at="2026-12-21T12:00:01Z",
                endpoints=("gpu-01",),
                report_digest=Digest("2" * 64),
                checks={
                    "atomic_link_excl": True,
                    "class_a_exclusive_isolation": True,
                    "flock_cross_endpoint_mutex": True,
                    "flock_handoff_visibility": True,
                    "fsync_durability_path": True,
                },
            )
            other_cfg.write_mount_qualification(cert_bad)
            writer_acquired.set()
        except BaseException as exc:  # pragma: no cover - surfaced below
            writer_errors.append(exc)

    prep_holder: list[Any] = []
    prep_errors: list[BaseException] = []

    def _run_prepare() -> None:
        try:
            prep_holder.append(
                h.service.prepare_submission(
                    SubmissionRequest(
                        items=(_item(_tid(900)),),
                        idempotency_key="class-a-locked-key",
                    ),
                    actor=_CLI_ACTOR,
                    updated_at=_ts(2),
                )
            )
        except BaseException as exc:  # pragma: no cover - surfaced below
            prep_errors.append(exc)

    t_prep = threading.Thread(target=_run_prepare)
    t_prep.start()
    assert in_publish.wait(timeout=2.0), f"prepare_submission did not reach publish; errors={prep_errors!r}"

    t_writer = threading.Thread(target=_replace_cert)
    t_writer.start()
    # Concurrent PROJECT_CONFIG(69, EX) writer must block while prepare_submission is publishing!
    assert not writer_acquired.wait(timeout=0.15)
    release_publish.set()

    t_prep.join(timeout=5.0)
    t_writer.join(timeout=5.0)
    assert not prep_errors
    assert not writer_errors
    assert len(prep_holder) == 1
    assert idem_held_config == [True]
    assert writer_acquired.is_set()

    # Subsequent prepare_submission immediately sees the replaced unqualified certificate and fails closed.
    with pytest.raises(FailClosedError) as exc_info:
        h.service.prepare_submission(
            SubmissionRequest(items=(_item(_tid(901)),), idempotency_key="class-a-post-replace"),
            actor=_CLI_ACTOR,
            updated_at=_ts(3),
        )
    assert exc_info.value.code == "mount_unqualified"
    assert h.pages.read_idempotency_binding(compute_idempotency_key_digest("class-a-post-replace")) is None


def test_concurrent_abort_after_pre_mark_before_dep_cas_recovers_cleanly(tmp_path: Path) -> None:
    import threading

    h = _Harness(tmp_path)
    placement = TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE_A,))

    # Seed another owner's legitimate dependency edge that must remain intact.
    owner_base, owner_dep = _tid(1101), _tid(1102)
    owner_prep = h.service.prepare_submission(
        SubmissionRequest(
            items=(
                _gpu_item(1101, placement=placement),
                _gpu_item(1102, placement=placement, depends_on=(owner_base,)),
            )
        ),
        actor=_CLI_ACTOR,
        updated_at=_ts(1),
    )
    owner_res = h.service.continue_submission(
        owner_prep.operation_id,
        ExpectedRevision(owner_prep.prepared_rev),
        actor=_CLI_ACTOR,
        updated_at=_ts(2),
    )
    assert owner_res.status == "committed"
    assert h.dep_graph.list_dependents(owner_base) == (owner_dep,)

    # Prepare a standalone submission with edges (reusing owner_base as prereq to verify edge isolation).
    cand_tid = _tid(1103)
    cand_prep = h.service.prepare_submission(
        SubmissionRequest(items=(_gpu_item(1103, placement=placement, depends_on=(owner_base,)),)),
        actor=_CLI_ACTOR,
        updated_at=_ts(3),
    )

    # Inject a real concurrent abort strictly AFTER pre_mark_check passes and BEFORE dep-graph CAS publishes.
    # Use a fresh ProjectLockManager so the concurrent abort doesn't collide with DEP(30, EX) on h.locks.
    orig_publish_cas = h.dep_graph._publish_graph_cas
    injected: dict[str, Any] = {"done": False, "abort_obligation_id": None}
    concurrent_service = submission_mod.SubmissionService(
        h.layout,
        project_id=_PROJECT_ID,
        storage=h.storage,
        locks=ProjectLockManager(h.layout),
        require_class_a_for_multiwriter=False,
    )

    def _abort_with_separate_locks(*args: Any, **kwargs: Any) -> Any:
        if not injected["done"]:
            injected["done"] = True
            abort_errors: list[BaseException] = []

            def _run_abort() -> None:
                try:
                    aborted = concurrent_service.abort_submission(
                        cand_prep.operation_id,
                        ExpectedRevision(cand_prep.prepared_rev),
                        reason=ReasonRef(namespace="cli", code="race_abort_after_pre_mark"),
                        actor=_CLI_ACTOR,
                        updated_at=_ts(4),
                    )
                    assert aborted.status == "aborted"
                    assert aborted.obligation_id is not None
                    injected["abort_obligation_id"] = aborted.obligation_id
                except BaseException as exc:  # pragma: no cover - surfaced below
                    abort_errors.append(exc)

            t_abort = threading.Thread(target=_run_abort)
            t_abort.start()
            t_abort.join(timeout=5.0)
            assert not t_abort.is_alive(), "concurrent abort thread timed out"
            assert not abort_errors, f"concurrent abort failed: {abort_errors!r}"
        return orig_publish_cas(*args, **kwargs)

    h.dep_graph._publish_graph_cas = _abort_with_separate_locks  # type: ignore[method-assign]
    try:
        with pytest.raises(ConflictError) as exc_info:
            h.service.continue_submission(
                cand_prep.operation_id,
                ExpectedRevision(cand_prep.prepared_rev),
                actor=_CLI_ACTOR,
                updated_at=_ts(5),
            )
    finally:
        h.dep_graph._publish_graph_cas = orig_publish_cas  # type: ignore[method-assign]

    assert injected["done"] is True
    assert exc_info.value.code == "submission_aborted"
    # Orphaned edge was written by the in-flight CAS before manifest CAS saw ABORTED.
    assert cand_tid in h.dep_graph.list_dependents(owner_base)

    # Running finalize recovery cleans the draft task and orphaned edge while preserving owner's edge.
    fin = h.service.finalize_submission_step(
        FinalizeSubmissionStepRequest(
            operation_id=cand_prep.operation_id,
            obligation_id=injected["abort_obligation_id"],
            updated_at=_ts(6),
        ),
        budget=_budget(),
        actor=_CLI_ACTOR,
    )
    assert fin.status == "completed"
    assert h.tasks.read_task(cand_tid, ensure_durable=True) is None
    assert h.dep_graph.list_dependents(owner_base) == (owner_dep,)


def test_continue_submission_replans_stale_dep_graph_rev_without_scope_conflict(tmp_path: Path) -> None:
    h = _Harness(tmp_path)
    placement = TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE_A,))
    t_other_a, t_other_b, t_cand_a, t_cand_b = _tid(1201), _tid(1202), _tid(1203), _tid(1204)

    # Seed unrelated tasks to compete on dependency-graph rev.
    seed_prep = h.service.prepare_submission(
        SubmissionRequest(items=(_gpu_item(1201, placement=placement), _gpu_item(1202, placement=placement))),
        actor=_CLI_ACTOR,
        updated_at=_ts(1),
    )
    seed_res = h.service.continue_submission(
        seed_prep.operation_id,
        ExpectedRevision(seed_prep.prepared_rev),
        actor=_CLI_ACTOR,
        updated_at=_ts(2),
    )
    assert seed_res.status == "committed"

    cand_prep = h.service.prepare_submission(
        SubmissionRequest(
            items=(
                _gpu_item(1203, placement=placement),
                _gpu_item(1204, placement=placement, depends_on=(t_cand_a,)),
            )
        ),
        actor=_CLI_ACTOR,
        updated_at=_ts(3),
    )

    from qqtools.plugins.qexp.project.dependency_graph import DependencyEditRequest

    comp_locks = ProjectLockManager(h.layout)
    competitor = DependencyGraphStore(
        h.layout,
        project_id=_PROJECT_ID,
        storage_store=h.storage,
        locks=comp_locks,
        project_tx=ProjectTx(
            h.layout,
            project_id=_PROJECT_ID,
            storage=h.storage,
            locks=comp_locks,
            require_class_a_for_multiwriter=False,
        ),
    )
    orig_read = h.dep_graph.read_dependency_graph
    injected: dict[str, Any] = {"done": False, "after_edit_rev": None}

    def _stale_rev_once(*, ensure_durable: bool = False) -> Any:
        snap = orig_read(ensure_durable=ensure_durable)
        if not ensure_durable and not injected["done"]:
            injected["done"] = True
            competitor.edit_dependencies(
                DependencyEditRequest(task_id=t_other_b, depends_on_task_ids=(t_other_a,)),
                actor=_CLI_ACTOR,
                updated_at=_ts(4),
            )
            injected["after_edit_rev"] = orig_read(ensure_durable=True).graph_rev
        return snap

    h.dep_graph.read_dependency_graph = _stale_rev_once  # type: ignore[method-assign]
    try:
        res = h.service.continue_submission(
            cand_prep.operation_id,
            ExpectedRevision(cand_prep.prepared_rev),
            actor=_CLI_ACTOR,
            updated_at=_ts(5),
        )
    finally:
        h.dep_graph.read_dependency_graph = orig_read  # type: ignore[method-assign]

    assert injected["done"] is True
    assert res.status == "committed"
    assert res.dependency_graph_rev == injected["after_edit_rev"] + 1
    assert h.dep_graph.list_dependents(t_other_a) == (t_other_b,)
    assert h.dep_graph.list_dependents(t_cand_a) == (t_cand_b,)


def test_group_live_progress_authoritative_inheritance_policy_change_and_crash_replay(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.project.group_cell import GroupObservationPolicy
    from qqtools.plugins.qexp.project.store import ProjectStore

    shared_root = tmp_path / "lp_store" / ".qexp"
    store = ProjectStore(shared_root, storage=DurableStore(), require_class_a_for_multiwriter=False)
    store.initialize_project(actor=_CLI_ACTOR, project_id=_PROJECT_ID)
    grp = GroupName("lp-authoritative")
    store.create_group(grp, actor=_CLI_ACTOR)

    # 1) Direct ProjectStore prepare + continue with live_progress=None inherits Group policy (default off -> False).
    prep_off = store.prepare_submission(
        SubmissionRequest(
            items=(
                SubmissionItemInput(command=("echo", "a"), working_directory="/tmp", lane=Lane.GPU, live_progress=None),
                SubmissionItemInput(command=("echo", "b"), working_directory="/tmp", lane=Lane.GPU, live_progress=True),
            ),
            target_group=grp,
            idempotency_key="lp-direct-off",
        ),
        actor=_CLI_ACTOR,
    )
    res_off = store.continue_submission(
        prep_off.operation_id, ExpectedRevision(prep_off.prepared_rev), actor=_CLI_ACTOR
    )
    t_off_0 = store.reader.read_task(res_off.task_ids[0], ensure_durable=True)
    t_off_1 = store.reader.read_task(res_off.task_ids[1], ensure_durable=True)
    assert t_off_0 is not None and t_off_0.live_progress is False
    assert t_off_1 is not None and t_off_1.live_progress is True

    # 2) Policy changed BETWEEN prepare_submission and continue_submission is honored atomically under 40 GROUP lock.
    prep_race = store.prepare_submission(
        SubmissionRequest(
            items=(
                SubmissionItemInput(command=("echo", "c"), working_directory="/tmp", lane=Lane.GPU, live_progress=None),
                SubmissionItemInput(
                    command=("echo", "d"), working_directory="/tmp", lane=Lane.GPU, live_progress=False
                ),
            ),
            target_group=grp,
            idempotency_key="lp-policy-race",
        ),
        actor=_CLI_ACTOR,
    )
    store.update_group_config(
        grp,
        observation_policy=GroupObservationPolicy(live_progress_mode="on", source="configured"),
        actor=_CLI_ACTOR,
    )
    res_race = store.continue_submission(
        prep_race.operation_id, ExpectedRevision(prep_race.prepared_rev), actor=_CLI_ACTOR
    )
    t_race_0 = store.reader.read_task(res_race.task_ids[0], ensure_durable=True)
    t_race_1 = store.reader.read_task(res_race.task_ids[1], ensure_durable=True)
    assert t_race_0 is not None and t_race_0.live_progress is True
    assert t_race_1 is not None and t_race_1.live_progress is False

    # 3) Crash after Group.pending_submission freezes resolved_group_live_progress=True;
    #    flipping Group policy to off before crash replay still yields live_progress=True deterministically.
    prep_crash = store.prepare_submission(
        SubmissionRequest(
            items=(
                SubmissionItemInput(
                    command=("echo", "e1"), working_directory="/tmp", lane=Lane.GPU, live_progress=None
                ),
                SubmissionItemInput(
                    command=("echo", "e2"), working_directory="/tmp", lane=Lane.GPU, live_progress=None
                ),
            ),
            target_group=grp,
            idempotency_key="lp-crash-replay",
        ),
        actor=_CLI_ACTOR,
    )
    with pytest.raises(RuntimeError, match="failpoint:after_group_pending"):
        store._services().submission_service.continue_submission(
            prep_crash.operation_id,
            ExpectedRevision(prep_crash.prepared_rev),
            actor=_CLI_ACTOR,
            failpoint=lambda name: _raise_bp(name) if name == "after_group_pending" else None,
        )
    pending_group = store.reader.read_group(grp, ensure_durable=True)
    assert pending_group is not None and pending_group.pending_submission is not None
    assert pending_group.pending_submission.op_id == prep_crash.operation_id
    assert pending_group.pending_submission.resolved_group_live_progress is True

    # Mutate Group observation_policy to off while pending_submission is in flight.
    store.update_group_config(
        grp,
        observation_policy=GroupObservationPolicy(live_progress_mode="off", source="configured"),
        actor=_CLI_ACTOR,
    )
    # Replay continue_submission: must use frozen pending_submission.resolved_group_live_progress == True.
    res_replay = store.continue_submission(
        prep_crash.operation_id, ExpectedRevision(prep_crash.prepared_rev), actor=_CLI_ACTOR
    )
    assert res_replay.status == "committed"
    for tid in res_replay.task_ids:
        t_rep = store.reader.read_task(tid, ensure_durable=True)
        assert t_rep is not None and t_rep.live_progress is True

    # 4) Subsequent fresh submission now sees the new Group policy (off -> False).
    prep_after = store.prepare_submission(
        SubmissionRequest(
            items=(
                SubmissionItemInput(command=("echo", "f"), working_directory="/tmp", lane=Lane.GPU, live_progress=None),
            ),
            target_group=grp,
            idempotency_key="lp-after-off",
        ),
        actor=_CLI_ACTOR,
    )
    res_after = store.continue_submission(
        prep_after.operation_id, ExpectedRevision(prep_after.prepared_rev), actor=_CLI_ACTOR
    )
    t_after = store.reader.read_task(res_after.task_ids[0], ensure_durable=True)
    assert t_after is not None and t_after.live_progress is False

    # 5) Committed-task finalizer recovery after Group.pending_submission is cleared and Group policy is off
    #    MUST recover the missing Task with live_progress=True from the COMMITTED manifest (A-R2-P1-1).
    import shutil

    assert res_replay.manifest.resolved_group_live_progress is True
    missing_tid = res_replay.task_ids[0]
    shutil.rmtree(store.layout.task_dir(missing_tid))
    assert store.reader.read_task(missing_tid, ensure_durable=True) is None
    fin_res = store._services().submission_service.finalize_submission_step(
        FinalizeSubmissionStepRequest(operation_id=res_replay.operation_id),
        budget=WorkBudget(
            WorkBudgetPolicy(items_limit=64, operations_limit=256, bytes_limit=4_000_000),
            clock_ns=lambda: 0,
        ),
        actor=_CLI_ACTOR,
    )
    assert fin_res.status == "completed"
    recovered = store.reader.read_task(missing_tid, ensure_durable=True)
    assert recovered is not None and recovered.live_progress is True
