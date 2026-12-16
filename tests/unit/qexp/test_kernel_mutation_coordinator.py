"""Unit tests for Wave 1 Card A2 write-ahead MutationCoordinator and ReadyIndex primitives."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.layout import ensure_shared_layout
from qqtools.plugins.qexp.runtime.admission_contexts import LockedMutationContext, WriteHandle
from qqtools.plugins.qexp.runtime.attempt_logs import initialize_empty_log_inventory
from qqtools.plugins.qexp.runtime.dependency_projection import initialize_empty_projection
from qqtools.plugins.qexp.runtime.group_discovery.activation import initialize_empty_group_service
from qqtools.plugins.qexp.runtime.group_namespace import initialize_group_authority
from qqtools.plugins.qexp.runtime.group_working_set import initialize_index
from qqtools.plugins.qexp.runtime.mutation_contracts import (
    PublicationOutcome,
    TaskTransitionKind,
    TruthOutcome,
    should_clear_intent,
)
from qqtools.plugins.qexp.runtime.mutation_coordinator import (
    TRANSITION_POLICIES,
    MutationCoordinator,
    TruthWriteStep,
    allocate_ranks_for_transition,
    get_transition_policy,
)
from qqtools.plugins.qexp.runtime.paths import shared_paths, task_path
from qqtools.plugins.qexp.runtime.project_format import (
    PROJECT_FORMAT_VERSION,
    RANKED_QUEUE_CAPABILITY,
    schema_version_path,
)
from qqtools.plugins.qexp.runtime.rank_authority import initialize_rank_authority, read_rank_authority
from qqtools.plugins.qexp.runtime.ready_v3 import (
    MAX_SUBSETS_PER_OWNER,
    ensure_ready_v3_initialized,
    list_dirty_markers,
    read_ready_v3_state,
    ready_v3_dirty_marker_path,
)
from qqtools.plugins.qexp.runtime.records import TaskRecord, TaskSpec, utc_now
from qqtools.plugins.qexp.runtime.store import AtomicReplaceError, atomic_replace, read_json


class _FencingError(RuntimeError):
    """Test-only fence failure exception."""


class _CountingFence:
    """Injected MutationFenceCapability that can fail on call index or when armed."""

    def __init__(self, *, fail_on_call: int | None = None, armed: bool = False) -> None:
        self.calls: int = 0
        self.fail_on_call = fail_on_call
        self.armed = armed

    def before_write(self) -> None:
        self.calls += 1
        if self.armed:
            raise _FencingError(f"fenced on call {self.calls}")
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise _FencingError(f"fenced on call {self.calls}")


def _init_project(tmp_path: Path, *, project_id: str = "aabbccddeeff0011") -> RootConfig:
    proj = tmp_path.resolve() / "proj"
    shared = proj / ".qexp"
    runtime = tmp_path.resolve() / "runtime"
    cfg = RootConfig(project_root=proj, shared_root=shared, runtime_root=runtime, machine_name="m0")
    ensure_shared_layout(cfg)
    atomic_replace(
        schema_version_path(cfg),
        {
            "schema": {
                "name": "qexp-runtime",
                "version": PROJECT_FORMAT_VERSION,
                "minimum_reader_version": PROJECT_FORMAT_VERSION,
                "created_at": utc_now(),
                "required_capabilities": ["task-events-v2", RANKED_QUEUE_CAPABILITY],
            }
        },
    )
    atomic_replace(
        shared_paths(shared)["project"] / "identity.json",
        {"project": {"project_id": project_id, "shared_root": str(shared)}},
    )
    initialize_empty_log_inventory(shared, project_id)
    initialize_empty_projection(cfg)
    initialize_group_authority(shared, project_id)
    initialize_empty_group_service(cfg)
    initialize_index(shared)
    initialize_rank_authority(cfg)
    ensure_ready_v3_initialized(cfg)
    return cfg


def _make_task(
    task_id: str,
    *,
    rank: int,
    machines: list[str] | None = None,
    ready_generation: int = 1,
    state: str = "queued",
) -> TaskRecord:
    subset = machines if machines is not None else ["m0", "m1"]
    spec = TaskSpec(command=["echo", task_id], working_directory="/tmp", requested_gpus=1, lane="gpu")
    task = TaskRecord.new_ranked(
        task_id=task_id,
        machine="m0",
        spec=spec,
        queue_rank=rank,
        placement_mode="machines",
        placement_machines=list(subset),
    )
    task.ready_generation = ready_generation
    task.state["projection"] = state
    return task


def _save_task(cfg: RootConfig, task: TaskRecord) -> None:
    atomic_replace(task_path(cfg.shared_root, task.task_id), task.to_dict())


# ---------------------------------------------------------------------------
# 1. Policy coverage across all 6 TaskTransitionKinds
# ---------------------------------------------------------------------------


def test_all_six_transition_policies_are_explicit_and_immutable() -> None:
    assert set(TRANSITION_POLICIES) == set(TaskTransitionKind)
    for kind in TaskTransitionKind:
        policy = get_transition_policy(kind)
        assert policy.kind is kind

    prelaunch = get_transition_policy(TaskTransitionKind.PRELAUNCH_REQUEUE)
    assert prelaunch.allow_subset_cap_overflow is True
    assert prelaunch.allow_degraded_index is True
    assert prelaunch.bumps_ready_generation is True

    for other in (
        TaskTransitionKind.ORDINARY_QUEUE_CONTROL,
        TaskTransitionKind.SUBMISSION,
        TaskTransitionKind.CLAIM,
        TaskTransitionKind.QUEUED_CANCELLATION,
        TaskTransitionKind.ATTEMPT_TERMINAL,
    ):
        assert get_transition_policy(other).allow_subset_cap_overflow is False

    assert get_transition_policy(TaskTransitionKind.SUBMISSION).uses_operation_commit_point is True
    assert get_transition_policy(TaskTransitionKind.SUBMISSION).allocates_rank is True
    assert get_transition_policy(TaskTransitionKind.CLAIM).retires_index_only is True
    assert get_transition_policy(TaskTransitionKind.QUEUED_CANCELLATION).retires_index_only is True
    assert get_transition_policy(TaskTransitionKind.ATTEMPT_TERMINAL).retires_index_only is True


# ---------------------------------------------------------------------------
# 2. CW-27 per-write fence loss: before first write vs after partial write
# ---------------------------------------------------------------------------


def test_fence_abort_before_first_truth_write_is_definitely_not_committed(tmp_path: Path) -> None:
    cfg = _init_project(tmp_path)
    coord = MutationCoordinator(cfg)
    task = _make_task("task-before-first", rank=1)

    fence = _CountingFence()
    handle = WriteHandle(config=cfg, fence=fence)
    locked_ctx = LockedMutationContext(config=cfg, lock_scope=("task:task-before-first",), fence=fence)

    plan = coord.plan_transition(
        handle,
        TaskTransitionKind.ORDINARY_QUEUE_CONTROL,
        current_tasks=[task],
        op_id="op-fence-before-first",
    )
    prepared = coord.prepare_locked(locked_ctx, plan, planned_after_tasks=[task])
    fence.armed = True

    executed: list[str] = []
    truth = coord.commit_truth(
        locked_ctx,
        prepared,
        write_steps=[TruthWriteStep("save_task", lambda: (executed.append("save_task"), _save_task(cfg, task)))],
    )
    pub = coord.publish_locked(locked_ctx, prepared, truth)
    fence.armed = False
    cleared, clear_err = coord.clear_intent(locked_ctx, prepared.op_id, truth.outcome, pub.outcome)

    assert truth.outcome is TruthOutcome.DEFINITELY_NOT_COMMITTED
    assert pub.outcome is PublicationOutcome.NOT_PUBLISHED
    assert cleared is True
    assert clear_err is None
    assert executed == []
    assert not task_path(cfg.shared_root, task.task_id).exists()
    assert list_dirty_markers(cfg) == []


def test_fence_abort_after_partial_truth_write_stops_immediately_and_retains_marker(tmp_path: Path) -> None:
    cfg = _init_project(tmp_path)
    coord = MutationCoordinator(cfg)
    task = _make_task("task-partial-write", rank=1)

    fence = _CountingFence()
    handle = WriteHandle(config=cfg, fence=fence)
    locked_ctx = LockedMutationContext(config=cfg, lock_scope=("task:task-partial-write",), fence=fence)

    executed: list[str] = []

    def _step1() -> None:
        executed.append("step1")
        _save_task(cfg, task)
        fence.armed = True

    result = coord.execute_transition(
        handle,
        locked_ctx,
        TaskTransitionKind.ATTEMPT_TERMINAL,
        current_tasks=[task],
        op_id="op-fence-partial",
        write_steps=[
            TruthWriteStep("write_attempt_result", _step1),
            TruthWriteStep("write_claim_archive", lambda: executed.append("step2")),
            TruthWriteStep("write_task_terminal", lambda: executed.append("step3")),
        ],
    )

    assert result.truth_outcome is TruthOutcome.OUTCOME_UNKNOWN
    assert result.publication_outcome is PublicationOutcome.UNKNOWN
    assert result.marker_cleared is False
    assert executed == ["step1"]
    assert result.truth_result is not None
    assert result.truth_result.writes_attempted == 1
    assert result.truth_result.writes_completed == 1
    assert ready_v3_dirty_marker_path(cfg.shared_root, "op-fence-partial").exists()


def test_preexisting_committing_evidence_never_classified_definitely_not_committed(tmp_path: Path) -> None:
    cfg = _init_project(tmp_path)
    coord = MutationCoordinator(cfg)
    task = _make_task("task-replay-sub", rank=1)

    fence = _CountingFence()
    handle = WriteHandle(config=cfg, fence=fence)
    locked_ctx = LockedMutationContext(config=cfg, lock_scope=("submission:sub-1",), fence=fence)

    plan = coord.plan_transition(
        handle,
        TaskTransitionKind.SUBMISSION,
        current_tasks=[task],
        op_id="op-replay-committing",
        submission_op_id="sub-1",
    )
    prepared = coord.prepare_locked(locked_ctx, plan, planned_after_tasks=[task])
    fence.armed = True

    truth = coord.commit_truth(
        locked_ctx,
        prepared,
        has_preexisting_committing_evidence=True,
        write_steps=[TruthWriteStep("write_task", lambda: _save_task(cfg, task))],
    )
    pub = coord.publish_locked(locked_ctx, prepared, truth)
    cleared, _ = coord.clear_intent(locked_ctx, prepared.op_id, truth.outcome, pub.outcome)

    assert truth.outcome is TruthOutcome.OUTCOME_UNKNOWN
    assert pub.outcome is PublicationOutcome.UNKNOWN
    assert cleared is False
    assert ready_v3_dirty_marker_path(cfg.shared_root, "op-replay-committing").exists()


def test_atomic_replace_error_classification_in_commit_truth(tmp_path: Path) -> None:
    cfg = _init_project(tmp_path)
    coord = MutationCoordinator(cfg)
    task = _make_task("task-atomic-err", rank=1)
    handle = WriteHandle(config=cfg)
    locked_ctx = LockedMutationContext(config=cfg, lock_scope=("task:task-atomic-err",))

    def _raise_pre_replace() -> None:
        raise AtomicReplaceError("pre_replace", OSError("disk full"))

    def _raise_replace_unknown() -> None:
        raise AtomicReplaceError("replace_unknown", OSError("io error"))

    res_pre = coord.execute_transition(
        handle,
        locked_ctx,
        TaskTransitionKind.ORDINARY_QUEUE_CONTROL,
        current_tasks=[task],
        op_id="op-pre-replace",
        write_steps=[TruthWriteStep("save", _raise_pre_replace)],
    )
    assert res_pre.truth_outcome is TruthOutcome.DEFINITELY_NOT_COMMITTED
    assert res_pre.publication_outcome is PublicationOutcome.NOT_PUBLISHED
    assert res_pre.marker_cleared is True

    res_unk = coord.execute_transition(
        handle,
        locked_ctx,
        TaskTransitionKind.ORDINARY_QUEUE_CONTROL,
        current_tasks=[task],
        op_id="op-replace-unknown",
        write_steps=[TruthWriteStep("save", _raise_replace_unknown)],
    )
    assert res_unk.truth_outcome is TruthOutcome.OUTCOME_UNKNOWN
    assert res_unk.publication_outcome is PublicationOutcome.UNKNOWN
    assert res_unk.marker_cleared is False
    assert ready_v3_dirty_marker_path(cfg.shared_root, "op-replace-unknown").exists()


# ---------------------------------------------------------------------------
# 3. All 4 (TruthOutcome, PublicationOutcome) cells & clear_intent fence safety
# ---------------------------------------------------------------------------


def test_four_outcome_cells_marker_cleanup_semantics(tmp_path: Path) -> None:
    cfg = _init_project(tmp_path)
    coord = MutationCoordinator(cfg)
    handle = WriteHandle(config=cfg)

    # Cell 1: (COMMITTED, PUBLISHED) -> CLEAR
    t1 = _make_task("task-cell-1", rank=1)
    ctx1 = LockedMutationContext(config=cfg, lock_scope=("task:task-cell-1",))
    res1 = coord.execute_transition(
        handle,
        ctx1,
        TaskTransitionKind.ORDINARY_QUEUE_CONTROL,
        current_tasks=[t1],
        op_id="op-cell-1",
        write_steps=[TruthWriteStep("save", lambda: _save_task(cfg, t1))],
    )
    assert (res1.truth_outcome, res1.publication_outcome) == (TruthOutcome.COMMITTED, PublicationOutcome.PUBLISHED)
    assert res1.marker_cleared is True
    assert not ready_v3_dirty_marker_path(cfg.shared_root, "op-cell-1").exists()

    # Cell 2: (DEFINITELY_NOT_COMMITTED, NOT_PUBLISHED) -> CLEAR
    assert should_clear_intent(TruthOutcome.DEFINITELY_NOT_COMMITTED, PublicationOutcome.NOT_PUBLISHED) is True

    # Cell 3: (COMMITTED, UNPUBLISHED) via fence abort at publish_locked entry -> RETAIN
    t3 = _make_task("task-cell-3", rank=2)
    fence3 = _CountingFence()
    ctx3 = LockedMutationContext(config=cfg, lock_scope=("task:task-cell-3",), fence=fence3)
    plan3 = coord.plan_transition(
        WriteHandle(config=cfg, fence=fence3),
        TaskTransitionKind.ORDINARY_QUEUE_CONTROL,
        current_tasks=[t3],
        op_id="op-cell-3",
    )
    prep3 = coord.prepare_locked(ctx3, plan3, planned_after_tasks=[t3])
    truth3 = coord.commit_truth(ctx3, prep3, write_steps=[TruthWriteStep("save", lambda: _save_task(cfg, t3))])
    fence3.armed = True
    pub3 = coord.publish_locked(ctx3, prep3, truth3)
    cleared3, _ = coord.clear_intent(ctx3, prep3.op_id, truth3.outcome, pub3.outcome)
    assert (truth3.outcome, pub3.outcome) == (TruthOutcome.COMMITTED, PublicationOutcome.UNPUBLISHED)
    assert cleared3 is False
    assert ready_v3_dirty_marker_path(cfg.shared_root, "op-cell-3").exists()

    # Cell 4: (COMMITTED, UNKNOWN) via fence abort mid-publish -> RETAIN
    t4 = _make_task("task-cell-4", rank=3)
    fence4 = _CountingFence()
    ctx4 = LockedMutationContext(config=cfg, lock_scope=("task:task-cell-4",), fence=fence4)
    plan4 = coord.plan_transition(
        WriteHandle(config=cfg, fence=fence4),
        TaskTransitionKind.ORDINARY_QUEUE_CONTROL,
        current_tasks=[t4],
        op_id="op-cell-4",
    )
    prep4 = coord.prepare_locked(ctx4, plan4, planned_after_tasks=[t4])
    truth4 = coord.commit_truth(ctx4, prep4, write_steps=[TruthWriteStep("save", lambda: _save_task(cfg, t4))])
    # Fail after publish_locked entry check (inside _apply_mutations_under_leaf_locks)
    fence4.fail_on_call = fence4.calls + 3
    pub4 = coord.publish_locked(ctx4, prep4, truth4)
    cleared4, _ = coord.clear_intent(ctx4, prep4.op_id, truth4.outcome, pub4.outcome)
    assert truth4.outcome is TruthOutcome.COMMITTED
    assert pub4.outcome is PublicationOutcome.UNKNOWN
    assert cleared4 is False
    assert ready_v3_dirty_marker_path(cfg.shared_root, "op-cell-4").exists()


def test_clear_intent_fence_abort_retains_marker(tmp_path: Path) -> None:
    cfg = _init_project(tmp_path)
    coord = MutationCoordinator(cfg)
    t1 = _make_task("task-clear-fence", rank=1)
    handle = WriteHandle(config=cfg)
    ctx_ok = LockedMutationContext(config=cfg, lock_scope=("task:task-clear-fence",))
    plan = coord.plan_transition(handle, TaskTransitionKind.ORDINARY_QUEUE_CONTROL, current_tasks=[t1], op_id="op-cf")
    prepared = coord.prepare_locked(ctx_ok, plan, planned_after_tasks=[t1])
    truth = coord.commit_truth(ctx_ok, prepared, write_steps=[TruthWriteStep("save", lambda: _save_task(cfg, t1))])
    pub = coord.publish_locked(ctx_ok, prepared, truth)
    assert pub.outcome is PublicationOutcome.PUBLISHED

    fence_fail = _CountingFence(fail_on_call=1)
    ctx_fenced = LockedMutationContext(config=cfg, lock_scope=("task:task-clear-fence",), fence=fence_fail)
    cleared, err = coord.clear_intent(ctx_fenced, "op-cf", truth.outcome, pub.outcome)
    assert cleared is False
    assert isinstance(err, _FencingError)
    assert ready_v3_dirty_marker_path(cfg.shared_root, "op-cf").exists()


# ---------------------------------------------------------------------------
# 4. PrelaunchRequeue subset-cap bypass & degraded state + rank allocation
# ---------------------------------------------------------------------------


def test_prelaunch_requeue_bypasses_subset_cap_and_marks_degraded(tmp_path: Path) -> None:
    cfg = _init_project(tmp_path)
    coord = MutationCoordinator(cfg)
    handle = WriteHandle(config=cfg)
    locked_ctx = LockedMutationContext(config=cfg, lock_scope=("standalone",))

    # Fill owner 'standalone' up to MAX_SUBSETS_PER_OWNER (64) distinct subsets.
    for i in range(MAX_SUBSETS_PER_OWNER):
        tid = f"seed-{i:02d}"
        task = _make_task(tid, rank=i + 1, machines=["m0", f"w{i:03d}"])
        res = coord.execute_transition(
            handle,
            locked_ctx,
            TaskTransitionKind.ORDINARY_QUEUE_CONTROL,
            current_tasks=[task],
            op_id=f"op-seed-{i:02d}",
            write_steps=[TruthWriteStep("save", lambda t=task: _save_task(cfg, t))],
        )
        assert res.marker_cleared is True

    assert read_ready_v3_state(cfg)["state"] == "active"

    # Ordinary queue control creating a 65th subset MUST fail in prepare_locked before any truth write.
    extra_ordinary = _make_task("extra-ordinary", rank=999, machines=["m0", "w999"])
    truth_called = False
    with pytest.raises(RuntimeError, match="subset cap"):
        coord.execute_transition(
            handle,
            locked_ctx,
            TaskTransitionKind.ORDINARY_QUEUE_CONTROL,
            current_tasks=[extra_ordinary],
            op_id="op-extra-ordinary",
            write_steps=[
                TruthWriteStep("save", lambda: (_save_task(cfg, extra_ordinary), globals().__setitem__("_x", 1))),
            ],
        )
    assert not truth_called
    assert not task_path(cfg.shared_root, "extra-ordinary").exists()
    assert list_dirty_markers(cfg) == []

    # PrelaunchRequeue creating a 65th subset MUST succeed and mark ready_v3 degraded.
    requeued = _make_task("requeued-65", rank=1000, machines=["m0", "w650"], ready_generation=2)
    res_requeue = coord.execute_transition(
        handle,
        locked_ctx,
        TaskTransitionKind.PRELAUNCH_REQUEUE,
        current_tasks=[requeued],
        op_id="op-prelaunch-65",
        write_steps=[TruthWriteStep("save", lambda: _save_task(cfg, requeued))],
    )
    assert res_requeue.truth_outcome is TruthOutcome.COMMITTED
    assert res_requeue.publication_outcome is PublicationOutcome.PUBLISHED
    assert res_requeue.marker_cleared is True
    state_doc = read_ready_v3_state(cfg)
    assert state_doc is not None
    assert state_doc["state"] == "degraded"
    assert "subset_cap_exceeded:standalone" in str(state_doc.get("degraded_reason"))

    # A second PrelaunchRequeue while already degraded MUST also succeed.
    requeued2 = _make_task("requeued-66", rank=1001, machines=["m0", "w660"], ready_generation=2)
    res_requeue2 = coord.execute_transition(
        handle,
        locked_ctx,
        TaskTransitionKind.PRELAUNCH_REQUEUE,
        current_tasks=[requeued2],
        op_id="op-prelaunch-66",
        write_steps=[TruthWriteStep("save", lambda: _save_task(cfg, requeued2))],
    )
    assert res_requeue2.marker_cleared is True
    assert read_ready_v3_state(cfg)["state"] == "degraded"


def test_allocate_ranks_for_transition_uses_rank_authority_lock_and_fence(tmp_path: Path) -> None:
    cfg = _init_project(tmp_path)
    coord = MutationCoordinator(cfg)
    fence = _CountingFence()
    handle = WriteHandle(config=cfg, fence=fence)
    locked_ctx = LockedMutationContext(config=cfg, lock_scope=("submission:sub-rank",), fence=fence)

    def _commit(session):
        ranks = allocate_ranks_for_transition(locked_ctx, count=2, direction="back", session=session)
        tasks = [
            _make_task("rank-t1", rank=ranks[0]),
            _make_task("rank-t2", rank=ranks[1]),
        ]
        for t in tasks:
            session.perform_write(f"save_{t.task_id}", lambda t=t: _save_task(cfg, t))
        return tasks

    t_placeholders = [_make_task("rank-t1", rank=1), _make_task("rank-t2", rank=2)]
    plan = coord.plan_transition(handle, TaskTransitionKind.SUBMISSION, current_tasks=t_placeholders, op_id="op-rank")
    prepared = coord.prepare_locked(locked_ctx, plan)
    truth = coord.commit_truth(locked_ctx, prepared, commit_fn=_commit)
    assert truth.outcome is TruthOutcome.COMMITTED
    assert truth.writes_completed == 3
    pub = coord.publish_locked(
        locked_ctx,
        prepared,
        TruthCommitResultProxy(truth).result_with_tasks(truth.value),
    )
    assert pub.outcome is PublicationOutcome.PUBLISHED
    cleared, _ = coord.clear_intent(locked_ctx, prepared.op_id, truth.outcome, pub.outcome)
    assert cleared is True
    ra = read_rank_authority(cfg)
    assert ra["max_rank"] == 2
    assert fence.calls >= 6


class TruthCommitResultProxy:
    def __init__(self, res):
        self._res = res

    def result_with_tasks(self, tasks):
        return replace(self._res, after_tasks=tuple(tasks))


def test_queue_control_finally_clears_marker_on_definitely_not_committed_without_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qqtools.plugins.qexp.runtime import task_queue_controls
    from qqtools.plugins.qexp.runtime.ready_v3 import has_dirty_markers

    cfg = _init_project(tmp_path)
    before = _make_task("task-qc-fail", rank=1)
    _save_task(cfg, before)
    after = _make_task("task-qc-fail", rank=2)

    def _fail_save(_cfg, _task):
        raise AtomicReplaceError("pre_replace", OSError("disk full"))

    monkeypatch.setattr(task_queue_controls, "save_task", _fail_save)

    with pytest.raises(AtomicReplaceError):
        task_queue_controls._execute_queue_control_transition(cfg, before, after)

    assert has_dirty_markers(cfg) is False


def test_queue_control_finally_retains_marker_on_base_exception_in_commit_truth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qqtools.plugins.qexp.runtime import task_queue_controls
    from qqtools.plugins.qexp.runtime.ready_v3 import has_dirty_markers

    cfg = _init_project(tmp_path)
    before = _make_task("task-qc-interrupt", rank=1)
    _save_task(cfg, before)
    after = _make_task("task-qc-interrupt", rank=2)

    def _interrupt_save(_cfg, _task):
        raise KeyboardInterrupt("simulated interrupt during commit_truth")

    monkeypatch.setattr(task_queue_controls, "save_task", _interrupt_save)

    with pytest.raises(KeyboardInterrupt, match="simulated interrupt"):
        task_queue_controls._execute_queue_control_transition(cfg, before, after)

    assert has_dirty_markers(cfg) is True


def test_unreadable_task_preserves_marker_and_original_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from qqtools.plugins.qexp.runtime import task_queue_controls, tasks
    from qqtools.plugins.qexp.runtime.ready_v3.store import list_dirty_markers, write_dirty_marker

    cfg = _init_project(tmp_path)
    before = _make_task("task-qc-read", rank=1)
    _save_task(cfg, before)
    after = _make_task(before.task_id, rank=2)
    error = AtomicReplaceError("pre_replace", OSError("disk full"))

    def fail_save(*args):
        raise error

    def fail_read(*args):
        raise OSError("unreadable")

    unrelated = write_dirty_marker(
        cfg, task_ids=["other"], old_bucket_keys=[], new_bucket_keys=[], expected_ready_gen={}
    )
    monkeypatch.setattr(task_queue_controls, "save_task", fail_save)
    monkeypatch.setattr(tasks, "load_task", fail_read)
    with pytest.raises(AtomicReplaceError) as caught:
        task_queue_controls._execute_queue_control_transition(cfg, before, after)
    assert caught.value is error
    markers = list_dirty_markers(cfg)
    assert len(markers) == 2
    assert unrelated in {p.stem for p in markers}


@pytest.mark.parametrize("fault", ["factory", "entry", "exit", "publish_raise", "publish_return", "clear"])
def test_queue_cleanup_follows_journal_and_preserves_primary_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    from contextlib import contextmanager

    from qqtools.plugins.qexp.runtime import task_queue_controls
    from qqtools.plugins.qexp.runtime.mutation_coordinator import PublicationResult

    cfg = _init_project(tmp_path)
    before = _make_task("task-journal", rank=1)
    _save_task(cfg, before)
    after = _make_task(before.task_id, rank=2)
    events = []
    primary = OSError(fault)
    cleanup = OSError("clear")

    @contextmanager
    def journal():
        if fault == "entry":
            raise primary
        try:
            yield
        except BaseException:
            events.append("unresolved")
            raise
        if fault == "exit":
            raise primary
        events.append("resolved")

    def factory(prepared):
        if fault == "factory":
            raise primary
        return journal()

    def publish(self, locked_ctx, prepared, truth):
        events.append("publish")
        if fault == "publish_raise":
            raise primary
        if fault == "publish_return":
            return PublicationResult(PublicationOutcome.UNKNOWN, error=primary)
        return PublicationResult(PublicationOutcome.PUBLISHED)

    def clear(self, locked_ctx, op_id, truth, publication):
        events.append((truth, publication))
        return False, cleanup

    monkeypatch.setattr(MutationCoordinator, "publish_locked", publish)
    monkeypatch.setattr(MutationCoordinator, "clear_intent", clear)
    with pytest.raises(OSError) as caught:
        task_queue_controls._execute_queue_control_transition(cfg, before, after, context_factory=factory)
    assert caught.value is (cleanup if fault == "clear" else primary)
    if fault in {"factory", "entry"}:
        assert events == [(TruthOutcome.DEFINITELY_NOT_COMMITTED, PublicationOutcome.NOT_PUBLISHED)]
    elif fault.startswith("publish"):
        assert events == ["publish", "unresolved", (TruthOutcome.COMMITTED, PublicationOutcome.UNKNOWN)]
    else:
        assert events == [
            "publish",
            *(["resolved"] if fault == "clear" else []),
            (TruthOutcome.COMMITTED, PublicationOutcome.PUBLISHED),
        ]
