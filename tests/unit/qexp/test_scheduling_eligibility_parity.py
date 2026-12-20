"""Additive parity characterization tests for scheduling eligibility and lazy I/O budgets."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.domain.policies import (
    group_worker_admits,
    task_local_scheduling_block,
    validate_candidate_group_worker,
)
from qqtools.plugins.qexp.layout import ensure_shared_layout
from qqtools.plugins.qexp.queue_providers.ranked_v1.provider import (
    RankedV1QueueProvider,
    _load_group_cached,
    _read_ranked_entry,
    _submission_committed_bounded,
    probe_ranked_quiescence_raw,
    validate_ranked_candidate_evidence_locked,
)
from qqtools.plugins.qexp.runtime.admission_contexts import LockedMutationContext, ProjectReadContext
from qqtools.plugins.qexp.runtime.gather import GatherSlotRecord
from qqtools.plugins.qexp.runtime.group_namespace import initialize_group_authority
from qqtools.plugins.qexp.runtime.group_working_set import initialize_index as initialize_group_index
from qqtools.plugins.qexp.runtime.operation_store import active_operation_path
from qqtools.plugins.qexp.runtime.paths import group_path, shared_paths, submission_path, task_path
from qqtools.plugins.qexp.runtime.project_format import (
    PROJECT_FORMAT_VERSION,
    RANKED_QUEUE_CAPABILITY,
    schema_version_path,
)
from qqtools.plugins.qexp.runtime.queue_contracts import BudgetExhausted, Candidate, MachineView, SelectionContext
from qqtools.plugins.qexp.runtime.rank_authority import initialize_rank_authority
from qqtools.plugins.qexp.runtime.ready_v3 import (
    BucketEntry,
    apply_task_ready_v3_update,
    bucket_address_for_task,
    ensure_ready_v3_initialized,
)
from qqtools.plugins.qexp.runtime.records import TaskRecord, TaskSpec, new_group, new_worker_member, utc_now
from qqtools.plugins.qexp.runtime.scheduling_mutations import set_gather_overlay
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.work_budget import SliceBudget, WorkBudgetPolicy
from qqtools.plugins.qexp.scheduling.project_io_transitions import is_task_claim_eligible
from qqtools.plugins.qexp.task_scheduling_readiness import TaskSchedulingObserver


def _make_ranked_project(tmp_path: Path, machine: str = "g1") -> RootConfig:
    project_root = tmp_path / "proj"
    shared_root = project_root / ".qexp"
    runtime_root = tmp_path / "runtime"
    shared_root.mkdir(parents=True, exist_ok=True)
    runtime_root.mkdir(parents=True, exist_ok=True)
    cfg = RootConfig(
        project_root=project_root, shared_root=shared_root, runtime_root=runtime_root, machine_name=machine
    )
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
        shared_paths(shared_root)["project"] / "identity.json",
        {"project": {"project_id": "0123456789abcdef", "shared_root": str(shared_root)}},
    )
    initialize_group_authority(shared_root, "0123456789abcdef")
    initialize_group_index(shared_root)
    initialize_rank_authority(cfg, min_rank=0, max_rank=0, revision=0)
    ensure_ready_v3_initialized(cfg)
    return cfg


def _write_submission(cfg: RootConfig, op_id: str, task_ids: list[str], *, state: str = "committed") -> None:
    atomic_replace(
        submission_path(cfg.shared_root, op_id),
        {"submission": {"operation_id": op_id, "state": state, "resolved_context": {"task_ids": task_ids}}},
    )


def _write_group(
    cfg: RootConfig,
    name: str,
    workers: dict[str, tuple[str, int | None]],
    *,
    dispatch_state: str = "active",
    worker_state: str = "active",
    revision: int = 1,
    dispatch_epoch: int = 1,
    worker_set_epoch: int = 1,
    worker_state_epoch: int = 0,
    cancellation_barriers: list[dict] | None = None,
) -> dict:
    group = new_group(name, cfg.machine_name)
    group["meta"]["revision"] = revision
    group["group"]["dispatch_state"] = dispatch_state
    group["group"]["dispatch_epoch"] = dispatch_epoch
    group["group"]["worker_set_epoch"] = worker_set_epoch
    if cancellation_barriers is not None:
        group["group"]["cancellation_barriers"] = cancellation_barriers
    group["group"]["worker_set"] = {
        m: {
            **new_worker_member(scheduling_role=role, gpu_limit_gpus=limit),
            "state": worker_state,
            "state_epoch": worker_state_epoch,
        }
        for m, (role, limit) in workers.items()
    }
    atomic_replace(group_path(cfg.shared_root, name), group)
    return group


def _write_task(
    cfg: RootConfig,
    task_id: str,
    workdir: Path,
    *,
    rank: int = 1,
    gpus: int = 1,
    group_name: str | None = None,
    placement_mode: str | None = None,
    placement_machines: list[str] | None = None,
    depends_on: list[str] | None = None,
    paused: bool = False,
    gather: dict | None = None,
    phase: str = "queued",
    operation_id: str | None = "default",
    submission_state: str = "committed",
    index_in_ready_v3: bool = True,
) -> TaskRecord:
    spec = TaskSpec(command=["echo", task_id], working_directory=str(workdir), requested_gpus=gpus, lane="gpu")
    op_id = f"sub_{task_id}" if operation_id == "default" else operation_id
    if op_id is not None and submission_state != "missing":
        _write_submission(cfg, op_id, [task_id], state=submission_state)
    task = TaskRecord.new_ranked(
        task_id=task_id,
        machine=cfg.machine_name,
        spec=spec,
        queue_rank=rank,
        group_name=group_name,
        placement_mode=placement_mode,
        placement_machines=placement_machines,
        depends_on_task_ids=depends_on,
        paused=paused,
        gather=gather,
    )
    task.submission_operation_id = op_id
    task.ready_generation = 1
    task.state["projection"] = phase
    atomic_replace(task_path(cfg.shared_root, task_id), task.to_dict())
    if index_in_ready_v3 and phase == "queued" and not paused:
        apply_task_ready_v3_update(cfg, previous_task=None, current_task=task)
    return task


def _write_active_group_cancel(cfg: RootConfig, op_id: str, *, status: str = "converging") -> None:
    path = active_operation_path(cfg, "group_control", op_id)
    atomic_replace(path, {"group_control": {"operation_id": op_id, "status": status}})


# ---------------------------------------------------------------------------
# 1. TaskSchedulingObserver.inspect() exact check ordering & message parity
# ---------------------------------------------------------------------------


def test_observer_inspect_returns_none_for_non_queued_or_active_claim(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path)
    workdir = tmp_path / "work"
    workdir.mkdir()

    running = _write_task(cfg, "t_running", workdir, phase="running", index_in_ready_v3=False)
    assert TaskSchedulingObserver(cfg).inspect(running) is None

    claimed = _write_task(cfg, "t_claimed", workdir, phase="queued", index_in_ready_v3=False)
    claimed.claim_control["active_claim"] = {"attempt_id": "att-1", "machine_name": "g1"}
    assert TaskSchedulingObserver(cfg).inspect(claimed) is None


def test_observer_inspect_check_ordering_precedence(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path)
    workdir = tmp_path / "work"
    workdir.mkdir()

    _write_task(cfg, "dep_waiting", workdir, phase="queued", index_in_ready_v3=False)
    _write_task(cfg, "dep_failed", workdir, phase="failed", index_in_ready_v3=False)
    _write_group(
        cfg,
        "grp_paused_cancel",
        {"other_machine": ("primary", None)},
        dispatch_state="paused",
        cancellation_barriers=[{"operation_id": "cancel_op_1", "membership_high_watermark": 10}],
    )
    _write_active_group_cancel(cfg, "cancel_op_1", status="converging")
    _write_group(
        cfg,
        "grp_active_cancel",
        {"other_machine": ("primary", None)},
        dispatch_state="active",
        cancellation_barriers=[{"operation_id": "cancel_op_2", "membership_high_watermark": 10}],
    )
    _write_active_group_cancel(cfg, "cancel_op_2", status="converging")
    _write_group(cfg, "grp_no_worker", {"other_machine": ("primary", None)}, dispatch_state="active")

    # 1) cleanup_in_progress beats cancellation_pending & task_paused
    t1 = _write_task(
        cfg,
        "t_cleanup",
        workdir,
        paused=True,
        depends_on=["dep_failed"],
        group_name="grp_paused_cancel",
        operation_id=None,
        index_in_ready_v3=False,
    )
    t1.control["cleanup_operation_id"] = "cln-1"
    t1.control["cancellation_requested_at"] = utc_now()
    obs1 = TaskSchedulingObserver(cfg).inspect(t1)
    assert obs1 is not None
    assert obs1["status"] == "waiting"
    assert obs1["reason"] == "cleanup_in_progress"
    assert obs1["message"] == "Task cleanup prevents scheduling."

    # Also via cleanup operation file on disk
    t1_file = _write_task(cfg, "t_cleanup_file", workdir, paused=True, index_in_ready_v3=False)
    t1_file.control["cancellation_requested_at"] = utc_now()
    atomic_replace(active_operation_path(cfg, "cleanup", t1_file.task_id), {"cleanup": {"operation_id": "cln-file"}})
    obs1_file = TaskSchedulingObserver(cfg).inspect(t1_file)
    assert obs1_file is not None
    assert obs1_file["reason"] == "cleanup_in_progress"

    # 2) cancellation_pending beats task_paused
    t2 = _write_task(
        cfg,
        "t_cancel",
        workdir,
        paused=True,
        depends_on=["dep_failed"],
        operation_id=None,
        index_in_ready_v3=False,
    )
    t2.control["cancellation_requested_at"] = utc_now()
    obs2 = TaskSchedulingObserver(cfg).inspect(t2)
    assert obs2 is not None
    assert obs2["status"] == "waiting"
    assert obs2["reason"] == "cancellation_pending"
    assert obs2["message"] == "Task cancellation prevents scheduling."

    # 3) task_paused beats submission_unconfirmed & dependencies
    t3 = _write_task(
        cfg,
        "t_paused",
        workdir,
        paused=True,
        depends_on=["dep_failed"],
        operation_id=None,
        index_in_ready_v3=False,
    )
    obs3 = TaskSchedulingObserver(cfg).inspect(t3)
    assert obs3 is not None
    assert obs3["status"] == "waiting"
    assert obs3["reason"] == "task_paused"
    assert obs3["message"] == "Task is paused in queue; resume with `qexp task resume`."

    # 4) submission_unconfirmed beats unready dependency when is_committed=False
    t4 = _write_task(
        cfg,
        "t_unconfirmed",
        workdir,
        depends_on=["dep_failed"],
        operation_id=None,
        index_in_ready_v3=False,
    )
    obs4 = TaskSchedulingObserver(cfg).inspect(t4, is_committed=False)
    assert obs4 is not None
    assert obs4["status"] == "unknown"
    assert obs4["reason"] == "submission_unconfirmed"
    assert obs4["message"] == "A committed submission could not be verified."

    # With is_committed=True, dependency check runs instead
    obs4_committed = TaskSchedulingObserver(cfg).inspect(t4, is_committed=True)
    assert obs4_committed is not None
    assert obs4_committed["reason"] == "dependencies_blocked"

    # 5) dependencies_waiting & dependencies_blocked beat group_dispatch_paused
    t5_wait = _write_task(
        cfg,
        "t_dep_wait",
        workdir,
        depends_on=["dep_waiting"],
        group_name="grp_paused_cancel",
        index_in_ready_v3=False,
    )
    obs5_wait = TaskSchedulingObserver(cfg).inspect(t5_wait)
    assert obs5_wait is not None
    assert obs5_wait["status"] == "waiting"
    assert obs5_wait["reason"] == "dependencies_waiting"
    assert obs5_wait["message"] == "Waiting for prerequisite Tasks to succeed."

    t5_block = _write_task(
        cfg,
        "t_dep_block",
        workdir,
        depends_on=["dep_failed"],
        group_name="grp_paused_cancel",
        index_in_ready_v3=False,
    )
    obs5_block = TaskSchedulingObserver(cfg).inspect(t5_block)
    assert obs5_block is not None
    assert obs5_block["status"] == "waiting"
    assert obs5_block["reason"] == "dependencies_blocked"
    assert obs5_block["message"] == "Prerequisite Tasks prevent scheduling."

    # 6) group_dispatch_paused beats group_cancellation and no_eligible_worker
    t6_paused = _write_task(
        cfg,
        "t_grp_paused",
        workdir,
        group_name="grp_paused_cancel",
        index_in_ready_v3=False,
    )
    t6_paused.group_membership_sequence = 1
    obs6_paused = TaskSchedulingObserver(cfg).inspect(t6_paused)
    assert obs6_paused is not None
    assert obs6_paused["status"] == "waiting"
    assert obs6_paused["reason"] == "group_dispatch_paused"
    assert obs6_paused["message"] == "Group dispatch is paused."

    # 7) group_cancellation beats no_eligible_worker
    t7_cancel = _write_task(
        cfg,
        "t_grp_cancel",
        workdir,
        group_name="grp_active_cancel",
        index_in_ready_v3=False,
    )
    t7_cancel.group_membership_sequence = 1
    obs7_cancel = TaskSchedulingObserver(cfg).inspect(t7_cancel)
    assert obs7_cancel is not None
    assert obs7_cancel["status"] == "waiting"
    assert obs7_cancel["reason"] == "group_cancellation"
    assert obs7_cancel["message"] == "A Group cancellation gate prevents scheduling."

    # 8) no_eligible_worker when active group has no matching worker
    t8_noworker = _write_task(
        cfg,
        "t_grp_noworker",
        workdir,
        group_name="grp_no_worker",
        placement_mode="machines",
        placement_machines=["g1"],
        index_in_ready_v3=False,
    )
    t8_noworker.group_membership_sequence = 1
    obs8 = TaskSchedulingObserver(cfg).inspect(t8_noworker)
    assert obs8 is not None
    assert obs8["status"] == "waiting"
    assert obs8["reason"] == "no_eligible_worker"
    assert obs8["message"] == "No active eligible Worker matches Task placement."


# ---------------------------------------------------------------------------
# 2. is_task_claim_eligible() exact behavior & paused-task parity
# ---------------------------------------------------------------------------


def test_is_task_claim_eligible_rejections_and_paused_parity(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path)
    workdir = tmp_path / "work"
    workdir.mkdir()

    _write_group(cfg, "grp_active", {"g1": ("primary", None)}, dispatch_state="active")
    _write_group(cfg, "grp_paused", {"g1": ("primary", None)}, dispatch_state="paused")
    _write_group(
        cfg,
        "grp_cancel",
        {"g1": ("primary", None)},
        dispatch_state="active",
        cancellation_barriers=[{"operation_id": "cancel_op_3", "membership_high_watermark": 10}],
    )
    _write_active_group_cancel(cfg, "cancel_op_3", status="converging")

    # Non-queued
    non_queued = _write_task(cfg, "e_running", workdir, phase="running", index_in_ready_v3=False)
    assert is_task_claim_eligible(cfg, non_queued) is False

    # Active claim
    active_claim = _write_task(cfg, "e_claimed", workdir, index_in_ready_v3=False)
    active_claim.claim_control["active_claim"] = {"attempt_id": "att-1", "machine_name": "g1"}
    assert is_task_claim_eligible(cfg, active_claim) is False

    # Inline cleanup
    inline_cleanup = _write_task(cfg, "e_inline_cln", workdir, index_in_ready_v3=False)
    inline_cleanup.control["cleanup_state"] = "pending"
    assert is_task_claim_eligible(cfg, inline_cleanup) is False

    # Cleanup operation file
    file_cleanup = _write_task(cfg, "e_file_cln", workdir, index_in_ready_v3=False)
    atomic_replace(active_operation_path(cfg, "cleanup", file_cleanup.task_id), {"cleanup": {"operation_id": "c1"}})
    assert is_task_claim_eligible(cfg, file_cleanup) is False

    # Cancellation requested
    cancelled = _write_task(cfg, "e_cancel", workdir, index_in_ready_v3=False)
    cancelled.control["cancellation_requested_at"] = utc_now()
    assert is_task_claim_eligible(cfg, cancelled) is False

    # Missing submission_operation_id
    no_sub_id = _write_task(cfg, "e_nosub", workdir, operation_id=None, index_in_ready_v3=False)
    assert is_task_claim_eligible(cfg, no_sub_id) is False

    # Uncommitted submission
    staged_sub = _write_task(cfg, "e_staged", workdir, submission_state="preparing", index_in_ready_v3=False)
    assert is_task_claim_eligible(cfg, staged_sub) is False

    # Group active cancellation
    grp_cancel = _write_task(cfg, "e_grpcancel", workdir, group_name="grp_cancel", index_in_ready_v3=False)
    grp_cancel.group_membership_sequence = 1
    assert is_task_claim_eligible(cfg, grp_cancel) is False

    # Paused group
    grp_paused = _write_task(cfg, "e_grppaused", workdir, group_name="grp_paused", index_in_ready_v3=False)
    grp_paused.group_membership_sequence = 1
    assert is_task_claim_eligible(cfg, grp_paused) is False

    # Mismatched machine
    wrong_machine = _write_task(
        cfg,
        "e_wrong_machine",
        workdir,
        placement_mode="machines",
        placement_machines=["other_machine"],
        index_in_ready_v3=False,
    )
    assert is_task_claim_eligible(cfg, wrong_machine) is False

    # Paused task: is_task_claim_eligible returns True (does NOT check task.is_paused),
    # while validate_ranked_candidate_evidence_locked rejects it with candidate_stale.
    paused_task = _write_task(cfg, "e_paused", workdir, paused=True, group_name="grp_active", index_in_ready_v3=False)
    paused_task.group_membership_sequence = 1
    assert is_task_claim_eligible(cfg, paused_task) is True

    bucket = bucket_address_for_task(paused_task)
    ev = validate_ranked_candidate_evidence_locked(
        cfg,
        paused_task,
        machine_name="g1",
        lane="gpu",
        admission_role="primary",
        expected_ready_generation=paused_task.ready_generation,
        queue_evidence={
            "scheduling_model": "ranked_queue_v1",
            "kind": "ready_v3_bucket_entry",
            "bucket_key": bucket.bucket_key,
            "queue_rank": paused_task.queue_rank,
        },
    )
    assert ev.valid is False
    assert ev.reason == "candidate_stale"


# ---------------------------------------------------------------------------
# 3. queue_providers/ranked_v1/provider.py lazy I/O budget & edge-case parity
# ---------------------------------------------------------------------------


def test_provider_missing_submission_id_and_cache_hits_charge_zero_budget(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path)
    workdir = tmp_path / "work"
    workdir.mkdir()

    _write_group(cfg, "grp1", {"g1": ("primary", None)})

    # Missing submission_operation_id -> treated as committed with 0 ops charged
    t_no_sub = _write_task(cfg, "t_nosub", workdir, operation_id=None, index_in_ready_v3=False)
    sub_cache: dict[str, str] = {}
    budget = SliceBudget(WorkBudgetPolicy(operation_hard_limit=10))
    assert _submission_committed_bounded(cfg, t_no_sub, sub_cache, budget=budget) == "committed"
    assert budget.operations_used == 0

    # First read charges 1 op; cache hit charges 0 extra ops
    t_with_sub = _write_task(cfg, "t_sub", workdir, operation_id="op_shared", index_in_ready_v3=False)
    assert _submission_committed_bounded(cfg, t_with_sub, sub_cache, budget=budget) == "committed"
    assert budget.operations_used == 1
    assert _submission_committed_bounded(cfg, t_with_sub, sub_cache, budget=budget) == "committed"
    assert budget.operations_used == 1

    # Group cache: first read charges 1 op; cache hit charges 0 extra ops
    grp_cache: dict[str, dict] = {}
    _load_group_cached(cfg, "grp1", grp_cache, budget=budget)
    assert budget.operations_used == 2
    _load_group_cached(cfg, "grp1", grp_cache, budget=budget)
    assert budget.operations_used == 2


def test_provider_zero_budget_exhaustion_stops_cleanly(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path)
    workdir = tmp_path / "work"
    workdir.mkdir()

    _write_group(cfg, "grp1", {"g1": ("primary", None)})
    task = _write_task(cfg, "t_budget", workdir, group_name="grp1")
    entry = BucketEntry(
        task_id=task.task_id,
        queue_rank=int(task.queue_rank or 1),
        ready_gen=int(task.ready_generation),
    )

    # Budget with 1 op already consumed (0 remaining)
    budget = SliceBudget(WorkBudgetPolicy(operation_hard_limit=1))
    budget.consume_operation()
    assert budget.remaining_operations == 0

    verdict = _read_ranked_entry(
        cfg,
        entry,
        submission_cache={},
        group_cache={},
        budget=budget,
        load_task_fn=lambda c, tid: task,
        read_group_fn=lambda root, g: new_group(g, "g1"),
    )
    assert verdict == "budget_reached"
    assert budget.operations_used == 1

    # Provider select_next with exhausted work_budget returns BudgetExhausted without over-consuming
    budget2 = SliceBudget(WorkBudgetPolicy(operation_hard_limit=1))
    budget2.consume_operation()
    provider = RankedV1QueueProvider()
    res = provider.select_next(
        ProjectReadContext(cfg),
        SelectionContext(
            machine_name="g1",
            lane="gpu",
            admission_role="primary",
            binding_generation="gen-1",
            free_capacity=4,
            work_budget=budget2,
        ),
        MachineView(machine_name="g1", visible_gpus=(0, 1, 2, 3), unreserved_gpu_capacity=4),
    )
    assert isinstance(res.outcome, BudgetExhausted)
    assert budget2.operations_used <= budget2.policy.operation_hard_limit


def test_provider_readiness_publish_vs_idle_probe_when_machine_or_group_disallows(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path)
    workdir = tmp_path / "work"
    workdir.mkdir()

    # Case 1: task_machine_matches is False (indexed on g1, then placement changed to other_machine)
    t_other = _write_task(
        cfg,
        "t_other_machine",
        workdir,
        rank=1,
        placement_mode="machines",
        placement_machines=["g1"],
    )
    t_other.placement["machines"] = ["other_machine"]
    atomic_replace(task_path(cfg.shared_root, t_other.task_id), t_other.to_dict())
    pub_res = probe_ranked_quiescence_raw(
        cfg,
        machine_name="g1",
        operation_kind="scheduling_readiness_publish",
    )
    idle_res = probe_ranked_quiescence_raw(
        cfg,
        machine_name="g1",
        operation_kind="idle_job_probe",
    )
    assert pub_res["state"] == "active"
    assert idle_res["state"] == "quiescent"

    # Case 2: task_machine_matches is True, but group_worker_allows is False (group paused)
    cfg2 = _make_ranked_project(tmp_path / "proj2")
    _write_group(cfg2, "grp_paused", {"g1": ("primary", None)}, dispatch_state="paused")
    t_grp = _write_task(cfg2, "t_grp_paused", workdir, rank=1, group_name="grp_paused")
    t_grp.group_membership_sequence = 1
    atomic_replace(task_path(cfg2.shared_root, t_grp.task_id), t_grp.to_dict())

    pub_res2 = probe_ranked_quiescence_raw(
        cfg2,
        machine_name="g1",
        operation_kind="scheduling_readiness_publish",
    )
    idle_res2 = probe_ranked_quiescence_raw(
        cfg2,
        machine_name="g1",
        operation_kind="idle_job_probe",
    )
    assert pub_res2["state"] == "active"
    assert idle_res2["state"] == "quiescent"


def test_provider_validate_candidate_rejects_gather_non_target_and_group_mismatches(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path)
    workdir = tmp_path / "work"
    workdir.mkdir()

    _write_group(
        cfg,
        "grp_val",
        {"g1": ("primary", 2)},
        dispatch_state="active",
        revision=3,
        dispatch_epoch=5,
        worker_set_epoch=7,
        worker_state_epoch=2,
    )
    task = _write_task(cfg, "t_val", workdir, rank=1, gpus=1, group_name="grp_val")
    task.group_membership_sequence = 1
    atomic_replace(task_path(cfg.shared_root, task.task_id), task.to_dict())

    bucket = bucket_address_for_task(task)
    provider = RankedV1QueueProvider()
    locked_ctx = LockedMutationContext(cfg)
    machine_view = MachineView(
        machine_name="g1",
        visible_gpus=(0, 1, 2, 3),
        unreserved_gpu_capacity=4,
        group_gpu_usage={"grp_val": 0},
    )
    base_candidate = Candidate(
        task_id=task.task_id,
        task_revision=int(task.meta["revision"]),
        ready_generation=int(task.ready_generation),
        lane="gpu",
        admission_role="primary",
        requested_gpus=1,
        requested_cpus=0,
        group_name="grp_val",
        group_dispatch_epoch=5,
        group_worker_set_epoch=7,
        worker_state_epoch=2,
        worker_scheduling_role="primary",
        gpu_limit_gpus=2,
        attempt_number=1,
        fencing_token=1,
    )
    base_evidence = {
        "scheduling_model": "ranked_queue_v1",
        "kind": "ready_v3_bucket_entry",
        "bucket_key": bucket.bucket_key,
        "queue_rank": task.queue_rank,
        "group_revision": 3,
    }

    # Baseline valid
    ok = provider.validate_candidate_locked(locked_ctx, base_candidate, base_evidence, machine_view)
    assert ok.valid is True

    # Group revision mismatch -> group_changed
    bad_rev = provider.validate_candidate_locked(
        locked_ctx, base_candidate, {**base_evidence, "group_revision": 999}, machine_view
    )
    assert bad_rev.valid is False
    assert bad_rev.reason == "group_changed"

    # dispatch_epoch mismatch -> group_changed
    bad_dispatch = provider.validate_candidate_locked(
        locked_ctx, replace(base_candidate, group_dispatch_epoch=999), base_evidence, machine_view
    )
    assert bad_dispatch.valid is False
    assert bad_dispatch.reason == "group_changed"

    # worker_set_epoch mismatch -> group_changed
    bad_wse = provider.validate_candidate_locked(
        locked_ctx, replace(base_candidate, group_worker_set_epoch=999), base_evidence, machine_view
    )
    assert bad_wse.valid is False
    assert bad_wse.reason == "group_changed"

    # worker_state_epoch mismatch -> group_changed
    bad_state_epoch = provider.validate_candidate_locked(
        locked_ctx, replace(base_candidate, worker_state_epoch=999), base_evidence, machine_view
    )
    assert bad_state_epoch.valid is False
    assert bad_state_epoch.reason == "group_changed"

    # gpu_limit_gpus candidate mismatch -> group_changed
    bad_gpu_limit_meta = provider.validate_candidate_locked(
        locked_ctx, replace(base_candidate, gpu_limit_gpus=4), base_evidence, machine_view
    )
    assert bad_gpu_limit_meta.valid is False
    assert bad_gpu_limit_meta.reason == "group_changed"

    # scheduling_role mismatch -> admission_role_changed
    bad_role = provider.validate_candidate_locked(
        locked_ctx, replace(base_candidate, admission_role="borrow"), base_evidence, machine_view
    )
    assert bad_role.valid is False
    assert bad_role.reason == "admission_role_changed"

    # group_gpu_limit_reached when usage + requested > gpu_limit_gpus (2)
    full_view = replace(machine_view, group_gpu_usage={"grp_val": 2})
    gpu_limit_hit = provider.validate_candidate_locked(locked_ctx, base_candidate, base_evidence, full_view)
    assert gpu_limit_hit.valid is False
    assert gpu_limit_hit.reason == "group_gpu_limit_reached"

    # Gather non-target task -> gather_non_target
    slot = GatherSlotRecord(
        schema_version=1,
        state="active",
        project_id="0123456789abcdef",
        machine_name="other_machine",
        registration_generation="reg-1",
        task_id=task.task_id,
        group_name=task.group_name,
        requested_gpus=task.spec.requested_gpus,
        gather_id="gth_0123456789abcdef",
        generation=1,
        created_at=utc_now(),
        created_by_machine="other_machine",
    )
    set_gather_overlay(task, slot.to_overlay(), bump_ready_generation=False)
    atomic_replace(task_path(cfg.shared_root, task.task_id), task.to_dict())
    gather_rejected = provider.validate_candidate_locked(locked_ctx, base_candidate, base_evidence, machine_view)
    assert gather_rejected.valid is False
    assert gather_rejected.reason == "gather_non_target"


# ---------------------------------------------------------------------------
# 6. Pure domain/policies.py predicate unit tests
# ---------------------------------------------------------------------------


def test_task_local_scheduling_block_pure_precedence(tmp_path: Path) -> None:
    spec = TaskSpec(command=["echo", "p"], working_directory=str(tmp_path), requested_gpus=1, lane="gpu")
    task = TaskRecord.new_ranked(task_id="t_pure", machine="g1", spec=spec, queue_rank=1, paused=True)

    # Not queued beats everything
    task.state["projection"] = "running"
    assert task_local_scheduling_block(task, has_cleanup_op=True, check_paused=True) == "not_queued"
    task.state["projection"] = "queued"

    # Active claim beats cleanup/cancel/pause
    task.claim_control["active_claim"] = {"attempt_id": "a1"}
    assert task_local_scheduling_block(task, has_cleanup_op=True, check_paused=True) == "active_claim"
    task.claim_control["active_claim"] = None

    # Cleanup (inline or external) beats cancellation & pause
    task.control["cancellation_requested_at"] = utc_now()
    assert task_local_scheduling_block(task, has_cleanup_op=True, check_paused=True) == "cleanup_in_progress"
    task.control["cleanup_operation_id"] = "cln-1"
    assert task_local_scheduling_block(task, has_cleanup_op=False, check_paused=True) == "cleanup_in_progress"
    task.control["cleanup_operation_id"] = None

    # Cancellation beats pause
    assert task_local_scheduling_block(task, check_paused=True) == "cancellation_pending"
    task.control["cancellation_requested_at"] = None

    # Pause is checked only when check_paused=True
    assert task_local_scheduling_block(task, check_paused=False) is None
    assert task_local_scheduling_block(task, check_paused=True) == "task_paused"


def test_group_worker_admits_and_validate_candidate_group_worker_pure(tmp_path: Path) -> None:
    spec = TaskSpec(command=["echo", "g"], working_directory=str(tmp_path), requested_gpus=2, lane="gpu")
    task = TaskRecord.new_ranked(task_id="t_grp", machine="g1", spec=spec, queue_rank=1, group_name="grp")
    group_doc = new_group("grp", "g1")
    group_doc["meta"]["revision"] = 4
    group_doc["group"]["dispatch_epoch"] = 2
    group_doc["group"]["worker_set_epoch"] = 3
    group_doc["group"]["worker_set"]["g1"] = {
        **new_worker_member(scheduling_role="primary", gpu_limit_gpus=3),
        "state": "active",
        "state_epoch": 5,
    }
    group = group_doc["group"]

    assert group_worker_admits(
        group,
        machine_name="g1",
        task=task,
        admission_role="primary",
        requested_gpus=2,
        used_gpus=1,
        check_gpu_limit=True,
    )
    assert not group_worker_admits(
        group,
        machine_name="g1",
        task=task,
        admission_role="primary",
        requested_gpus=2,
        used_gpus=2,
        check_gpu_limit=True,
    )
    assert not group_worker_admits(group, machine_name="g1", task=task, admission_role="borrow")

    evidence = {
        "group_revision": 4,
        "group_dispatch_epoch": 2,
        "group_worker_set_epoch": 3,
        "worker_state_epoch": 5,
        "worker_scheduling_role": "primary",
        "gpu_limit_gpus": 3,
    }
    assert (
        validate_candidate_group_worker(
            group_doc,
            evidence,
            machine_name="g1",
            admission_role="primary",
            requested_gpus=2,
            used_gpus=1,
            check_gpu_limit=True,
            task=task,
        )
        is None
    )
    assert (
        validate_candidate_group_worker(
            group_doc,
            {**evidence, "group_revision": 99},
            machine_name="g1",
            admission_role="primary",
            check_group_revision=False,
        )
        is None
    )
    assert (
        validate_candidate_group_worker(
            group_doc,
            {**evidence, "group_revision": 99},
            machine_name="g1",
            admission_role="primary",
            check_group_revision=True,
        )
        == "group_changed"
    )
    assert (
        validate_candidate_group_worker(group_doc, evidence, machine_name="g1", admission_role="borrow")
        == "admission_role_changed"
    )
    assert (
        validate_candidate_group_worker(
            group_doc,
            evidence,
            machine_name="g1",
            admission_role="primary",
            requested_gpus=2,
            used_gpus=2,
            check_gpu_limit=True,
        )
        == "group_gpu_limit_reached"
    )


def test_validate_candidate_locked_role_precedes_group_epochs(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path)
    workdir = tmp_path / "work"
    workdir.mkdir()

    _write_group(
        cfg,
        "grp_order",
        {"g1": ("primary", 2)},
        dispatch_state="active",
        revision=3,
        dispatch_epoch=5,
        worker_set_epoch=7,
        worker_state_epoch=2,
    )
    task = _write_task(cfg, "t_order", workdir, rank=1, gpus=1, group_name="grp_order")
    task.group_membership_sequence = 1
    atomic_replace(task_path(cfg.shared_root, task.task_id), task.to_dict())

    bucket = bucket_address_for_task(task)
    provider = RankedV1QueueProvider()
    locked_ctx = LockedMutationContext(cfg)
    machine_view = MachineView(
        machine_name="g1",
        visible_gpus=(0, 1, 2, 3),
        unreserved_gpu_capacity=4,
        group_gpu_usage={"grp_order": 0},
    )
    candidate = Candidate(
        task_id=task.task_id,
        task_revision=int(task.meta["revision"]),
        ready_generation=int(task.ready_generation),
        lane="gpu",
        admission_role="primary",
        requested_gpus=1,
        requested_cpus=0,
        group_name="grp_order",
        group_dispatch_epoch=5,
        group_worker_set_epoch=7,
        worker_state_epoch=2,
        worker_scheduling_role="primary",
        gpu_limit_gpus=2,
        attempt_number=1,
        fencing_token=1,
    )
    evidence = {
        "scheduling_model": "ranked_queue_v1",
        "kind": "ready_v3_bucket_entry",
        "bucket_key": bucket.bucket_key,
        "queue_rank": task.queue_rank,
        "group_revision": 3,
    }

    # Mutate group so BOTH header/epochs (revision, dispatch_epoch, worker_set_epoch)
    # AND worker.scheduling_role differ simultaneously.
    mutated_group = _write_group(
        cfg,
        "grp_order",
        {"g1": ("borrow", 2)},
        dispatch_state="active",
        revision=4,
        dispatch_epoch=6,
        worker_set_epoch=8,
        worker_state_epoch=2,
    )

    res = provider.validate_candidate_locked(locked_ctx, candidate, evidence, machine_view)
    assert res.valid is False
    assert res.reason == "admission_role_changed"

    flat_evidence = {
        **evidence,
        "group_dispatch_epoch": candidate.group_dispatch_epoch,
        "group_worker_set_epoch": candidate.group_worker_set_epoch,
        "worker_state_epoch": candidate.worker_state_epoch,
        "worker_scheduling_role": candidate.worker_scheduling_role,
        "gpu_limit_gpus": candidate.gpu_limit_gpus,
    }
    assert (
        validate_candidate_group_worker(
            mutated_group,
            flat_evidence,
            machine_name="g1",
            admission_role="primary",
            role_precedes_group_epochs=False,
        )
        == "group_changed"
    )
    assert (
        validate_candidate_group_worker(
            mutated_group,
            flat_evidence,
            machine_name="g1",
            admission_role="primary",
            role_precedes_group_epochs=True,
        )
        == "admission_role_changed"
    )
