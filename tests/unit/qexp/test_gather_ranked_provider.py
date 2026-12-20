"""Unit tests for RankedV1QueueProvider Gather selection, barrier, eligibility parity, and demand/quiescence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.queue_providers.ranked_v1.provider import RankedV1QueueProvider
from qqtools.plugins.qexp.runtime.admission_contexts import LockedMutationContext, ProjectReadContext
from qqtools.plugins.qexp.runtime.gather import (
    GatherSlotRecord,
    allocate_gather_generation,
    new_gather_id,
    write_gather_slot,
)
from qqtools.plugins.qexp.runtime.group_namespace import read_group
from qqtools.plugins.qexp.runtime.operation_store import write_active_operation
from qqtools.plugins.qexp.runtime.paths import gather_slot_path, group_path, submission_path
from qqtools.plugins.qexp.runtime.project_format import project_id as compute_project_id
from qqtools.plugins.qexp.runtime.queue_contracts import Exhausted, MachineView, Selected, SelectionContext, Unresolved
from qqtools.plugins.qexp.runtime.ready_v3 import ReadyIndex, bucket_address_for_task
from qqtools.plugins.qexp.runtime.records import new_group, new_worker_member, utc_now
from qqtools.plugins.qexp.runtime.scheduling_mutations import set_gather_overlay
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.submission import submit_specs
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task


def _make_project(tmp_path: Path, machine: str = "g1") -> RootConfig:
    project_root = (tmp_path / "proj").resolve()
    project_root.mkdir(parents=True, exist_ok=True)
    cfg = init_shared_root(project_root / ".qexp", machine, runtime_root=(tmp_path / "rt").resolve())
    init_shared_root(project_root / ".qexp", "g2", runtime_root=(tmp_path / "rt_g2").resolve())
    return cfg


def _add_group(cfg: RootConfig, name: str, workers: dict[str, tuple[str, int | None]]) -> None:
    group = new_group(name, cfg.machine_name)
    group["group"]["dispatch_state"] = "active"
    group["group"]["worker_set"] = {
        m: new_worker_member(scheduling_role=role, gpu_limit_gpus=limit) for m, (role, limit) in workers.items()
    }
    atomic_replace(group_path(cfg.shared_root, name), group)


def _arm_gather(cfg: RootConfig, task_id: str, machine: str = "g1") -> GatherSlotRecord:
    task = load_task(cfg, task_id)
    prev = load_task(cfg, task_id)
    gen = allocate_gather_generation(cfg.shared_root, machine)
    gid = new_gather_id()
    slot = GatherSlotRecord(
        schema_version=1,
        state="active",
        project_id=compute_project_id(cfg.shared_root),
        machine_name=machine,
        registration_generation="reg-1",
        task_id=task.task_id,
        group_name=task.group_name,
        requested_gpus=task.spec.requested_gpus,
        gather_id=gid,
        generation=gen,
        created_at=utc_now(),
        created_by_machine=machine,
    )
    write_gather_slot(cfg.shared_root, slot)
    set_gather_overlay(task, slot.to_overlay(), bump_ready_generation=True)
    save_task(cfg, task)
    ReadyIndex(cfg).publish_locked(previous_task=prev, current_task=task)
    return slot


def _sel_ctx(
    machine: str = "g1",
    *,
    lane: str = "gpu",
    role: str = "primary",
    free_capacity: int = 4,
    group_gpu_usage: dict[str, int] | None = None,
) -> SelectionContext:
    return SelectionContext(
        machine_name=machine,
        lane=lane,  # type: ignore[arg-type]
        admission_role=role,  # type: ignore[arg-type]
        binding_generation="gen-1",
        free_capacity=free_capacity,
        group_gpu_usage=group_gpu_usage or {},
    )


def test_target_first_selection_and_dev15_ordinary_evidence_rejected(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path, machine="g1")
    provider = RankedV1QueueProvider()
    read_ctx = ProjectReadContext(config=cfg)
    locked_ctx = LockedMutationContext(config=cfg)

    small_first, small_second, wide_target = submit_specs(
        cfg,
        [
            {
                "command": ["echo", "s1"],
                "working_directory": str(cfg.project_root),
                "requested_gpus": 1,
                "placement": {"mode": "machines", "machines": ["g1", "g2"]},
            },
            {"command": ["echo", "s2"], "working_directory": str(cfg.project_root), "requested_gpus": 1},
            {"command": ["echo", "wide"], "working_directory": str(cfg.project_root), "requested_gpus": 4},
        ],
    )
    assert (small_first.queue_rank or 0) < (wide_target.queue_rank or 0)

    slot = _arm_gather(cfg, wide_target.task_id, machine="g1")
    mv = MachineView(machine_name="g1", visible_gpus=(0, 1, 2, 3), unreserved_gpu_capacity=4)

    # Target-first selection even though wide_target is ranked behind small_first/small_second.
    sel = provider.select_next(read_ctx, _sel_ctx(free_capacity=4), mv)
    assert isinstance(sel.outcome, Selected)
    assert sel.outcome.candidate.task_id == wide_target.task_id
    assert sel.outcome.queue_evidence["kind"] == "active_gather_target"
    assert sel.outcome.queue_evidence["gather_id"] == slot.gather_id
    assert sel.outcome.queue_evidence["gather_generation"] == slot.generation

    # Validated with exact active_gather_target evidence.
    val_ok = provider.validate_candidate_locked(locked_ctx, sel.outcome.candidate, sel.outcome.queue_evidence, mv)
    assert val_ok.valid is True

    # DEV-15: ordinary ready_v3_bucket_entry evidence for the gathered target MUST be rejected.
    refreshed_target = load_task(cfg, wide_target.task_id)
    bucket_addr = bucket_address_for_task(refreshed_target)
    ordinary_evidence = {
        "scheduling_model": "ranked_queue_v1",
        "kind": "ready_v3_bucket_entry",
        "queue_rank": refreshed_target.queue_rank,
        "bucket_key": bucket_addr.bucket_key,
        "bucket_revision": 1,
    }
    val_ordinary = provider.validate_candidate_locked(locked_ctx, sel.outcome.candidate, ordinary_evidence, mv)
    assert val_ordinary.valid is False
    assert val_ordinary.reason == "gather_changed"

    # Non-target peer g2 skips wide_target and selects small_first.
    mv_g2 = MachineView(machine_name="g2", visible_gpus=(0, 1, 2, 3), unreserved_gpu_capacity=4)
    sel_g2 = provider.select_next(read_ctx, _sel_ctx(machine="g2", free_capacity=4), mv_g2)
    assert isinstance(sel_g2.outcome, Selected)
    assert sel_g2.outcome.candidate.task_id == small_first.task_id
    assert sel_g2.outcome.queue_evidence["kind"] == "ready_v3_bucket_entry"


def test_capacity_quota_barriers_cpu_external_vram_and_dev19_demand_quiescence(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path, machine="g1")
    provider = RankedV1QueueProvider()
    read_ctx = ProjectReadContext(config=cfg)

    _add_group(cfg, "grp_a", {"g1": ("primary", 4)})
    _add_group(cfg, "grp_b", {"g1": ("primary", 4)})

    (comp_same_1,) = submit_specs(
        cfg,
        [{"command": ["echo", "same1"], "working_directory": str(cfg.project_root), "requested_gpus": 1}],
        group_name="grp_a",
    )
    (comp_other_2,) = submit_specs(
        cfg,
        [{"command": ["echo", "other2"], "working_directory": str(cfg.project_root), "requested_gpus": 2}],
        group_name="grp_b",
    )
    (cpu_task,) = submit_specs(
        cfg,
        [
            {
                "command": ["echo", "cpu"],
                "working_directory": str(cfg.project_root),
                "requested_gpus": 0,
                "requested_cpus": 1,
            }
        ],
    )
    (wide_target,) = submit_specs(
        cfg,
        [{"command": ["echo", "wide4"], "working_directory": str(cfg.project_root), "requested_gpus": 4}],
        group_name="grp_a",
    )
    _arm_gather(cfg, wide_target.task_id, machine="g1")

    # 1) Accumulating (U=2 < W=4): GPU competitors blocked; primary_demand=waiting_for_aggregation; quiescence=active.
    mv_acc = MachineView(
        machine_name="g1",
        visible_gpus=(0, 1, 2, 3),
        reserved_gpus=(0, 1),
        unreserved_gpu_capacity=2,
        group_gpu_usage={"grp_a": 0, "grp_b": 0},
    )
    assert isinstance(provider.select_next(read_ctx, _sel_ctx(free_capacity=2), mv_acc).outcome, Exhausted)
    pd_acc = provider.probe_primary_demand(read_ctx, mv_acc, free_cap=2, lane="gpu")
    assert pd_acc.has_primary_demand is True
    assert pd_acc.reason == "waiting_for_aggregation"
    q_acc = provider.probe_quiescence(read_ctx, mv_acc, free_cap=2, mode="idle_job_probe")
    assert q_acc.scheduling_readiness == "active"
    assert q_acc.quiescent is False

    # CPU lane is unaffected while GPU Gather is accumulating.
    sel_cpu = provider.select_next(read_ctx, _sel_ctx(lane="cpu", free_capacity=1), mv_acc)
    assert isinstance(sel_cpu.outcome, Selected)
    assert sel_cpu.outcome.candidate.task_id == cpu_task.task_id

    # 2) Surplus admission when Runnable (U=6 >= W=4):
    #    - comp_same_1 (w=1, same group): U-1=5 >= 4 AND A+w+W = 0+1+4 = 5 > L=4 -> blocked!
    #    - comp_other_2 (w=2, other group): U-2=4 >= 4 -> allowed (when target isn't selected, e.g. borrow or surplus)!
    mv_surplus = MachineView(
        machine_name="g1",
        visible_gpus=(0, 1, 2, 3, 4, 5),
        unreserved_gpu_capacity=6,
        group_gpu_usage={"grp_a": 0, "grp_b": 0},
    )
    # In borrow role, target-first is not active, so ready_v3 scan evaluates competitors against the barrier:
    # comp_same_1 is blocked by same-Group A+w+W > L; comp_other_2 (w=2, U-2=4>=4) is allowed if borrow worker exists.
    # For primary role, target-first selects wide_target immediately.
    sel_run = provider.select_next(read_ctx, _sel_ctx(free_capacity=6), mv_surplus)
    assert isinstance(sel_run.outcome, Selected)
    assert sel_run.outcome.candidate.task_id == wide_target.task_id

    # 3) DEV-19 Local Worker quota draining (W=4 <= L=4, A=2 -> A+W=6 > L=4, U=6 >= 4):
    #    - same-Group comp_same_1 blocked; other-Group comp_other_2 (U-2=4 >= 4) admitted!
    #    - primary_demand emits waiting_for_aggregation (NOT group_gpu_limit_reached / no_primary_demand)
    #    - quiescence emits active
    mv_drain = MachineView(
        machine_name="g1",
        visible_gpus=(0, 1, 2, 3, 4, 5, 6, 7),
        reserved_gpus=(0, 1),
        unreserved_gpu_capacity=6,
        group_gpu_usage={"grp_a": 2, "grp_b": 0},
    )
    sel_drain = provider.select_next(
        read_ctx, _sel_ctx(free_capacity=6, group_gpu_usage={"grp_a": 2, "grp_b": 0}), mv_drain
    )
    assert isinstance(sel_drain.outcome, Selected)
    assert sel_drain.outcome.candidate.task_id == comp_other_2.task_id

    pd_drain = provider.probe_primary_demand(read_ctx, mv_drain, free_cap=6, lane="gpu")
    assert pd_drain.has_primary_demand is True
    assert pd_drain.reason == "waiting_for_aggregation"
    q_drain = provider.probe_quiescence(read_ctx, mv_drain, free_cap=6, mode="idle_job_probe")
    assert q_drain.scheduling_readiness == "active"

    # 4) External VRAM suspended (C=4 >= W=4, C_ext=2 < W=4 under skip-busy):
    #    - fitting competitors (comp_same_1, comp_other_2) allowed;
    #    - primary_demand evaluates ordinary demand (runnable_now for comp_same_1).
    mv_ext = MachineView(
        machine_name="g1",
        visible_gpus=(0, 1, 2, 3),
        external_busy_gpus=(2, 3),
        unreserved_gpu_capacity=2,
        external_vram_policy="skip-busy",
        group_gpu_usage={"grp_a": 0, "grp_b": 0},
    )
    sel_ext = provider.select_next(read_ctx, _sel_ctx(free_capacity=2), mv_ext)
    assert isinstance(sel_ext.outcome, Selected)
    assert sel_ext.outcome.candidate.task_id == comp_same_1.task_id
    pd_ext = provider.probe_primary_demand(read_ctx, mv_ext, free_cap=2, lane="gpu")
    assert pd_ext.has_primary_demand is True
    assert pd_ext.reason == "runnable_now"

    # 5) Unresolved evidence (capacity_known=False) -> Unresolved / unresolved / pending.
    mv_unres = MachineView(machine_name="g1", visible_gpus=(), capacity_known=False)
    assert isinstance(provider.select_next(read_ctx, _sel_ctx(free_capacity=2), mv_unres).outcome, Unresolved)
    pd_unres = provider.probe_primary_demand(read_ctx, mv_unres, free_cap=2, lane="gpu")
    assert pd_unres.has_primary_demand is False
    assert pd_unres.is_locally_valid is False
    assert pd_unres.reason == "unresolved"
    q_unres = provider.probe_quiescence(read_ctx, mv_unres, free_cap=2, mode="idle_job_probe")
    assert q_unres.scheduling_readiness == "pending"


def test_dev04_eligibility_parity_cleanup_cancellation_and_uncommitted_submission(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path, machine="g1")
    provider = RankedV1QueueProvider()
    read_ctx = ProjectReadContext(config=cfg)

    _add_group(cfg, "grp_cancel", {"g1": ("primary", None)})
    t_cleanup, t_active_op = submit_specs(
        cfg,
        [
            {"command": ["echo", "clean"], "working_directory": str(cfg.project_root), "requested_gpus": 1},
            {"command": ["echo", "op"], "working_directory": str(cfg.project_root), "requested_gpus": 1},
        ],
    )
    (t_cancel,) = submit_specs(
        cfg,
        [{"command": ["echo", "cancel"], "working_directory": str(cfg.project_root), "requested_gpus": 1}],
        group_name="grp_cancel",
    )
    (t_uncommitted,) = submit_specs(
        cfg,
        [{"command": ["echo", "uncomm"], "working_directory": str(cfg.project_root), "requested_gpus": 1}],
    )
    (t_healthy,) = submit_specs(
        cfg,
        [{"command": ["echo", "ok"], "working_directory": str(cfg.project_root), "requested_gpus": 1}],
    )

    # 1) cleanup_pending_on_task
    rec1 = load_task(cfg, t_cleanup.task_id)
    rec1.control["cleanup_state"] = "pending"
    save_task(cfg, rec1)

    # 2) active cleanup operation
    write_active_operation(cfg, "cleanup", t_active_op.task_id, {"state": "running"})

    # 3) applicable Group cancellation barrier
    write_active_operation(
        cfg, "group_control", "gcancel-1", {"group_control": {"operation_id": "gcancel-1", "state": "converging"}}
    )
    gdoc = read_group(cfg.shared_root, "grp_cancel")
    gdoc["group"]["cancellation_barriers"] = [
        {
            "operation_id": "gcancel-1",
            "reason": "test",
            "cutoff_membership_sequence": 100,
            "is_default_barrier": True,
        }
    ]
    atomic_replace(group_path(cfg.shared_root, "grp_cancel"), gdoc)

    # 4) uncommitted production submission
    sub_doc = read_json(submission_path(cfg.shared_root, t_uncommitted.submission_operation_id))
    sub_doc["submission"]["state"] = "committing"
    atomic_replace(submission_path(cfg.shared_root, t_uncommitted.submission_operation_id), sub_doc)

    mv = MachineView(machine_name="g1", visible_gpus=(0,), unreserved_gpu_capacity=1)
    sel = provider.select_next(read_ctx, _sel_ctx(free_capacity=1), mv)
    assert isinstance(sel.outcome, Selected)
    assert sel.outcome.candidate.task_id == t_healthy.task_id

    # If t_healthy is removed (paused), primary_demand sees uncommitted submission -> unresolved (not false runnable).
    rec_ok = load_task(cfg, t_healthy.task_id)
    prev_ok = load_task(cfg, t_healthy.task_id)
    rec_ok.scheduling["paused"] = True
    save_task(cfg, rec_ok)
    ReadyIndex(cfg).publish_locked(previous_task=prev_ok, current_task=rec_ok)

    pd = provider.probe_primary_demand(read_ctx, mv, free_cap=1, lane="gpu")
    assert pd.has_primary_demand is False
    assert pd.reason == "unresolved"

    # Once t_uncommitted is also paused, only cleanup/cancel-blocked tasks remain -> no_primary_demand / quiescent!
    rec_u = load_task(cfg, t_uncommitted.task_id)
    prev_u = load_task(cfg, t_uncommitted.task_id)
    rec_u.scheduling["paused"] = True
    save_task(cfg, rec_u)
    ReadyIndex(cfg).publish_locked(previous_task=prev_u, current_task=rec_u)

    pd2 = provider.probe_primary_demand(read_ctx, mv, free_cap=1, lane="gpu")
    assert pd2.has_primary_demand is False
    assert pd2.reason == "no_primary_demand"
    q2 = provider.probe_quiescence(read_ctx, mv, free_cap=1, mode="idle_job_probe")
    assert q2.scheduling_readiness == "quiescent"


def test_dev11_validate_candidate_locked_parity_and_competitor_barrier(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path, machine="g1")
    provider = RankedV1QueueProvider()
    read_ctx = ProjectReadContext(config=cfg)
    locked_ctx = LockedMutationContext(config=cfg)

    _add_group(cfg, "grp_v", {"g1": ("primary", 4)})
    t_comp, t_wide = submit_specs(
        cfg,
        [
            {"command": ["echo", "c"], "working_directory": str(cfg.project_root), "requested_gpus": 1},
            {"command": ["echo", "w"], "working_directory": str(cfg.project_root), "requested_gpus": 4},
        ],
        group_name="grp_v",
    )
    mv = MachineView(machine_name="g1", visible_gpus=(0, 1, 2, 3), unreserved_gpu_capacity=4)

    # Observe t_comp BEFORE Gather is armed.
    sel_comp = provider.select_next(read_ctx, _sel_ctx(free_capacity=4), mv)
    assert isinstance(sel_comp.outcome, Selected)
    assert sel_comp.outcome.candidate.task_id == t_comp.task_id

    # Arm Gather on t_wide AFTER t_comp was observed (G-07 race).
    slot = _arm_gather(cfg, t_wide.task_id, machine="g1")
    val_race = provider.validate_candidate_locked(
        locked_ctx, sel_comp.outcome.candidate, sel_comp.outcome.queue_evidence, mv
    )
    assert val_race.valid is False
    assert val_race.reason == "held_by_gather"

    # Observe t_wide via active_gather_target, then test DEV-11 mutations one by one.
    sel_wide = provider.select_next(read_ctx, _sel_ctx(free_capacity=4), mv)
    assert isinstance(sel_wide.outcome, Selected)
    cand = sel_wide.outcome.candidate
    ev = sel_wide.outcome.queue_evidence

    # Mismatched gather_id / gather_generation
    assert (
        provider.validate_candidate_locked(locked_ctx, cand, {**ev, "gather_id": "gth_0000"}, mv).reason
        == "gather_changed"
    )
    assert (
        provider.validate_candidate_locked(
            locked_ctx, cand, {**ev, "gather_generation": slot.generation + 1}, mv
        ).reason
        == "gather_changed"
    )

    # Stale Group revision / worker_state_epoch
    changed = read_group(cfg.shared_root, "grp_v")
    worker = changed["group"]["worker_set"]["g1"]
    worker["state_epoch"] = worker.get("state_epoch", 0) + 1
    original = read_group(cfg.shared_root, "grp_v")
    atomic_replace(group_path(cfg.shared_root, "grp_v"), changed)
    assert provider.validate_candidate_locked(locked_ctx, cand, ev, mv).reason == "group_changed"
    atomic_replace(group_path(cfg.shared_root, "grp_v"), original)
    gdoc = read_group(cfg.shared_root, "grp_v")
    orig_gdoc: dict[str, Any] = read_group(cfg.shared_root, "grp_v")
    gdoc["meta"]["revision"] += 1
    atomic_replace(group_path(cfg.shared_root, "grp_v"), gdoc)
    assert provider.validate_candidate_locked(locked_ctx, cand, ev, mv).reason == "group_changed"
    atomic_replace(group_path(cfg.shared_root, "grp_v"), orig_gdoc)

    # Cancellation barrier
    write_active_operation(
        cfg, "group_control", "gcancel-v", {"group_control": {"operation_id": "gcancel-v", "state": "converging"}}
    )
    gdoc2 = read_group(cfg.shared_root, "grp_v")
    gdoc2["group"]["cancellation_barriers"] = [
        {"operation_id": "gcancel-v", "reason": "test", "cutoff_membership_sequence": 100, "is_default_barrier": True}
    ]
    atomic_replace(group_path(cfg.shared_root, "grp_v"), gdoc2)
    assert provider.validate_candidate_locked(locked_ctx, cand, ev, mv).reason == "candidate_stale"


def test_readonly_stale_infeasible_gather_emits_maintenance_hint_without_mutating_disk(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path, machine="g1")
    provider = RankedV1QueueProvider()
    read_ctx = ProjectReadContext(config=cfg)

    t_small, t_wide = submit_specs(
        cfg,
        [
            {"command": ["echo", "small"], "working_directory": str(cfg.project_root), "requested_gpus": 1},
            {"command": ["echo", "wide"], "working_directory": str(cfg.project_root), "requested_gpus": 4},
        ],
    )
    _arm_gather(cfg, t_wide.task_id, machine="g1")
    slot_file = gather_slot_path(cfg.shared_root, "g1")
    assert slot_file.exists()
    before_bytes = slot_file.read_bytes()

    # Machine structurally shrank to 2 GPUs (C=2 < W=4): permanently_infeasible -> maintenance_hint emitted,
    # ordinary t_small selected, and gathers/g1.json is untouched on disk!
    mv_shrunk = MachineView(machine_name="g1", visible_gpus=(0, 1), unreserved_gpu_capacity=2)
    sel = provider.select_next(read_ctx, _sel_ctx(free_capacity=2), mv_shrunk)
    assert isinstance(sel.outcome, Selected)
    assert sel.outcome.candidate.task_id == t_small.task_id
    assert sel.maintenance_hint is not None
    assert sel.maintenance_hint["gather_maintenance_needed"] is True
    assert sel.maintenance_hint["reason"] == "gather_released_infeasible"
    assert slot_file.exists()
    assert slot_file.read_bytes() == before_bytes


def test_f03_suspended_gather_absence_proof_cannot_authorize_borrow_after_pressure_clears(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.queue_providers.ranked_v1.provider import probe_ranked_primary_demand_raw
    from qqtools.plugins.qexp.scheduling.grants import PrimaryEmptinessProof

    cfg = _make_project(tmp_path, machine="g1")
    (t_gather,) = submit_specs(
        cfg,
        [{"command": ["echo", "g"], "working_directory": str(tmp_path), "requested_gpus": 4, "machine": "g1"}],
    )
    _arm_gather(cfg, t_gather.task_id, machine="g1")

    # External VRAM pressure leaves C_ext=3 < W=4, suspending Gather.
    mv_suspended = MachineView(
        machine_name="g1",
        visible_gpus=(0, 1, 2, 3, 4, 5, 6, 7),
        external_busy_gpus=(0, 1, 2, 3, 4),
        unreserved_gpu_capacity=3,
        external_vram_policy="skip-busy",
        capacity_known=True,
        group_usage_known=True,
    )
    probe1 = probe_ranked_primary_demand_raw(
        cfg,
        machine_name="g1",
        lane="gpu",
        visible_capacity=8,
        free_capacity=3,
        machine_view=mv_suspended,
    )
    assert probe1["demand"] == "no_primary_demand"
    witness = probe1["emptiness_witness"]
    assert witness is not None
    assert witness["min_exceeded_visible_needed"] == 0

    proof = PrimaryEmptinessProof(
        lane="gpu",
        activation_epoch=witness["activation_epoch"],
        activation_sequence=witness["activation_sequence"],
        min_aggregation_needed=witness["min_aggregation_needed"],
        min_exceeded_visible_needed=witness["min_exceeded_visible_needed"],
        limit_blocked_group_usage=tuple(sorted(witness["limit_blocked_group_usage"].items())),
    )
    # Cached proof must NOT be locally valid when external pressure clears (C_ext=8, U=2).
    assert proof.is_locally_valid(visible_capacity=8, free_capacity=2, group_gpu_usage={}) is False

    # Re-probing after external pressure clears reactivates Gather demand (waiting_for_aggregation).
    mv_cleared = MachineView(
        machine_name="g1",
        visible_gpus=(0, 1, 2, 3, 4, 5, 6, 7),
        reserved_gpus=(0, 1, 2, 3, 4, 5),
        external_busy_gpus=(),
        unreserved_gpu_capacity=2,
        external_vram_policy="skip-busy",
        capacity_known=True,
        group_usage_known=True,
    )
    probe2 = probe_ranked_primary_demand_raw(
        cfg,
        machine_name="g1",
        lane="gpu",
        visible_capacity=8,
        free_capacity=2,
        machine_view=mv_cleared,
    )
    assert probe2["demand"] == "waiting_for_aggregation"


def test_f08_gather_target_with_many_dependencies_resumes_across_slices(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.queue_providers.ranked_v1.provider import (
        observe_ranked_candidate_raw,
        probe_ranked_primary_demand_raw,
        probe_ranked_quiescence_raw,
    )
    from qqtools.plugins.qexp.runtime.ready_v3 import RankedContinuation
    from qqtools.plugins.qexp.runtime.work_budget import SliceBudget, WorkBudgetPolicy

    cfg = _make_project(tmp_path, machine="g1")
    deps = submit_specs(
        cfg,
        [
            {"command": ["echo", f"d{i}"], "working_directory": str(tmp_path), "requested_gpus": 1, "machine": "g1"}
            for i in range(12)
        ],
    )
    for dep in deps:
        loaded = load_task(cfg, dep.task_id)
        prev = load_task(cfg, dep.task_id)
        loaded.state["projection"] = "succeeded"
        save_task(cfg, loaded)
        ReadyIndex(cfg).publish_locked(previous_task=prev, current_task=loaded)

    (t_gather,) = submit_specs(
        cfg,
        [
            {
                "command": ["echo", "gather"],
                "working_directory": str(tmp_path),
                "requested_gpus": 2,
                "machine": "g1",
                "depends_on_task_ids": [d.task_id for d in deps],
            }
        ],
    )
    _arm_gather(cfg, t_gather.task_id, machine="g1")

    mv = MachineView(
        machine_name="g1",
        visible_gpus=(0, 1, 2, 3),
        unreserved_gpu_capacity=2,
        capacity_known=True,
        group_usage_known=True,
    )

    # 1) Observation converges across small slices and selects the Gather target.
    cont = None
    seen_indices: list[int] = []
    obs_final: dict[str, Any] | None = None
    for _ in range(20):
        obs = observe_ranked_candidate_raw(
            cfg,
            machine_name="g1",
            lane="gpu",
            admission_role="primary",
            free_capacity=2,
            machine_view=mv,
            continuation=cont,
            budget=SliceBudget(policy=WorkBudgetPolicy(record_hard_limit=4, operation_hard_limit=8)),
        )
        if obs["outcome"] == "candidate":
            obs_final = obs
            break
        assert obs["reason"] == "slice_exhausted"
        raw_cont = obs["continuation"]
        assert raw_cont is not None and raw_cont.get("gather_dep_progress") is not None
        seen_indices.append(int(raw_cont["gather_dep_progress"]["dep_index"]))
        cont = RankedContinuation.from_dict(raw_cont)

    assert obs_final is not None
    assert obs_final["candidate"]["task_id"] == t_gather.task_id
    assert len(seen_indices) >= 2
    assert seen_indices == sorted(seen_indices)
    assert seen_indices[-1] > seen_indices[0]

    # 2) Primary demand probe also converges across small slices.
    ps: dict[str, Any] | None = None
    demand_final: dict[str, Any] | None = None
    for _ in range(20):
        pr = probe_ranked_primary_demand_raw(
            cfg,
            machine_name="g1",
            lane="gpu",
            visible_capacity=4,
            free_capacity=2,
            machine_view=mv,
            probe_state=ps,
            budget=SliceBudget(policy=WorkBudgetPolicy(record_hard_limit=4, operation_hard_limit=8)),
        )
        if pr["demand"] == "runnable_now":
            demand_final = pr
            break
        assert pr["demand"] == "unresolved"
        ps = pr["probe_state"]
        assert ps is not None
    assert demand_final is not None

    # 3) Quiescence probe also converges across small slices.
    q_cont: Any = None
    q_final: dict[str, Any] | None = None
    for _ in range(20):
        qr = probe_ranked_quiescence_raw(
            cfg,
            machine_name="g1",
            operation_kind="scheduler_quiescence_probe",
            gpu_capacity=2,
            cpu_capacity=0,
            machine_view=mv,
            continuation=q_cont,
            budget=SliceBudget(policy=WorkBudgetPolicy(record_hard_limit=4, operation_hard_limit=8)),
        )
        if qr["state"] == "active":
            q_final = qr
            break
        assert qr["state"] == "pending"
        q_cont = qr["continuation"]
        assert q_cont is not None
    assert q_final is not None


@pytest.mark.parametrize("operation", ["observe", "primary", "quiescence"])
def test_suspended_gather_preserves_completed_dependencies_across_ranked_work(tmp_path, operation):
    from qqtools.plugins.qexp.queue_providers.ranked_v1 import provider
    from qqtools.plugins.qexp.runtime.ready_v3 import RankedContinuation, rebuild_ready_v3
    from qqtools.plugins.qexp.runtime.work_budget import SliceBudget

    cfg = _make_project(tmp_path, machine="g1")

    def new(width, **kwargs):
        return submit_specs(
            cfg, [dict(command=["true"], working_directory=str(tmp_path), requested_gpus=width, machine="g1", **kwargs)]
        )[0]

    parents = [new(1) for _ in range(3)]
    for parent in parents:
        parent.state["projection"] = "succeeded"
        save_task(cfg, parent)
    deps = [d.task_id for d in parents]
    wide = new(2, depends_on_task_ids=deps)
    other = new(1, depends_on_task_ids=deps)
    rebuild_ready_v3(cfg)
    _arm_gather(cfg, wide.task_id)
    mv = MachineView(
        machine_name="g1",
        visible_gpus=(0, 1),
        external_busy_gpus=(1,),
        unreserved_gpu_capacity=1,
        capacity_known=True,
        group_usage_known=True,
    )

    def turn(state):
        now = 0
        budget = SliceBudget(clock_ns=lambda: now)
        with budget.resumable():
            now = 600_000_000
            kwargs = dict(machine_name="g1", machine_view=mv, budget=budget)
            if operation == "observe":
                value = provider.observe_ranked_candidate_raw(
                    cfg,
                    **kwargs,
                    lane="gpu",
                    admission_role="primary",
                    free_capacity=1,
                    continuation=RankedContinuation.from_dict(state) if state else None,
                )
                if value["candidate"]:
                    assert value["candidate"]["task_id"] == other.task_id
                return value["outcome"] == "candidate", value["continuation"]
            if operation == "primary":
                value = provider.probe_ranked_primary_demand_raw(
                    cfg, **kwargs, lane="gpu", visible_capacity=2, free_capacity=1, probe_state=state
                )
                return value["demand"] == "runnable_now", value["probe_state"]
            value = provider.probe_ranked_quiescence_raw(
                cfg,
                **kwargs,
                operation_kind="scheduler_quiescence_probe",
                gpu_capacity=1,
                cpu_capacity=0,
                continuation=state,
            )
            return value["state"] == "active", value["continuation"]

    def cursor(state):
        return state if operation == "observe" else state["continuation" if operation == "primary" else "cursor"]

    state = None
    offsets = []
    for _ in range(12):
        done, state = turn(state)
        if done:
            break
        progress = cursor(state)["gather_dep_progress"]
        offsets.append(progress["dep_index"])
        if len(offsets) == 1:
            import copy

            for key, value in [("dep_index", 99), ("gather_id", "replacement")]:
                invalid = copy.deepcopy(state)
                cursor(invalid)["gather_dep_progress"][key] = value
                assert cursor(turn(invalid)[1])["gather_dep_progress"]["dep_index"] == 1
            invalid = copy.deepcopy(state)
            cursor(invalid)["index_revision"] += 1
            _, restarted = turn(invalid)
            assert cursor(restarted)["index_revision"] == cursor(state)["index_revision"]
            assert cursor(turn(restarted)[1])["gather_dep_progress"]["dep_index"] == 2
    assert done and offsets[:3] == [1, 2, 3] and offsets == sorted(offsets)


def test_expired_gather_selection_skips_optional_witness(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.queue_providers.ranked_v1 import provider
    from qqtools.plugins.qexp.runtime.work_budget import SliceBudget

    cfg = _make_project(tmp_path)
    (task,) = submit_specs(
        cfg, [dict(command=["true"], working_directory=str(tmp_path), requested_gpus=2, machine="g1")]
    )
    _arm_gather(cfg, task.task_id)
    now = 0
    budget = SliceBudget(clock_ns=lambda: now)
    monkeypatch.setattr(provider, "_capture_base_header_bounded", lambda *a, **kw: pytest.fail("optional read"))
    with budget.resumable():
        now = 600_000_000
        result = provider.observe_ranked_candidate_raw(
            cfg,
            machine_name="g1",
            lane="gpu",
            admission_role="primary",
            free_capacity=2,
            budget=budget,
            machine_view=MachineView(
                machine_name="g1",
                visible_gpus=(0, 1),
                unreserved_gpu_capacity=2,
                capacity_known=True,
                group_usage_known=True,
            ),
        )
    assert result["candidate"]["task_id"] == task.task_id
    assert result["witness"] is None


def test_stale_gather_rechecks_only_blocked_edge_before_ranked_resume(tmp_path):
    from qqtools.plugins.qexp.queue_providers.ranked_v1 import provider
    from qqtools.plugins.qexp.runtime.ready_v3 import RankedContinuation, rebuild_ready_v3
    from qqtools.plugins.qexp.runtime.work_budget import SliceBudget, WorkBudgetPolicy

    cfg = _make_project(tmp_path)
    spec = dict(command=["true"], working_directory=str(tmp_path), requested_gpus=1, machine="g1")
    parents = sorted(submit_specs(cfg, [spec.copy() for _ in range(12)]), key=lambda t: t.task_id)
    for parent in parents:
        parent.state["projection"] = "succeeded" if parent is not parents[-1] else "failed"
        save_task(cfg, parent)
    blocker = submit_specs(cfg, [spec.copy()])[0]
    blocker.state["projection"] = "failed"
    save_task(cfg, blocker)
    wide, _skipped, other = submit_specs(
        cfg,
        [
            dict(spec, requested_gpus=2, depends_on_task_ids=[p.task_id for p in parents]),
            dict(spec, depends_on_task_ids=[blocker.task_id]),
            spec,
        ],
    )
    rebuild_ready_v3(cfg)
    _arm_gather(cfg, wide.task_id)
    cont = None
    reads = []

    def load(root, tid):
        reads.append(tid)
        return load_task(root, tid)

    for _ in range(6):
        budget = SliceBudget(policy=WorkBudgetPolicy(operation_hard_limit=32), clock_ns=lambda: 0)
        with budget.resumable():
            value = provider.observe_ranked_candidate_raw(
                cfg,
                machine_name="g1",
                lane="gpu",
                admission_role="primary",
                free_capacity=1,
                budget=budget,
                continuation=cont,
                load_task_fn=load,
                machine_view=MachineView(
                    machine_name="g1",
                    visible_gpus=(0, 1),
                    external_busy_gpus=(1,),
                    unreserved_gpu_capacity=1,
                    capacity_known=True,
                    group_usage_known=True,
                ),
            )
        if value["candidate"]:
            break
        cont = RankedContinuation.from_dict(value["continuation"])
    assert value["candidate"] and value["candidate"]["task_id"] == other.task_id
    assert reads.count(parents[0].task_id) == 1
    assert reads.count(parents[-1].task_id) >= 2
