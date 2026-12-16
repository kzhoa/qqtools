"""Integration tests for RankedV1QueueProvider read-only guards, probes, validation, and 64 KiB frames."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.project_io.protocol.records import (
    PROJECT_IO_MAX_RECORD_BYTES,
    PROJECT_IO_PROTOCOL_VERSION,
    ProjectIORequest,
    ProjectIOResult,
)
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.queue_providers.ranked_v1.provider import RankedV1QueueProvider
from qqtools.plugins.qexp.runtime.admission_contexts import LockedMutationContext, ProjectReadContext
from qqtools.plugins.qexp.runtime.project_format import project_id as compute_project_id
from qqtools.plugins.qexp.runtime.queue_contracts import (
    BudgetExhausted,
    MachineView,
    RecoveryOutcome,
    RepairRequired,
    RepairScope,
    Selected,
    SelectionContext,
    SliceBudget,
)
from qqtools.plugins.qexp.runtime.ready_v3 import (
    BucketAddress,
    BucketEntry,
    BucketMutation,
    ReadyIndex,
    apply_batch_ready_v3_mutations,
)
from qqtools.plugins.qexp.runtime.ready_v3.layout import COMPACTION_DEAD_THRESHOLD
from qqtools.plugins.qexp.runtime.records import utc_now
from qqtools.plugins.qexp.runtime.submission import submit_specs
from qqtools.plugins.qexp.scheduling.ranked_dispatch import observe_ranked_candidate
from tests.helpers.qexp import ReadOnlyDirectoryGuard


def _make_project(tmp_path: Path, machine: str = "g1") -> RootConfig:
    project_root = (tmp_path / "proj").resolve()
    project_root.mkdir(parents=True, exist_ok=True)
    return init_shared_root(project_root / ".qexp", machine, runtime_root=(tmp_path / "rt").resolve())


def test_readonly_observation_under_dirty_and_stale_states_mutates_zero_files(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path, machine="g1")
    provider = RankedV1QueueProvider()
    read_ctx = ProjectReadContext(config=cfg)
    machine_view = MachineView(machine_name="g1", visible_gpus=(0,), unreserved_gpu_capacity=1)
    sel_ctx = SelectionContext(
        machine_name="g1",
        lane="gpu",
        admission_role="primary",
        binding_generation="gen-1",
        free_capacity=1,
    )

    # 1. Stale entries (> COMPACTION_DEAD_THRESHOLD) ahead of a live task.
    addr = BucketAddress(owner_key="machine.g1", eligibility_key="pin.g1", lane="gpu", width=1)
    stale_count = COMPACTION_DEAD_THRESHOLD + 3
    apply_batch_ready_v3_mutations(
        cfg,
        [
            BucketMutation(
                task_id=f"stale_{i:03d}",
                old_bucket_key=None,
                new_bucket=addr,
                new_entry=BucketEntry(queue_rank=-stale_count + i - 1, task_id=f"stale_{i:03d}", ready_gen=1),
            )
            for i in range(1, stale_count + 1)
        ],
    )
    live = submit_specs(
        cfg,
        [{"command": ["echo", "live"], "working_directory": str(cfg.project_root), "requested_gpus": 1}],
    )[0]

    with ReadOnlyDirectoryGuard(cfg.shared_root):
        res = provider.select_next(read_ctx, sel_ctx, machine_view)
        assert isinstance(res.outcome, Selected)
        assert res.outcome.candidate.task_id == live.task_id
        assert res.maintenance_hint == {"compaction_needed": True}

        obs = observe_ranked_candidate(cfg, machine_name="g1", lane="gpu", admission_role="primary", free_capacity=1)
        assert obs["outcome"] == "candidate"
        assert obs["candidate"]["task_id"] == live.task_id
        assert obs["witness"]["compaction_needed"] is True

    # 2. Dirty marker present: both provider.select_next and observe_ranked_candidate must NOT recover or write.
    ReadyIndex(cfg).prepare_locked(
        task_ids=[live.task_id],
        old_bucket_keys=[addr.bucket_key],
        new_buckets=[],
        expected_ready_gen={live.task_id: 1},
    )
    with ReadOnlyDirectoryGuard(cfg.shared_root):
        dirty_res = provider.select_next(read_ctx, sel_ctx, machine_view)
        assert isinstance(dirty_res.outcome, RepairRequired)
        assert dirty_res.outcome.scope == RepairScope.DIRTY_RECOVERY

        dirty_obs = observe_ranked_candidate(
            cfg, machine_name="g1", lane="gpu", admission_role="primary", free_capacity=1
        )
        assert dirty_obs["outcome"] == "none"
        assert dirty_obs["reason"] == "ready_v3_dirty"

        findings = provider.check_health(read_ctx)
        assert any(f.code == "ready_v3_dirty_markers" for f in findings)

    # Explicit maintenance recovers the dirty marker and compacts stale entries.
    locked_ctx = LockedMutationContext(config=cfg, lock_scope=("ready_v3",))
    outcome = provider.run_maintenance_locked(locked_ctx)
    assert outcome == RecoveryOutcome.PROGRESSED


def test_primary_demand_quiescence_witness_and_locked_validation(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path, machine="g1")
    provider = RankedV1QueueProvider()
    read_ctx = ProjectReadContext(config=cfg)
    locked_ctx = LockedMutationContext(config=cfg, lock_scope=("claim",))
    machine_view = MachineView(machine_name="g1", visible_gpus=(0, 1), unreserved_gpu_capacity=1)

    # Empty queue -> quiescent across idle_job and scheduling_readiness, no primary demand with valid witness.
    with ReadOnlyDirectoryGuard(cfg.shared_root):
        q_idle = provider.probe_quiescence(read_ctx, machine_view, free_cap=1, mode="idle_job")
        assert q_idle.quiescent is True
        assert q_idle.idle_job is True
        assert q_idle.pinned_witness is not None

        demand_empty = provider.probe_primary_demand(read_ctx, machine_view, free_cap=1, lane="gpu")
        assert demand_empty.has_primary_demand is False
        assert demand_empty.proof is not None
        assert provider.verify_witness(read_ctx, demand_empty.proof).valid is True

    # Submit a 2-GPU task when free_cap=1, visible=2 -> no_primary_demand with min_aggregation_needed=2.
    wide_task = submit_specs(
        cfg,
        [{"command": ["echo", "wide"], "working_directory": str(cfg.project_root), "requested_gpus": 2}],
    )[0]
    # Witness from before submission is now stale.
    assert provider.verify_witness(read_ctx, demand_empty.proof).valid is False  # type: ignore[arg-type]

    demand_wide = provider.probe_primary_demand(read_ctx, machine_view, free_cap=1, lane="gpu")
    assert demand_wide.has_primary_demand is False
    assert demand_wide.min_aggregation_needed == 2
    assert demand_wide.proof is not None
    assert provider.verify_witness(read_ctx, demand_wide.proof).valid is True

    # With free_cap=2, primary demand is runnable_now, select_next picks wide_task, validate_candidate_locked passes.
    mv_two = MachineView(machine_name="g1", visible_gpus=(0, 1), unreserved_gpu_capacity=2)
    demand_ready = provider.probe_primary_demand(read_ctx, mv_two, free_cap=2, lane="gpu")
    assert demand_ready.has_primary_demand is True
    assert demand_ready.reason == "runnable_now"

    q_active = provider.probe_quiescence(read_ctx, mv_two, free_cap=2, mode="scheduling_readiness")
    assert q_active.quiescent is False
    assert q_active.scheduling_readiness == "active"

    sel = provider.select_next(
        read_ctx,
        SelectionContext(
            machine_name="g1",
            lane="gpu",
            admission_role="primary",
            binding_generation="gen-1",
            free_capacity=2,
        ),
        mv_two,
    )
    assert isinstance(sel.outcome, Selected)
    assert sel.outcome.candidate.task_id == wide_task.task_id
    val = provider.validate_candidate_locked(locked_ctx, sel.outcome.candidate, sel.outcome.queue_evidence, mv_two)
    assert val.valid is True
    assert val.admitted_as_borrow is False

    # Tampered evidence fails validate_candidate_locked.
    bad_val = provider.validate_candidate_locked(
        locked_ctx,
        sel.outcome.candidate,
        {**sel.outcome.queue_evidence, "bucket_key": "machine.g1/wrong"},
        mv_two,
    )
    assert bad_val.valid is False

    # allocate_ranks_locked allocates monotonic ranks.
    ranks = provider.allocate_ranks_locked(locked_ctx, 3)
    assert len(ranks) == 3
    assert list(ranks) == sorted(ranks)
    assert len(set(ranks)) == 3


def test_provider_multi_slice_frames_stay_under_64kib(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path, machine="g1")
    provider = RankedV1QueueProvider()
    read_ctx = ProjectReadContext(config=cfg)
    machine_view = MachineView(machine_name="g1", visible_gpus=(0, 1, 2, 3), unreserved_gpu_capacity=1)

    blocker = submit_specs(
        cfg,
        [{"command": ["echo", "blocker"], "working_directory": str(cfg.project_root), "requested_gpus": 4}],
    )[0]
    for g_idx in range(3):
        submit_specs(
            cfg,
            [
                {
                    "command": ["echo", f"t-{g_idx}-{i}"],
                    "working_directory": str(cfg.project_root),
                    "requested_gpus": 1,
                    "depends_on_task_ids": [blocker.task_id],
                }
                for i in range(4)
            ],
            group_name=f"grp-frame-{g_idx:02d}-" + ("x" * 16),
            worker_set={"g1": {"scheduling_role": "primary", "gpu_limit_gpus": 4}},
        )
    tail = submit_specs(
        cfg,
        [{"command": ["echo", "tail"], "working_directory": str(cfg.project_root), "requested_gpus": 1}],
    )[0]

    sel_ctx = SelectionContext(
        machine_name="g1",
        lane="gpu",
        admission_role="primary",
        binding_generation="gen-1",
        free_capacity=1,
        slice_budget=SliceBudget(max_buckets=2, max_pages=2, max_entries=4, max_bytes=16384),
    )

    proj_id = compute_project_id(cfg.shared_root)
    reg_gen = uuid.uuid4().hex
    exec_epoch = uuid.uuid4().hex
    rt_id = uuid.uuid4().hex + uuid.uuid4().hex
    cont = None
    for _ in range(32):
        res = provider.select_next(read_ctx, sel_ctx, machine_view, continuation=cont)
        if isinstance(res.outcome, Selected):
            assert res.outcome.candidate.task_id == tail.task_id
            break
        assert isinstance(res.outcome, BudgetExhausted)
        next_cont = res.outcome.next_continuation
        req = ProjectIORequest(
            protocol_version=PROJECT_IO_PROTOCOL_VERSION,
            runtime_id=rt_id,
            executor_epoch=exec_epoch,
            request_id=uuid.uuid4().hex,
            operation_kind="scheduler_observe",
            project_id=proj_id,
            canonical_shared_root=str(cfg.shared_root),
            registration_generation=reg_gen,
            registry_revision=0,
            source_revisions={},
            provisional_offer_id=None,
            prepared_at=utc_now(),
            parameters={
                "machine_name": "g1",
                "lane": "gpu",
                "admission_role": "primary",
                "free_capacity": 1,
                **({"ranked_continuation": dict(cont)} if cont else {}),
            },
        )
        envelope = ProjectIOResult(
            request=req,
            status="completed",
            reason_code=None,
            completed_at=utc_now(),
            evidence={
                "scheduling_model": "ranked_queue_v1",
                "outcome": "none",
                "reason": "slice_exhausted",
                "candidate": None,
                "continuation": dict(next_cont),
                "witness": dict(res.witness) if res.witness is not None else None,
                "source_revisions": {"ready_v3_index": int((res.witness or {}).get("index_revision", 0))},
                "cursor": None,
            },
        )
        frame_bytes = len(
            json.dumps(envelope.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        )
        assert frame_bytes < PROJECT_IO_MAX_RECORD_BYTES
        cont = next_cont
    else:
        raise AssertionError("select_next did not converge within 32 slices")


def test_locked_validation_prioritizes_revision_and_generation_over_pause(tmp_path: Path) -> None:
    from dataclasses import replace

    from qqtools.plugins.qexp.runtime.task_queue_controls import pause_tasks
    from qqtools.plugins.qexp.runtime.tasks import load_task

    cfg = _make_project(tmp_path)
    task = submit_specs(
        cfg, [{"command": ["echo", "test"], "working_directory": str(cfg.project_root), "requested_gpus": 1}]
    )[0]
    provider = RankedV1QueueProvider()
    view = MachineView(machine_name="g1", visible_gpus=(0,), unreserved_gpu_capacity=1)
    selection = provider.select_next(
        ProjectReadContext(config=cfg),
        SelectionContext(
            machine_name="g1", lane="gpu", admission_role="primary", binding_generation="gen-1", free_capacity=1
        ),
        view,
    )
    assert isinstance(selection.outcome, Selected)
    pause_tasks(cfg, [task.task_id])
    paused = load_task(cfg, task.task_id)
    locked = LockedMutationContext(config=cfg, lock_scope=("claim",))
    candidate = selection.outcome.candidate
    revised = replace(candidate, task_revision=paused.meta["revision"])
    for observed, expected in (
        (candidate, "task_changed"),
        (revised, "ready_changed"),
        (replace(revised, ready_generation=paused.ready_generation), "candidate_stale"),
    ):
        result = provider.validate_candidate_locked(locked, observed, selection.outcome.queue_evidence, view)
        assert not result.valid
        assert result.reason == expected
