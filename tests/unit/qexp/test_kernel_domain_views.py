"""Unit tests for qexp kernel domain views and controlled scheduling mutations."""

from __future__ import annotations

from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.runtime.dependencies import dependency_gate
from qqtools.plugins.qexp.runtime.placement import (
    TaskPlacement,
    base_placement,
    effective_dispatch_eligibility,
    post_transition_eligibility,
)
from qqtools.plugins.qexp.runtime.records import TaskRecord, TaskSpec, new_group, new_worker_member, utc_now
from qqtools.plugins.qexp.runtime.scheduling_mutations import (
    GatherOverlay,
    RankedSchedulingState,
    build_placement,
    build_scheduling,
    clear_gather_overlay,
    pause_task_scheduling,
    reorder_task_rank,
    reset_task_for_retry,
    resume_task_scheduling,
    retire_task_scheduling,
    set_gather_overlay,
    update_task_placement,
)
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.runtime.upgrade.ranked_queue_activation import activate_ranked_queue


def _make_project(tmp_path: Path, machine: str = "g1") -> RootConfig:
    cfg = init_shared_root(tmp_path / "proj" / ".qexp", machine, runtime_root=tmp_path / "runtime")
    activate_ranked_queue(cfg)
    return cfg


def _make_task(
    tmp_path: Path,
    task_id: str = "task00000001",
    *,
    group_name: str | None = "grp",
    placement_mode: str | None = None,
    placement_machines: list[str] | None = None,
    requested_gpus: int = 1,
    depends_on: list[str] | None = None,
    rank: int = 10,
) -> TaskRecord:
    task = TaskRecord.new_ranked(
        task_id=task_id,
        machine="g1",
        spec=TaskSpec(command=["echo", task_id], working_directory=str(tmp_path), requested_gpus=requested_gpus),
        queue_rank=rank,
        group_name=group_name,
        placement_mode=placement_mode,
        placement_machines=placement_machines,
        depends_on_task_ids=depends_on,
    )
    task.ready_generation = 1
    return task


def _make_group(
    *,
    dispatch_state: str = "active",
    workers: dict[str, dict[str, object]] | None = None,
) -> dict[str, object]:
    if workers is None:
        workers = {
            "g1": new_worker_member(scheduling_role="primary", gpu_limit_gpus=4),
            "g2": new_worker_member(scheduling_role="borrow", gpu_limit_gpus=2),
        }
    doc = new_group("grp", "g1")
    doc["group"]["dispatch_state"] = dispatch_state
    doc["group"]["worker_set"] = workers
    return doc


def test_real_task_persistence_and_historical_terminal_scheduling_none(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path)
    queued = _make_task(
        tmp_path, "task00000001", group_name="grp", placement_mode="machines", placement_machines=["g2", "g1"]
    )
    set_gather_overlay(queued, GatherOverlay(gather_id="g-1", target_machine="g2", generation=1))
    save_task(cfg, queued)

    reloaded = load_task(cfg, "task00000001")
    assert reloaded is not None
    assert base_placement(reloaded) == TaskPlacement(mode="machines", machines=("g1", "g2"))
    assert reloaded.gather_target == "g2"

    # Historical terminal record with scheduling=None persists and reloads cleanly.
    terminal = _make_task(
        tmp_path, "task00000002", group_name=None, placement_mode="machines", placement_machines=["g1"]
    )
    terminal.state = {"projection": "succeeded", "reason": None, "phase_changed_at": utc_now()}
    terminal.scheduling = None
    terminal.ready_generation = 4
    save_task(cfg, terminal)

    reloaded_terminal = load_task(cfg, "task00000002")
    assert reloaded_terminal is not None
    assert reloaded_terminal.scheduling is None
    assert reloaded_terminal.is_paused is False
    assert reloaded_terminal.queue_rank is None
    assert base_placement(reloaded_terminal) == TaskPlacement(mode="machines", machines=("g1",))
    assert RankedSchedulingState.from_task(reloaded_terminal) is None
    assert retire_task_scheduling(reloaded_terminal) == 4
    assert reloaded_terminal.scheduling is None
    assert effective_dispatch_eligibility(reloaded_terminal, None, "g1") is False


def test_effective_dispatch_eligibility_and_dependency_gate_separation(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path)
    prereq = _make_task(tmp_path, "task_prereq", group_name=None)
    save_task(cfg, prereq)

    dependent = _make_task(
        tmp_path,
        "task_dep",
        group_name="grp",
        placement_mode="group",
        requested_gpus=2,
        depends_on=["task_prereq"],
    )
    save_task(cfg, dependent)
    group = _make_group()

    # effective_dispatch_eligibility intentionally ignores dependency gates; callers compose dependencies.py.
    assert effective_dispatch_eligibility(dependent, group, "g1") is True
    assert effective_dispatch_eligibility(dependent, group, "g2") is True
    assert dependency_gate(cfg, dependent).is_ready is False

    # Pause, Gather overlay, group pause, worker gpu_limit, and cancellation/claim gates are enforced.
    pause_task_scheduling(dependent, paused_at="2026-12-14T00:00:00Z")
    assert effective_dispatch_eligibility(dependent, group, "g1") is False

    resume_task_scheduling(dependent)
    set_gather_overlay(dependent, {"gather_id": "g-9", "target_machine": "g2", "generation": 1})
    assert effective_dispatch_eligibility(dependent, group, "g1") is False
    assert effective_dispatch_eligibility(dependent, group, "g2") is True

    clear_gather_overlay(dependent)
    assert effective_dispatch_eligibility(dependent, _make_group(dispatch_state="paused"), "g1") is False

    tight_group = _make_group(
        workers={
            "g1": new_worker_member(scheduling_role="primary", gpu_limit_gpus=1),
            "g2": {**new_worker_member(scheduling_role="primary", gpu_limit_gpus=4), "state": "inactive"},
        }
    )
    assert effective_dispatch_eligibility(dependent, tight_group, "g1") is False
    assert effective_dispatch_eligibility(dependent, tight_group, "g2") is False


def test_post_transition_eligibility_ignores_pause_and_gather_overlays(tmp_path: Path) -> None:
    task = _make_task(tmp_path, "task_pool", group_name="grp", placement_mode="group", requested_gpus=2)
    pause_task_scheduling(task, paused_at="2026-12-14T00:00:00Z")
    set_gather_overlay(task, GatherOverlay(gather_id="g-1", target_machine="g1", generation=1))
    group = _make_group()

    # Even though paused and gathered onto g1, structural post-transition eligibility still sees g2 as viable.
    assert post_transition_eligibility(task, group, exclude_machine="g1") is True
    assert post_transition_eligibility(task, group, exclude_machine="g2") is True

    only_small_g2 = _make_group(
        workers={
            "g1": new_worker_member(scheduling_role="primary", gpu_limit_gpus=4),
            "g2": new_worker_member(scheduling_role="borrow", gpu_limit_gpus=1),
        }
    )
    assert post_transition_eligibility(task, only_small_g2, exclude_machine="g1") is False


def test_scheduling_mutations_canonical_outputs_and_generation_rules(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path)
    assert build_placement("group", group_name="grp") == {"mode": "group", "machines": []}
    assert build_placement("machines", ["g2", "g1", "g2"]) == {"mode": "machines", "machines": ["g1", "g2"]}
    assert build_scheduling(42) == {"queue_rank": 42, "paused": False, "paused_at": None, "gather": None}

    with pytest.raises(ValueError, match="standalone ungrouped"):
        build_placement("group", group_name=None)

    task = _make_task(tmp_path, "task_mut", group_name="grp", placement_mode="group", rank=5)
    assert task.ready_generation == 1

    gen = pause_task_scheduling(task, paused_at="2026-12-14T01:00:00Z")
    assert gen == 2
    assert task.scheduling == {
        "queue_rank": 5,
        "paused": True,
        "paused_at": "2026-12-14T01:00:00Z",
        "gather": None,
    }
    assert task.state["reason"] == "task_paused"

    gen = reorder_task_rank(task, 17)
    assert gen == 3
    assert task.scheduling["queue_rank"] == 17
    assert task.scheduling["paused"] is True

    gen = set_gather_overlay(task, GatherOverlay(gather_id="g-2", target_machine="g2", generation=2))
    assert gen == 4
    assert task.gather_target == "g2"

    gen = resume_task_scheduling(task)
    assert gen == 5
    assert task.scheduling["paused"] is False
    assert task.scheduling["paused_at"] is None
    assert task.scheduling["gather"] == {"gather_id": "g-2", "target_machine": "g2", "generation": 2}
    assert task.state["reason"] is None

    gen = update_task_placement(task, {"mode": "machines", "machines": ["g2", "g1"]})
    assert gen == 6
    assert task.placement == {"mode": "machines", "machines": ["g1", "g2"]}

    gen = reset_task_for_retry(task, queue_rank=99)
    assert gen == 7
    assert task.scheduling == {"queue_rank": 99, "paused": False, "paused_at": None, "gather": None}

    # Cancel / terminal retirement preserves ready_generation and clears active pause/gather overlays.
    pause_task_scheduling(task, paused_at="2026-12-14T02:00:00Z")
    set_gather_overlay(task, GatherOverlay(gather_id="g-3", target_machine="g1", generation=1))
    assert task.ready_generation == 9
    assert retire_task_scheduling(task) == 9
    assert task.ready_generation == 9
    assert task.scheduling == {"queue_rank": 99, "paused": False, "paused_at": None, "gather": None}

    save_task(cfg, task)
    reloaded = load_task(cfg, "task_mut")
    assert reloaded is not None
    assert reloaded.to_dict()["task"]["scheduling"] == {
        "queue_rank": 99,
        "paused": False,
        "paused_at": None,
        "gather": None,
    }

    # Terminal scheduling=None records reject queue-control mutations.
    task.scheduling = None
    for fn in (
        lambda: pause_task_scheduling(task),
        lambda: resume_task_scheduling(task),
        lambda: reorder_task_rank(task, 1),
        lambda: set_gather_overlay(task, {"gather_id": "g-x", "target_machine": "g1", "generation": 1}),
        lambda: clear_gather_overlay(task),
    ):
        with pytest.raises(ValueError, match="lacks ranked scheduling state"):
            fn()
