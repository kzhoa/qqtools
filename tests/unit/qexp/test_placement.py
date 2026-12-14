from pathlib import Path

import pytest

from qqtools.plugins.qexp.domain.policies import group_allows, task_machine_matches
from qqtools.plugins.qexp.runtime.records import TaskRecord, TaskSpec, new_group, new_worker_member


def _task(tmp_path: Path, *, mode: str, machines: list[str] | None = None) -> TaskRecord:
    return TaskRecord.new_ranked(
        task_id="task-1",
        machine="g3",
        spec=TaskSpec(["true"], str(tmp_path), 1),
        queue_rank=1,
        group_name="exp",
        placement_mode=mode,
        placement_machines=machines,
    )


def _group(*, dispatch_state: str = "active") -> dict:
    group = new_group("exp", "g3")
    group["group"]["dispatch_state"] = dispatch_state
    group["group"]["worker_set"] = {machine: new_worker_member() for machine in ("g2", "g3", "g4")}
    return group


def test_single_machine_placement_allows_only_pinned_machine(tmp_path: Path):
    task = _task(tmp_path, mode="machines", machines=["g3"])

    assert task_machine_matches(task, "g3")
    assert not task_machine_matches(task, "g2")


def test_explicit_machine_subset_allows_listed_machines_only(tmp_path: Path):
    task = _task(tmp_path, mode="machines", machines=["g2", "g3"])

    assert task_machine_matches(task, "g3")
    assert task_machine_matches(task, "g2")
    assert not task_machine_matches(task, "g4")


@pytest.mark.parametrize("machine", ["g2", "g3", "g4"])
def test_group_pool_placement_allows_group_candidates(tmp_path: Path, machine: str):
    task = _task(tmp_path, mode="group")

    assert task_machine_matches(task, machine)
    assert group_allows(_group(), task, machine)


@pytest.mark.parametrize("machine", ["g2", "g3"])
def test_paused_group_rejects_targeted_workers(tmp_path: Path, machine: str):
    task = _task(tmp_path, mode="machines", machines=["g2", "g3"])

    assert not group_allows(_group(dispatch_state="paused"), task, machine)


@pytest.mark.parametrize("machine", ["g2", "g3"])
def test_inactive_worker_rejects_targeted_workers(tmp_path: Path, machine: str):
    task = _task(tmp_path, mode="machines", machines=["g2", "g3"])
    group = _group()
    group["group"]["worker_set"][machine]["state"] = "draining"

    assert not group_allows(group, task, machine)
