from __future__ import annotations

import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent import dispatch_loop as machine_agent
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.lifecycle import dispatch_machine_cycle_locked
from qqtools.plugins.qexp.agent.project_io.controller import ProjectIOController
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
from qqtools.plugins.qexp.agent.working_set import SERVICE_LANES
from qqtools.plugins.qexp.commands.group import change_worker, create_group
from qqtools.plugins.qexp.commands.task import cancel, edit_dependencies
from qqtools.plugins.qexp.executor import LaunchHandle, LaunchHandoff
from qqtools.plugins.qexp.runtime import group_namespace
from qqtools.plugins.qexp.runtime.paths import shared_paths, task_path
from qqtools.plugins.qexp.runtime.ready_v3 import (
    bucket_address_for_task,
    compact_bucket_stale_entries,
    ready_v3_owner_manifest_path,
    ready_v3_owners_path,
    ready_v3_state_path,
    verify_ranked_bucket_membership,
)
from qqtools.plugins.qexp.runtime.resources.cpu_lane import reserve_cpu, set_cpu_lane_capacity
from qqtools.plugins.qexp.runtime.resources.reservations import attach, reconcile_snapshot, reserve
from qqtools.plugins.qexp.runtime.store import atomic_replace, iter_json, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.runtime.work_budget import AdaptiveBatchSizer, SliceBudget, WorkBudgetPolicy
from qqtools.plugins.qexp.scheduling import ranked_dispatch
from qqtools.plugins.qexp.scheduling.ranked_dispatch import (
    observe_ranked_candidate,
    probe_ranked_primary_demand,
    verify_ranked_primary_emptiness,
)
from tests.helpers.qexp.scheduling import attached_project_io_executor, claim_task, run_isolated_dispatch_until

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


class _RecordingExecutor:
    def __init__(self) -> None:
        self.launched: list[str] = []

    def launch_attempt(self, _cfg, task_id, _attempt) -> None:
        self.launched.append(task_id)

    def initiate_authorized_attempt(self, cfg, *, claim_identity, launch_id, launch_handoff_timeout_seconds=None):
        task_id = claim_identity["task_id"]
        attempt_id = claim_identity["attempt_id"]
        self.launched.append(task_id)
        intent = cfg.runtime_root / "launch-intents" / f"{attempt_id}.json"
        intent.parent.mkdir(parents=True, exist_ok=True)
        intent.touch()
        process = SimpleNamespace(pid=4321, poll=lambda: None)
        handle = LaunchHandle("detached", process, runner_process=process)
        return handle, LaunchHandoff(attempt_id, intent, time.monotonic() + 60.0, handle)


class _BatchedRecordingExecutor(_RecordingExecutor):
    def __init__(self) -> None:
        super().__init__()
        self.waited_attempt_ids: list[str] = []

    def initiate_attempt(self, cfg, task_id, attempt):
        self.launched.append(task_id)
        return "runner", LaunchHandoff(attempt.attempt_id, cfg.runtime_root / "unused", float("inf"))

    def initiate_authorized_attempt(self, cfg, *, claim_identity, launch_id, launch_handoff_timeout_seconds=None):
        task_id = claim_identity["task_id"]
        attempt_id = claim_identity["attempt_id"]
        self.launched.append(task_id)
        process = SimpleNamespace(pid=4321, poll=lambda: None)
        handle = LaunchHandle("detached", process, runner_process=process)
        return handle, LaunchHandoff(attempt_id, cfg.runtime_root / "unused", float("inf"), handle)

    def wait_for_launch_handoffs(self, handoffs):
        raise AssertionError(f"machine launch handoffs must never block: {handoffs!r}")


def _borrow_project(tmp_path: Path, work: Path):
    cfg = init_shared_root(tmp_path / "borrow" / ".qexp", "gpu-1", runtime_root=tmp_path / "borrow-rt")
    create_group(cfg, "borrow-group")
    change_worker(cfg, "borrow-group", "gpu-1", "set", role="borrow")
    task = submit(
        cfg,
        ["echo", "borrow"],
        group="borrow-group",
        working_dir=work,
    )
    return cfg, task


def _probe_ranked_until_terminal(
    cfg,
    *,
    machine_name: str,
    lane: str = "gpu",
    visible_capacity: int = 1,
    free_capacity: int = 1,
    group_gpu_usage: Mapping[str, int] | None = None,
    budget_policy: WorkBudgetPolicy | None = None,
    max_evaluations: int = 64,
    max_slices: int = 24,
) -> dict:
    probe_state = None
    last: dict = {"demand": "unresolved"}
    for _ in range(max_slices):
        budget = SliceBudget(budget_policy, clock_ns=lambda: 0) if budget_policy is not None else None
        last = probe_ranked_primary_demand(
            cfg,
            machine_name=machine_name,
            lane=lane,
            visible_capacity=visible_capacity,
            free_capacity=free_capacity,
            group_gpu_usage=group_gpu_usage,
            probe_state=probe_state,
            max_evaluations=max_evaluations,
            budget=budget,
        )
        if last["demand"] != "unresolved" or last.get("probe_state") is None:
            return last
        probe_state = last["probe_state"]
    return last


def test_machine_agent_admits_borrow_only_after_no_primary_demand(
    tmp_path: Path,
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    cfg, task = _borrow_project(tmp_path, work)

    runtime = MachineRuntime(tmp_path / "machine-runtime")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    executor = _RecordingExecutor()

    with attached_project_io_executor(runtime):
        results = run_isolated_dispatch_until(
            runtime,
            lambda items: any(item["launched"] == [task.task_id] for item in items),
            available_gpus=[0],
            executor=executor,
        )

    assert results == [
        {
            "project_id": binding.project_id,
            "launched": [task.task_id],
            "status": "dispatched",
        }
    ]
    assert executor.launched == [task.task_id]


def _retire_bindings(runtime: MachineRuntime, bindings) -> None:
    """Build dormant residency through the real asynchronous consumer protocol."""
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    controller = ProjectIOController(runtime, executor)
    deadline = time.monotonic() + 30
    acknowledged = set()
    try:
        while time.monotonic() < deadline:
            revision, registered = runtime.load_registry_snapshot()
            machine_agent._advance_activation_working_set(runtime, controller, revision, registered)
            for binding in bindings:
                state = runtime.working_set._states[runtime.working_set._identity(binding)]
                if state.activation_observed and binding not in acknowledged:
                    for lane in SERVICE_LANES:
                        turn = runtime.working_set.begin_turn(binding, lane)
                        assert not runtime.working_set.acknowledge(turn, quiescent=True)
                    acknowledged.add(binding)
            if all(
                runtime.working_set._states[runtime.working_set._identity(binding)].state == "dormant"
                for binding in bindings
            ):
                return
            time.sleep(0.02)
        raise AssertionError("activation consumer acknowledgements did not retire bindings")
    finally:
        executor.shutdown()


def test_machine_agent_denies_borrow_while_enabled_bindings_are_dormant(
    tmp_path: Path,
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    borrow_cfg, borrow_task = _borrow_project(tmp_path, work)
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    borrow_binding = runtime.add_binding(borrow_cfg.shared_root, borrow_cfg.machine_name)
    dormant = []
    for index in range(5):
        cfg = init_shared_root(
            tmp_path / f"primary-{index}" / ".qexp",
            "gpu-1",
            runtime_root=tmp_path / f"primary-{index}-rt",
        )
        dormant.append(runtime.add_binding(cfg.shared_root, cfg.machine_name))

    registry_revision, registry_snapshot = runtime.load_registry_snapshot()
    runtime.working_set.reconcile(registry_snapshot, revision=registry_revision)
    _retire_bindings(runtime, dormant)

    assert runtime.working_set.snapshot()["dormant_bindings"] == 5

    executor = _RecordingExecutor()
    with attached_project_io_executor(runtime):
        run_isolated_dispatch_until(
            runtime,
            lambda _items: (
                runtime.authority_ready_generations.get(borrow_binding.project_id)
                == borrow_binding.registration_generation
            ),
            available_gpus=[0],
            executor=executor,
        )

    assert executor.launched == []
    assert runtime.working_set.snapshot()["dormant_bindings"] >= 1
    assert (
        read_json(borrow_cfg.shared_root / "tasks" / f"{borrow_task.task_id}.json")["task"]["state"]["projection"]
        == "queued"
    )


def test_dormant_population_does_not_drive_dispatch_truth_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    bindings = []
    for index in range(40):
        cfg = init_shared_root(
            tmp_path / f"project-{index}" / ".qexp",
            "gpu-1",
            runtime_root=tmp_path / f"project-{index}-runtime",
        )
        bindings.append(runtime.add_binding(cfg.shared_root, cfg.machine_name))
    registry_revision, registry_snapshot = runtime.load_registry_snapshot()
    runtime.working_set.reconcile(registry_snapshot, revision=registry_revision)
    _retire_bindings(runtime, bindings)

    original_status = runtime.registration_status
    original_eligible = runtime.binding_write_eligible
    reads = {"registration": 0, "eligibility": 0}

    def counted_status(binding):
        reads["registration"] += 1
        return original_status(binding)

    def counted_eligible(binding, *args, **kwargs):
        reads["eligibility"] += 1
        return original_eligible(binding, *args, **kwargs)

    monkeypatch.setattr(runtime, "registration_status", counted_status)
    monkeypatch.setattr(runtime, "binding_write_eligible", counted_eligible)

    with attached_project_io_executor(runtime):
        assert (
            dispatch_machine_cycle_locked(
                runtime,
                available_gpus=[],
                supervise=False,
                publish_snapshots=False,
            )
            == []
        )
    assert reads["registration"] <= 4
    assert reads["eligibility"] <= 4
    assert runtime.working_set.snapshot()["dormant_bindings"] == len(bindings)


def test_temporary_primary_dependency_gate_is_rechecked_before_borrowing(
    tmp_path: Path,
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    prereq = submit(cfg, ["echo", "prereq"], task_id="prereq000001", working_dir=work)
    prereq_rec = load_task(cfg, prereq.task_id)
    prereq_rec.state["projection"] = "running"
    save_task(cfg, prereq_rec)
    task = submit(
        cfg,
        ["echo", "primary"],
        task_id="prmary986a00",
        working_dir=work,
        depends_on_task_ids=[prereq.task_id],
    )

    first = probe_ranked_primary_demand(
        cfg,
        machine_name="gpu-1",
        lane="gpu",
        visible_capacity=1,
        free_capacity=1,
    )
    # Dependency waiting needs revisiting, but is not primary resource demand
    # and therefore must not block a borrow admission.
    assert first["demand"] == "no_primary_demand"
    assert first["emptiness_witness"] is not None

    edit_dependencies(cfg, task.task_id, [])
    assert verify_ranked_primary_emptiness(cfg, first["emptiness_witness"]) is False
    second = probe_ranked_primary_demand(
        cfg,
        machine_name="gpu-1",
        lane="gpu",
        visible_capacity=1,
        free_capacity=1,
    )
    assert second["demand"] == "runnable_now"


def test_primary_probe_retains_dependency_recheck_across_budgeted_batches(
    tmp_path: Path,
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    prereq = submit(cfg, ["echo", "prereq"], task_id="prereq000002", working_dir=work)
    prereq_rec = load_task(cfg, prereq.task_id)
    prereq_rec.state["projection"] = "running"
    save_task(cfg, prereq_rec)
    first_task = submit(
        cfg,
        ["echo", "first"],
        task_id="frsta7930000",
        working_dir=work,
        depends_on_task_ids=[prereq.task_id],
    )
    submit(
        cfg,
        ["echo", "second"],
        task_id="secnd1636000",
        working_dir=work,
        depends_on_task_ids=[prereq.task_id],
    )

    incomplete = probe_ranked_primary_demand(
        cfg,
        machine_name="gpu-1",
        lane="gpu",
        visible_capacity=1,
        free_capacity=1,
        max_evaluations=1,
    )
    assert incomplete["demand"] == "unresolved"
    assert incomplete["probe_state"] is not None

    completed = probe_ranked_primary_demand(
        cfg,
        machine_name="gpu-1",
        lane="gpu",
        visible_capacity=1,
        free_capacity=1,
        probe_state=incomplete["probe_state"],
        max_evaluations=64,
    )
    assert completed["demand"] == "no_primary_demand"
    assert completed["emptiness_witness"] is not None

    edit_dependencies(cfg, first_task.task_id, [])
    assert verify_ranked_primary_emptiness(cfg, completed["emptiness_witness"]) is False
    rechecked = probe_ranked_primary_demand(
        cfg,
        machine_name="gpu-1",
        lane="gpu",
        visible_capacity=1,
        free_capacity=1,
    )
    assert rechecked["demand"] == "runnable_now"


@pytest.mark.parametrize("is_dependency_first", [True, False])
def test_dependency_rechecks_do_not_starve_later_project_baseline_scans(
    tmp_path: Path,
    is_dependency_first: bool,
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    dependency_cfg = init_shared_root(
        tmp_path / "dependencies" / ".qexp", "gpu-1", runtime_root=tmp_path / "dependencies-rt"
    )
    create_group(dependency_cfg, "dependencies")
    for index in range(3):
        parent = submit(
            dependency_cfg,
            ["echo", "parent"],
            task_id=f"p{index:011d}",
            group="dependencies",
            working_dir=work,
        )
        submit(
            dependency_cfg,
            ["echo", "child"],
            task_id=f"c{index:011d}",
            group="dependencies",
            working_dir=work,
            depends_on_task_ids=[parent.task_id],
        )
        cancel(dependency_cfg, parent.task_id)
    borrow_cfg, _ = _borrow_project(tmp_path, work)
    borrow_parent = submit(
        borrow_cfg,
        ["echo", "borrow-parent"],
        task_id="brrwpare75da",
        group="borrow-group",
        working_dir=work,
    )
    submit(
        borrow_cfg,
        ["echo", "borrow-child"],
        task_id="brrwchd08ec0",
        group="borrow-group",
        working_dir=work,
        depends_on_task_ids=[borrow_parent.task_id],
    )
    cancel(borrow_cfg, borrow_parent.task_id)

    ordered_cfgs = [dependency_cfg, borrow_cfg] if is_dependency_first else [borrow_cfg, dependency_cfg]
    budget_policy = WorkBudgetPolicy(record_hard_limit=2, operation_hard_limit=24, initial_batch_size=1)

    for _round in range(3):
        for target_cfg in ordered_cfgs:
            res = _probe_ranked_until_terminal(
                target_cfg,
                machine_name="gpu-1",
                lane="gpu",
                visible_capacity=1,
                free_capacity=1,
                budget_policy=budget_policy,
                max_evaluations=2,
            )
            assert res["demand"] == "no_primary_demand"


def test_dependency_recheck_advances_past_a_still_blocked_first_candidate(
    tmp_path: Path,
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    create_group(cfg, "dependencies")
    children = []
    for index in range(3):
        parent = submit(
            cfg,
            ["echo", "parent"],
            task_id=f"p{index:011d}",
            group="dependencies",
            working_dir=work,
        )
        children.append(
            submit(
                cfg,
                ["echo", "child"],
                task_id=f"c{index:011d}",
                group="dependencies",
                working_dir=work,
                depends_on_task_ids=[parent.task_id],
            )
        )
        cancel(cfg, parent.task_id)

    budget_policy = WorkBudgetPolicy(record_hard_limit=16, operation_hard_limit=64, initial_batch_size=1)
    completed = _probe_ranked_until_terminal(
        cfg,
        machine_name="gpu-1",
        lane="gpu",
        visible_capacity=1,
        free_capacity=1,
        budget_policy=budget_policy,
    )
    assert completed["demand"] == "no_primary_demand"

    edit_dependencies(cfg, children[-1].task_id, [])
    res = _probe_ranked_until_terminal(
        cfg,
        machine_name="gpu-1",
        lane="gpu",
        visible_capacity=1,
        free_capacity=1,
        budget_policy=budget_policy,
    )
    assert res["demand"] == "runnable_now"


@pytest.mark.parametrize("ready_index", [0, 2])
@pytest.mark.parametrize("lane", ["gpu", "cpu"])
def test_dependency_recheck_retains_aggregation_demand(
    tmp_path: Path,
    ready_index: int,
    lane: str,
) -> None:
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    create_group(cfg, "dependencies")
    change_worker(cfg, "dependencies", "gpu-1", "set", role="primary")
    parent = submit(cfg, ["echo", "parent"], task_id="parente47100", group="dependencies", working_dir=tmp_path)
    for index in range(3):
        child = submit(
            cfg,
            ["echo", "child"],
            task_id=f"c{index:011d}",
            group="dependencies",
            working_dir=tmp_path,
            depends_on_task_ids=[parent.task_id],
            requested_gpus=2 if lane == "gpu" else 0,
            requested_cpus=2 if lane == "cpu" else None,
        )
        child_rec = load_task(cfg, child.task_id)
        child_rec.scheduling["gather"] = {"gather_id": f"gth_{index:032x}", "target_machine": "gpu-1", "generation": 1}
        save_task(cfg, child_rec)
    cancel(cfg, parent.task_id)

    def probe(free: list[int]) -> dict:
        return probe_ranked_primary_demand(
            cfg,
            machine_name="gpu-1",
            lane=lane,
            visible_capacity=2,
            free_capacity=len(free),
            budget=SliceBudget(WorkBudgetPolicy(), clock_ns=lambda: 0),
        )

    assert probe([0])["demand"] == "no_primary_demand"
    edit_dependencies(cfg, f"c{ready_index:011d}", [])
    assert probe([0])["demand"] == "waiting_for_aggregation"
    assert probe([0, 1])["demand"] == "runnable_now"
    cancel(cfg, f"c{ready_index:011d}")
    assert probe([0])["demand"] == "no_primary_demand"


def test_dependency_recheck_rounds_are_independent_between_lanes(tmp_path: Path) -> None:
    cfgs = []
    for index in range(2):
        cfg = init_shared_root(tmp_path / str(index) / ".qexp", "gpu-1", runtime_root=tmp_path / f"rt-{index}")
        create_group(cfg, "dependencies")
        parent = submit(
            cfg,
            ["echo", "parent"],
            task_id="parente47100",
            group="dependencies",
            working_dir=tmp_path,
        )
        for lane in ("gpu", "cpu"):
            submit(
                cfg,
                ["echo", lane],
                task_id="000000000001" if lane == "gpu" else "000000000002",
                group="dependencies",
                working_dir=tmp_path,
                depends_on_task_ids=[parent.task_id],
                requested_gpus=1 if lane == "gpu" else 0,
                requested_cpus=1 if lane == "cpu" else None,
            )
        cancel(cfg, parent.task_id)
        cfgs.append(cfg)

    def probe_all(lane: str) -> str:
        for cfg in cfgs:
            res = probe_ranked_primary_demand(
                cfg,
                machine_name="gpu-1",
                lane=lane,
                visible_capacity=1,
                free_capacity=1,
            )
            if res["demand"] != "no_primary_demand":
                return res["demand"]
        return "no_primary_demand"

    for lane in ("gpu", "cpu"):
        assert probe_all(lane) == "no_primary_demand"
    last_cfg = cfgs[-1]
    for lane in ("gpu", "cpu"):
        edit_dependencies(last_cfg, "000000000001" if lane == "gpu" else "000000000002", [])
    assert {lane for lane in ("gpu", "cpu") if probe_all(lane) == "runnable_now"} == {"gpu", "cpu"}


def test_direct_borrow_claim_requires_machine_agent_admission(
    tmp_path: Path,
) -> None:
    from qqtools.plugins.qexp.domain.attempt_invariants import offer_matches_claim_candidate

    work = tmp_path / "work"
    work.mkdir()
    cfg, task = _borrow_project(tmp_path, work)
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)

    assert not offer_matches_claim_candidate(
        {
            "task_id": task.task_id,
            "attempt_id": f"{task.task_id}-attempt-1",
            "attempt_number": 1,
            "fencing_token": 1,
            "lane": "gpu",
            "group_name": "borrow-group",
            "group_dispatch_epoch": 1,
            "group_worker_set_epoch": 1,
            "worker_state_epoch": 1,
            "worker_scheduling_role": "borrow",
            "gpu_limit_gpus": None,
        },
        {
            "project_id": binding.project_id,
            "shared_root": str(cfg.shared_root),
            "registration_generation": binding.registration_generation,
            "task_id": task.task_id,
            "attempt_id": f"{task.task_id}-attempt-1",
            "attempt_number": 1,
            "fencing_token": 1,
            "lane": "gpu",
            "gpu_ids": [0],
            "cpu_slots": 0,
            "admitted_as_borrow": False,
        },
        project_id=binding.project_id,
        shared_root=str(cfg.shared_root),
        registration_generation=binding.registration_generation,
        admission_role="primary",
    )


def test_regular_dispatch_reports_borrow_admission_requirement(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.domain.attempt_invariants import offer_matches_claim_candidate

    work = tmp_path / "work"
    work.mkdir()
    cfg, task = _borrow_project(tmp_path, work)
    assert offer_matches_claim_candidate(
        {
            "task_id": task.task_id,
            "attempt_id": f"{task.task_id}-attempt-1",
            "attempt_number": 1,
            "fencing_token": 1,
            "lane": "gpu",
            "group_name": "borrow-group",
            "group_dispatch_epoch": 1,
            "group_worker_set_epoch": 1,
            "worker_state_epoch": 1,
            "worker_scheduling_role": "borrow",
            "gpu_limit_gpus": None,
        },
        {
            "reservation_id": "res-1",
            "project_id": "proj",
            "shared_root": str(cfg.shared_root),
            "registration_generation": "gen-1",
            "task_id": task.task_id,
            "attempt_id": f"{task.task_id}-attempt-1",
            "attempt_number": 1,
            "fencing_token": 1,
            "lane": "gpu",
            "gpu_ids": [0],
            "cpu_slots": 0,
            "admitted_as_borrow": True,
            "group_name": "borrow-group",
            "group_dispatch_epoch": 1,
            "group_worker_set_epoch": 1,
            "worker_state_epoch": 1,
            "worker_scheduling_role": "borrow",
            "gpu_limit_gpus": None,
        },
        project_id="proj",
        shared_root=str(cfg.shared_root),
        registration_generation="gen-1",
        admission_role="borrow",
    )


def test_borrow_emptiness_witness_is_invalidated_by_primary_mutation(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    cfg, _task = _borrow_project(tmp_path, work)
    empty_res = probe_ranked_primary_demand(
        cfg,
        machine_name="gpu-1",
        lane="gpu",
        visible_capacity=1,
        free_capacity=1,
    )
    assert empty_res["demand"] == "no_primary_demand"
    witness = empty_res["emptiness_witness"]
    assert witness is not None
    assert verify_ranked_primary_emptiness(cfg, witness) is True

    # Submitting a primary task bumps index_revision & activation watermark, invalidating the witness.
    submit(cfg, ["echo", "primary"], working_dir=work)
    assert verify_ranked_primary_emptiness(cfg, witness) is False


def test_primary_probe_skips_borrow_only_group_buckets_without_loading_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    cfg, _task = _borrow_project(tmp_path, work)

    def fail_if_task_is_loaded(*_args, **_kwargs):
        raise AssertionError("borrow-only group tasks must not be loaded by primary probe")

    monkeypatch.setattr(ranked_dispatch, "load_task", fail_if_task_is_loaded)
    res = probe_ranked_primary_demand(
        cfg,
        machine_name="gpu-1",
        lane="gpu",
        visible_capacity=1,
        free_capacity=1,
    )
    assert res["demand"] == "no_primary_demand"


def test_primary_probe_accepts_empty_initialized_project(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    res = probe_ranked_primary_demand(
        cfg,
        machine_name="gpu-1",
        lane="gpu",
        visible_capacity=1,
        free_capacity=1,
    )
    assert res["demand"] == "no_primary_demand"
    assert res["emptiness_witness"] is not None


@pytest.mark.parametrize("damage", ["state", "owners", "manifest"])
def test_damaged_ready_v3_fails_closed_in_primary_probe(tmp_path: Path, damage: str) -> None:
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    submit(cfg, ["echo", "primary"], task_id="prmaryta8238", working_dir=tmp_path)
    if damage == "state":
        ready_v3_state_path(cfg.shared_root).unlink()
    elif damage == "owners":
        ready_v3_owners_path(cfg.shared_root).unlink()
    else:
        ready_v3_owner_manifest_path(cfg.shared_root, "machine.gpu-1").unlink()

    res = probe_ranked_primary_demand(
        cfg,
        machine_name="gpu-1",
        lane="gpu",
        visible_capacity=1,
        free_capacity=1,
    )
    assert res["demand"] == "unresolved"


def test_primary_probe_skips_demand_that_exceeds_remaining_group_gpu_limit(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    create_group(cfg, "workers")
    change_worker(cfg, "workers", "gpu-1", "set", gpu_limit_gpus=1, has_gpu_limit=True)
    submit(
        cfg,
        ["echo", "primary"],
        group="workers",
        task_id="prmaryta8238",
        working_dir=work,
    )

    res = probe_ranked_primary_demand(
        cfg,
        machine_name="gpu-1",
        lane="gpu",
        visible_capacity=2,
        free_capacity=1,
        group_gpu_usage={"workers": 1},
    )
    assert res["demand"] == "no_primary_demand"


def test_unprobeable_enabled_project_blocks_borrow_admission(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    blocked_cfg, _blocked_task = _borrow_project(tmp_path / "blocked", work)
    allowed_cfg = init_shared_root(tmp_path / "allowed" / ".qexp", "gpu-1", runtime_root=tmp_path / "allowed-rt")
    create_group(allowed_cfg, "borrow-group")
    change_worker(allowed_cfg, "borrow-group", "gpu-1", "set", role="borrow")
    allowed_task = submit(
        allowed_cfg,
        ["echo", "allowed"],
        group="borrow-group",
        working_dir=work,
    )
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    blocked_binding = runtime.add_binding(blocked_cfg.shared_root, blocked_cfg.machine_name)
    allowed_binding = runtime.add_binding(allowed_cfg.shared_root, allowed_cfg.machine_name)
    (blocked_cfg.shared_root / "schema" / "version.json").write_text("{corrupt", encoding="utf-8")
    executor = _RecordingExecutor()

    def _borrow_candidate_observed(project_id: str, task_id: str) -> bool:
        controller = getattr(runtime, "project_io_controller", None)
        if controller is None:
            return False
        driver = controller._scheduler_driver
        if "gpu" in driver.borrow_grants:
            return False
        return any(
            key[0].project_id == project_id
            and key[1] == "scheduler_observe"
            and key[2] == "gpu"
            and key[3] == "borrow"
            and isinstance(ev, Mapping)
            and isinstance(ev.get("candidate"), Mapping)
            and ev["candidate"].get("task_id") == task_id
            for key, ev in driver.observations.items()
        )

    with attached_project_io_executor(runtime) as io_executor:
        results = run_isolated_dispatch_until(
            runtime,
            lambda items: (
                runtime.authority_ready_generations.get(allowed_binding.project_id)
                == allowed_binding.registration_generation
                and any(
                    item["project_id"] == blocked_binding.project_id and item["status"] == "binding_validation_pending"
                    for item in items
                )
                and _borrow_candidate_observed(allowed_binding.project_id, allowed_task.task_id)
            ),
            available_gpus=[0],
            executor=executor,
        )
        result_by_project = {item["project_id"]: item for item in results}
        assert result_by_project.get(allowed_binding.project_id, {}).get("launched", []) == []
        assert executor.launched == []
        assert "gpu" not in runtime.project_io_controller._scheduler_driver.borrow_grants

        runtime.set_enabled(blocked_binding.project_id, False)
        disabled_results = run_isolated_dispatch_until(
            runtime,
            lambda items: any(
                item["project_id"] == allowed_binding.project_id and item["launched"] == [allowed_task.task_id]
                for item in items
            ),
            available_gpus=[0, 1],
            executor=executor,
        )
        disabled_by_project = {item["project_id"]: item for item in disabled_results}
        assert disabled_by_project[allowed_binding.project_id]["launched"] == [allowed_task.task_id]

        second_borrow = submit(
            allowed_cfg,
            ["echo", "second-borrow"],
            group="borrow-group",
            working_dir=work,
        )
        runtime.set_enabled(blocked_binding.project_id, True)

        reenabled_results = run_isolated_dispatch_until(
            runtime,
            lambda _items: not io_executor.has_unfinished_work(),
            available_gpus=[0, 1],
            executor=executor,
        )
        reenabled_by_project = {item["project_id"]: item for item in reenabled_results}
        assert second_borrow.task_id not in reenabled_by_project.get(allowed_binding.project_id, {}).get("launched", [])
        assert second_borrow.task_id not in executor.launched


def test_machine_agent_primary_demand_blocks_new_borrow_claim(
    tmp_path: Path,
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    primary_cfg = init_shared_root(tmp_path / "primary" / ".qexp", "gpu-1", runtime_root=tmp_path / "primary-rt")
    create_group(primary_cfg, "primary-group")
    primary_task = submit(primary_cfg, ["echo", "primary"], group="primary-group", working_dir=work)
    borrow_cfg, borrow_task = _borrow_project(tmp_path, work)

    runtime = MachineRuntime(tmp_path / "machine-runtime")
    primary_binding = runtime.add_binding(primary_cfg.shared_root, primary_cfg.machine_name)
    runtime.add_binding(borrow_cfg.shared_root, borrow_cfg.machine_name)
    executor = _RecordingExecutor()

    with attached_project_io_executor(runtime):
        results = run_isolated_dispatch_until(
            runtime,
            lambda items: any(
                item["project_id"] == primary_binding.project_id and item["launched"] == [primary_task.task_id]
                for item in items
            ),
            available_gpus=[0],
            executor=executor,
        )

    result_by_project = {item["project_id"]: item for item in results}
    assert executor.launched == [primary_task.task_id]
    assert result_by_project[primary_binding.project_id]["launched"] == [primary_task.task_id]
    assert borrow_task.task_id not in executor.launched


def test_cpu_primary_probe_waits_for_aggregation_with_partial_free_capacity(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    cfg = init_shared_root(tmp_path / "cpu-primary" / ".qexp", "cpu-1", runtime_root=tmp_path / "cpu-project-runtime")
    cpu_task = submit(cfg, ["echo", "primary"], requested_gpus=0, requested_cpus=4, working_dir=work)
    cpu_rec = load_task(cfg, cpu_task.task_id)
    cpu_rec.scheduling["gather"] = {"gather_id": "g-cpu", "target_machine": "cpu-1", "generation": 1}
    save_task(cfg, cpu_rec)
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    runtime.add_binding(cfg.shared_root, cfg.machine_name)
    set_cpu_lane_capacity(runtime.root, capacity=4)
    reserve_cpu(runtime.root, "occupied", 2, project_id="external")

    res = probe_ranked_primary_demand(
        cfg,
        machine_name="cpu-1",
        lane="cpu",
        visible_capacity=4,
        free_capacity=2,
        budget=SliceBudget(WorkBudgetPolicy(), clock_ns=lambda: 0),
    )
    assert res["demand"] == "waiting_for_aggregation"


def test_primary_probe_restarts_when_new_primary_demand_arrives_mid_continuation(
    tmp_path: Path,
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    cfg, _borrow_task = _borrow_project(tmp_path, work)
    create_group(cfg, "primary-group")
    change_worker(cfg, "primary-group", "gpu-1", "set", role="primary")

    prereq = submit(cfg, ["echo", "prereq"], task_id="prereq000010", working_dir=work)
    prereq_rec = load_task(cfg, prereq.task_id)
    prereq_rec.state["projection"] = "running"
    save_task(cfg, prereq_rec)
    for idx in range(3):
        submit(
            cfg,
            ["echo", f"wait-{idx}"],
            working_dir=work,
            depends_on_task_ids=[prereq.task_id],
        )

    first_slice = probe_ranked_primary_demand(
        cfg,
        machine_name="gpu-1",
        lane="gpu",
        visible_capacity=2,
        free_capacity=1,
        max_evaluations=1,
    )
    assert first_slice["demand"] == "unresolved"
    assert first_slice["probe_state"] is not None

    # Submit a 2-GPU primary task at an early rank (--front) while continuation is past rank 1!
    front_task = submit(
        cfg,
        ["echo", "primary"],
        group="primary-group",
        requested_gpus=2,
        position_intent="front",
        working_dir=work,
    )
    front_rec = load_task(cfg, front_task.task_id)
    front_rec.scheduling["gather"] = {"gather_id": "g-front", "target_machine": "gpu-1", "generation": 1}
    save_task(cfg, front_rec)

    second_slice = probe_ranked_primary_demand(
        cfg,
        machine_name="gpu-1",
        lane="gpu",
        visible_capacity=2,
        free_capacity=1,
        probe_state=first_slice["probe_state"],
        max_evaluations=64,
    )
    assert second_slice["demand"] == "waiting_for_aggregation"


def test_primary_aggregation_waiting_blocks_borrow_admission(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    primary_cfg = init_shared_root(tmp_path / "primary" / ".qexp", "gpu-1", runtime_root=tmp_path / "primary-rt")
    create_group(primary_cfg, "primary-group")
    primary_task = submit(
        primary_cfg,
        ["echo", "primary"],
        group="primary-group",
        requested_gpus=2,
        working_dir=work,
    )
    borrow_cfg, borrow_task = _borrow_project(tmp_path, work)
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    primary_binding = runtime.add_binding(primary_cfg.shared_root, primary_cfg.machine_name)
    borrow_binding = runtime.add_binding(borrow_cfg.shared_root, borrow_cfg.machine_name)
    occupied = reserve(runtime.root, "occupied", [0], project_id="external")
    attach(runtime.root, occupied["reservation"]["reservation_id"], "occupied-attempt", 1)
    executor = _RecordingExecutor()
    post_ready_cycles = 0

    def _ready_and_settled(_items):
        nonlocal post_ready_cycles
        if (
            runtime.authority_ready_generations.get(primary_binding.project_id)
            != primary_binding.registration_generation
            or runtime.authority_ready_generations.get(borrow_binding.project_id)
            != borrow_binding.registration_generation
        ):
            return False
        post_ready_cycles += 1
        return post_ready_cycles >= 15

    with attached_project_io_executor(runtime):
        run_isolated_dispatch_until(
            runtime,
            _ready_and_settled,
            available_gpus=[0, 1],
            executor=executor,
        )

    assert primary_task.task_id not in executor.launched
    assert borrow_task.task_id not in executor.launched


def test_ungrouped_primary_demand_blocks_borrow_admission(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    primary_cfg = init_shared_root(tmp_path / "primary" / ".qexp", "gpu-1", runtime_root=tmp_path / "primary-rt")
    create_group(primary_cfg, "borrow-route")
    change_worker(primary_cfg, "borrow-route", "gpu-1", "set", role="borrow")
    submit(
        primary_cfg,
        ["echo", "borrow-route"],
        group="borrow-route",
        working_dir=work,
    )
    primary_task = submit(
        primary_cfg,
        ["echo", "primary"],
        requested_gpus=2,
        working_dir=work,
    )
    primary_rec = load_task(primary_cfg, primary_task.task_id)
    primary_rec.scheduling["gather"] = {"gather_id": "g-ungrouped", "target_machine": "gpu-1", "generation": 1}
    save_task(primary_cfg, primary_rec)
    borrow_cfg, borrow_task = _borrow_project(tmp_path, work)

    res = probe_ranked_primary_demand(
        primary_cfg,
        machine_name="gpu-1",
        lane="gpu",
        visible_capacity=2,
        free_capacity=1,
    )
    assert res["demand"] == "waiting_for_aggregation"

    runtime = MachineRuntime(tmp_path / "machine-runtime")
    primary_binding = runtime.add_binding(primary_cfg.shared_root, primary_cfg.machine_name)
    borrow_binding = runtime.add_binding(borrow_cfg.shared_root, borrow_cfg.machine_name)
    occupied = reserve(runtime.root, "occupied", [0], project_id="external")
    attach(runtime.root, occupied["reservation"]["reservation_id"], "occupied-attempt", 1)

    executor = _RecordingExecutor()
    post_ready_cycles = 0

    def _ready_and_settled(_items):
        nonlocal post_ready_cycles
        if (
            runtime.authority_ready_generations.get(primary_binding.project_id)
            != primary_binding.registration_generation
            or runtime.authority_ready_generations.get(borrow_binding.project_id)
            != borrow_binding.registration_generation
        ):
            return False
        post_ready_cycles += 1
        return post_ready_cycles >= 15

    with attached_project_io_executor(runtime):
        run_isolated_dispatch_until(
            runtime,
            _ready_and_settled,
            available_gpus=[0, 1],
            executor=executor,
        )

    assert executor.launched == []
    assert primary_task.task_id not in executor.launched
    assert borrow_task.task_id not in executor.launched


def test_active_ready_dispatch_does_not_enumerate_task_truth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qqtools.plugins.qexp.runtime.ready_v3 import traversal as rv3_traversal

    work = tmp_path / "work"
    work.mkdir()
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    task = submit(cfg, ["echo", "ready"], task_id="taskread8db3", working_dir=work)
    original_iter_json = iter_json

    def reject_task_enumeration(directory):
        assert Path(directory) != shared_paths(cfg.shared_root)["tasks"]
        return original_iter_json(directory)

    monkeypatch.setattr(rv3_traversal, "iter_json", reject_task_enumeration, raising=False)
    obs = observe_ranked_candidate(
        cfg,
        machine_name="gpu-1",
        lane="gpu",
        admission_role="primary",
        free_capacity=1,
    )
    assert obs["outcome"] == "candidate"
    assert obs["candidate"]["task_id"] == task.task_id

    runtime = MachineRuntime(tmp_path / "machine-runtime")
    runtime.add_binding(cfg.shared_root, cfg.machine_name)
    executor = _RecordingExecutor()
    with attached_project_io_executor(runtime):
        run_isolated_dispatch_until(
            runtime,
            lambda items: any(item["launched"] == [task.task_id] for item in items),
            available_gpus=[0],
            executor=executor,
        )
    assert executor.launched == [task.task_id]


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_machine_cycle_fills_available_gpus_when_budget_permits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    batch_size: int,
) -> None:
    # Exercise batch boundaries deterministically; adaptation has separate unit coverage.
    def observe_batch(self: AdaptiveBatchSizer, elapsed_ns: int) -> int:
        self.batch_size = batch_size
        return self.batch_size

    monkeypatch.setattr(AdaptiveBatchSizer, "observe", observe_batch)
    work = tmp_path / "work"
    work.mkdir()
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    tasks = [submit(cfg, ["echo", str(index)], task_id=f"{index:012d}", working_dir=work) for index in range(3)]
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    executor = _RecordingExecutor()

    expected_task_ids = {task.task_id for task in tasks}
    with attached_project_io_executor(runtime):
        run_isolated_dispatch_until(
            runtime,
            lambda _items: (
                len(reconcile_snapshot(runtime.root).reservations) == 3 and set(executor.launched) == expected_task_ids
            ),
            available_gpus=[0, 1, 2],
            executor=executor,
        )

    expected_tasks = Counter(task.task_id for task in tasks)
    assert set(executor.launched) == expected_task_ids

    reservations = reconcile_snapshot(runtime.root).reservations
    assert Counter(item["task_id"] for item in reservations) == expected_tasks
    assert all(item["project_id"] == binding.project_id for item in reservations)
    assert all(len(item["gpu_ids"]) == 1 for item in reservations)
    assert Counter(gpu for item in reservations for gpu in item["gpu_ids"]) == Counter([0, 1, 2])


def test_degraded_ready_index_fails_closed_for_new_claims(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    task = submit(cfg, ["echo", "ready"], task_id="taskread8db3", working_dir=tmp_path)
    state_path = ready_v3_state_path(cfg.shared_root)
    state = read_json(state_path)
    state["ready_v3"]["state"] = "degraded"
    atomic_replace(state_path, state)
    # Block automatic background rebuild with an unreadable task truth sibling so ready_v3 stays degraded.
    (shared_paths(cfg.shared_root)["tasks"] / "corrupt00001.json").write_text("{corrupt", encoding="utf-8")

    obs = observe_ranked_candidate(
        cfg,
        machine_name="gpu-1",
        lane="gpu",
        admission_role="primary",
        free_capacity=1,
    )
    assert obs["outcome"] == "none"
    assert obs["reason"] == "ready_v3_dirty"

    runtime = MachineRuntime(tmp_path / "machine-runtime")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    executor = _RecordingExecutor()
    settled_cycles = 0

    def _ready_and_settled(_items):
        nonlocal settled_cycles
        if runtime.authority_ready_generations.get(binding.project_id) != binding.registration_generation:
            return False
        settled_cycles += 1
        return settled_cycles >= 8

    with attached_project_io_executor(runtime):
        run_isolated_dispatch_until(
            runtime,
            _ready_and_settled,
            available_gpus=[0],
            executor=executor,
        )
    assert executor.launched == []
    assert read_json(task_path(cfg.shared_root, task.task_id))["task"]["state"]["projection"] == "queued"
    _ = monkeypatch


def test_claim_race_does_not_degrade_ready_index_or_block_other_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    other_cfg = replace(cfg, runtime_root=tmp_path / "other-rt")
    raced = submit(cfg, ["echo", "raced"], task_id="taskaracc722", working_dir=work)
    unrelated = submit(cfg, ["echo", "unrelated"], task_id="taskbnre5a98", working_dir=work)

    runtime = MachineRuntime(tmp_path / "machine-runtime")
    runtime.add_binding(cfg.shared_root, cfg.machine_name)
    executor = _RecordingExecutor()
    did_claim = False

    with attached_project_io_executor(runtime) as io_executor:
        original_prepare = io_executor.prepare_scheduler_claim

        def claim_before_prepare(*args, **kwargs):
            nonlocal did_claim
            if not did_claim:
                did_claim = True
                assert claim_task(other_cfg, raced.task_id, [1]) is not None
            return original_prepare(*args, **kwargs)

        monkeypatch.setattr(io_executor, "prepare_scheduler_claim", claim_before_prepare)
        run_isolated_dispatch_until(
            runtime,
            lambda items: any(item["launched"] == [unrelated.task_id] for item in items),
            available_gpus=[0],
            executor=executor,
        )

    assert did_claim
    assert executor.launched == [unrelated.task_id]
    assert read_json(ready_v3_state_path(cfg.shared_root))["ready_v3"]["state"] == "active"


def test_slow_ready_reads_shrink_the_process_local_batch(
    tmp_path: Path,
) -> None:
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    submit(cfg, ["echo", "ready"], task_id="taskread8db3", working_dir=tmp_path)
    policy = WorkBudgetPolicy(soft_deadline_ms=50, initial_batch_size=4)
    sizer = AdaptiveBatchSizer(policy)
    sizer.observe(100_000_000)

    assert sizer.batch_size < policy.initial_batch_size


def test_ready_dispatch_stops_when_record_operation_cost_exceeds_budget(
    tmp_path: Path,
) -> None:
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    task = submit(cfg, ["echo", "ready"], task_id="taskread8db3", working_dir=tmp_path)
    budget = SliceBudget(
        WorkBudgetPolicy(
            operation_hard_limit=2,
            soft_deadline_ms=60_000,
        )
    )
    budget.consume_operation(operations=2)
    with pytest.raises(RuntimeError, match="operation hard limit exceeded"):
        budget.consume_operation(operations=1)
    assert budget.records_used == 0
    assert (
        read_json(shared_paths(cfg.shared_root)["tasks"] / f"{task.task_id}.json")["task"]["state"]["projection"]
        == "queued"
    )


def test_full_capacity_machine_cycle_reads_no_ready_candidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)

    reservation = reserve(
        runtime.root,
        "occupied",
        [0],
        attempt_id="occupied-attempt",
        fencing_token=1,
        project_id="external-project",
    )
    attach(runtime.root, reservation["reservation"]["reservation_id"], "occupied-attempt", 1)
    with attached_project_io_executor(runtime) as io_executor:
        monkeypatch.setattr(
            io_executor,
            "prepare_scheduler_observe",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("ready candidates must not be read at full capacity")
            ),
        )
        assert dispatch_machine_cycle_locked(runtime, available_gpus=[0], supervise=False, publish_snapshots=False) == [
            {"project_id": binding.project_id, "launched": [], "status": "binding_validation_pending"}
        ]


def test_stale_generation_compaction_cannot_delete_current_entry(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    task = submit(cfg, ["echo", "ready"], task_id="taskread8db3", working_dir=tmp_path)
    bkey = bucket_address_for_task(task).bucket_key

    # Attempting to compact a stale generation (ready_generation - 1) must NOT remove the live entry.
    removed = compact_bucket_stale_entries(cfg, bkey, [(task.task_id, task.ready_generation - 1)])
    assert removed == 0
    assert verify_ranked_bucket_membership(
        cfg,
        bkey,
        task_id=task.task_id,
        queue_rank=int(task.queue_rank),
        ready_gen=int(task.ready_generation),
    )


def test_project_round_robin_fairness_survives_dynamic_binding(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    projects = []
    for name in ("first", "second"):
        cfg = init_shared_root(
            tmp_path / name / ".qexp",
            "gpu-1",
            runtime_root=tmp_path / f"{name}-runtime",
        )
        task = submit(cfg, ["echo", name], working_dir=work)
        binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
        projects.append((cfg, task, binding))
    runtime.save_cursor(projects[1][2].project_id)
    executor = _BatchedRecordingExecutor()

    with attached_project_io_executor(runtime):
        run_isolated_dispatch_until(
            runtime,
            lambda _items: len(executor.launched) == 2,
            available_gpus=[0, 1],
            executor=executor,
        )

    assert set(executor.launched) == {projects[1][1].task_id, projects[0][1].task_id}
    assert executor.waited_attempt_ids == []
    assert len(runtime.pending_launch_handoffs) == 2


def test_machine_dispatch_keeps_unconfirmed_handoff_pending(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ready"], task_id="taskread8db3", working_dir=work)
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)

    with attached_project_io_executor(runtime):
        results = run_isolated_dispatch_until(
            runtime,
            lambda items: any(item["launched"] == [task.task_id] for item in items),
            available_gpus=[0],
            executor=_BatchedRecordingExecutor(),
        )

    result_by_project = {item["project_id"]: item for item in results}
    assert result_by_project[binding.project_id] == {
        "project_id": binding.project_id,
        "launched": [task.task_id],
        "status": "dispatched",
    }
    assert len(runtime.pending_launch_handoffs) == 1
    assert (
        read_json(shared_paths(cfg.shared_root)["tasks"] / f"{task.task_id}.json")["task"]["state"]["projection"]
        == "running"
    )


def test_ready_traversal_fifo_preserves_anti_pinning_and_backfill(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    create_group(cfg, "paused")
    # Submit paused task first (lowest rank, highest lexical ID), then two runnable tasks in submission order.
    paused = submit(cfg, ["echo", "paused"], task_id="z00000000001", group="paused", working_dir=work)
    first_ready = submit(cfg, ["echo", "r1"], task_id="m00000000002", working_dir=work)
    second_ready = submit(cfg, ["echo", "r2"], task_id="a00000000003", working_dir=work)
    group_file = group_namespace.group_directory(cfg.shared_root) / "paused.json"
    group = read_json(group_file)
    group["group"]["dispatch_state"] = "paused"
    atomic_replace(group_file, group)

    runtime = MachineRuntime(tmp_path / "machine-runtime")
    runtime.add_binding(cfg.shared_root, cfg.machine_name)
    executor = _BatchedRecordingExecutor()
    with attached_project_io_executor(runtime):
        run_isolated_dispatch_until(
            runtime,
            lambda _items: len(executor.launched) == 2,
            available_gpus=[0, 1],
            executor=executor,
        )

    assert executor.launched == [first_ready.task_id, second_ready.task_id]
    assert paused.task_id not in executor.launched
