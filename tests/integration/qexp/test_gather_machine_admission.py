"""Integration tests for Wave 3 Card D1: Machine-wide capacity, multi-Project Gather admission, and Idle Job protection."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent import dispatch_loop
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_io.controller import ProjectIOController
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.commands.group import change_worker, create_group
from qqtools.plugins.qexp.runtime.gather import GATHER_WRITER_CAPABILITY
from qqtools.plugins.qexp.runtime.paths import shared_paths
from qqtools.plugins.qexp.runtime.project_format import RANKED_QUEUE_CAPABILITY
from qqtools.plugins.qexp.runtime.resources.reservations import reservation_snapshot, reserve
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.task_queue_controls import arm_task_gather
from tests.helpers.qexp.resources import track_and_shutdown_project_io_executors
from tests.helpers.qexp.worker_diagnostics import describe_project_io_workers

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


@pytest.fixture(autouse=True)
def _cleanup_executors(monkeypatch: pytest.MonkeyPatch):
    yield from track_and_shutdown_project_io_executors(monkeypatch)


def _advance_until_validated(controller: ProjectIOController, bindings, revision: int) -> None:
    target_ids = {b.project_id for b in bindings}
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        with controller.admission_turn():
            validated = controller.advance_binding_validation(bindings, revision)
        if target_ids.issubset(validated):
            return
        time.sleep(0.02)
    raise AssertionError(f"bindings did not validate: {describe_project_io_workers(controller.executor)}")


def _observe_working_set_activation(
    runtime: MachineRuntime, controller: ProjectIOController, bindings, revision: int
) -> None:
    runtime.working_set.reconcile(bindings, revision=revision)
    selected = {b.project_id for b in bindings}
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        with controller.admission_turn():
            dispatch_loop._advance_activation_working_set(runtime, controller, revision, bindings)
        states = [
            runtime.working_set._states[runtime.working_set._identity(b)] for b in bindings if b.project_id in selected
        ]
        pending = [
            req
            for req in controller.executor.unresolved_requests()
            if req.project_id in selected and req.operation_kind.startswith("activation_")
        ]
        if (
            states
            and not pending
            and all(
                s.consumer_registered and s.activation_observed and not s.observation_due and not s.unknown
                for s in states
            )
        ):
            return
        time.sleep(0.02)
    raise AssertionError(f"activation not observed: {describe_project_io_workers(controller.executor)}")


def _setup_machine(tmp_path: Path, name: str, machine_name: str):
    runtime = MachineRuntime(tmp_path / name)
    initialize_machine(runtime, machine_name, agent_mode="daemon")
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    controller = ProjectIOController(runtime, executor)
    runtime.project_io_executor = executor
    runtime.project_io_controller = controller
    return runtime, executor, controller


def test_multi_project_gather_machine_admission_and_non_target_isolation(tmp_path: Path) -> None:
    """Real MachineRuntime + ProjectIOController across g1 (Gather target) and g2 (non-target)."""
    rt_g1, exec_g1, ctrl_g1 = _setup_machine(tmp_path, "m-g1", "g1")
    rt_g2, exec_g2, ctrl_g2 = _setup_machine(tmp_path, "m-g2", "g2")

    cfg_other = init_shared_root(tmp_path / "p_other" / ".qexp", "g1", runtime_root=rt_g1.root)
    cfg_gather = init_shared_root(tmp_path / "p_gather" / ".qexp", "g1", runtime_root=rt_g1.root)
    cfg_borrow = init_shared_root(tmp_path / "p_borrow" / ".qexp", "g2", runtime_root=rt_g2.root)

    # Register p_other and p_gather on g1; p_gather and p_borrow on g2.
    b_other_g1 = rt_g1.add_binding(cfg_other.shared_root, "g1")
    b_gather_g1 = rt_g1.add_binding(cfg_gather.shared_root, "g1")
    rev_g1, bindings_g1 = rt_g1.load_registry()

    b_gather_g2 = rt_g2.add_binding(cfg_gather.shared_root, "g2")
    b_borrow_g2 = rt_g2.add_binding(cfg_borrow.shared_root, "g2")
    rev_g2, bindings_g2 = rt_g2.load_registry()

    # Validate bindings and observe activation, and publish gather-v1 agent.json snapshots.
    now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    for rt, ctrl, bindings, rev, mname, reg_gen in (
        (rt_g1, ctrl_g1, bindings_g1, rev_g1, "g1", b_gather_g1.registration_generation),
        (rt_g2, ctrl_g2, bindings_g2, rev_g2, "g2", b_gather_g2.registration_generation),
    ):
        _advance_until_validated(ctrl, bindings, rev)
        _observe_working_set_activation(rt, ctrl, bindings, rev)
        atomic_replace(
            shared_paths(cfg_gather.shared_root)["machines"] / mname / "state" / "agent.json",
            {
                "agent": {
                    "machine_name": mname,
                    "instance_id": rt.instance_id,
                    "pid": 12345,
                    "configured_mode": "active",
                    "observed_state": "idle",
                    "started_at": now_iso,
                    "heartbeat_at": now_iso,
                    "heartbeat_interval_seconds": 10.0,
                    "registration_generation": reg_gen,
                    "writer_capabilities": [RANKED_QUEUE_CAPABILITY, GATHER_WRITER_CAPABILITY],
                    "gpu_policy": {"visible_status": "available", "visible_gpu_ids": list(range(8))},
                }
            },
        )

    # Create a borrow group in p_borrow on g2.
    create_group(cfg_borrow, "bg", workers=["g2"])
    change_worker(cfg_borrow, "bg", "g2", "set", role="borrow")
    submit(cfg_borrow, ["echo", "borrow-work"], working_dir=tmp_path, group="bg", requested_gpus=2)

    # p_other holds 4/8 GPUs ([0, 1, 2, 3]) on g1.
    reserve(
        rt_g1.root,
        "other-running-task",
        [0, 1, 2, 3],
        project_id=b_other_g1.project_id,
        shared_root=str(cfg_other.shared_root),
        machine_name="g1",
    )

    # In p_gather: submit wide Task T (6 GPUs), competitor S (2 GPUs), and CPU task C (0 GPUs, 1 CPU).
    sub_t = submit(
        cfg_gather,
        ["echo", "wide-T"],
        working_dir=tmp_path,
        requested_gpus=6,
        placement={"mode": "machines", "machines": ["g1", "g2"]},
    )
    sub_s = submit(
        cfg_gather,
        ["echo", "small-S"],
        working_dir=tmp_path,
        requested_gpus=2,
        placement={"mode": "machines", "machines": ["g1", "g2"]},
    )
    sub_c = submit(
        cfg_gather,
        ["echo", "cpu-C"],
        working_dir=tmp_path,
        requested_gpus=0,
        requested_cpus=1,
        placement={"mode": "machines", "machines": ["g1"]},
    )
    t_id = sub_t.task_id
    s_id = sub_s.task_id
    c_id = sub_c.task_id

    # Arm Gather for T on g1.
    arm_res = arm_task_gather(cfg_gather, t_id, "g1")
    assert len(arm_res["accepted"]) == 1

    # 1. On g1 (4 GPUs free: [4, 5, 6, 7]):
    # - T (needs 6) is accumulating, so S (needs 2) is blocked by Gather.
    # - CPU lane is unaffected and observes C.
    # - Idle Job demand on g1 is "busy" (active Gather) with zero synthetic reservations.
    obs_g1_gpu: dict = {}
    obs_g1_cpu: dict = {}
    idle_demand_g1 = "unknown"
    deadline = time.monotonic() + 8.0
    for b in bindings_g1:
        rt_g1.working_set.begin_turn(b, "scheduler")
    while time.monotonic() < deadline:
        with ctrl_g1.admission_turn():
            if b_gather_g1.project_id not in obs_g1_gpu:
                batch_gpu = ctrl_g1.advance_scheduler_observations(
                    [b_gather_g1], rev_g1, lane="gpu", admission_role="primary", free_capacity=4
                )
                if b_gather_g1.project_id in batch_gpu:
                    obs_g1_gpu = dict(batch_gpu[b_gather_g1.project_id])
            if b_gather_g1.project_id not in obs_g1_cpu:
                batch_cpu = ctrl_g1.advance_scheduler_observations(
                    [b_gather_g1], rev_g1, lane="cpu", admission_role="primary", free_capacity=4
                )
                if b_gather_g1.project_id in batch_cpu:
                    obs_g1_cpu = dict(batch_cpu[b_gather_g1.project_id])
            if idle_demand_g1 == "unknown":
                idle_demand_g1 = ctrl_g1.advance_idle_job_demand(
                    tuple(bindings_g1), rev_g1, gpu_capacity=8, cpu_capacity=4, capacity_key="cap-g1"
                )
        if obs_g1_gpu and obs_g1_cpu and idle_demand_g1 != "unknown":
            break
        time.sleep(0.02)

    assert obs_g1_gpu.get("outcome") == "none"
    assert obs_g1_cpu.get("outcome") == "candidate"
    assert obs_g1_cpu["candidate"]["task_id"] == c_id
    assert idle_demand_g1 == "busy"
    # Verify no fake GPU reservation was created for Gather or Idle Job on g1.
    assert reservation_snapshot(rt_g1.root).reserved_gpu_ids == frozenset({0, 1, 2, 3})

    # Borrow on g1 must also be denied while Gather T is accumulating.
    borrow_deadline = time.monotonic() + 3.0
    while time.monotonic() < borrow_deadline:
        with ctrl_g1.admission_turn():
            grant = ctrl_g1.issue_borrow_admission(bindings_g1, rev_g1, lane="gpu", visible_capacity=8, free_capacity=4)
            assert grant is None
        if ctrl_g1._scheduler_driver.primary_rounds.get("gpu") is not None:
            break
        time.sleep(0.02)

    # 2. On g2 (non-target Machine, 8 GPUs free):
    # - g2 skips T (gathered on g1) and observes S!
    obs_g2_gpu: dict = {}
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        with ctrl_g2.admission_turn():
            batch_g2 = ctrl_g2.advance_scheduler_observations(
                [b_gather_g2], rev_g2, lane="gpu", admission_role="primary", free_capacity=8
            )
            if b_gather_g2.project_id in batch_g2:
                obs_g2_gpu = dict(batch_g2[b_gather_g2.project_id])
                break
        time.sleep(0.02)
    assert obs_g2_gpu.get("outcome") == "candidate"
    assert obs_g2_gpu["candidate"]["task_id"] == s_id

    # Keep b_borrow_g2 referenced to verify non-target g2 registry remains clean.
    assert b_borrow_g2.enabled is True
