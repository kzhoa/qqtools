"""Regression tests for bounded transient unknown-demand grace in IdleJobSupervisor."""

from __future__ import annotations

import sys
import time

import pytest

from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.idle_job import (
    TRANSIENT_UNKNOWN_DEMAND_GRACE_SECONDS,
    IdleJobSupervisor,
    idle_job_status,
)
from qqtools.plugins.qexp.agent.idle_job_config import set_idle_job_config
from qqtools.plugins.qexp.agent.idle_job_diagnostics import build_demand_observation
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.gpu_policy import GpuDiscovery, GpuReservationPolicy
from qqtools.plugins.qexp.runtime.resources.idle_job import read_idle_job_ownership
from qqtools.plugins.qexp.runtime.resources.reservations import reserve

POLICY = GpuReservationPolicy(GpuDiscovery((0, 1), "available"), None, "unset")


def _runtime(tmp_path, *, idle_delay_seconds: float = 60.0) -> MachineRuntime:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1", agent_mode="daemon")
    set_idle_job_config(
        runtime,
        enabled=True,
        gpu_ids=(0,),
        command=f'{sys.executable} -c "import time; time.sleep(30)"',
        working_directory=str(tmp_path),
        idle_delay_seconds=idle_delay_seconds,
        stop_timeout_seconds=0.5,
    )
    return runtime


def _until(supervisor: IdleJobSupervisor, predicate, *, demand: str = "idle", timeout: float = 5.0):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = supervisor.tick(demand=demand, gpu_policy=POLICY)
        if predicate(last):
            return last
        time.sleep(0.02)
    raise AssertionError(f"condition not reached; last status: {last}")


def test_transient_unknown_demand_pauses_countdown_without_advancing_and_resumes(tmp_path):
    runtime = _runtime(tmp_path, idle_delay_seconds=60.0)
    clock = [0.0]
    wall = [1_700_000_000.0]
    supervisor = IdleJobSupervisor(runtime, monotonic=lambda: clock[0], wall_clock=lambda: wall[0])
    try:
        # Establish idle interval at t=0.
        status = supervisor.tick(demand="idle", gpu_policy=POLICY)
        assert status["state"] == "waiting"
        assert status["reason"] == "idle_delay"

        # Advance 45s of proven idle, then hit a transient demand_census_unknown tick.
        clock[0] = 45.0
        wall[0] += 45.0
        supervisor.set_demand_observation(
            "unknown", build_demand_observation("demand_census_unknown"), agent_instance_id="agent-1"
        )
        status = supervisor.tick(demand="unknown", gpu_policy=POLICY)
        assert status["state"] == "waiting"
        assert status["reason"] == "unknown_demand"
        assert read_idle_job_ownership(runtime.root) is None
        detail = idle_job_status(runtime)["interval_detail"]
        assert detail["last_reset"] is None
        assert detail["idle_elapsed_seconds"] == pytest.approx(45.0)

        # Remain unknown for 5s (within grace): elapsed time must stay frozen at 45s and never launch.
        clock[0] = 50.0
        wall[0] += 5.0
        supervisor.set_demand_observation(
            "unknown", build_demand_observation("demand_census_unknown"), agent_instance_id="agent-1"
        )
        status = supervisor.tick(demand="unknown", gpu_policy=POLICY)
        assert status["state"] == "waiting"
        assert status["reason"] == "unknown_demand"
        assert read_idle_job_ownership(runtime.root) is None
        detail = idle_job_status(runtime)["interval_detail"]
        assert detail["last_reset"] is None
        assert detail["idle_elapsed_seconds"] == pytest.approx(45.0)

        # Demand returns to idle at t=52 (7s total unknown <= grace): resumes at 45s, does not launch early.
        clock[0] = 52.0
        wall[0] += 2.0
        status = supervisor.tick(demand="idle", gpu_policy=POLICY)
        assert status["state"] == "waiting"
        assert status["reason"] == "idle_delay"
        assert read_idle_job_ownership(runtime.root) is None
        detail = idle_job_status(runtime)["interval_detail"]
        assert detail["last_reset"] is None
        assert detail["idle_elapsed_seconds"] == pytest.approx(45.0)

        # 14s more proven idle -> 59s total -> still waiting.
        clock[0] = 66.0
        wall[0] += 14.0
        status = supervisor.tick(demand="idle", gpu_policy=POLICY)
        assert status["state"] == "waiting"
        assert status["reason"] == "idle_delay"

        # 1s more proven idle -> 60s total -> begins preparation and launches.
        clock[0] = 67.0
        wall[0] += 1.0
        status = supervisor.tick(demand="idle", gpu_policy=POLICY)
        assert status["reason"] == "preparing"
        assert read_idle_job_ownership(runtime.root) is not None
    finally:
        assert supervisor.shutdown()


def test_persistent_unknown_demand_beyond_grace_resets_interval(tmp_path):
    runtime = _runtime(tmp_path, idle_delay_seconds=60.0)
    clock = [0.0]
    wall = [1_700_000_000.0]
    supervisor = IdleJobSupervisor(runtime, monotonic=lambda: clock[0], wall_clock=lambda: wall[0])
    try:
        assert supervisor.tick(demand="idle", gpu_policy=POLICY)["reason"] == "idle_delay"

        clock[0] = 45.0
        wall[0] += 45.0
        supervisor.set_demand_observation(
            "unknown", build_demand_observation("demand_census_unknown"), agent_instance_id="agent-1"
        )
        assert supervisor.tick(demand="unknown", gpu_policy=POLICY)["reason"] == "unknown_demand"
        assert idle_job_status(runtime)["interval_detail"]["last_reset"] is None

        # Exceed grace window: interval must reset and record the frozen 45s elapsed.
        clock[0] = 45.0 + TRANSIENT_UNKNOWN_DEMAND_GRACE_SECONDS + 1.0
        wall[0] += TRANSIENT_UNKNOWN_DEMAND_GRACE_SECONDS + 1.0
        supervisor.set_demand_observation(
            "unknown", build_demand_observation("demand_census_unknown"), agent_instance_id="agent-1"
        )
        assert supervisor.tick(demand="unknown", gpu_policy=POLICY)["reason"] == "unknown_demand"
        detail = idle_job_status(runtime)["interval_detail"]
        assert detail["idle_elapsed_seconds"] == 0
        assert detail["last_reset"]["check"] == "demand_census_unknown"
        assert detail["last_reset"]["elapsed_seconds"] == pytest.approx(45.0)

        # Returning to idle starts a fresh 60s countdown from 0.
        clock[0] += 1.0
        wall[0] += 1.0
        assert supervisor.tick(demand="idle", gpu_policy=POLICY)["reason"] == "idle_delay"
        assert idle_job_status(runtime)["interval_detail"]["idle_elapsed_seconds"] == 0

        clock[0] += 30.0
        wall[0] += 30.0
        assert supervisor.tick(demand="idle", gpu_policy=POLICY)["reason"] == "idle_delay"
        assert read_idle_job_ownership(runtime.root) is None
    finally:
        assert supervisor.shutdown()


def test_stale_paused_interval_expires_when_idle_returns_after_grace(tmp_path):
    runtime = _runtime(tmp_path, idle_delay_seconds=60.0)
    clock = [0.0]
    wall = [1_700_000_000.0]
    supervisor = IdleJobSupervisor(runtime, monotonic=lambda: clock[0], wall_clock=lambda: wall[0])
    try:
        assert supervisor.tick(demand="idle", gpu_policy=POLICY)["reason"] == "idle_delay"

        clock[0] = 45.0
        wall[0] += 45.0
        supervisor.set_demand_observation(
            "unknown", build_demand_observation("demand_census_unknown"), agent_instance_id="agent-1"
        )
        assert supervisor.tick(demand="unknown", gpu_policy=POLICY)["reason"] == "unknown_demand"

        # Idle does not return until after the grace window has elapsed.
        clock[0] = 45.0 + TRANSIENT_UNKNOWN_DEMAND_GRACE_SECONDS + 5.0
        wall[0] += TRANSIENT_UNKNOWN_DEMAND_GRACE_SECONDS + 5.0
        status = supervisor.tick(demand="idle", gpu_policy=POLICY)
        assert status["state"] == "waiting"
        assert status["reason"] == "idle_delay"
        assert read_idle_job_ownership(runtime.root) is None
        detail = idle_job_status(runtime)["interval_detail"]
        assert detail["idle_elapsed_seconds"] == 0
        assert detail["last_reset"]["check"] == "demand_census_unknown"
        assert detail["last_reset"]["elapsed_seconds"] == pytest.approx(45.0)
    finally:
        assert supervisor.shutdown()


@pytest.mark.parametrize("trigger", ["busy", "launch_handoff_pending", "executor_unready", "gpu_reserved"])
def test_real_demand_and_policy_events_reset_immediately(tmp_path, trigger):
    runtime = _runtime(tmp_path, idle_delay_seconds=60.0)
    clock = [0.0]
    wall = [1_700_000_000.0]
    supervisor = IdleJobSupervisor(runtime, monotonic=lambda: clock[0], wall_clock=lambda: wall[0])
    try:
        assert supervisor.tick(demand="idle", gpu_policy=POLICY)["reason"] == "idle_delay"
        clock[0] = 45.0
        wall[0] += 45.0

        if trigger == "busy":
            status = supervisor.tick(demand="busy", gpu_policy=POLICY)
            assert status["reason"] == "busy"
            expected_check = "busy"
        elif trigger in {"launch_handoff_pending", "executor_unready"}:
            supervisor.set_demand_observation("unknown", build_demand_observation(trigger), agent_instance_id="agent-1")
            status = supervisor.tick(demand="unknown", gpu_policy=POLICY)
            assert status["reason"] == "unknown_demand"
            expected_check = trigger
        else:
            reserve(runtime.root, "training", [0])
            status = supervisor.tick(demand="idle", gpu_policy=POLICY)
            assert status["reason"] == "gpu_reserved"
            expected_check = "demand_revision_changed"

        detail = idle_job_status(runtime)["interval_detail"]
        assert detail["idle_elapsed_seconds"] == 0
        assert detail["last_reset"]["check"] == expected_check
        assert detail["last_reset"]["elapsed_seconds"] == pytest.approx(45.0)
    finally:
        assert supervisor.shutdown()


def test_running_idle_job_stops_immediately_on_unknown_demand(tmp_path):
    runtime = _runtime(tmp_path, idle_delay_seconds=0.05)
    supervisor = IdleJobSupervisor(runtime)
    try:
        _until(supervisor, lambda value: value["state"] == "running")
        supervisor.set_demand_observation(
            "unknown", build_demand_observation("demand_census_unknown"), agent_instance_id="agent-1"
        )
        status = supervisor.tick(demand="unknown", gpu_policy=POLICY)
        assert status["state"] == "stopping"
        assert status["reason"] == "unknown_demand"
    finally:
        assert supervisor.shutdown()


def test_unknown_demand_cannot_start_interval_or_launch(tmp_path):
    runtime = _runtime(tmp_path, idle_delay_seconds=1.0)
    clock = [0.0]
    supervisor = IdleJobSupervisor(runtime, monotonic=lambda: clock[0])
    try:
        for step in range(5):
            clock[0] = float(step)
            status = supervisor.tick(demand="unknown", gpu_policy=POLICY)
            assert status["state"] == "waiting"
            assert status["reason"] == "unknown_demand"
            assert read_idle_job_ownership(runtime.root) is None
    finally:
        assert supervisor.shutdown()


def test_idle_guard_rejection_resets_idle_interval_immediately(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.agent.idle_guard_digest import IdleGuardRejection

    runtime = _runtime(tmp_path, idle_delay_seconds=60.0)
    clock = [0.0]
    wall = [1_700_000_000.0]
    supervisor = IdleJobSupervisor(runtime, monotonic=lambda: clock[0], wall_clock=lambda: wall[0])
    try:
        assert supervisor.tick(demand="idle", gpu_policy=POLICY)["reason"] == "idle_delay"
        assert supervisor._idle_since == 0.0

        clock[0] = 60.0
        wall[0] += 60.0

        def reject_finish(*_args, **_kwargs):
            raise IdleGuardRejection("lock_busy", project_id="proj-1")

        monkeypatch.setattr(supervisor, "_finish_idle_observation_locked", reject_finish)
        status = supervisor.tick(demand="idle", gpu_policy=POLICY)
        assert status["state"] == "waiting"
        assert status["reason"] == "unknown_demand"
        assert supervisor._idle_since is None
        detail = idle_job_status(runtime)["interval_detail"]
        assert detail["idle_elapsed_seconds"] == 0
        assert detail["last_reset"]["check"] == "demand_census_unknown"
        assert detail["last_reset"]["elapsed_seconds"] == pytest.approx(60.0)
    finally:
        assert supervisor.shutdown()
