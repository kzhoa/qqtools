"""Regression tests for immediate unknown-demand resets in IdleJobSupervisor."""

from __future__ import annotations

import sys
import time

import pytest

from qqtools.plugins.qexp.agent import idle_job_authorization
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.idle_job import IdleJobSupervisor, idle_job_status
from qqtools.plugins.qexp.agent.idle_job_config import set_idle_job_config
from qqtools.plugins.qexp.agent.idle_job_observation import DemandObservation
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.gpu_policy import GpuDiscovery, GpuReservationPolicy
from qqtools.plugins.qexp.runtime.resources.idle_job import read_idle_job_ownership
from qqtools.plugins.qexp.runtime.resources.reservations import reserve
from tests.helpers.qexp.idle_supervision import idle_view, supervised_tick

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
        last = supervised_tick(supervisor, POLICY, demand=demand)
        if predicate(last):
            return last
        time.sleep(0.02)
    raise AssertionError(f"condition not reached; last status: {last}")


@pytest.mark.parametrize("interruption", [45.0, 60.0])
@pytest.mark.parametrize("gap", [0.0, 1.0, 65.0])
def test_unknown_requires_a_fresh_delay_even_at_launch_threshold(tmp_path, interruption, gap):
    runtime = _runtime(tmp_path)
    clock = [0.0]
    supervisor = IdleJobSupervisor(runtime, monotonic=lambda: clock[0])
    try:
        assert supervised_tick(supervisor, POLICY)["reason"] == "idle_delay"
        clock[0] = interruption
        status = supervisor.tick(DemandObservation("unknown", "observation_failed"))
        assert status["state"] == "waiting"
        assert status["reason"] == "unknown_demand"
        assert read_idle_job_ownership(runtime.root) is None
        detail = idle_job_status(runtime)["interval_detail"]
        reset = detail["last_reset"]
        assert reset["check"] == "observation_failed"
        assert reset["elapsed_seconds"] == interruption
        assert detail["idle_elapsed_seconds"] == 0

        clock[0] += gap
        assert supervisor.tick(DemandObservation("unknown", "launch_handoff_pending"))["reason"] == "unknown_demand"
        assert idle_job_status(runtime)["interval_detail"]["last_reset"] == reset
        for elapsed in (0, 59):
            clock[0] = interruption + gap + elapsed
            status = supervised_tick(supervisor, POLICY)
            assert status["state"] == "waiting"
            assert status["reason"] == "idle_delay"
            assert read_idle_job_ownership(runtime.root) is None
            detail = idle_job_status(runtime)["interval_detail"]
            assert detail["idle_elapsed_seconds"] == elapsed
            assert detail["last_reset"] == reset

        clock[0] += 1
        assert supervised_tick(supervisor, POLICY)["reason"] == "preparing"
        assert read_idle_job_ownership(runtime.root) is not None
    finally:
        assert supervisor.shutdown()


@pytest.mark.parametrize("trigger", ["busy", "launch_handoff_pending", "executor_unready", "gpu_reserved"])
def test_real_demand_and_policy_events_reset_immediately(tmp_path, trigger):
    runtime = _runtime(tmp_path, idle_delay_seconds=60.0)
    clock = [0.0]
    wall = [1_700_000_000.0]
    supervisor = IdleJobSupervisor(runtime, monotonic=lambda: clock[0], wall_clock=lambda: wall[0])
    try:
        assert supervised_tick(supervisor, POLICY)["reason"] == "idle_delay"
        clock[0] = 45.0
        wall[0] += 45.0

        if trigger == "busy":
            status = supervisor.tick(DemandObservation("busy"), gpu_policy=POLICY)
            assert status["reason"] == "busy"
            expected_check = "busy"
        elif trigger in {"launch_handoff_pending", "executor_unready"}:
            status = supervisor.tick(DemandObservation("unknown", trigger), gpu_policy=POLICY)
            assert status["reason"] == "unknown_demand"
            expected_check = trigger
        else:
            reserve(runtime.root, "training", [0])
            status = supervised_tick(supervisor, POLICY)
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
        status = supervisor.tick(DemandObservation("unknown", "demand_census_unknown"), gpu_policy=POLICY)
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
            status = supervisor.tick(DemandObservation("unknown"), gpu_policy=POLICY)
            assert status["state"] == "waiting"
            assert status["reason"] == "unknown_demand"
            assert read_idle_job_ownership(runtime.root) is None
    finally:
        assert supervisor.shutdown()


def test_repeated_unknown_never_reads_launch_inputs_or_sends_permit(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.agent import idle_job

    runtime = _runtime(tmp_path)
    clock = [0.0]
    supervisor = IdleJobSupervisor(runtime, monotonic=lambda: clock[0])
    calls = []
    for name in ("read_idle_job_demand", "cpu_occupied_locked", "gpu_occupied_locked", "send_idle_launch_permit"):
        target = idle_job_authorization if name == "send_idle_launch_permit" else idle_job
        original = getattr(target, name)

        def count(*args, _name=name, _original=original, **kwargs):
            calls.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(target, name, count)
    try:
        assert supervised_tick(supervisor, POLICY)["reason"] == "idle_delay"
        reads = ["read_idle_job_demand", "cpu_occupied_locked", "gpu_occupied_locked"]
        assert calls == reads
        for now in (10.0, 20.0, 25.0):
            clock[0] = now
            assert supervisor.tick(DemandObservation("unknown"))["reason"] == "unknown_demand"
            assert idle_job_status(runtime)["interval_detail"]["idle_elapsed_seconds"] == 0
            assert calls == reads
        clock[0] = 25.001
        assert supervised_tick(supervisor, POLICY)["reason"] == "idle_delay"
        detail = idle_job_status(runtime)["interval_detail"]
        assert detail["idle_elapsed_seconds"] == 0
        assert detail["last_reset"]["elapsed_seconds"] == 10
        assert calls == reads * 2
        assert read_idle_job_ownership(runtime.root) is None
    finally:
        assert supervisor.shutdown()


@pytest.mark.parametrize("check", ["executor_unready", "launch_handoff_pending", "demand_census_unknown"])
def test_decisive_check_survives_missing_optional_detail(tmp_path, check):
    runtime = _runtime(tmp_path)
    clock = [0.0]
    supervisor = IdleJobSupervisor(runtime, monotonic=lambda: clock[0])
    try:
        assert supervised_tick(supervisor, POLICY)["reason"] == "idle_delay"
        clock[0] = 10.0
        status = supervisor.tick(DemandObservation("unknown", check), agent_instance_id="agent-1")
        assert status["reason"] == "unknown_demand"
        detail = idle_job_status(runtime)["interval_detail"]
        assert detail["idle_elapsed_seconds"] == 0
        assert detail["last_reset"]["check"] == check
        clock[0] += 1
        assert supervised_tick(supervisor, POLICY)["reason"] == "idle_delay"
        assert idle_job_status(runtime)["interval_detail"]["idle_elapsed_seconds"] == 0
    finally:
        assert supervisor.shutdown()


@pytest.mark.parametrize("training", ["quiet", "unknown", "busy"])
def test_failed_tick_discards_credit_without_second_delivery(tmp_path, monkeypatch, training):
    from qqtools.plugins.qexp.agent.idle_job_integration import advance_machine_idle_job

    runtime = _runtime(tmp_path)
    clock = [0.0]
    supervisor = IdleJobSupervisor(runtime, monotonic=lambda: clock[0])
    attempts = []

    def fail(observation, *args):
        attempts.append(observation.demand)
        raise OSError("supervision unavailable")

    try:
        assert supervised_tick(supervisor, POLICY)["reason"] == "idle_delay"
        clock[0] = 45.0
        with monkeypatch.context() as patch:
            patch.setattr(supervisor, "_advance", fail)
            assert (
                advance_machine_idle_job(
                    supervisor,
                    training=training,
                    gpu_observation=(POLICY, idle_view(supervisor, POLICY)),
                    instance_id="agent-1",
                    partition_observation="clear",
                    enablement_converged=True,
                )
                == {}
            )
        assert attempts == ["idle" if training == "quiet" else training]
        assert supervisor._state.interval.since is None
        assert supervisor._state.pending_stop.reason == ("busy" if training == "busy" else "unknown_demand")
        clock[0] = 60.0
        assert supervised_tick(supervisor, POLICY)["reason"] == "idle_delay"
        detail = idle_job_status(runtime)["interval_detail"]
        assert detail["idle_elapsed_seconds"] == 0
        assert detail["last_reset"]["elapsed_seconds"] == 45.0
        assert detail["last_reset"]["check"] == ("busy" if training == "busy" else "observation_failed")
        assert read_idle_job_ownership(runtime.root) is None
    finally:
        assert supervisor.shutdown()


def test_unknown_during_ownership_clears_credit_even_after_exit(tmp_path, monkeypatch):
    runtime = _runtime(tmp_path)
    clock = [0.0]
    supervisor = IdleJobSupervisor(runtime, monotonic=lambda: clock[0])
    try:
        assert supervised_tick(supervisor, POLICY)["reason"] == "idle_delay"
        clock[0] = 10.0
        # Stop reconciliation discovers the original owner has exited.
        with monkeypatch.context() as patch:
            from qqtools.plugins.qexp.agent.idle_job_policy import ExactOwner, PendingStop
            from qqtools.plugins.qexp.agent.idle_job_reconciliation import OwnershipSample, Reconciliation

            patch.setattr(
                supervisor, "_reconcile_locked", lambda **kwargs: Reconciliation("empty", OwnershipSample(None))
            )
            owner = ExactOwner(2, "runtime", "boot", "job", 1, (0,), 1, 1, "time")
            supervisor._settle_stop(
                supervisor._load_config().config,
                PendingStop("unknown_demand", "observation_failed", owner),
                previous=supervisor._state,
            )
        assert supervisor._state.interval.since is None
    finally:
        assert supervisor.shutdown()
