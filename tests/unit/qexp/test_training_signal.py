"""The training level is independent of the daemon's broader demand flag."""

from contextlib import contextmanager
from unittest.mock import Mock

import pytest

from qqtools.plugins.qexp.agent import dispatch_loop
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.runtime.resources.cpu_lane import set_cpu_lane_capacity
from tests.helpers.qexp.scheduling import attached_project_io_executor


@pytest.fixture
def machine(tmp_path):
    runtime = MachineRuntime(tmp_path / "runtime")
    initialize_machine(runtime, "host")
    set_cpu_lane_capacity(runtime.root, capacity=2)
    with attached_project_io_executor(runtime):
        yield runtime, dispatch_loop._project_io_controller(runtime)


def cycle(runtime):
    assert dispatch_loop.dispatch_machine_cycle_locked(runtime, available_gpus=[0]) == []
    return runtime.last_cycle_training


def test_empty_registry_and_background_churn(machine, monkeypatch):
    runtime, controller = machine
    assert runtime.last_cycle_training == "unknown"
    polls = Mock(wraps=controller.executor.poll)
    monkeypatch.setattr(controller.executor, "poll", polls)
    assert cycle(runtime) == "quiet"
    assert not runtime.last_cycle_had_demand
    assert polls.call_count == 1
    monkeypatch.setattr(controller, "advance_maintenance_event_flushes", Mock(side_effect=OSError))
    assert cycle(runtime) == "quiet"
    assert runtime.last_cycle_had_demand
    assert polls.call_count == 2


@pytest.mark.parametrize("lane", ["gpu", "cpu"])
@pytest.mark.parametrize("role", ["primary", "borrow"])
@pytest.mark.parametrize("event", ["candidate", "claimed", "observation_error", "claim_error", "busy_error"])
def test_lane_signal(machine, monkeypatch, lane, role, event):
    runtime, controller = machine

    def response(*args, **kwargs):
        if (kwargs["lane"], kwargs["admission_role"]) != (lane, role):
            return {}
        if "observations" in kwargs:
            if event in {"claim_error", "busy_error"}:
                raise OSError
            return {"p": {"outcome": "claimed"}} if event == "claimed" else {}
        if event == "observation_error":
            raise OSError
        return {"p": {"outcome": "candidate"}} if event in {"candidate", "busy_error"} else {}

    observe = Mock(side_effect=response)
    claims = Mock(side_effect=response)
    monkeypatch.setattr(controller, "advance_scheduler_observations", observe)
    monkeypatch.setattr(controller, "advance_scheduler_claims", claims)
    monkeypatch.setattr(controller, "issue_borrow_admission", Mock(return_value=object()))
    assert cycle(runtime) == ("unknown" if event in {"observation_error", "claim_error"} else "busy")
    if event in {"candidate", "claimed"}:
        assert observe.call_count == claims.call_count == 4
        assert runtime.last_cycle_had_demand == (event == "claimed" or role == "primary")


def test_borrow_without_grant(machine, monkeypatch):
    runtime, controller = machine

    def observe(*args, admission_role, **kwargs):
        return {"p": {"outcome": "candidate"}} if admission_role == "borrow" else {}

    monkeypatch.setattr(controller, "advance_scheduler_observations", observe)
    monkeypatch.setattr(controller, "issue_borrow_admission", Mock(return_value=None))
    monkeypatch.setattr(controller, "advance_scheduler_claims", Mock(return_value={}))
    assert cycle(runtime) == "quiet"


@pytest.mark.parametrize("read", [1, 2, 3, 4, 5])
def test_capacity_or_final_snapshot_failure(machine, monkeypatch, read):
    runtime, _ = machine
    snapshot = dispatch_loop.reservation_snapshot(runtime.root)
    snapshots = [snapshot] * 5
    snapshots[read - 1] = OSError()
    monkeypatch.setattr(dispatch_loop, "reservation_snapshot", Mock(side_effect=snapshots))
    assert cycle(runtime) == "unknown"


@pytest.mark.parametrize("lane", ["cpu", "gpu"])
@pytest.mark.parametrize("state", ["active", "provisional"])
@pytest.mark.parametrize("read", [4, 5])
def test_occupancy_wins_over_error(machine, monkeypatch, lane, state, read):
    from dataclasses import replace

    runtime, controller = machine
    snapshot = dispatch_loop.reservation_snapshot(runtime.root)
    record = {"cpu_slots": 1} if lane == "cpu" else {"gpu_ids": [0]}
    occupied = replace(snapshot, **{state: (record,)})
    snapshots = [snapshot] * 5
    snapshots[read - 1] = occupied
    monkeypatch.setattr(dispatch_loop, "reservation_snapshot", Mock(side_effect=snapshots))
    monkeypatch.setattr(controller, "advance_scheduler_observations", Mock(side_effect=OSError))
    assert cycle(runtime) == "busy"


@pytest.mark.parametrize("event, expected", [("failed", "unknown"), ("occupied", "busy")])
def test_launch_recheck_updates_training(machine, monkeypatch, event, expected):
    from dataclasses import replace

    runtime, controller = machine
    snapshot = dispatch_loop.reservation_snapshot(runtime.root)
    latest = OSError() if event == "failed" else replace(snapshot, provisional=({"cpu_slots": 1},))
    monkeypatch.setattr(dispatch_loop, "reservation_snapshot", Mock(side_effect=[snapshot] * 5 + [latest]))
    monkeypatch.setattr(controller, "advance_scheduler_launch_authorizations", Mock(return_value={"old": {}}))
    assert cycle(runtime) == expected
    assert runtime.last_cycle_had_demand == (event == "failed")


def test_only_pending_claim_offers_count_after_admission(machine, monkeypatch):
    runtime, controller = machine
    turn = controller.admission_turn

    @contextmanager
    def admission():
        with turn():
            yield
        controller._scheduler_driver.pending_claim_offers["offer"] = object()

    monkeypatch.setattr(controller, "admission_turn", admission)
    try:
        assert cycle(runtime) == "busy"
    finally:
        controller._scheduler_driver.pending_claim_offers.clear()


def test_failed_turn_discards_previous_quiet(machine, monkeypatch):
    runtime, controller = machine
    assert cycle(runtime) == "quiet"

    @contextmanager
    def failure():
        yield
        raise RuntimeError("turn failed")

    monkeypatch.setattr(controller, "admission_turn", failure)
    with pytest.raises(RuntimeError, match="turn failed"):
        cycle(runtime)
    assert runtime.last_cycle_training == "unknown"


@pytest.mark.parametrize("completed", [False, True])
def test_pending_handoff_counts_even_if_polled_to_completion(machine, monkeypatch, completed):
    runtime, _ = machine
    runtime.pending_launch_handoffs["p", "attempt"] = object()

    def poll(*args, **kwargs):
        if completed:
            runtime.pending_launch_handoffs.clear()

    monkeypatch.setattr(dispatch_loop._LaunchHandoffBatch, "poll", poll)
    try:
        assert cycle(runtime) == "busy"
        assert runtime.last_cycle_had_demand == (not completed)
    finally:
        runtime.pending_launch_handoffs.clear()


def test_non_training_admission_does_not_count(machine, monkeypatch):
    runtime, controller = machine
    monkeypatch.setattr(type(controller), "has_pending_admission", property(lambda self: True))
    assert cycle(runtime) == "quiet"
    assert runtime.last_cycle_had_demand
