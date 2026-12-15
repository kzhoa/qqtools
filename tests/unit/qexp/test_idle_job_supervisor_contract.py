"""Public tick and durable-record traces for the Idle Job supervisor."""

from __future__ import annotations

import json
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent import idle_job, idle_job_effects
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.idle_job_config import set_idle_job_config
from qqtools.plugins.qexp.agent.idle_job_observation import DemandObservation
from qqtools.plugins.qexp.agent.idle_job_process import IdleJobProcessObservation
from qqtools.plugins.qexp.agent.idle_launch_permit import poll_idle_launch_permit, send_idle_launch_ready
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.gpu_policy import GpuDiscovery, GpuReservationPolicy
from qqtools.plugins.qexp.runtime import store
from qqtools.plugins.qexp.runtime.resources.idle_job import (
    clear_idle_job_ownership,
    idle_job_guard,
    idle_job_instance_path,
    read_idle_job_ownership,
    write_idle_job_ownership,
)
from tests.helpers.qexp.idle_supervision import supervised_tick

POLICY = GpuReservationPolicy(GpuDiscovery((0,), "available"), None, "unset")
STAMP = "1970-01-01T00:01:40Z"


@dataclass
class Clock:
    monotonic: float = 0
    wall: float = 100

    def supervisor(self, runtime):
        return idle_job.IdleJobSupervisor(runtime, monotonic=lambda: self.monotonic, wall_clock=lambda: self.wall)


def _runtime(tmp_path, *, delay):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1", agent_mode="daemon")
    config = set_idle_job_config(
        runtime, enabled=True, command="python -c pass", gpu_ids=(0,), idle_delay_seconds=delay
    )
    return runtime, config


def _idle(supervisor):
    return supervised_tick(supervisor, POLICY)


def _state(runtime):
    return json.loads((runtime.root / "idle-job/state.json").read_text())["idle_job_state"]


def _status(runtime):
    return idle_job.idle_job_status(runtime)


def test_unknown_and_busy_reset_credit_even_when_reconciliation_is_deferred(tmp_path):
    runtime, _ = _runtime(tmp_path, delay=60)
    clock = Clock()
    supervisor = clock.supervisor(runtime)
    try:
        assert _idle(supervisor)["reason"] == "idle_delay"
        clock.monotonic = 10
        unknown = DemandObservation("unknown", "demand_census_unknown")
        assert supervisor.tick(unknown)["reason"] == "unknown_demand"
        assert _status(runtime)["interval_detail"]["idle_elapsed_seconds"] == 0

        clock.monotonic = 15
        assert _idle(supervisor)["reason"] == "idle_delay"
        assert _status(runtime)["interval_detail"]["idle_elapsed_seconds"] == 0
        assert _status(runtime)["interval_detail"]["last_reset"]["elapsed_seconds"] == 10

        clock.monotonic = 20
        with idle_job_guard(runtime.root, blocking=False) as acquired:
            assert acquired
            assert supervisor.tick(DemandObservation("busy"))["reason"] == "ownership_reconciliation_failed"
        assert _idle(supervisor)["reason"] == "idle_delay"
        interval = _status(runtime)["interval_detail"]
        assert interval["idle_elapsed_seconds"] == 0
        assert interval["last_reset"]["check"] == "busy"
        assert interval["last_reset"]["elapsed_seconds"] == 5
        assert read_idle_job_ownership(runtime.root) is None
    finally:
        assert supervisor.shutdown()


def test_pending_stop_cannot_follow_owner_replacement(tmp_path, monkeypatch):
    runtime, config = _runtime(tmp_path, delay=60)
    supervisor = Clock().supervisor(runtime)
    owner = {
        "version": 2,
        "runtime_id": supervisor.runtime_id,
        "boot_id": idle_job.current_boot_id(),
        "instance_id": "1" * 32,
        "phase": "running",
        "config_revision": config.revision,
        "gpu_ids": [0],
        "parent_pid": 1,
        "parent_start_ticks": 1,
        "created_at": STAMP,
    }
    replacement = {**owner, "instance_id": "2" * 32}
    for record in (owner, replacement):
        idle_job_instance_path(runtime.root, record["instance_id"]).mkdir(parents=True)

    samples = []

    def unreadable(directory, *, owner):
        samples.append(owner["instance_id"])
        return IdleJobProcessObservation("unknown", reason="unreadable_instance")

    monkeypatch.setattr(idle_job, "observe_idle_job_process", unreadable)
    busy = DemandObservation("busy")
    try:
        with idle_job_guard(runtime.root, blocking=False) as acquired:
            assert acquired
            write_idle_job_ownership(runtime.root, owner)
        assert supervisor.tick(busy)["reason"] == "cleanup_uncertain"
        assert supervisor.has_local_instance
        with idle_job_guard(runtime.root, blocking=False) as acquired:
            assert acquired
            clear_idle_job_ownership(runtime.root, owner["instance_id"])
            write_idle_job_ownership(runtime.root, replacement)
        assert supervisor.tick(busy)["reason"] == "ownership_changed"
        assert samples == [owner["instance_id"]]
        assert read_idle_job_ownership(runtime.root) == replacement
        assert not list((runtime.root / "idle-job/instances").glob("*/stop.json"))
    finally:
        with idle_job_guard(runtime.root, blocking=False) as acquired:
            assert acquired
            clear_idle_job_ownership(runtime.root, replacement["instance_id"])
        assert supervisor.shutdown()


class _FakeChild:
    def poll(self):
        return None


@pytest.mark.parametrize("foreign_field", [None, "boot_id", "runtime_id"])
def test_launch_witness_and_terminal_release_preserve_matching_retry_on_reload(tmp_path, monkeypatch, foreign_field):
    runtime, _ = _runtime(tmp_path, delay=0)
    clock = Clock()
    supervisor = clock.supervisor(runtime)
    restarted = None
    endpoints = []
    process = IdleJobProcessObservation("present")
    samples = []

    def observe(directory, *, owner):
        samples.append((directory.name, owner["phase"]))
        return process

    with ExitStack() as sockets:

        def spawn(directory, *, permit_socket, **kwargs):
            endpoint = sockets.enter_context(permit_socket.dup())
            endpoints.append((directory.name, endpoint))
            send_idle_launch_ready(endpoint)
            return _FakeChild()

        monkeypatch.setattr(idle_job_effects, "spawn_idle_job", spawn)
        monkeypatch.setattr(idle_job, "observe_idle_job_process", observe)
        try:
            status = _idle(supervisor)
            assert (status["state"], status["reason"]) == ("waiting", "preparing")
            owner = read_idle_job_ownership(runtime.root)
            assert owner["phase"] == "prepared"
            assert supervisor.has_local_instance
            assert len(endpoints) == 1
            instance, endpoint = endpoints[0]
            assert instance == owner["instance_id"]
            assert poll_idle_launch_permit(endpoint, instance) is None

            status_path = runtime.root / "idle-job/status.json"
            prepared_inode = status_path.stat().st_ino
            assert _idle(supervisor)["reason"] == "preparing"
            assert poll_idle_launch_permit(endpoint, instance) is not None
            assert status_path.stat().st_ino == prepared_inode

            with idle_job_guard(runtime.root, blocking=False) as acquired:
                assert acquired
                write_idle_job_ownership(runtime.root, {**owner, "phase": "launching"})
            status = _idle(supervisor)
            assert (status["state"], status["reason"], status["process"]) == ("waiting", "preparing", None)
            assert read_idle_job_ownership(runtime.root)["phase"] == "launching"

            identity = {key: owner[key] for key in ("runtime_id", "instance_id", "boot_id")}
            registration = {
                **identity,
                "version": 1,
                "supervisor_pid": 11,
                "supervisor_start_ticks": 12,
                "pid": 13,
                "start_time_ticks": 14,
                "process_group_id": 13,
                "started_at": STAMP,
                "command_started": True,
            }
            process = IdleJobProcessObservation("present", registration, command_started=True)
            assert _idle(supervisor)["state"] == "running"
            assert _status(runtime)["process"] == registration
            assert read_idle_job_ownership(runtime.root)["phase"] == "running"
            key = _state(runtime)["observation_key"]
            assert key is not None
            exit_record = {**identity, "version": 1, "returncode": 7, "reason": "command_failed", "exited_at": STAMP}
            directory = idle_job_instance_path(runtime.root, instance)
            store.atomic_replace(directory / "exit.json", {"idle_job_exit": exit_record})
            process = IdleJobProcessObservation("absent", exit_record=exit_record)

            if foreign_field:
                # The same instance id on another boot or runtime is not this exit's receipt.
                state = _state(runtime)
                state["last_exit"] = {**exit_record, foreign_field: "different"}
                store.atomic_replace(runtime.root / "idle-job/state.json", {"idle_job_state": state})
                supervisor = clock.supervisor(runtime)
            status = _idle(supervisor)
            assert (status["state"], status["next_retry_at"], status["failure_count"]) == ("backoff", 101, 1)
            assert samples[-1] == (instance, "running")
            assert read_idle_job_ownership(runtime.root) is None
            assert not supervisor.has_local_instance
            persisted = _state(runtime)
            assert persisted["last_exit"] == exit_record
            assert (persisted["observation_key"], persisted["retry_at"], persisted["failure_count"]) == (key, 101, 1)

            restarted = clock.supervisor(runtime)
            assert _idle(restarted)["state"] == "backoff"
            assert _state(runtime)["last_exit"] == exit_record
            assert len(endpoints) == 1
            clock.wall = 101
            assert _idle(restarted)["reason"] == "preparing"
            assert len(endpoints) == 2
            assert endpoints[1][0] != instance
        finally:
            process = IdleJobProcessObservation("absent")
            if restarted is not None:
                assert restarted.shutdown()
            assert supervisor.shutdown()


def test_both_status_writes_can_fail_without_changing_decision_or_leaking_detail(tmp_path, monkeypatch):
    runtime, _ = _runtime(tmp_path, delay=60)
    clock = Clock()
    supervisor = clock.supervisor(runtime)
    attempts = []
    status_path = runtime.root / "idle-job/status.json"
    replace = store.os.replace

    def fail_status_replace(source, target):
        if target == status_path:
            attempts.append(json.loads(Path(source).read_text()))
            raise OSError("injected status write failure")
        return replace(source, target)

    try:
        assert _idle(supervisor)["reason"] == "idle_delay"
        clock.monotonic = 10
        with monkeypatch.context() as patch:
            patch.setattr(store.os, "replace", fail_status_replace)
            status = supervisor.tick(
                DemandObservation("unknown", "demand_census_unknown"),
                demand_detail={"code": "demand_census_unknown", "project_count": 0, "projects": []},
                agent_instance_id="trace-agent",
            )
        assert (status["state"], status["reason"]) == ("waiting", "unknown_demand")
        enriched, base = attempts
        assert enriched["idle_job_demand_detail"]["agent_instance_id"] == "trace-agent"
        assert base == {"idle_job_status": status}
        assert _status(runtime)["reason"] == "idle_delay"

        clock.monotonic = 12
        assert _idle(supervisor)["reason"] == "idle_delay"
        current = _status(runtime)
        assert current["demand_detail"] is None
        assert current["interval_detail"]["idle_elapsed_seconds"] == 0
    finally:
        assert supervisor.shutdown()


def test_missing_cycle_gpu_view_cannot_reuse_prior_visibility_at_threshold(tmp_path):
    runtime, _ = _runtime(tmp_path, delay=60)
    clock = Clock()
    supervisor = clock.supervisor(runtime)
    try:
        assert _idle(supervisor)["reason"] == "idle_delay"
        clock.monotonic = 60
        status = supervisor.tick(DemandObservation("idle"), POLICY)
        assert status["reason"] == "gpu_policy_unavailable"
        assert read_idle_job_ownership(runtime.root) is None
        assert _idle(supervisor)["reason"] == "idle_delay"
        interval = _status(runtime)["interval_detail"]
        assert interval["idle_elapsed_seconds"] == 0
        assert interval["last_reset"]["elapsed_seconds"] == 60
    finally:
        assert supervisor.shutdown()
