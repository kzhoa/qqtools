"""Observe local partition readiness and training priority at command execution."""

import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent import lifecycle
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.idle_job import IdleJobSupervisor
from qqtools.plugins.qexp.agent.idle_job_config import set_idle_job_config
from qqtools.plugins.qexp.agent.idle_job_status import idle_job_status
from qqtools.plugins.qexp.agent.lifecycle import start_machine_agent, stop_machine_agent
from qqtools.plugins.qexp.agent.project_io.controller import ProjectIOController
from qqtools.plugins.qexp.agent.readiness import capture_readiness_snapshot, wait_for_readiness
from qqtools.plugins.qexp.agent.setup import initialize_machine, initialize_project, register_projects
from qqtools.plugins.qexp.commands.task import submit
from qqtools.plugins.qexp.infrastructure.process import read_process_presence
from qqtools.plugins.qexp.runtime.resources.cpu_lane import set_cpu_lane_capacity
from qqtools.plugins.qexp.runtime.resources.idle_job import read_idle_job_ownership

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]

# Keep past groups even if terminal instance directories have already been pruned.
_COMMAND = """
import fcntl
import os
import sys
import time
from pathlib import Path
from qqtools.plugins.qexp.infrastructure.process import read_process_presence

event = sys.argv[1]
with Path(__file__).with_suffix(".trace").open("a+") as trace:
    fcntl.flock(trace, fcntl.LOCK_EX)
    trace.seek(0)
    for line in trace:
        previous, group = line.split()
        if previous == "idle" and read_process_presence(int(group), is_group=True).state != "absent":
            print("overlap", group, file=trace, flush=True)
            raise RuntimeError("previous Idle Job is still present")
    print(event, os.getpgrp(), file=trace, flush=True)
if event == "idle":
    time.sleep(120)
"""


def _machine(tmp_path: Path) -> MachineRuntime:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "test-machine")
    script = tmp_path / "command.py"
    script.write_text(_COMMAND)
    script.with_suffix(".trace").touch()
    set_idle_job_config(
        runtime,
        enabled=True,
        command=shlex.join([sys.executable, str(script), "idle"]),
        idle_delay_seconds=0,
        stop_timeout_seconds=0.2,
    )
    return runtime


def _trace(runtime: MachineRuntime) -> list[tuple[str, int]]:
    lines = (runtime.root.parent / "command.trace").read_text().splitlines()
    events = [(name, int(group)) for name, group in map(str.split, lines)]
    assert all(name != "overlap" for name, _ in events), events
    return events


def _wait(
    runtime: MachineRuntime,
    condition: Callable[[list[tuple[str, int]]], object],
) -> list[tuple[str, int]]:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        events = _trace(runtime)
        if condition(events):
            return events
        time.sleep(0.05)
    pytest.fail(f"Timed out: {_trace(runtime)}, {idle_job_status(runtime)}")


def _absent(group: int) -> bool:
    return read_process_presence(group, is_group=True).state == "absent"


def test_restart_then_repeated_training_preempts_each_replacement(tmp_path):
    runtime = _machine(tmp_path)
    set_cpu_lane_capacity(runtime.root, capacity=1)
    process = start_machine_agent(runtime, available_gpus=[0, 3], loop_interval=0.05)
    try:
        first = _wait(runtime, lambda events: events)[0][1]
        process.kill()
        process.wait(timeout=5)
        process = start_machine_agent(runtime, available_gpus=[0, 3], loop_interval=0.05)
        _wait(runtime, lambda events: len(events) >= 2)
        assert _absent(first)
        projects = [tmp_path / "first", tmp_path / "second"]
        for project in projects:
            initialize_project(project)
        result = register_projects(runtime, projects)
        assert [item["status"] for item in result["projects"]] == ["registered", "registered"]
        ready = wait_for_readiness(runtime, capture_readiness_snapshot(runtime), timeout_seconds=30)
        assert ready["ready"], ready
        for binding, lane in zip(runtime.load_registry()[1], ("cpu", "gpu"), strict=True):
            before = _wait(runtime, lambda events: events[-1][0] == "idle" and not _absent(events[-1][1]))
            submit(
                binding.root_config(),
                [sys.executable, str(tmp_path / "command.py"), lane],
                requested_gpus=int(lane == "gpu"),
                requested_cpus=1 if lane == "cpu" else None,
                working_dir=tmp_path,
            )
            _wait(
                runtime,
                lambda events: any(name == lane for name, _ in events),
            )
            assert _absent(before[-1][1])
        _wait(runtime, lambda events: events[-1][0] == "idle" and not _absent(events[-1][1]))
        set_idle_job_config(runtime, enabled=False)
        events = _wait(
            runtime,
            lambda events: (
                idle_job_status(runtime)["state"] == "disabled" and read_idle_job_ownership(runtime.root) is None
            ),
        )
        print("Command groups", events)
        assert all(_absent(group) for name, group in events if name == "idle")
        assert [name for name, _ in events if name != "idle"] == ["cpu", "gpu"]
    finally:
        stop_machine_agent(runtime)
        process.wait(timeout=5)


@pytest.mark.parametrize("lane", ["cpu", "gpu"])
def test_authorized_borrow_retries_after_placeholder_cleanup(tmp_path, lane):
    from qqtools.plugins.qexp.commands.group import change_worker, create_group

    runtime = _machine(tmp_path)
    set_cpu_lane_capacity(runtime.root, capacity=1)
    project = tmp_path / "borrow"
    initialize_project(project)
    register_projects(runtime, [project])
    cfg = runtime.load_registry()[1][0].root_config()
    create_group(cfg, "borrow-group")
    change_worker(cfg, "borrow-group", "test-machine", "set", role="borrow")
    process = start_machine_agent(runtime, available_gpus=[0], loop_interval=0.25)
    try:
        group = _wait(runtime, lambda events: events)[0][1]
        submit(
            cfg,
            [sys.executable, str(tmp_path / "command.py"), "borrow"],
            group="borrow-group",
            placement={"mode": "group", "machines": []},
            requested_gpus=int(lane == "gpu"),
            requested_cpus=1 if lane == "cpu" else None,
            working_dir=tmp_path,
        )
        _wait(runtime, lambda events: any(name == "borrow" for name, _ in events))
        assert _absent(group)
    finally:
        stop_machine_agent(runtime)
        process.wait(timeout=5)


# Delay the real iterator without changing the scan limits or the agent's decision.
_PARTITION_AGENT = """
import sys
from pathlib import Path
from qqtools.plugins.qexp.agent import helpers, lifecycle
from qqtools.plugins.qexp.runtime.resources.idle_job import read_idle_job_ownership

root = Path(sys.argv[1])
original = helpers._unregistered_partition_evidence
def delayed(runtime, registered):
    while not (root / "resume").exists():
        yield False
    if (root.parent / "command.trace").stat().st_size:
        owner = read_idle_job_ownership(root)
        if owner and owner["phase"] == "running":
            (root / "running-sweep").touch()
            while True:
                yield False
    for entry in original(runtime, registered):
        if entry:
            (root / "found-evidence").touch()
        yield entry

helpers._unregistered_partition_evidence = delayed
lifecycle.run_machine_agent_loop(root, available_gpus=[0], loop_interval=0.05)
"""


def test_no_initial_credit_until_partitions_clear_and_incomplete_continuation_stops(tmp_path):
    runtime = _machine(tmp_path)
    for index in range(65):
        (runtime.paths["projects"] / f"empty-{index}").mkdir(parents=True)
    blocker = runtime.paths["projects"] / "empty-0" / "orphan.json"
    blocker.write_text("{}")
    process = subprocess.Popen([sys.executable, "-c", _PARTITION_AGENT, str(runtime.root)], start_new_session=True)
    try:
        _wait(runtime, lambda _: idle_job_status(runtime)["reason"] == "partition_scan_pending")
        assert idle_job_status(runtime)["interval_detail"] is None
        assert read_idle_job_ownership(runtime.root) is None
        assert not _trace(runtime)
        (runtime.root / "resume").touch()
        _wait(
            runtime,
            lambda _: (
                (runtime.root / "found-evidence").exists() and idle_job_status(runtime)["reason"] == "unknown_demand"
            ),
        )
        assert idle_job_status(runtime)["interval_detail"] is None
        assert read_idle_job_ownership(runtime.root) is None
        assert not _trace(runtime)
        blocker.unlink()
        group = _wait(runtime, lambda events: events)[0][1]
        _wait(runtime, lambda _: (runtime.root / "running-sweep").exists())
        events = _wait(runtime, lambda _: _absent(group) and read_idle_job_ownership(runtime.root) is None)
        print("Command groups", events)
        assert events == [("idle", group)]
    finally:
        stop_machine_agent(runtime)
        process.wait(timeout=5)


@pytest.mark.parametrize(
    ("fault", "expected"),
    [
        ("stop", ["stop", "unknown"]),
        ("admission_close", ["admission_close", "unknown"]),
        ("migration_skip", ["migration_skip", "unknown"]),
        ("publication", ["idle", "publication"]),
        ("tick", ["idle", "tick"]),
    ],
)
def test_lifecycle_delivers_once_per_turn(tmp_path, monkeypatch, fault, expected):
    runtime = _machine(tmp_path)
    set_idle_job_config(runtime, idle_delay_seconds=300)
    turns: list[list[str]] = []
    events: list[str] = []
    tick = IdleJobSupervisor.tick
    publish = lifecycle._publish_process_status
    migration = runtime.migration_read_guard
    admission = ProjectIOController.admission_turn

    def inject(stage: str) -> bool:
        if len(turns) != 1 or stage != fault or stage in events:
            return False
        events.append(stage)
        return True

    @contextmanager
    def migration_guard(*args, **kwargs):
        if inject("migration_skip"):
            yield False
        else:
            with migration(*args, **kwargs) as acquired:
                yield acquired

    @contextmanager
    def admission_turn(controller):
        with admission(controller):
            yield
        if not controller.turn_tracker.scope_active and inject("stop"):
            stop = signal.getsignal(signal.SIGTERM)
            assert callable(stop)
            stop(signal.SIGTERM, None)
        if not controller.turn_tracker.scope_active and inject("admission_close"):
            raise OSError("failed closing dispatch admission")

    def observe_tick(supervisor, observation, *args, **kwargs):
        events.append(observation.demand)
        result = tick(supervisor, observation, *args, **kwargs)
        if inject("tick"):
            raise OSError("lost tick result")
        return result

    def publish_status(*args, **kwargs):
        if inject("publication"):
            raise OSError("failed publishing lifecycle status")
        return publish(*args, **kwargs)

    def finish_turn(*args, **kwargs):
        turns.append(events.copy())
        events.clear()
        if len(turns) == 2:
            # Invoke the loop's installed stop handler after all fallback paths.
            stop = signal.getsignal(signal.SIGTERM)
            assert callable(stop)
            stop(signal.SIGTERM, None)
        return False

    monkeypatch.setattr(runtime, "migration_read_guard", migration_guard)
    monkeypatch.setattr(ProjectIOController, "admission_turn", admission_turn)
    monkeypatch.setattr(IdleJobSupervisor, "tick", observe_tick)
    monkeypatch.setattr(lifecycle, "_publish_process_status", publish_status)
    monkeypatch.setattr(lifecycle.idle_exit, "can_exit_when_idle", finish_turn)
    lifecycle.run_machine_agent_loop(runtime, available_gpus=[0], loop_interval=0.01)
    assert turns == [["idle"], expected]
    assert not _trace(runtime)
