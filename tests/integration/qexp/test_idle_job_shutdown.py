"""Shutdown bounds machine admission waits and retains unconfirmed ownership."""

import multiprocessing
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from multiprocessing.synchronize import Event
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.idle_job import IdleJobSupervisor
from qqtools.plugins.qexp.agent.idle_job_config import set_idle_job_config
from qqtools.plugins.qexp.agent.idle_job_process import idle_job_processes_exited
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.gpu_policy import GpuDiscovery, GpuReservationPolicy
from qqtools.plugins.qexp.runtime.resources.idle_job import (
    idle_job_guard,
    idle_job_instance_path,
    read_idle_job_ownership,
)
from qqtools.plugins.qexp.runtime.store import read_json
from tests.helpers.qexp.idle_supervision import supervised_tick

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _hold_admission(root: Path, held: Event, release: Event, watchdog_seconds: float) -> None:
    with idle_job_guard(root) as acquired:
        assert acquired
        held.set()
        release.wait(watchdog_seconds)


@contextmanager
def _contend_for_admission(root: Path, *, watchdog_seconds: float) -> Iterator[None]:
    ctx = multiprocessing.get_context("spawn")
    held, release = ctx.Event(), ctx.Event()
    holder = ctx.Process(target=_hold_admission, args=(root, held, release, watchdog_seconds))
    holder.start()
    try:
        assert held.wait(5), "admission holder did not acquire its lock"
        yield
    finally:
        release.set()
        holder.join(5)
        if holder.is_alive():
            holder.kill()
            holder.join(5)
        assert holder.exitcode == 0
        holder.close()


@pytest.fixture
def idle_runtime(tmp_path: Path) -> MachineRuntime:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "shutdown-test", agent_mode="daemon")
    set_idle_job_config(
        runtime,
        enabled=True,
        command=f'{sys.executable} -c "import time; time.sleep(60)"',
        idle_delay_seconds=0,
        stop_timeout_seconds=0.2,
    )
    return runtime


@pytest.fixture
def running_supervisor(idle_runtime: MachineRuntime) -> Iterator[IdleJobSupervisor]:
    supervisor = IdleJobSupervisor(idle_runtime)
    policy = GpuReservationPolicy(GpuDiscovery((0,), "available"), None, "unset")
    try:
        deadline = time.monotonic() + 10
        status = supervised_tick(supervisor, policy)
        while status["state"] != "running":
            assert time.monotonic() < deadline, status
            time.sleep(0.02)
            status = supervised_tick(supervisor, policy)
        yield supervisor
    finally:
        assert supervisor.shutdown()


def _assert_reclaimed(root: Path, directory: Path) -> None:
    assert read_idle_job_ownership(root) is None
    assert idle_job_processes_exited(directory)
    assert read_json(directory / "stop.json")["reason"] == "agent_stop"


def test_shutdown_reclaims_after_admission_released_before_deadline(running_supervisor: IdleJobSupervisor):
    root = running_supervisor.root
    owner = read_idle_job_ownership(root)
    assert owner is not None
    directory = idle_job_instance_path(root, owner["instance_id"])
    with _contend_for_admission(root, watchdog_seconds=0.15):
        assert running_supervisor.shutdown(timeout=3)
    _assert_reclaimed(root, directory)
    assert not running_supervisor.has_local_instance


def test_zero_timeout_checks_empty_slot_once_without_sleep(idle_runtime: MachineRuntime, monkeypatch):
    from qqtools.plugins.qexp.agent.idle_local_reader import IdleLocalReader

    deadlines = []
    read_before = IdleLocalReader.read_before

    def count_reads(reader, read, *, deadline):
        deadlines.append(deadline)
        return read_before(reader, read, deadline=deadline)

    monkeypatch.setattr(IdleLocalReader, "read_before", count_reads)

    def unexpected_sleep(seconds):
        pytest.fail(f"zero-timeout shutdown tried to sleep for {seconds} seconds")

    supervisor = IdleJobSupervisor(idle_runtime, monotonic=lambda: -100_000.0, sleep=unexpected_sleep)
    assert supervisor.shutdown(timeout=0)
    assert len(deadlines) == 1
    assert not supervisor.has_local_instance


@pytest.mark.parametrize("offline_reclaim", [False, True], ids=["retry", "offline-reclaim"])
def test_zero_timeout_requests_stop_and_defers_unconfirmed_cleanup(
    running_supervisor: IdleJobSupervisor, offline_reclaim: bool, monkeypatch
):
    from qqtools.plugins.qexp.agent.lifecycle import stop_machine_agent

    root = running_supervisor.root
    owner = read_idle_job_ownership(root)
    assert owner is not None
    directory = idle_job_instance_path(root, owner["instance_id"])

    def unexpected_sleep(seconds):
        pytest.fail(f"zero-timeout shutdown tried to sleep for {seconds} seconds")

    with monkeypatch.context() as patch:
        patch.setattr(running_supervisor, "_sleep", unexpected_sleep)
        assert running_supervisor.shutdown(timeout=0) is False
    assert running_supervisor.has_local_instance
    assert read_idle_job_ownership(root) == {**owner, "phase": "stopping"}
    assert read_json(directory / "stop.json")["reason"] == "agent_stop"

    if offline_reclaim:
        assert stop_machine_agent(running_supervisor.runtime) is False
    else:
        assert running_supervisor.shutdown(timeout_seconds=3)
    _assert_reclaimed(root, directory)


def test_shutdown_converts_remaining_budget_and_sleeps_outside_admission(running_supervisor, monkeypatch):
    from qqtools.plugins.qexp.agent.idle_local_reader import IdleLocalReader

    now = [-100_000.0]
    budgets = []
    sleeps = []

    def read_before(reader, read, *, deadline):
        budgets.append(deadline - time.monotonic())
        return None

    def sleep(seconds):
        with idle_job_guard(running_supervisor.root, blocking=False) as acquired:
            assert acquired
        sleeps.append(seconds)
        now[0] += seconds

    with monkeypatch.context() as patch:
        patch.setattr(running_supervisor, "_monotonic", lambda: now[0])
        patch.setattr(running_supervisor, "_sleep", sleep)
        patch.setattr(IdleLocalReader, "read_before", read_before)
        assert running_supervisor.shutdown(timeout=0.075) is False
    assert len(budgets) == 2
    assert 0 < budgets[0] <= 0.05
    assert 0 < budgets[1] <= 0.025 + 1e-9
    assert sleeps == pytest.approx([0.05, 0.025])
    assert running_supervisor.has_local_instance


def test_positive_shutdown_does_not_attempt_admission_after_deadline(idle_runtime, monkeypatch):
    from qqtools.plugins.qexp.agent import idle_job

    now = [0.0]
    boot = idle_job.current_boot_id

    def slow_boot():
        now[0] += 1
        return boot()

    def unexpected_attempt(*args, **kwargs):
        pytest.fail("an expired positive timeout attempted admission")

    supervisor = IdleJobSupervisor(idle_runtime, monotonic=lambda: now[0])
    monkeypatch.setattr(idle_job, "current_boot_id", slow_boot)
    monkeypatch.setattr(idle_job, "idle_job_guard", unexpected_attempt)
    assert supervisor.shutdown(timeout=0.5) is False


def test_late_shutdown_absence_cannot_release_owner(running_supervisor, monkeypatch):
    from qqtools.plugins.qexp.agent import idle_job
    from qqtools.plugins.qexp.agent.idle_job_process import IdleJobProcessObservation

    root = running_supervisor.root
    owner = read_idle_job_ownership(root)
    assert owner is not None
    directory = idle_job_instance_path(root, owner["instance_id"])
    started, release, finished = threading.Event(), threading.Event(), threading.Event()

    def stalled(instance_dir, *, owner):
        assert instance_dir == directory
        started.set()
        try:
            assert release.wait(2)
            return IdleJobProcessObservation("absent")
        finally:
            finished.set()

    try:
        with monkeypatch.context() as patch:
            patch.setattr(idle_job, "observe_idle_job_process", stalled)
            assert running_supervisor.shutdown(timeout=0.15) is False
            assert started.is_set() and not finished.is_set()
            with idle_job_guard(root, blocking=False) as acquired:
                assert acquired
    finally:
        release.set()
    assert finished.wait(2)
    assert read_idle_job_ownership(root) == owner
    assert not (directory / "stop.json").exists()
    assert running_supervisor.has_local_instance


@pytest.mark.parametrize(
    ("timeout", "offline_reclaim"),
    [(0.0, False), (0.15, False), (0.15, True)],
    ids=["zero", "retry", "offline-reclaim"],
)
def test_shutdown_returns_within_budget_while_admission_stays_held(
    running_supervisor: IdleJobSupervisor, timeout: float, offline_reclaim: bool
):
    from qqtools.plugins.qexp.agent.lifecycle import stop_machine_agent

    root = running_supervisor.root
    owner = read_idle_job_ownership(root)
    assert owner is not None
    directory = idle_job_instance_path(root, owner["instance_id"])
    with _contend_for_admission(root, watchdog_seconds=1.5):
        started = time.monotonic()
        result = running_supervisor.shutdown(timeout=timeout)
        elapsed = time.monotonic() - started
        assert elapsed < timeout + 0.5, f"shutdown with {timeout:g}s budget took {elapsed:.3f}s"
        assert result is False
        with idle_job_guard(root, blocking=False) as acquired:
            assert not acquired, "watchdog released admission before shutdown returned"
        assert running_supervisor.has_local_instance
        assert read_idle_job_ownership(root) == owner
        assert not (directory / "stop.json").exists()

    if offline_reclaim:
        assert stop_machine_agent(running_supervisor.runtime) is False
    else:
        assert running_supervisor.shutdown(timeout_seconds=3)
    _assert_reclaimed(root, directory)
