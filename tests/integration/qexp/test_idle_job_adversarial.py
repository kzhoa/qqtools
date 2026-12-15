"""Idle Job recovery traces across failed writes and changing ownership."""

import shlex
import sys
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent import idle_job, idle_job_effects
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.idle_job import IdleJobSupervisor
from qqtools.plugins.qexp.agent.idle_job_config import set_idle_job_config
from qqtools.plugins.qexp.agent.idle_job_process import idle_job_processes_exited
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.gpu_policy import GpuDiscovery, GpuReservationPolicy
from qqtools.plugins.qexp.runtime.resources.idle_job import idle_job_instance_path, read_idle_job_ownership
from qqtools.plugins.qexp.runtime.store import read_json
from tests.helpers.qexp.barriers import wait_for_condition
from tests.helpers.qexp.idle_supervision import supervised_tick

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]

POLICY = GpuReservationPolicy(GpuDiscovery((0,), "available"), None, "unset")


def _runtime(
    root: Path, *, delay: float = 0, python_args: tuple[str, ...] = ("-c", "import time; time.sleep(60)")
) -> MachineRuntime:
    runtime = MachineRuntime(root)
    initialize_machine(runtime, "test-machine", agent_mode="daemon")
    set_idle_job_config(
        runtime,
        enabled=True,
        command=shlex.join((sys.executable, *python_args)),
        idle_delay_seconds=delay,
        stop_timeout_seconds=0.2,
    )
    return runtime


def _running(supervisor: IdleJobSupervisor):
    wait_for_condition("running idle job", lambda: supervised_tick(supervisor, POLICY)["state"] == "running")
    owner = read_idle_job_ownership(supervisor.root)
    assert owner is not None and owner["phase"] == "running"
    return owner


def test_failed_stop_remains_targeted_after_a_new_owner_starts(tmp_path, monkeypatch):
    runtime = _runtime(tmp_path / "machine")
    original = IdleJobSupervisor(runtime)
    replacement = IdleJobSupervisor(runtime)
    try:
        owner = _running(original)
        directory = idle_job_instance_path(runtime.root, owner["instance_id"])
        stop_attempts = []

        def fail_stop(path, reason):
            stop_attempts.append((path, reason))
            raise OSError("stop publication interrupted")

        with monkeypatch.context() as patch:
            patch.setattr(idle_job_effects, "request_idle_job_stop", fail_stop)
            assert supervised_tick(original, POLICY, demand="busy")["state"] == "blocked"
            assert supervised_tick(original, POLICY)["state"] == "blocked"
        assert stop_attempts == [(directory, "busy"), (directory, "busy")]
        assert read_idle_job_ownership(runtime.root) == owner
        assert not (directory / "stop.json").exists()

        def release_old_owner() -> bool:
            supervised_tick(replacement, POLICY, demand="busy")
            return read_idle_job_ownership(runtime.root) is None

        wait_for_condition("release of the original owner", release_old_owner)
        assert idle_job_processes_exited(directory)
        new_owner = _running(replacement)
        assert new_owner["instance_id"] != owner["instance_id"]
        new_directory = idle_job_instance_path(runtime.root, new_owner["instance_id"])

        status = supervised_tick(original, POLICY)
        assert (status["state"], status["reason"]) == ("blocked", "ownership_changed")
        assert read_idle_job_ownership(runtime.root) == new_owner
        assert not (new_directory / "stop.json").exists()
        assert supervised_tick(original, POLICY)["state"] == "running"
    finally:
        assert replacement.shutdown()
        assert original.shutdown()


def test_interrupted_interval_writes_require_a_new_countdown(tmp_path, monkeypatch):
    runtime = _runtime(tmp_path / "machine", delay=60)
    state_path = runtime.root / "idle-job" / "state.json"
    now = 0
    supervisor = IdleJobSupervisor(runtime, monotonic=lambda: now)
    write = idle_job.atomic_replace
    faults = iter(("replace", "directory_fsync"))
    attempts = []

    def interrupt_interval(path, value, **kwargs):
        if path != state_path:
            return write(path, value, **kwargs)
        fault = next(faults)

        def interrupt(step):
            if step == fault:
                attempts.append((step, value["idle_job_state"]["idle_since"]))
                raise OSError(f"interval write interrupted at {step}")

        return write(path, value, io_step_observer=interrupt, **kwargs)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(idle_job, "atomic_replace", interrupt_interval)
            assert supervised_tick(supervisor, POLICY)["reason"] == "unknown_demand"
            assert not state_path.exists()
            assert read_idle_job_ownership(runtime.root) is None

            now = 60
            assert supervised_tick(supervisor, POLICY)["reason"] == "unknown_demand"
            assert read_json(state_path)["idle_job_state"]["idle_since"] == 60
            assert read_idle_job_ownership(runtime.root) is None

        assert attempts == [("replace", 0), ("directory_fsync", 60)]
        now = 120
        assert supervised_tick(supervisor, POLICY)["reason"] == "idle_delay"
        assert read_json(state_path)["idle_job_state"]["idle_since"] == 120
        now = 179
        assert supervised_tick(supervisor, POLICY)["reason"] == "idle_delay"
        assert read_idle_job_ownership(runtime.root) is None
    finally:
        assert supervisor.shutdown(timeout=0)


@pytest.mark.parametrize("unlinked", [False, True], ids=["before-unlink", "after-unlink"])
def test_failed_receipt_write_then_release_crash_replays_exactly_once(tmp_path, monkeypatch, unlinked):
    trigger = tmp_path / "exit-command"
    command = tmp_path / "fail-on-trigger.py"
    command.write_text(
        "from pathlib import Path\n"
        "import sys, time\n"
        "while not Path(sys.argv[1]).exists():\n"
        "    time.sleep(0.01)\n"
        "sys.exit(7)\n",
        encoding="utf-8",
    )
    runtime = _runtime(tmp_path / "machine", python_args=(str(command), str(trigger)))
    state_path = runtime.root / "idle-job" / "state.json"
    supervisor = IdleJobSupervisor(runtime, wall_clock=lambda: 100)
    write = idle_job.atomic_replace
    clear = idle_job_effects.clear_idle_job_ownership
    writes = []
    releases = []

    class ControllerCrash(BaseException):
        pass

    def fail_first_receipt(path, value, **kwargs):
        if path == state_path and (receipt := value["idle_job_state"]["last_exit"]) is not None:
            writes.append(receipt["instance_id"])
            if len(writes) == 1:
                raise OSError("terminal receipt write interrupted")
        return write(path, value, **kwargs)

    def crash_at_release(root, instance_id):
        releases.append(instance_id)
        if unlinked:
            clear(root, instance_id)
        raise ControllerCrash

    try:
        owner = _running(supervisor)
        instance_id = owner["instance_id"]
        directory = idle_job_instance_path(runtime.root, instance_id)
        original = read_json(state_path)["idle_job_state"]
        assert original["observation_key"] and original["last_exit"] is None

        trigger.touch()
        wait_for_condition("failed idle command has exited", lambda: idle_job_processes_exited(directory))
        with monkeypatch.context() as patch:
            patch.setattr(idle_job, "atomic_replace", fail_first_receipt)
            patch.setattr(idle_job_effects, "clear_idle_job_ownership", crash_at_release)
            assert supervised_tick(supervisor, POLICY, demand="busy")["reason"] == "cleanup_uncertain"
            assert read_idle_job_ownership(runtime.root) == owner
            assert read_json(state_path)["idle_job_state"] == original
            assert writes == [instance_id] and not releases

            with pytest.raises(ControllerCrash):
                supervised_tick(supervisor, POLICY, demand="busy")
            assert writes == [instance_id, instance_id] and releases == [instance_id]
            assert (read_idle_job_ownership(runtime.root) is None) == unlinked

        receipt = read_json(state_path)["idle_job_state"]
        assert receipt["last_exit"]["instance_id"] == instance_id
        assert receipt["last_exit"]["returncode"] == 7
        assert receipt["observation_key"] == original["observation_key"]
        assert (receipt["failure_count"], receipt["retry_at"]) == (1, 101)

        recovered = IdleJobSupervisor(runtime, wall_clock=lambda: 100)
        try:
            for _ in range(2):
                status = supervised_tick(recovered, POLICY)
                assert (status["state"], status["failure_count"], status["next_retry_at"]) == ("backoff", 1, 101)
                assert read_idle_job_ownership(runtime.root) is None
                assert read_json(state_path)["idle_job_state"]["last_exit"] == receipt["last_exit"]
                assert list(directory.parent.iterdir()) == [directory]
        finally:
            assert recovered.shutdown()
    finally:
        assert supervisor.shutdown()
