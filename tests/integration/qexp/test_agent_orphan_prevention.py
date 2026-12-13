"""Real-process regression tests for test-mode machine-agent orphan prevention."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.lifecycle import get_machine_agent_status, stop_machine_agent
from qqtools.plugins.qexp.agent.process import TEST_PARENT_PID_ENV
from qqtools.plugins.qexp.agent.setup import initialize_machine

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_until(predicate, *, timeout: float = 10.0, description: str) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError(f"{description} did not converge within {timeout:.1f}s")


def _force_kill_pid(pid: int | None) -> None:
    if pid is None or not _is_pid_alive(pid):
        return
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass


def test_test_mode_detached_agent_exits_when_direct_parent_is_sigkilled(
    tmp_path: Path,
    checkout_subprocess_env: dict[str, str],
) -> None:
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1", agent_mode="daemon")
    pid_file = tmp_path / "agent.pid"

    parent_script = """
import os
import sys
import time
from pathlib import Path
from qqtools.plugins.qexp.agent.process import TEST_PARENT_PID_ENV, spawn_machine_agent_process

os.environ[TEST_PARENT_PID_ENV] = str(os.getpid())
process = spawn_machine_agent_process(sys.argv[1], available_gpus=[], loop_interval=0.05)
Path(sys.argv[2]).write_text(str(process.pid), encoding="utf-8")
while True:
    time.sleep(1.0)
"""
    env = dict(checkout_subprocess_env)
    parent = subprocess.Popen(
        [sys.executable, "-c", parent_script, str(runtime.root), str(pid_file)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    agent_pid: int | None = None
    try:
        _wait_until(
            lambda: pid_file.exists() or parent.poll() is not None,
            timeout=15.0,
            description="parent spawned machine agent",
        )
        if parent.poll() is not None:
            pytest.fail(f"parent exited early ({parent.returncode}): {parent.stderr.read()}")
        agent_pid = int(pid_file.read_text(encoding="utf-8").strip())
        assert get_machine_agent_status(runtime)["is_running"] is True
        assert get_machine_agent_status(runtime)["pid"] == agent_pid

        os.kill(parent.pid, signal.SIGKILL)
        parent.wait(timeout=5.0)

        _wait_until(
            lambda: not _is_pid_alive(agent_pid),
            timeout=10.0,
            description=f"detached test-mode machine agent {agent_pid} exit after parent SIGKILL",
        )
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5.0)
        _force_kill_pid(agent_pid)


def test_production_detached_agent_survives_short_lived_parent_exit(
    tmp_path: Path,
    checkout_subprocess_env: dict[str, str],
) -> None:
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1", agent_mode="daemon")
    pid_file = tmp_path / "agent.pid"

    launcher_script = """
import sys
from pathlib import Path
from qqtools.plugins.qexp.agent.process import spawn_machine_agent_process

process = spawn_machine_agent_process(sys.argv[1], available_gpus=[], loop_interval=0.05)
Path(sys.argv[2]).write_text(str(process.pid), encoding="utf-8")
"""
    env = dict(checkout_subprocess_env)
    env.pop(TEST_PARENT_PID_ENV, None)
    result = subprocess.run(
        [sys.executable, "-c", launcher_script, str(runtime.root), str(pid_file)],
        env=env,
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    agent_pid = int(pid_file.read_text(encoding="utf-8").strip())
    try:
        # Give any unintended parent-death signal time to arrive.
        time.sleep(0.3)
        assert _is_pid_alive(agent_pid)
        status = get_machine_agent_status(runtime)
        assert status["is_running"] is True
        assert status["pid"] == agent_pid
    finally:
        try:
            stop_machine_agent(runtime, timeout=5.0)
        except (OSError, RuntimeError, TimeoutError):
            pass
        _force_kill_pid(agent_pid)


def test_test_mode_indirect_launcher_survives_cli_exit_and_dies_with_test_runner(
    tmp_path: Path,
    checkout_subprocess_env: dict[str, str],
) -> None:
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1", agent_mode="daemon")
    pid_file = tmp_path / "agent.pid"
    cli_done_file = tmp_path / "cli.done"

    runner_script = """
import os
import subprocess
import sys
import time
from pathlib import Path
from qqtools.plugins.qexp.agent.process import TEST_PARENT_PID_ENV

os.environ[TEST_PARENT_PID_ENV] = str(os.getpid())
cli_script = '''
import sys
from pathlib import Path
from qqtools.plugins.qexp.agent.process import spawn_machine_agent_process

process = spawn_machine_agent_process(sys.argv[1], available_gpus=[], loop_interval=0.05)
Path(sys.argv[2]).write_text(str(process.pid), encoding="utf-8")
'''
subprocess.run([sys.executable, "-c", cli_script, sys.argv[1], sys.argv[2]], check=True)
Path(sys.argv[3]).write_text("done", encoding="utf-8")
while True:
    time.sleep(1.0)
"""
    env = dict(checkout_subprocess_env)
    runner = subprocess.Popen(
        [sys.executable, "-c", runner_script, str(runtime.root), str(pid_file), str(cli_done_file)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    agent_pid: int | None = None
    try:
        _wait_until(
            lambda: cli_done_file.exists() or runner.poll() is not None,
            timeout=15.0,
            description="intermediate CLI launcher exit",
        )
        if runner.poll() is not None:
            pytest.fail(f"runner exited early ({runner.returncode}): {runner.stderr.read()}")
        agent_pid = int(pid_file.read_text(encoding="utf-8").strip())

        # The agent must survive the short-lived CLI launcher exit while the test runner is alive.
        time.sleep(0.3)
        assert _is_pid_alive(agent_pid)
        assert get_machine_agent_status(runtime)["is_running"] is True
        assert get_machine_agent_status(runtime)["pid"] == agent_pid

        # Killing the simulated test runner must still terminate the agent promptly.
        os.kill(runner.pid, signal.SIGKILL)
        runner.wait(timeout=5.0)
        _wait_until(
            lambda: not _is_pid_alive(agent_pid),
            timeout=10.0,
            description=f"indirectly launched agent {agent_pid} exit after test runner SIGKILL",
        )
    finally:
        if runner.poll() is None:
            runner.kill()
            runner.wait(timeout=5.0)
        _force_kill_pid(agent_pid)
