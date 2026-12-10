"""Real CLI-process evidence for read-only continuous Task observation."""

from __future__ import annotations

import errno
import os
import pty
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.lifecycle import get_machine_agent_status, start_machine_agent, stop_machine_agent
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.progress_policy import set_progress_policy
from qqtools.plugins.qexp.runtime.progress_v3 import _shared_path
from qqtools.plugins.qexp.runtime.tasks import load_task
from tests.helpers.qexp.resources import _has_active_unix_socket

pytestmark = [pytest.mark.integration, pytest.mark.machine_lab]


def _wait_for(predicate, description: str, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError(f"{description} did not converge within {timeout:.1f}s")


def _read_available(fd: int) -> bytes:
    chunks = []
    while True:
        try:
            chunk = os.read(fd, 65536)
        except BlockingIOError:
            break
        except OSError as exc:
            if exc.errno == errno.EIO:
                break
            raise
        if not chunk:
            break
        chunks.append(chunk)
    return b"".join(chunks)


def _viewer_command(cfg, runtime: MachineRuntime, *args: str) -> list[str]:
    return [
        sys.executable,
        "-m",
        "qqtools.plugins.qexp.cli",
        "--project",
        str(cfg.shared_root),
        "--runtime-root",
        str(cfg.runtime_root),
        "--machine-runtime-root",
        str(runtime.root),
        *args,
    ]


def _start_watch(command: list[str], env: dict[str, str]) -> tuple[subprocess.Popen, int]:
    master, slave = pty.openpty()
    os.set_blocking(master, False)
    process = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=slave,
        stderr=subprocess.PIPE,
        env=env,
        start_new_session=True,
    )
    os.close(slave)
    return process, master


def test_independent_viewers_do_not_control_training_and_exit_on_terminal_by_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    checkout_subprocess_env,
    qexp_resource_scope,
) -> None:
    monkeypatch.setenv("QEXP_VISIBLE_GPUS", "0")
    project_root = tmp_path / "project"
    cfg = init_shared_root(project_root / ".qexp", "gpu-1", agent_mode="daemon", runtime_root=tmp_path / "legacy")
    set_progress_policy(cfg, 1)
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1", agent_mode="daemon")
    runtime.ensure_binding(cfg.shared_root, "gpu-1")
    ready, finish = tmp_path / "ready", tmp_path / "finish"
    command = [
        sys.executable,
        "-c",
        (
            "import time\nfrom pathlib import Path\nfrom qqtools.qexp import progress\n"
            f"ready,finish=map(Path,{[str(ready), str(finish)]!r})\n"
            "progress.update(stage='train',current=1,total=2,message='viewer-live')\n"
            "progress.flush()\nprint('log-before-viewers',flush=True)\nready.touch()\n"
            "deadline=time.monotonic()+30\n"
            "while not finish.exists():\n"
            "    if time.monotonic()>deadline: raise SystemExit(93)\n"
            "    time.sleep(.02)\n"
            "print('log-after-viewers',flush=True)\n"
        ),
    ]
    task = submit(cfg, command, working_dir=project_root)
    agent = start_machine_agent(runtime, available_gpus=[0], loop_interval=0.1)
    log_viewer = watch_viewer = None
    live_watch_fd = terminal_watch_fd = None
    env = os.environ.copy()
    env.update(checkout_subprocess_env)
    try:

        def binding_is_validated() -> bool:
            status = get_machine_agent_status(runtime)
            return status["is_running"] and not status["waiting_for_first_registration"]

        _wait_for(binding_is_validated, "binding validation")
        _wait_for(ready.exists, "training output")
        _wait_for(lambda: load_task(cfg, task.task_id).state["projection"] == "running", "running truth")
        stored = load_task(cfg, task.task_id)
        attempt_id = stored.attempt_control["current_attempt_id"]
        assert isinstance(attempt_id, str)
        _wait_for(
            lambda: _shared_path(cfg, task.task_id, attempt_id).exists(),
            "projected application progress",
        )

        log_viewer = subprocess.Popen(
            _viewer_command(cfg, runtime, "logs", task.task_id, "--follow", "--interval", "1"),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            start_new_session=True,
        )
        assert log_viewer.stdout is not None
        os.set_blocking(log_viewer.stdout.fileno(), False)
        live_log = bytearray()

        watch_viewer, live_watch_fd = _start_watch(
            _viewer_command(cfg, runtime, "show", task.task_id, "--watch", "--interval", "1"),
            env,
        )
        live_watch = bytearray()

        def viewers_observed() -> bool:
            live_log.extend(_read_available(log_viewer.stdout.fileno()))
            live_watch.extend(_read_available(live_watch_fd))
            return b"log-before-viewers" in live_log and b"viewer-live" in live_watch

        _wait_for(viewers_observed, "live log and progress viewers")
        for viewer in (log_viewer, watch_viewer):
            viewer.send_signal(signal.SIGINT)
        assert log_viewer.wait(timeout=5) == 130
        assert watch_viewer.wait(timeout=5) == 130
        assert load_task(cfg, task.task_id).state["projection"] == "running"
        assert load_task(cfg, task.task_id).attempt_control["current_attempt_id"] == attempt_id

        finish.touch()
        _wait_for(lambda: load_task(cfg, task.task_id).state["projection"] == "succeeded", "terminal truth")

        log_viewer = subprocess.Popen(
            _viewer_command(cfg, runtime, "logs", task.task_id, "--follow", "--interval", "1"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            start_new_session=True,
        )
        assert log_viewer.stdout is not None
        os.set_blocking(log_viewer.stdout.fileno(), False)
        watch_viewer, terminal_watch_fd = _start_watch(
            _viewer_command(cfg, runtime, "show", task.task_id, "--watch", "--interval", "1"),
            env,
        )
        terminal_logs = bytearray()
        terminal_watch = bytearray()

        def terminal_observed():
            terminal_logs.extend(_read_available(log_viewer.stdout.fileno()))
            terminal_watch.extend(_read_available(terminal_watch_fd))
            return b"log-after-viewers" in terminal_logs and b"succeeded" in terminal_watch

        _wait_for(terminal_observed, "terminal log and watch frame")
        assert b"log-before-viewers" in terminal_logs
        assert task.task_id.encode() in terminal_watch
        for viewer in (log_viewer, watch_viewer):
            assert viewer.wait(timeout=5) == 0
            viewer_err = viewer.stderr.read() if viewer.stderr is not None else b""
            assert b"succeeded (exit 0)" in viewer_err

        log_retry_viewer = subprocess.Popen(
            _viewer_command(cfg, runtime, "logs", task.task_id, "--follow", "--follow-retries", "--interval", "1"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            start_new_session=True,
        )
        assert log_retry_viewer.stdout is not None and log_retry_viewer.stderr is not None
        os.set_blocking(log_retry_viewer.stdout.fileno(), False)
        os.set_blocking(log_retry_viewer.stderr.fileno(), False)
        watch_retry_viewer, retry_watch_fd = _start_watch(
            _viewer_command(cfg, runtime, "show", task.task_id, "--watch", "--follow-retries", "--interval", "1"),
            env,
        )
        assert watch_retry_viewer.stderr is not None
        os.set_blocking(watch_retry_viewer.stderr.fileno(), False)
        retry_logs_err = bytearray()
        retry_watch_err = bytearray()

        def retry_notice_observed():
            retry_logs_err.extend(_read_available(log_retry_viewer.stderr.fileno()))
            retry_watch_err.extend(_read_available(watch_retry_viewer.stderr.fileno()))
            return (
                b"still following for retries" in retry_logs_err and b"still following for retries" in retry_watch_err
            )

        try:
            _wait_for(retry_notice_observed, "follow-retries terminal notice")
            for viewer in (log_retry_viewer, watch_retry_viewer):
                assert viewer.poll() is None
                viewer.send_signal(signal.SIGINT)
                assert viewer.wait(timeout=5) == 130
        finally:
            for viewer in (log_retry_viewer, watch_retry_viewer):
                if viewer.poll() is None:
                    viewer.kill()
                    viewer.wait(timeout=5)
            os.close(retry_watch_fd)
    finally:
        finish.touch()
        for viewer in (log_viewer, watch_viewer):
            if viewer is not None and viewer.poll() is None:
                viewer.kill()
                viewer.wait(timeout=5)
        for fd in (live_watch_fd, terminal_watch_fd):
            if fd is not None:
                os.close(fd)
        try:
            if get_machine_agent_status(runtime)["is_running"]:
                stop_machine_agent(runtime, timeout=5)
        finally:
            if agent.poll() is None:
                agent.kill()
            agent.wait(timeout=5)
            for socket_path in qexp_resource_scope.tmux_root.rglob("*"):
                if socket_path.is_socket():
                    subprocess.run(
                        ["tmux", "-S", str(socket_path), "kill-server"],
                        capture_output=True,
                        timeout=5,
                        check=False,
                    )
            _wait_for(
                lambda: not _has_active_unix_socket(qexp_resource_scope.tmux_root),
                "tmux cleanup",
                timeout=5,
            )
