from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent.config import set_agent_config
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.diagnostics import DEFAULT_LOG_MAX_BYTES, MIN_LOG_MAX_BYTES, summarize_diagnostic_record
from qqtools.plugins.qexp.agent.lifecycle import ensure_machine_agent_started, get_machine_agent_status
from qqtools.plugins.qexp.agent.process import spawn_machine_agent_process
from qqtools.plugins.qexp.agent.setup import initialize_machine, initialize_project, register_projects
from qqtools.plugins.qexp.layout import machine_state_path
from qqtools.plugins.qexp.runtime.store import read_json

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _wait_for(predicate, *, timeout: float = 15.0, description: str) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError(f"{description} did not converge within {timeout:.1f}s")


def _child_environment(checkout_subprocess_env: dict[str, str]) -> dict[str, str]:
    return {**os.environ, "PYTHONPATH": checkout_subprocess_env["PYTHONPATH"]}


def _latest_record(runtime: MachineRuntime) -> dict:
    records = [read_json(path) for path in runtime.paths["diagnostic_instances"].glob("*.json")]
    assert records
    return max(records, key=lambda value: value["startup_sequence"])


def _foreground_command(
    runtime: MachineRuntime,
    *,
    raise_after_start: bool,
    fail_pid_unlink: bool = False,
    fail_initial_log_open: bool = False,
    degrade_reconciliation: bool = False,
) -> list[str]:
    source_lines = [
        "from pathlib import Path",
        "import signal",
        "from qqtools.plugins.qexp.agent.lifecycle import run_machine_agent_loop",
        "original_handlers = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}",
    ]
    if fail_pid_unlink:
        source_lines.extend(
            (
                "original_unlink = Path.unlink",
                "def unlink(path, *args, **kwargs):",
                "    if path.name == 'machine-agent.pid':",
                "        raise PermissionError('injected PID removal failure')",
                "    return original_unlink(path, *args, **kwargs)",
                "Path.unlink = unlink",
            )
        )
    if fail_initial_log_open:
        source_lines.extend(
            (
                "from qqtools.plugins.qexp.agent import diagnostics",
                "original_log_open = diagnostics._open_log_file",
                "log_open_attempts = 0",
                "def fail_first_log_open(path):",
                "    global log_open_attempts",
                "    log_open_attempts += 1",
                "    if log_open_attempts == 1:",
                "        raise OSError('injected transient log open failure')",
                "    return original_log_open(path)",
                "diagnostics._open_log_file = fail_first_log_open",
            )
        )
    if degrade_reconciliation:
        source_lines.extend(
            (
                "from qqtools.plugins.qexp.agent import diagnostics",
                "diagnostics.reconcile_agent_diagnostics = lambda *_args, **_kwargs: {",
                "    'available': True, 'reconciled': False, 'coverage': {'evicted_count': 0}",
                "}",
            )
        )
    if raise_after_start:
        source_lines.extend(
            (
                "from qqtools.plugins.qexp.agent.control_plane import _MachineControlPlane",
                "def fail_cycle(_self):",
                "    raise RuntimeError('post-handshake boom')",
                "_MachineControlPlane.start = fail_cycle",
            )
        )
    source_lines.append(f"run_machine_agent_loop({str(runtime.root)!r}, loop_interval=0.05, available_gpus=[])")
    source_lines.append("assert all(signal.getsignal(s) == handler for s, handler in original_handlers.items())")
    return [sys.executable, "-c", "\n".join(source_lines)]


def test_exception_after_active_handshake_keeps_traceback_and_specific_reason(
    tmp_path: Path, checkout_subprocess_env: dict[str, str]
) -> None:
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1")
    process = subprocess.run(
        _foreground_command(runtime, raise_after_start=True, fail_pid_unlink=True),
        env=_child_environment(checkout_subprocess_env),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )

    assert process.returncode != 0
    record = _latest_record(runtime)
    summary = summarize_diagnostic_record(record)
    assert summary["reason"] == "unhandled_exception"
    assert summary["source"] == "agent"
    assert summary["cleanup_outcome"] == "failed"
    assert record["writers"]["agent"]["primary_exception"]["exception_type"] == "RuntimeError"
    assert record["writers"]["agent"]["cleanup_steps"]["identity_checked_pid_removal"] == {
        "outcome": "failed",
        "error_type": "PermissionError",
    }
    log_path = Path(record["log_path"])
    assert log_path.is_file()
    assert "post-handshake boom" in log_path.read_text(encoding="utf-8")


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP], ids=["term", "int", "hup"])
@pytest.mark.parametrize("is_detached", [False, True], ids=["foreground", "detached"])
def test_handled_signal_records_reason_log_and_completed_cleanup(
    tmp_path: Path, checkout_subprocess_env: dict[str, str], signum: int, is_detached: bool
) -> None:
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1")
    if is_detached:
        process = spawn_machine_agent_process(runtime, loop_interval=0.05, available_gpus=[])
    else:
        process = subprocess.Popen(
            _foreground_command(runtime, raise_after_start=False),
            env=_child_environment(checkout_subprocess_env),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    try:
        _wait_for(
            lambda: (
                (runtime.paths["agent"] / "status.json").exists()
                and read_json(runtime.paths["agent"] / "status.json").get("machine_agent", {}).get("state") == "active"
            ),
            description="agent active status",
        )
        process.send_signal(signum)
        assert process.wait(timeout=15) == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)

    record = _latest_record(runtime)
    summary = summarize_diagnostic_record(record)
    assert summary["reason"] == "stopped_by_signal"
    assert summary["handled_signal"] == signum
    assert summary["cleanup_outcome"] == "succeeded"
    assert f"stopped_by_signal (signal={int(signum)})" in Path(record["log_path"]).read_text(encoding="utf-8")
    cleanup_steps = list(record["writers"]["agent"]["cleanup_steps"])
    assert cleanup_steps.index("project_io_executor_fence") < cleanup_steps.index("recovery_enrollment_stop")
    status = read_json(runtime.paths["agent"] / "status.json")["machine_agent"]
    assert status["state"] == "stopped"
    assert status["stop_reason"] == "stopped_by_signal"


def test_project_reason_survives_later_pid_cleanup_failure(
    tmp_path: Path, checkout_subprocess_env: dict[str, str]
) -> None:
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1")
    project = tmp_path / "project"
    initialize_project(project)
    result = register_projects(runtime, [project])
    assert result["projects"][0]["status"] == "registered"
    binding = runtime.load_registry()[1][0]

    process = subprocess.Popen(
        _foreground_command(runtime, raise_after_start=False, fail_pid_unlink=True),
        env=_child_environment(checkout_subprocess_env),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for(
            lambda: (
                (runtime.paths["agent"] / "status.json").exists()
                and read_json(runtime.paths["agent"] / "status.json").get("machine_agent", {}).get("state") == "active"
            ),
            description="registered foreground active status",
        )
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=15) != 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)

    record = _latest_record(runtime)
    summary = summarize_diagnostic_record(record)
    assert summary["reason"] == "stopped_by_signal"
    assert summary["cleanup_outcome"] == "failed"
    assert record["writers"]["agent"]["cleanup_steps"]["project_stop_publications"]["outcome"] == "succeeded"
    assert record["writers"]["agent"]["cleanup_steps"]["identity_checked_pid_removal"]["outcome"] == "failed"
    local_status = read_json(runtime.paths["agent"] / "status.json")["machine_agent"]
    assert local_status["stop_reason"] == "stopped_by_signal"
    project_status = read_json(machine_state_path(binding.root_config(), "agent.json"))["agent"]
    assert project_status["stop_reason"] == "stopped_by_signal"


def test_initial_log_open_failure_recovers_without_agent_restart(
    tmp_path: Path, checkout_subprocess_env: dict[str, str]
) -> None:
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1")
    process = subprocess.Popen(
        _foreground_command(runtime, raise_after_start=False, fail_initial_log_open=True),
        env=_child_environment(checkout_subprocess_env),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for(
            lambda: (
                bool(list(runtime.paths["diagnostic_instances"].glob("*.json")))
                and _latest_record(runtime).get("capture_health") == "healthy"
                and "capture_error" not in _latest_record(runtime)
            ),
            description="log capture recovery",
        )
        record = _latest_record(runtime)
        assert Path(record["log_path"]).is_file()
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=15) == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)


def test_log_health_cannot_hide_degraded_reconciliation(
    tmp_path: Path, checkout_subprocess_env: dict[str, str]
) -> None:
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1")
    process = subprocess.Popen(
        _foreground_command(runtime, raise_after_start=False, degrade_reconciliation=True),
        env=_child_environment(checkout_subprocess_env),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for(
            lambda: (
                bool(list(runtime.paths["diagnostic_instances"].glob("*.json")))
                and _latest_record(runtime).get("phase") == "active"
            ),
            description="agent activation with degraded reconciliation",
        )
        record = _latest_record(runtime)
        assert record["capture_health"] == "degraded"
        assert record["capture_error"] == "reconciliation_unavailable"
        assert Path(record["log_path"]).is_file()
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=15) == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)


def test_detached_raw_descriptors_follow_repeated_rotation(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1")
    set_agent_config(runtime, log_max_bytes=MIN_LOG_MAX_BYTES)
    process = spawn_machine_agent_process(runtime, loop_interval=0.05, available_gpus=[])
    try:
        set_agent_config(runtime, log_max_bytes=DEFAULT_LOG_MAX_BYTES)
        replacement, idempotent_status = ensure_machine_agent_started(runtime)
        assert replacement is None
        assert idempotent_status["pid"] == process.pid
        diagnostics = get_machine_agent_status(runtime)["diagnostics"]
        assert diagnostics["configured_log_max_bytes"] == DEFAULT_LOG_MAX_BYTES
        assert diagnostics["effective_log_max_bytes"] == MIN_LOG_MAX_BYTES

        status = read_json(runtime.paths["agent"] / "status.json")["machine_agent"]
        record = read_json(runtime.paths["diagnostic_instances"] / f"{status['instance_id']}.json")
        log_path = Path(record["log_path"])
        raw_stdout_path = Path(f"/proc/{process.pid}/fd/1")
        raw_stderr_path = Path(f"/proc/{process.pid}/fd/2")

        def rotation_complete(expected_count: int) -> bool:
            if len(list(log_path.parent.glob("_agent_*.log"))) < expected_count:
                return False
            try:
                inode = log_path.stat().st_ino
                return raw_stdout_path.stat().st_ino == raw_stderr_path.stat().st_ino == inode
            except FileNotFoundError:
                return False

        for rotation in range(2):
            with raw_stdout_path.open("wb", buffering=0) as raw_stdout:
                raw_stdout.write(bytes([65 + rotation]) * (MIN_LOG_MAX_BYTES + 4096))
            _wait_for(
                lambda: rotation_complete(rotation + 1),
                description=f"rotation {rotation + 1}",
            )
        with raw_stderr_path.open("wb", buffering=0) as raw_stderr:
            raw_stderr.write(b"after-rotation\n")
        _wait_for(
            lambda: b"after-rotation" in log_path.read_bytes(),
            description="post-rotation stderr",
        )
        assert len(list(log_path.parent.glob("_agent_*.log"))) == 2
    finally:
        if process.poll() is None:
            process.terminate()
        process.wait(timeout=15)


def test_sigkill_is_reconciled_as_unknown_without_invented_signal(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1")
    first = spawn_machine_agent_process(runtime, loop_interval=0.05, available_gpus=[])
    first_status = read_json(runtime.paths["agent"] / "status.json")["machine_agent"]
    first.kill()
    assert first.wait(timeout=10) == -signal.SIGKILL

    successor = spawn_machine_agent_process(runtime, loop_interval=0.05, available_gpus=[])
    try:
        record = read_json(runtime.paths["diagnostic_instances"] / f"{first_status['instance_id']}.json")
        summary = summarize_diagnostic_record(record)
        assert summary["reason"] == "abnormal_exit_unknown"
        assert summary["source"] == "observer"
        assert summary.get("signal") is None
        assert summary.get("exit_code") is None
        assert summary.get("exited_at") is None
    finally:
        successor.terminate()
        successor.wait(timeout=15)


def test_sigkill_at_first_active_status_retains_reconcilable_identity(tmp_path, checkout_subprocess_env):
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1")
    script = """
import os, signal, sys
from qqtools.plugins.qexp.agent import lifecycle
original = lifecycle._publish_process_status
def publish(*args, **kwargs):
    original(*args, **kwargs)
    os.kill(os.getpid(), signal.SIGKILL)
lifecycle._publish_process_status = publish
lifecycle.run_machine_agent_loop(sys.argv[1], loop_interval=0.05, available_gpus=[])
"""
    first = subprocess.run(
        [sys.executable, "-c", script, str(runtime.root)],
        env=_child_environment(checkout_subprocess_env),
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert first.returncode == -signal.SIGKILL, first.stderr.decode()
    status = read_json(runtime.paths["agent"] / "status.json")["machine_agent"]
    successor = spawn_machine_agent_process(runtime, loop_interval=0.05, available_gpus=[])
    try:
        record = read_json(runtime.paths["diagnostic_instances"] / f"{status['instance_id']}.json")
        summary = summarize_diagnostic_record(record)
        assert summary["reason"] == "abnormal_exit_unknown"
        assert summary["source"] == "observer"
        assert summary.get("signal") is None
        assert summary.get("exit_code") is None
    finally:
        successor.terminate()
        successor.wait(timeout=15)


def _exercise_scheduler_wait(root: Path, mode: str) -> None:
    import threading

    from qqtools.plugins.qexp.agent import lifecycle
    from qqtools.plugins.qexp.agent.control_plane import _MachineControlPlane

    handlers = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    original_wait = lifecycle._SchedulerWake.wait
    turns = 0

    def inject():
        # Verify the main thread is actually asleep in socket timeout polling.
        task = Path(f"/proc/self/task/{os.getpid()}")
        _wait_for(
            lambda: (
                "poll" in (task / "wchan").read_text()
                or (task / "syscall").read_text().split()[0] in {"7", "73", "271"}
            ),
            timeout=2,
            description="blocked scheduler",
        )
        print("blocked", mode, flush=True)
        if mode == "registry":
            plane._registry_revision = object()
            plane._supervised_bindings()
        else:
            signal.pthread_kill(threading.main_thread().ident, signal.SIGTERM)

    def wait(wake, seconds):
        nonlocal turns
        turns += 1
        if turns == 2:
            assert mode == "registry"
            signal.raise_signal(signal.SIGTERM)
            return
        if mode == "entry":
            print("inject entry", flush=True)
            signal.raise_signal(signal.SIGTERM)
        else:
            threading.Thread(target=inject, daemon=True).start()
        original_wait(wake, 0.2 if mode == "failed_send" else 60)
        assert wake.reader.gettimeout() == (0.2 if mode == "failed_send" else 60)

    def start(control):
        nonlocal plane
        plane = control
        if mode == "failed_send":

            def fail_send(data):
                print("failed send", flush=True)
                raise OSError("injected")

            from unittest.mock import Mock

            writer = plane._scheduler_wakeup.writer
            plane._scheduler_wakeup.writer = Mock(wraps=writer, send=fail_send)

    plane = None
    _MachineControlPlane.start = start
    lifecycle._SchedulerWake.wait = wait
    lifecycle.run_machine_agent_loop(root, loop_interval=60, available_gpus=[])
    assert turns == (2 if mode == "registry" else 1)
    assert all(signal.getsignal(s) == handler for s, handler in handlers.items())


@pytest.mark.parametrize("mode", ["entry", "signal", "registry", "failed_send"])
def test_scheduler_wakes_before_long_timeout(tmp_path, checkout_subprocess_env, mode):
    import inspect

    runtime = MachineRuntime(tmp_path / "runtime")
    initialize_machine(runtime, "gpu-1")
    source = "import os, signal, time, sys\nfrom pathlib import Path\n"
    source += inspect.getsource(_wait_for) + inspect.getsource(_exercise_scheduler_wait)
    source += "\n_exercise_scheduler_wait(Path(sys.argv[1]), sys.argv[2])"
    child = subprocess.run(
        [sys.executable, "-c", source, str(runtime.root), mode],
        env=_child_environment(checkout_subprocess_env),
        timeout=5,
        capture_output=True,
        text=True,
    )
    assert child.returncode == 0, child.stderr
    assert ("inject entry" if mode == "entry" else f"blocked {mode}") in child.stdout
    if mode == "failed_send":
        assert "failed send" in child.stdout
    record = _latest_record(runtime)
    summary = summarize_diagnostic_record(record)
    assert summary["reason"] == "stopped_by_signal"
    assert summary["handled_signal"] == signal.SIGTERM
    assert summary["cleanup_outcome"] == "succeeded"
    assert "stopped_by_signal (signal=15)" in Path(record["log_path"]).read_text()


@pytest.mark.parametrize("endpoint", ["reader", "writer"])
@pytest.mark.parametrize("primary", [True, False])
def test_wake_close_failure_is_independent(tmp_path, monkeypatch, endpoint, primary):
    from unittest.mock import Mock

    from qqtools.plugins.qexp.agent import lifecycle
    from qqtools.plugins.qexp.agent.control_plane import _MachineControlPlane

    runtime = MachineRuntime(tmp_path / "runtime")
    initialize_machine(runtime, "gpu-1")
    closed = []

    def start(plane):
        wake = plane._scheduler_wakeup

        def wrap(name):
            sock = getattr(wake, name)

            def close():
                closed.append(name)
                sock.close()
                if endpoint == name:
                    raise OSError(name)

            return Mock(wraps=sock, close=close)

        wake.reader = wrap("reader")
        wake.writer = wrap("writer")
        wake.writer.send.side_effect = OSError("failed wake")
        signal.getsignal(signal.SIGTERM)(int(signal.SIGTERM), None)
        if primary:
            raise ValueError("primary")

    monkeypatch.setattr(_MachineControlPlane, "start", start)
    step = f"scheduler_wake_{endpoint}_close"
    with pytest.raises(
        ValueError if primary else lifecycle.MachineAgentStopError, match="primary" if primary else step
    ):
        lifecycle.run_machine_agent_loop(runtime, available_gpus=[])
    assert closed == ["writer", "reader"]
    record = _latest_record(runtime)
    agent = record["writers"]["agent"]
    assert agent["handled_signal"] == signal.SIGTERM
    assert agent["stop_reason"] == ("unhandled_exception" if primary else "stopped_by_signal")
    assert agent["cleanup_steps"][step]["outcome"] == "failed"
    assert summarize_diagnostic_record(record)["cleanup_outcome"] == "failed"


@pytest.mark.parametrize("failure", ["socket", "install", "restore"])
def test_scheduler_startup_and_handler_unwind(tmp_path, monkeypatch, failure):
    from qqtools.plugins.qexp.agent import lifecycle
    from qqtools.plugins.qexp.agent.control_plane import _MachineControlPlane

    runtime = MachineRuntime(tmp_path / "runtime")
    initialize_machine(runtime, "gpu-1")
    handlers = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    restores = []
    install = signal.signal

    def change(signum, handler):
        if handler == handlers[signum]:
            restores.append(signum)
            if failure == "restore" and signum == signal.SIGINT:
                raise OSError("restore")
        elif failure == "install" and signum == signal.SIGHUP:
            raise OSError("install")
        return install(signum, handler)

    def fail_pair():
        raise OSError("socket")

    if failure == "socket":
        monkeypatch.setattr(lifecycle, "_SchedulerWake", fail_pair)
    monkeypatch.setattr(signal, "signal", change)
    monkeypatch.setattr(_MachineControlPlane, "start", lambda plane: signal.getsignal(signal.SIGTERM)(15, None))
    try:
        for _ in range(2):
            before = len(os.listdir("/proc/self/fd"))
            restores.clear()
            with pytest.raises(lifecycle.MachineAgentStopError if failure == "restore" else OSError, match=failure):
                lifecycle.run_machine_agent_loop(runtime.root, available_gpus=[])
            assert restores == {"socket": [], "install": [2, 15], "restore": [1, 2, 15]}[failure]
            assert len(os.listdir("/proc/self/fd")) <= before
            if failure == "restore":
                install(signal.SIGINT, handlers[signal.SIGINT])
    finally:
        for signum, handler in handlers.items():
            install(signum, handler)


@pytest.mark.parametrize(
    ("timing", "nested", "winner"),
    [
        ("before", signal.SIGHUP, signal.SIGHUP),
        ("after", signal.SIGHUP, signal.SIGTERM),
        ("after", signal.SIGTERM, signal.SIGTERM),
    ],
)
def test_nested_stop_claim_wakes_only_once(tmp_path, monkeypatch, timing, nested, winner):
    from qqtools.plugins.qexp.agent import lifecycle
    from qqtools.plugins.qexp.agent.control_plane import _MachineControlPlane

    runtime = MachineRuntime(tmp_path / "runtime")
    initialize_machine(runtime, "gpu-1")
    actions = []
    send = lifecycle._SchedulerWake.set

    def wake(self):
        actions.append("send")
        send(self)

    def start(plane):
        handler = signal.getsignal(signal.SIGTERM)

        def interrupt(frame, event, arg):
            if frame.f_code is handler.__code__ and event == "line":
                if timing == "before" or frame.f_locals["decision"]:
                    sys.settrace(None)
                    actions.append("interrupt")
                    signal.raise_signal(nested)
            return interrupt

        previous = sys.gettrace()
        try:
            sys.settrace(interrupt)
            signal.raise_signal(signal.SIGTERM)
        finally:
            sys.settrace(previous)

    def stop(plane):
        actions.append("cleanup")
        signal.raise_signal(signal.SIGTERM)

    monkeypatch.setattr(lifecycle._SchedulerWake, "set", wake)
    monkeypatch.setattr(_MachineControlPlane, "start", start)
    monkeypatch.setattr(_MachineControlPlane, "stop", stop)
    lifecycle.run_machine_agent_loop(runtime, available_gpus=[])
    assert actions == ["interrupt", "send", "cleanup"]
    record = _latest_record(runtime)
    summary = summarize_diagnostic_record(record)
    assert summary["reason"] == "stopped_by_signal"
    assert summary["handled_signal"] == winner
    assert summary["cleanup_outcome"] == "succeeded"
    assert f"stopped_by_signal (signal={int(winner)})" in Path(record["log_path"]).read_text()


@pytest.mark.parametrize("signal_during_confirm", [True, False])
def test_idle_shutdown_guard_survives_signal_until_stopped_status(tmp_path, monkeypatch, signal_during_confirm):
    from contextlib import contextmanager

    from qqtools.plugins.qexp.agent import lifecycle
    from qqtools.plugins.qexp.agent.control_plane import _MachineControlPlane

    runtime = MachineRuntime(tmp_path / "runtime")
    initialize_machine(runtime, "gpu-1")
    releases = []

    @contextmanager
    def retain_guard():
        with runtime.agent_lifecycle_guard(blocking=False) as acquired:
            assert acquired
            if signal_during_confirm:
                signal.raise_signal(signal.SIGTERM)
            yield
            releases.append(read_json(runtime.paths["agent"] / "status.json")["machine_agent"]["state"])

    def confirm(*args, **kwargs):
        guard = retain_guard()
        guard.__enter__()
        return guard

    def stop(plane):
        with runtime.agent_lifecycle_guard(blocking=False) as acquired:
            assert not acquired
        signal.raise_signal(signal.SIGHUP)

    monkeypatch.setattr(lifecycle.idle_exit, "can_exit_when_idle", lambda *args, **kwargs: True)
    monkeypatch.setattr(lifecycle.idle_exit, "confirm_idle_shutdown", confirm)
    monkeypatch.setattr(_MachineControlPlane, "start", lambda plane: None)
    monkeypatch.setattr(_MachineControlPlane, "stop", stop)
    lifecycle.run_machine_agent_loop(runtime, loop_interval=0.01, available_gpus=[])
    assert releases == ["stopped"]
    summary = summarize_diagnostic_record(_latest_record(runtime))
    assert summary["reason"] == ("stopped_by_signal" if signal_during_confirm else "idle")
    assert summary["handled_signal"] == (signal.SIGTERM if signal_during_confirm else None)
    assert summary["cleanup_outcome"] == "succeeded"
