"""Real-subprocess integration tests for ``qexp_v2.execution.idle_guardian``."""

from __future__ import annotations

import ast
import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.execution.idle_guardian import (
    IDLE_COMMAND_LOG_MAX_BYTES,
    IDLE_EXIT_RECEIPT_MAX_BYTES,
    IDLE_EXIT_RECEIPT_SCHEMA_VERSION,
    IDLE_GUARDIAN_GO_BYTE,
    IdleCommandStartedMessage,
    IdleExitReceipt,
    IdleGuardianConfig,
    IdleGuardianReadyMessage,
    read_exit_receipt,
)
from qqtools.plugins.qexp.kernel import BootId, HostId, ProcessIdentity, ValidationError
from qqtools.plugins.qexp.storage import (
    DurableStore,
    StrictJsonError,
    decode_strict_json_object,
    observe_process_identity,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src"
IDLE_GUARDIAN_PATH = SRC_ROOT / "qqtools" / "plugins" / "qexp" / "execution" / "idle_guardian.py"

_FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {"machine", "agent", "project", "isolation", "projections", "guardian", "launch_gate"}
)


def _read_json_line(fd: int, *, timeout_seconds: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    buf = bytearray()
    poller = select.poll()
    poller.register(fd, select.POLLIN | select.POLLHUP | select.POLLERR)
    while b"\n" not in buf:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"timed out reading line from ready_fd; partial={bytes(buf)!r}")
        events = poller.poll(max(1, int(remaining * 1000)))
        if not events:
            continue
        chunk = os.read(fd, 4096)
        if not chunk:
            raise EOFError(f"EOF before newline on ready_fd; partial={bytes(buf)!r}")
        buf.extend(chunk)
    line = bytes(buf).split(b"\n", 1)[0]
    return decode_strict_json_object(line, max_bytes=4096, record_type="idle_message")


def _spawn_idle_guardian(
    instance_dir: Path,
    command: list[str],
    *,
    timeout_seconds: float = 5.0,
    stop_timeout_seconds: float = 1.0,
    go_deadline_mono: float | None = None,
) -> tuple[subprocess.Popen[bytes], int, int]:
    ready_r, ready_w = os.pipe()
    go_r, go_w = os.pipe()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_ROOT)
    argv = [
        sys.executable,
        "-m",
        "qqtools.plugins.qexp.execution.idle_guardian",
        "--instance-dir",
        str(instance_dir),
        "--working-directory",
        str(instance_dir),
        "--expected-parent-pid",
        str(os.getpid()),
        "--ready-fd",
        str(ready_w),
        "--go-fd",
        str(go_r),
        "--stop-timeout-seconds",
        str(stop_timeout_seconds),
    ]
    if go_deadline_mono is not None:
        argv.extend(("--go-deadline-mono", str(go_deadline_mono)))
    else:
        argv.extend(("--timeout-seconds", str(timeout_seconds)))
    argv.append("--")
    argv.extend(command)
    proc = subprocess.Popen(
        argv,
        env=env,
        cwd=str(instance_dir),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        pass_fds=(ready_w, go_r),
    )
    os.close(ready_w)
    os.close(go_r)
    return proc, ready_r, go_w


def test_ready_emits_seven_field_process_identity_before_go(tmp_path: Path) -> None:
    sentinel = tmp_path / "should-not-exist"
    proc, ready_r, go_w = _spawn_idle_guardian(
        tmp_path,
        [sys.executable, "-c", f"from pathlib import Path; Path({str(sentinel)!r}).write_text('ran')"],
        timeout_seconds=5.0,
    )
    try:
        raw_ready = _read_json_line(ready_r)
        assert raw_ready["kind"] == "ready"
        pi = raw_ready["process_identity"]
        assert set(pi) == {
            "host_id",
            "boot_id",
            "pid_ns",
            "wrapper_pid",
            "wrapper_start_ticks",
            "process_group_id",
            "process_group_start_ticks",
        }
        ready_pi = ProcessIdentity(
            host_id=HostId(pi["host_id"]),
            boot_id=BootId(pi["boot_id"]),
            pid_ns=pi["pid_ns"],
            wrapper_pid=pi["wrapper_pid"],
            wrapper_start_ticks=pi["wrapper_start_ticks"],
            process_group_id=pi["process_group_id"],
            process_group_start_ticks=pi["process_group_start_ticks"],
        )
        assert IdleGuardianReadyMessage(ready_pi).to_dict() == raw_ready
        assert ready_pi.wrapper_pid is None
        assert ready_pi.wrapper_start_ticks is None
        assert ready_pi.process_group_id == proc.pid
        assert not sentinel.exists()
        os.close(go_w)
        go_w = -1
        rc = proc.wait(timeout=5.0)
        assert rc == 0
        assert not sentinel.exists()
    finally:
        os.close(ready_r)
        if go_w >= 0:
            os.close(go_w)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)


@pytest.mark.parametrize("mode", ["eof", "wrong_byte", "timeout"])
def test_abort_before_go_never_executes_command(tmp_path: Path, mode: str) -> None:
    sentinel = tmp_path / "sentinel"
    cmd = [sys.executable, "-c", f"from pathlib import Path; Path({str(sentinel)!r}).write_text('ran')"]
    timeout_s = 0.25 if mode == "timeout" else 5.0
    proc, ready_r, go_w = _spawn_idle_guardian(tmp_path, cmd, timeout_seconds=timeout_s)
    try:
        raw_ready = _read_json_line(ready_r)
        assert raw_ready["kind"] == "ready"
        if mode == "eof":
            os.close(go_w)
            go_w = -1
        elif mode == "wrong_byte":
            os.write(go_w, b"X")
            os.close(go_w)
            go_w = -1
        rc = proc.wait(timeout=5.0)
        assert rc == 0
        assert not sentinel.exists()
        receipt = read_exit_receipt(tmp_path / "exit-receipt.json", storage=DurableStore())
        assert receipt.schema_version == IDLE_EXIT_RECEIPT_SCHEMA_VERSION
        assert receipt.kind == "idle_exit_receipt"
        assert receipt.command_started is False
        assert receipt.exit_code is None
        assert receipt.signal is None
        assert receipt.started_at is None
        expected_reason = {"eof": "go_eof", "wrong_byte": "invalid_go_byte", "timeout": "go_timeout"}[mode]
        assert receipt.termination_reason == expected_reason
    finally:
        os.close(ready_r)
        if go_w >= 0:
            os.close(go_w)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)


def test_go_byte_emits_witness_rotates_log_and_writes_immutable_receipt(tmp_path: Path) -> None:
    sentinel = tmp_path / "executed"
    total_bytes = IDLE_COMMAND_LOG_MAX_BYTES + 4096
    script = (
        "import sys; "
        f"from pathlib import Path; Path({str(sentinel)!r}).write_text('ok'); "
        f"sys.stdout.buffer.write(b'A' * {total_bytes}); sys.stdout.buffer.flush()"
    )
    proc, ready_r, go_w = _spawn_idle_guardian(tmp_path, [sys.executable, "-c", script], timeout_seconds=5.0)
    try:
        raw_ready = _read_json_line(ready_r)
        assert raw_ready["kind"] == "ready"
        assert raw_ready["process_identity"]["process_group_id"] == proc.pid
        os.write(go_w, IDLE_GUARDIAN_GO_BYTE)
        os.close(go_w)
        go_w = -1

        raw_started = _read_json_line(ready_r)
        assert set(raw_started) == {"kind", "child_pid", "child_start_ticks", "started_at"}
        started_msg = IdleCommandStartedMessage(
            child_pid=raw_started["child_pid"],
            child_start_ticks=raw_started["child_start_ticks"],
            started_at=raw_started["started_at"],
        )
        assert started_msg.to_dict() == raw_started
        assert started_msg.kind == "command_started"
        assert started_msg.child_pid >= 1
        assert started_msg.child_start_ticks >= 0

        rc = proc.wait(timeout=10.0)
        assert rc == 0
        assert sentinel.read_text() == "ok"

        log_path = tmp_path / "command.log"
        backup_path = tmp_path / "command.log.1"
        assert backup_path.exists()
        assert log_path.exists()
        assert backup_path.stat().st_size == IDLE_COMMAND_LOG_MAX_BYTES
        assert log_path.stat().st_size == 4096

        receipt = read_exit_receipt(tmp_path / "exit-receipt.json", storage=DurableStore())
        assert receipt.command_started is True
        assert receipt.exit_code == 0
        assert receipt.signal is None
        assert receipt.started_at == started_msg.started_at
        assert receipt.termination_reason == "command_exited"
    finally:
        os.close(ready_r)
        if go_w >= 0:
            os.close(go_w)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)


def test_sigterm_drains_grandchild_in_pgid_and_writes_exit_receipt(tmp_path: Path) -> None:
    gc_pid_file = tmp_path / "grandchild.pid"
    script = (
        "import signal, subprocess, sys, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"gc = subprocess.Popen([sys.executable, '-c', 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)']); "
        f"open({str(gc_pid_file)!r}, 'w').write(str(gc.pid)); "
        "time.sleep(60)"
    )
    proc, ready_r, go_w = _spawn_idle_guardian(
        tmp_path,
        [sys.executable, "-c", script],
        timeout_seconds=5.0,
        stop_timeout_seconds=0.3,
    )
    gc_pid: int | None = None
    try:
        raw_ready = _read_json_line(ready_r)
        assert raw_ready["kind"] == "ready"
        os.write(go_w, IDLE_GUARDIAN_GO_BYTE)
        os.close(go_w)
        go_w = -1
        raw_started = _read_json_line(ready_r)
        assert raw_started["kind"] == "command_started"
        assert raw_started["child_pid"] >= 1

        deadline = time.monotonic() + 5.0
        while not gc_pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert gc_pid_file.exists()
        gc_pid = int(gc_pid_file.read_text().strip())
        gc_obs = observe_process_identity(gc_pid)
        assert gc_obs.state == "present" and gc_obs.stat is not None
        assert gc_obs.stat.pgrp == proc.pid

        os.kill(proc.pid, signal.SIGTERM)
        rc = proc.wait(timeout=10.0)
        assert rc != 0

        after_gc = observe_process_identity(gc_pid)
        assert after_gc.state == "absent" or (after_gc.stat is not None and after_gc.stat.state_char in {"Z", "X", "x"})

        receipt = read_exit_receipt(tmp_path / "exit-receipt.json", storage=DurableStore())
        assert receipt.command_started is True
        assert receipt.termination_reason == "signal_term"
        assert receipt.signal == int(signal.SIGKILL)
        assert receipt.exit_code is None
    finally:
        os.close(ready_r)
        if go_w >= 0:
            os.close(go_w)
        if gc_pid is not None:
            try:
                os.kill(gc_pid, signal.SIGKILL)
            except OSError:
                pass
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)


def test_read_exit_receipt_rejects_extra_keys_and_invalid_config(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(
        '{"schema_version":1,"kind":"idle_exit_receipt","command_started":false,'
        '"exit_code":null,"signal":null,"termination_reason":"go_eof",'
        '"started_at":null,"exited_at":"2026-12-21T00:00:00Z","extra":1}'
    )
    with pytest.raises(StrictJsonError):
        read_exit_receipt(bad_path, storage=DurableStore())

    oversized = tmp_path / "big.json"
    oversized.write_bytes(b" " * (IDLE_EXIT_RECEIPT_MAX_BYTES + 1))
    with pytest.raises(Exception):
        read_exit_receipt(oversized, storage=DurableStore())

    with pytest.raises(ValueError):
        IdleGuardianConfig(
            command=(),
            working_directory=tmp_path,
            instance_dir=tmp_path,
            expected_parent_pid=os.getpid(),
            timeout_seconds=1.0,
        )
    with pytest.raises(ValidationError):
        IdleExitReceipt(
            command_started=False,
            exit_code=0,
            signal=None,
            termination_reason="go_eof",
            started_at=None,
            exited_at="2026-12-21T00:00:00Z",
        )


def test_idle_guardian_ast_has_no_forbidden_imports() -> None:
    tree = ast.parse(IDLE_GUARDIAN_PATH.read_text(encoding="utf-8"), filename=str(IDLE_GUARDIAN_PATH))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.update(alias.name.split("."))
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                found.update(node.module.split("."))
            for alias in node.names:
                found.add(alias.name)
    assert found.isdisjoint(_FORBIDDEN_IMPORTS), f"forbidden imports found: {sorted(found & _FORBIDDEN_IMPORTS)}"
    assert "json" not in found
    assert "fcntl" not in found


def test_setsid_non_session_leader_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from qqtools.plugins.qexp.execution import idle_guardian as ig
    from qqtools.plugins.qexp.execution.errors import ExecutionError

    r_fd, w_fd = os.pipe()
    try:
        cfg = IdleGuardianConfig(
            command=(sys.executable, "-c", "pass"),
            working_directory=tmp_path,
            instance_dir=tmp_path,
            expected_parent_pid=os.getppid(),
            timeout_seconds=1.0,
        )
        monkeypatch.setattr(os, "setsid", lambda: (_ for _ in ()).throw(PermissionError("EPERM")))
        monkeypatch.setattr(os, "getsid", lambda _pid: os.getpid() + 1)
        with pytest.raises(ExecutionError, match="independent session required"):
            ig.run_idle_guardian(cfg, ready_fd=w_fd, go_fd=r_fd)
    finally:
        os.close(r_fd)
        os.close(w_fd)


def test_unwritable_instance_dir_fails_exit_receipt_durability(tmp_path: Path) -> None:
    inst_dir = tmp_path / "inst_removed"
    inst_dir.mkdir()
    proc, ready_r, go_w = _spawn_idle_guardian(
        inst_dir,
        [sys.executable, "-c", "pass"],
        timeout_seconds=1.0,
    )
    try:
        _ = _read_json_line(ready_r, timeout_seconds=5.0)
        inst_dir.rmdir()
        inst_dir.write_text("not-a-directory", encoding="utf-8")
        os.close(go_w)
        go_w = -1
        rc = proc.wait(timeout=5.0)
        assert rc != 0
    finally:
        os.close(ready_r)
        if go_w >= 0:
            os.close(go_w)


def test_command_started_rejects_zero_start_ticks_and_pgid_scan_survives_single_oserror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qqtools.plugins.qexp.execution import idle_guardian as ig
    from qqtools.plugins.qexp.storage.os_env import ProcessIdentityResult, ProcessStatSnapshot

    with pytest.raises(ValidationError):
        ig.IdleCommandStartedMessage(
            child_pid=123,
            child_start_ticks=0,
            started_at="2026-12-21T00:00:00Z",
        )

    class _FakeEntry:
        def __init__(self, name: str) -> None:
            self.name = name

    monkeypatch.setattr(os, "scandir", lambda _p: [_FakeEntry("100"), _FakeEntry("200")])

    def _fake_observe(pid: int) -> ProcessIdentityResult:
        if pid == 100:
            raise OSError("transient /proc failure")
        return ProcessIdentityResult(
            state="present",
            stat=ProcessStatSnapshot(pid=200, state_char="S", ppid=1, pgrp=999, start_time_ticks=42),
        )

    monkeypatch.setattr(ig.storage, "observe_process_identity", _fake_observe)
    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: killed.append((pid, int(sig))))
    assert ig._signal_pgid(999, 1, None, signal.SIGTERM) is True
    assert killed == [(200, int(signal.SIGTERM))]
