"""Integration tests for ``qexp_v2.storage.os_env`` (``ST-12`` and ``ST-13`` mount locality)."""

from __future__ import annotations

import ctypes
import errno
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp.storage import os_env
from qqtools.plugins.qexp.storage.errors import IoBoundaryViolationError, OsProbeError, StorageConfigurationError
from qqtools.plugins.qexp.storage.store import forbid_root_io_guard

_REPO_SRC = str(Path(__file__).resolve().parents[4] / "src")


def _wait_until(predicate, *, timeout: float = 5.0, interval: float = 0.02) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(interval)
    raise AssertionError("condition did not become true before timeout")


def _spawn_sleeper(*, start_new_session: bool = False) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-c", "import time; print('ready', flush=True); time.sleep(30)"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=start_new_session,
    )


def _await_ready(proc: subprocess.Popen[str]) -> None:
    assert proc.stdout is not None
    line = proc.stdout.readline().strip()
    assert line == "ready", f"unexpected child output: {line!r}"


def _cleanup_proc(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        pass
    if proc.stdout is not None:
        proc.stdout.close()
    if proc.stderr is not None:
        proc.stderr.close()


# ---------------------------------------------------------------------------
# Host / boot / namespace identity
# ---------------------------------------------------------------------------


def test_identity_probes_and_scope() -> None:
    os_env.require_linux_proc()
    scope = os_env.current_process_scope()
    assert scope.host_id == os_env.read_host_machine_id()
    assert scope.boot_id == os_env.read_boot_id()
    assert scope.pid_ns_inode == os_env.read_pid_namespace_inode()
    assert scope.pid_ns_inode > 0


def test_require_linux_proc_rejects_non_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    with pytest.raises(StorageConfigurationError):
        os_env.require_linux_proc()


def test_read_boot_id_rejects_invalid_and_missing(tmp_path: Path) -> None:
    missing_proc = tmp_path / "missing_proc"
    with pytest.raises(OsProbeError):
        os_env.read_boot_id(proc_root=missing_proc)

    bad_proc = tmp_path / "bad_proc"
    boot_file = bad_proc / "sys" / "kernel" / "random" / "boot_id"
    boot_file.parent.mkdir(parents=True)

    for bad_content in (
        "not-a-uuid\n",
        "B5A34683-7C25-422D-ADBB-25882C5E68ED\n",  # non-canonical uppercase
        "b5a346837c25422dadbb25882c5e68ed\n",  # missing hyphens
        "12345678-1234-4234-1234-123456789abc\n",  # canonical spelling, non-RFC-4122 variant
        "00000000-0000-0000-0000-000000000000\n",  # nil UUID (invalid variant/version)
        "unknown-boot\n",
        "a" * 300,
    ):
        boot_file.write_text(bad_content, encoding="utf-8")
        with pytest.raises(OsProbeError):
            os_env.read_boot_id(proc_root=bad_proc)

    valid_uuid = "b5a34683-7c25-422d-adbb-25882c5e68ed"
    boot_file.write_text(f"{valid_uuid}\n", encoding="ascii")
    assert os_env.read_boot_id(proc_root=bad_proc) == valid_uuid


def test_read_pid_namespace_inode_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(OsProbeError):
        os_env.read_pid_namespace_inode(proc_root=tmp_path / "no_proc")


def test_read_host_machine_id_validation_and_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    primary = tmp_path / "machine-id"
    fallback = tmp_path / "dbus-machine-id"
    monkeypatch.setattr(os_env, "_MACHINE_ID_PATHS", (primary, fallback))

    with pytest.raises(OsProbeError):
        os_env.read_host_machine_id()

    fallback.write_text("0123456789abcdef0123456789abcdef\n", encoding="ascii")
    assert os_env.read_host_machine_id() == "0123456789abcdef0123456789abcdef"

    for invalid in (
        "has space",
        "bad/id",
        "bad..id",
        "bad\x00id",
        "uninitialized",
        "UNINITIALIZED",
        "0" * 32,
        "x" * 129,
    ):
        primary.write_text(invalid, encoding="ascii")
        with pytest.raises(OsProbeError):
            os_env.read_host_machine_id()


# ---------------------------------------------------------------------------
# /proc/<pid>/stat parsing and double-sandwich process probes (ST-12)
# ---------------------------------------------------------------------------


def test_parse_proc_stat_with_spaces_and_parens_in_comm() -> None:
    fields_after_comm = ["S", "12", "34"] + ["0"] * 16 + ["987654", "0"]
    raw = f"42 (my (weird) proc ) name) {' '.join(fields_after_comm)}\n".encode()
    parsed = os_env._parse_proc_stat_bytes(42, raw)
    assert parsed == os_env.ProcessStatSnapshot(
        pid=42,
        state_char="S",
        ppid=12,
        pgrp=34,
        start_time_ticks=987654,
    )
    assert os_env._parse_proc_stat_bytes(99, raw) is None
    assert os_env._parse_proc_stat_bytes(42, b"42 (truncated) S 1 2") is None


def test_observe_process_identity_invalid_inputs() -> None:
    for bad_pid in (0, -1, True, "123"):  # type: ignore[arg-type]
        result = os_env.observe_process_identity(bad_pid)
        assert result.state == "unknown"
        assert result.reason == "invalid_identity"


def test_observe_exact_process_all_states() -> None:
    scope = os_env.current_process_scope()
    proc = _spawn_sleeper()
    try:
        _await_ready(proc)
        identity = os_env.observe_process_identity(proc.pid)
        assert identity.state == "present"
        assert identity.stat is not None
        ticks = identity.stat.start_time_ticks

        alive = os_env.observe_exact_process(
            proc.pid,
            ticks,
            expected_boot_id=scope.boot_id,
            expected_pid_ns_inode=scope.pid_ns_inode,
            expected_host_id=scope.host_id,
        )
        assert alive.state == "alive"
        assert alive.stat is not None
        assert alive.stat.start_time_ticks == ticks

        reused = os_env.observe_exact_process(
            proc.pid,
            ticks + 1,
            expected_boot_id=scope.boot_id,
            expected_pid_ns_inode=scope.pid_ns_inode,
            expected_host_id=scope.host_id,
        )
        assert reused.state == "exited_reused"

        # Priority: foreign_host > foreign_namespace > rebooted.
        foreign_host = os_env.observe_exact_process(
            proc.pid,
            ticks,
            expected_boot_id="00000000-0000-0000-0000-000000000000",
            expected_pid_ns_inode=scope.pid_ns_inode + 1,
            expected_host_id="different-host-id",
        )
        assert foreign_host.state == "foreign_host"

        foreign_ns = os_env.observe_exact_process(
            proc.pid,
            ticks,
            expected_boot_id="00000000-0000-0000-0000-000000000000",
            expected_pid_ns_inode=scope.pid_ns_inode + 1,
            expected_host_id=scope.host_id,
        )
        assert foreign_ns.state == "foreign_namespace"

        rebooted = os_env.observe_exact_process(
            proc.pid,
            ticks,
            expected_boot_id="00000000-0000-0000-0000-000000000000",
            expected_pid_ns_inode=scope.pid_ns_inode,
            expected_host_id=scope.host_id,
        )
        assert rebooted.state == "rebooted"

        # Terminate WITHOUT waiting so the child becomes an unreaped zombie.
        proc.kill()
        _wait_until(
            lambda: (
                (obs := os_env.observe_process_identity(proc.pid)).state == "present"
                and obs.stat is not None
                and obs.stat.state_char in {"Z", "X", "x"}
            )
        )
        zombie = os_env.observe_exact_process(
            proc.pid,
            ticks,
            expected_boot_id=scope.boot_id,
            expected_pid_ns_inode=scope.pid_ns_inode,
            expected_host_id=scope.host_id,
        )
        assert zombie.state == "exited_zombie"

        proc.wait(timeout=5.0)
        absent = os_env.observe_exact_process(
            proc.pid,
            ticks,
            expected_boot_id=scope.boot_id,
            expected_pid_ns_inode=scope.pid_ns_inode,
            expected_host_id=scope.host_id,
        )
        assert absent.state == "exited_absent"
    finally:
        _cleanup_proc(proc)


def test_observe_exact_process_group_zombie_leader_only_and_with_live_child() -> None:
    scope = os_env.current_process_scope()

    # Case 1: Live group -> zombie leader with NO live children -> reaped absent.
    solo = _spawn_sleeper(start_new_session=True)
    try:
        _await_ready(solo)
        obs = os_env.observe_process_identity(solo.pid)
        assert obs.state == "present" and obs.stat is not None
        solo_ticks = obs.stat.start_time_ticks

        assert (
            os_env.observe_exact_process_group(
                solo.pid,
                solo_ticks,
                expected_boot_id=scope.boot_id,
                expected_pid_ns_inode=scope.pid_ns_inode,
                expected_host_id=scope.host_id,
            ).state
            == "alive"
        )
        assert os_env.observe_process_group_presence(solo.pid).state == "present"

        solo.kill()
        _wait_until(
            lambda: (
                (cur := os_env.observe_process_identity(solo.pid)).state == "present"
                and cur.stat is not None
                and cur.stat.state_char in {"Z", "X", "x"}
            )
        )
        assert (
            os_env.observe_exact_process_group(
                solo.pid,
                solo_ticks,
                expected_boot_id=scope.boot_id,
                expected_pid_ns_inode=scope.pid_ns_inode,
                expected_host_id=scope.host_id,
            ).state
            == "exited_zombie"
        )
        solo.wait(timeout=5.0)
        assert (
            os_env.observe_exact_process_group(
                solo.pid,
                solo_ticks,
                expected_boot_id=scope.boot_id,
                expected_pid_ns_inode=scope.pid_ns_inode,
                expected_host_id=scope.host_id,
            ).state
            == "exited_absent"
        )
        assert os_env.observe_process_group_presence(solo.pid).state == "absent"
    finally:
        _cleanup_proc(solo)

    # Case 2: Group leader becomes zombie WHILE a grandchild in the same pgrp stays alive.
    script = (
        "import os, subprocess, sys; "
        "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        "print(f'{os.getpid()} {gc.pid}', flush=True); "
        "os._exit(0)"
    )
    leader = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    leader_pid = leader.pid
    try:
        assert leader.stdout is not None
        parts = leader.stdout.readline().strip().split()
        assert len(parts) == 2
        assert int(parts[0]) == leader_pid
        grandchild_pid = int(parts[1])

        _wait_until(
            lambda: (
                (cur := os_env.observe_process_identity(leader_pid)).state == "present"
                and cur.stat is not None
                and cur.stat.state_char in {"Z", "X", "x"}
            )
        )
        leader_obs = os_env.observe_process_identity(leader_pid)
        assert leader_obs.state == "present" and leader_obs.stat is not None
        leader_ticks = leader_obs.stat.start_time_ticks

        # Single-process check sees zombie leader, but process-group check MUST see live group!
        assert (
            os_env.observe_exact_process(
                leader_pid,
                leader_ticks,
                expected_boot_id=scope.boot_id,
                expected_pid_ns_inode=scope.pid_ns_inode,
                expected_host_id=scope.host_id,
            ).state
            == "exited_zombie"
        )
        gc_obs = os_env.observe_process_identity(grandchild_pid)
        assert gc_obs.state == "present" and gc_obs.stat is not None
        assert gc_obs.stat.pgrp == leader_pid

        group_status = os_env.observe_exact_process_group(
            leader_pid,
            leader_ticks,
            expected_boot_id=scope.boot_id,
            expected_pid_ns_inode=scope.pid_ns_inode,
            expected_host_id=scope.host_id,
        )
        assert group_status.state == "alive"

        assert os_env.signal_process_group(leader_pid, signal.SIGKILL) == "delivered"
        leader.wait(timeout=5.0)
        _wait_until(
            lambda: (
                os_env.observe_exact_process_group(
                    leader_pid,
                    leader_ticks,
                    expected_boot_id=scope.boot_id,
                    expected_pid_ns_inode=scope.pid_ns_inode,
                    expected_host_id=scope.host_id,
                ).state
                == "exited_absent"
            )
        )
    finally:
        os_env.signal_process_group(leader_pid, signal.SIGKILL)
        _cleanup_proc(leader)


def test_observe_exact_process_group_scope_reused_and_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    scope = os_env.current_process_scope()
    proc = _spawn_sleeper(start_new_session=True)
    try:
        _await_ready(proc)
        obs = os_env.observe_process_identity(proc.pid)
        assert obs.state == "present" and obs.stat is not None
        ticks = obs.stat.start_time_ticks

        # Scope priority: foreign_host > foreign_namespace > rebooted.
        assert (
            os_env.observe_exact_process_group(
                proc.pid,
                ticks,
                expected_boot_id="00000000-0000-0000-0000-000000000000",
                expected_pid_ns_inode=scope.pid_ns_inode + 1,
                expected_host_id="other-host",
            ).state
            == "foreign_host"
        )
        assert (
            os_env.observe_exact_process_group(
                proc.pid,
                ticks,
                expected_boot_id="00000000-0000-0000-0000-000000000000",
                expected_pid_ns_inode=scope.pid_ns_inode + 1,
                expected_host_id=scope.host_id,
            ).state
            == "foreign_namespace"
        )
        assert (
            os_env.observe_exact_process_group(
                proc.pid,
                ticks,
                expected_boot_id="00000000-0000-0000-0000-000000000000",
                expected_pid_ns_inode=scope.pid_ns_inode,
                expected_host_id=scope.host_id,
            ).state
            == "rebooted"
        )

        # Leader PID reused by a new group leader.
        assert (
            os_env.observe_exact_process_group(
                proc.pid,
                ticks + 1,
                expected_boot_id=scope.boot_id,
                expected_pid_ns_inode=scope.pid_ns_inode,
                expected_host_id=scope.host_id,
            ).state
            == "exited_reused"
        )

        # Invalid identifiers and unreadable identity yield unknown.
        assert (
            os_env.observe_exact_process_group(
                0,
                ticks,
                expected_boot_id=scope.boot_id,
                expected_pid_ns_inode=scope.pid_ns_inode,
                expected_host_id=scope.host_id,
            ).state
            == "unknown"
        )
        assert (
            os_env.observe_exact_process_group(
                proc.pid,
                -1,
                expected_boot_id=scope.boot_id,
                expected_pid_ns_inode=scope.pid_ns_inode,
                expected_host_id=scope.host_id,
            ).state
            == "unknown"
        )
        monkeypatch.setattr(
            os_env,
            "observe_process_identity",
            lambda _pid: os_env.ProcessIdentityResult(state="unknown", reason="read_failed"),
        )
        unknown_status = os_env.observe_exact_process_group(
            proc.pid,
            ticks,
            expected_boot_id=scope.boot_id,
            expected_pid_ns_inode=scope.pid_ns_inode,
            expected_host_id=scope.host_id,
        )
        assert unknown_status.state == "unknown"
        assert unknown_status.reason == "read_failed"
    finally:
        _cleanup_proc(proc)


def test_forbid_root_io_guard_blocks_proc_probes_with_zero_syscalls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forbidden_proc = tmp_path / "forbidden_proc"
    syscall_hits: list[str] = []
    real_open = os.open
    real_stat = os.stat
    real_lstat = os.lstat
    real_scandir = os.scandir

    def _is_forbidden_target(target: object, root: Path) -> bool:
        try:
            text = os.fsdecode(os.fspath(target))  # type: ignore[arg-type]
        except TypeError:
            return False
        root_text = str(root)
        return text == root_text or text.startswith(root_text + "/")

    def _watch_targets(roots: tuple[Path, ...]) -> None:
        def _spy_open(path, *args, **kwargs):
            if any(_is_forbidden_target(path, r) for r in roots):
                syscall_hits.append(f"open:{path}")
            return real_open(path, *args, **kwargs)

        def _spy_stat(path, *args, **kwargs):
            if any(_is_forbidden_target(path, r) for r in roots):
                syscall_hits.append(f"stat:{path}")
            return real_stat(path, *args, **kwargs)

        def _spy_lstat(path, *args, **kwargs):
            if any(_is_forbidden_target(path, r) for r in roots):
                syscall_hits.append(f"lstat:{path}")
            return real_lstat(path, *args, **kwargs)

        def _spy_scandir(path=".", *args, **kwargs):
            if any(_is_forbidden_target(path, r) for r in roots):
                syscall_hits.append(f"scandir:{path}")
            return real_scandir(path, *args, **kwargs)

        monkeypatch.setattr(os, "open", _spy_open)
        monkeypatch.setattr(os, "stat", _spy_stat)
        monkeypatch.setattr(os, "lstat", _spy_lstat)
        monkeypatch.setattr(os, "scandir", _spy_scandir)

    _watch_targets((Path("/proc"), forbidden_proc))
    scope = os_env.current_process_scope()
    syscall_hits.clear()

    with forbid_root_io_guard([forbidden_proc]):
        with pytest.raises(IoBoundaryViolationError):
            os_env.read_boot_id(proc_root=forbidden_proc)
        with pytest.raises(IoBoundaryViolationError):
            os_env.read_pid_namespace_inode(proc_root=forbidden_proc)

    with forbid_root_io_guard([Path("/proc")]):
        with pytest.raises(IoBoundaryViolationError):
            os_env.require_linux_proc()
        with pytest.raises(IoBoundaryViolationError):
            os_env.observe_process_identity(os.getpid())
        with pytest.raises(IoBoundaryViolationError):
            os_env.observe_exact_process(
                os.getpid(),
                0,
                expected_boot_id=scope.boot_id,
                expected_pid_ns_inode=scope.pid_ns_inode,
                expected_host_id=scope.host_id,
            )
        with pytest.raises(IoBoundaryViolationError):
            os_env.observe_exact_process_group(
                os.getpgrp(),
                0,
                expected_boot_id=scope.boot_id,
                expected_pid_ns_inode=scope.pid_ns_inode,
                expected_host_id=scope.host_id,
            )

    assert syscall_hits == []


# ---------------------------------------------------------------------------
# pidfd TOCTOU verification, exact signaling, PR_SET_PDEATHSIG
# ---------------------------------------------------------------------------


def _assert_fd_closed(fd: int) -> None:
    with pytest.raises(OSError) as exc_info:
        os.fstat(fd)
    assert exc_info.value.errno == errno.EBADF


def test_open_verified_pidfd_and_signal_exact_process(monkeypatch: pytest.MonkeyPatch) -> None:
    if not os_env.pidfd_supported():
        pytest.skip("pidfd not supported on this host")

    scope = os_env.current_process_scope()
    proc = _spawn_sleeper()
    try:
        _await_ready(proc)
        identity = os_env.observe_process_identity(proc.pid)
        assert identity.state == "present" and identity.stat is not None
        ticks = identity.stat.start_time_ticks

        # Simulate PID reuse between pidfd_open and post-open identity verification.
        real_observe = os_env.observe_process_identity
        real_pidfd_open = os.pidfd_open
        real_close = os.close
        events: list[tuple[str, int]] = []
        calls = 0

        def _swapped_observe(pid: int) -> os_env.ProcessIdentityResult:
            nonlocal calls
            calls += 1
            if calls == 3:
                swapped = os_env.ProcessStatSnapshot(
                    pid=pid,
                    state_char="S",
                    ppid=os.getpid(),
                    pgrp=pid,
                    start_time_ticks=ticks + 777,
                )
                return os_env.ProcessIdentityResult(state="present", stat=swapped)
            return real_observe(pid)

        def _spy_pidfd_open(pid: int, flags: int = 0) -> int:
            fd = real_pidfd_open(pid, flags)
            events.append(("open", fd))
            return fd

        def _spy_close(fd: int) -> None:
            events.append(("close", fd))
            real_close(fd)

        monkeypatch.setattr(os_env, "observe_process_identity", _swapped_observe)
        monkeypatch.setattr(os, "pidfd_open", _spy_pidfd_open)
        monkeypatch.setattr(os, "close", _spy_close)

        def _assert_single_open_then_close() -> None:
            open_indices = [idx for idx, (kind, _) in enumerate(events) if kind == "open"]
            assert len(open_indices) == 1
            open_idx = open_indices[0]
            opened_fd = events[open_idx][1]
            assert events[open_idx:] == [("open", opened_fd), ("close", opened_fd)]
            _assert_fd_closed(opened_fd)

        assert (
            os_env.open_verified_pidfd(
                proc.pid,
                ticks,
                expected_boot_id=scope.boot_id,
                expected_pid_ns_inode=scope.pid_ns_inode,
                expected_host_id=scope.host_id,
            )
            is None
        )
        _assert_single_open_then_close()

        calls = 0
        events.clear()
        outcome = os_env.signal_exact_process(
            proc.pid,
            ticks,
            signal.SIGTERM,
            expected_boot_id=scope.boot_id,
            expected_pid_ns_inode=scope.pid_ns_inode,
            expected_host_id=scope.host_id,
        )
        assert outcome == "absent_or_mismatch"
        _assert_single_open_then_close()
        assert proc.poll() is None

        # Post-open exception MUST still close the newly opened pidfd.
        calls = 0
        events.clear()

        def _raising_observe(pid: int) -> os_env.ProcessIdentityResult:
            nonlocal calls
            calls += 1
            if calls == 3:
                raise RuntimeError("post-open probe boom")
            return real_observe(pid)

        monkeypatch.setattr(os_env, "observe_process_identity", _raising_observe)
        with pytest.raises(RuntimeError, match="post-open probe boom"):
            os_env.open_verified_pidfd(
                proc.pid,
                ticks,
                expected_boot_id=scope.boot_id,
                expected_pid_ns_inode=scope.pid_ns_inode,
                expected_host_id=scope.host_id,
            )
        _assert_single_open_then_close()

        # Operational pidfd_open failures MUST NOT be misreported as absent_or_mismatch.
        monkeypatch.setattr(os_env, "observe_process_identity", real_observe)
        for injected_errno, expected_outcome in (
            (errno.EMFILE, "failed"),
            (errno.ENOSYS, "unsupported"),
            (errno.ESRCH, "absent_or_mismatch"),
        ):

            def _failing_pidfd_open(pid: int, flags: int = 0, _err: int = injected_errno) -> int:
                raise OSError(_err, os.strerror(_err))

            monkeypatch.setattr(os, "pidfd_open", _failing_pidfd_open)
            assert (
                os_env.signal_exact_process(
                    proc.pid,
                    ticks,
                    0,
                    expected_boot_id=scope.boot_id,
                    expected_pid_ns_inode=scope.pid_ns_inode,
                    expected_host_id=scope.host_id,
                )
                == expected_outcome
            )

        # Restore real probes and deliver real SIGTERM via verified pidfd.
        monkeypatch.undo()
        delivered = os_env.signal_exact_process(
            proc.pid,
            ticks,
            signal.SIGTERM,
            expected_boot_id=scope.boot_id,
            expected_pid_ns_inode=scope.pid_ns_inode,
            expected_host_id=scope.host_id,
        )
        assert delivered == "delivered"
        assert proc.wait(timeout=5.0) == -signal.SIGTERM
    finally:
        _cleanup_proc(proc)


def test_arm_parent_death_signal_race_and_live_child(monkeypatch: pytest.MonkeyPatch) -> None:
    real_ppid = os.getppid()
    prctl_calls: list[tuple[int, ...]] = []

    def _fake_prctl(*args: int) -> int:
        prctl_calls.append(args)
        return 0

    monkeypatch.setattr(os_env, "_load_prctl", lambda: _fake_prctl)

    # Case 1: Parent changed before prctl -> False without calling prctl.
    monkeypatch.setattr(os, "getppid", lambda: real_ppid + 12345)
    assert os_env.arm_parent_death_signal(real_ppid, signal.SIGTERM) is False
    assert prctl_calls == []

    # Case 2: Parent changed between pre-check and post-check -> False (without arming pytest parent).
    ppid_seq = iter((real_ppid, 1))
    monkeypatch.setattr(os, "getppid", lambda: next(ppid_seq))
    assert os_env.arm_parent_death_signal(real_ppid, signal.SIGTERM) is False
    assert prctl_calls == [(1, int(signal.SIGTERM), 0, 0, 0)]
    monkeypatch.undo()

    # Case 3: Real child subprocess arms PR_SET_PDEATHSIG against its live parent.
    env = os.environ.copy()
    env["PYTHONPATH"] = _REPO_SRC
    script = (
        "import os, signal; "
        "from qqtools.plugins.qexp.storage.os_env import arm_parent_death_signal; "
        "assert arm_parent_death_signal(os.getppid(), signal.SIGTERM) is True; "
        "assert arm_parent_death_signal(os.getppid(), int(signal.SIGTERM)) is True"
    )
    completed = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=10)
    assert completed.returncode == 0, completed.stderr

    # Reject bool as signum.
    with pytest.raises(ValueError):
        os_env.arm_parent_death_signal(real_ppid, True)  # type: ignore[arg-type]
    assert os_env.signal_process_group(os.getpgrp(), True) == "failed"  # type: ignore[arg-type]


def test_set_child_subreaper_in_child_process() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = _REPO_SRC
    script = (
        "import ctypes; "
        "from qqtools.plugins.qexp.storage.os_env import set_child_subreaper; "
        "set_child_subreaper(); "
        "flag = ctypes.c_int(0); "
        "libc = ctypes.CDLL(None, use_errno=True); "
        "assert libc.prctl(37, ctypes.byref(flag), 0, 0, 0) == 0; "
        "assert flag.value == 1"
    )
    completed = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=10)
    assert completed.returncode == 0, completed.stderr


# ---------------------------------------------------------------------------
# Raw clock probes
# ---------------------------------------------------------------------------


def test_probe_chrony_parses_tracking_and_rejects_unsynced(monkeypatch: pytest.MonkeyPatch) -> None:
    normal_output = (
        "Reference ID    : A9FEA97B (169.254.169.123)\n"
        "Stratum         : 3\n"
        "System time     : -0.000123456 seconds slow of NTP time\n"
        "Root delay      : 0.002000000 seconds\n"
        "Root dispersion : 0.000500000 seconds\n"
        "Skew            : 12.500 ppm\n"
        "Leap status     : Normal\n"
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=normal_output, stderr=""),
    )
    res = os_env.probe_chrony()
    assert res.provider == "chrony"
    assert res.error is None
    assert res.sample is not None
    expected_bound = abs(-0.000123456) + 0.002 / 2.0 + 0.0005
    assert res.sample.lower_error_seconds == pytest.approx(-expected_bound)
    assert res.sample.upper_error_seconds == pytest.approx(expected_bound)
    assert res.sample.max_drift_rate == pytest.approx(12.5e-6)
    assert res.sample.boot_id == os_env.read_boot_id()

    unsync_output = normal_output.replace("Leap status     : Normal", "Leap status     : Not synchronised")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=unsync_output, stderr=""),
    )
    bad = os_env.probe_chrony()
    assert bad.sample is None
    assert bad.error is not None
    assert "Not synchronised" in bad.error


def test_probe_adjtimex_and_probe_clock_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    # Real kernel probe must always return a structured result without raising.
    live_res = os_env.probe_adjtimex()
    assert live_res.provider == "linux_adjtimex"
    assert (live_res.sample is not None) ^ (live_res.error is not None)

    class _FakeLibC:
        def __init__(self, state: int, status: int) -> None:
            self._state = state
            self._status = status

            def _adjtimex(ptr) -> int:
                timex = ptr._obj
                timex.maxerror = 500
                timex.esterror = 100
                timex.precision = 50
                timex.tolerance = 65_536 * 500
                timex.status = self._status
                if self._state < 0:
                    ctypes.set_errno(errno.EPERM)
                return self._state

            self.adjtimex = _adjtimex

    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: _FakeLibC(0, 0))
    synced = os_env.probe_adjtimex()
    assert synced.error is None and synced.sample is not None
    assert synced.sample.upper_error_seconds == pytest.approx(0.0005)
    assert synced.sample.max_drift_rate == pytest.approx(500e-6)

    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: _FakeLibC(0, os_env._STA_UNSYNC))
    unsynced = os_env.probe_adjtimex()
    assert unsynced.sample is None
    assert unsynced.error == "linux_adjtimex_unsynchronized"

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=1, stdout="", stderr="err"),
    )
    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: _FakeLibC(0, 0))
    combined = os_env.probe_clock_providers()
    assert len(combined) == 2
    assert combined[0].provider == "chrony" and combined[0].sample is None
    assert combined[1].provider == "linux_adjtimex" and combined[1].sample is not None


# ---------------------------------------------------------------------------
# 3-state mountinfo locality classification (ST-13)
# ---------------------------------------------------------------------------


def test_classify_filesystem_mount_and_require_persistent_local_fs(tmp_path: Path) -> None:
    mountinfo = "\n".join(
        [
            "10 1 8:1 / / rw,relatime - ext4 /dev/sda1 rw",
            "11 10 8:2 / /data/xfs rw,relatime - xfs /dev/sdb1 rw",
            "12 10 0:20 / /mnt/tmp rw,nosuid - tmpfs tmpfs rw",
            "13 10 0:21 / /mnt/ram rw - ramfs ramfs rw",
            "14 10 0:22 / /mnt/nfs rw - nfs server:/export rw",
            "15 10 0:23 / /mnt/nfs4 rw - nfs4 server:/export4 rw",
            "16 10 0:24 / /mnt/lustre rw - lustre mds@tcp:/fs rw",
            "17 10 0:25 / /mnt/ceph rw - ceph mon:/ rw",
            "18 10 0:26 / /mnt/ssh rw - fuse.sshfs user@host:/ rw",
            r"19 10 8:3 / /mnt/my\040disk rw - ext4 /dev/sdc1 rw",
            "20 10 0:27 / /mnt/ovl rw - overlay overlay rw,lowerdir=/l,upperdir=/u,workdir=/w",
        ]
    )

    ext4_res = os_env.require_persistent_local_fs("/etc/hosts", mountinfo_text=mountinfo)
    assert ext4_res == os_env.MountClassification("ext4", "/", "local_persistent", False)

    xfs_res = os_env.require_persistent_local_fs("/data/xfs/runtime", mountinfo_text=mountinfo)
    assert xfs_res == os_env.MountClassification("xfs", "/data/xfs", "local_persistent", False)

    spaced_res = os_env.require_persistent_local_fs("/mnt/my disk/sub", mountinfo_text=mountinfo)
    assert spaced_res == os_env.MountClassification("ext4", "/mnt/my disk", "local_persistent", False)

    ovl_res = os_env.require_persistent_local_fs("/mnt/ovl/work", mountinfo_text=mountinfo)
    assert ovl_res == os_env.MountClassification("overlay", "/mnt/ovl", "local_persistent", True)

    for volatile_path, expected_fs in (("/mnt/tmp/a", "tmpfs"), ("/mnt/ram/a", "ramfs")):
        cls = os_env.classify_filesystem_mount(volatile_path, mountinfo_text=mountinfo)
        assert cls.locality == "local_volatile"
        assert cls.fstype == expected_fs
        with pytest.raises(StorageConfigurationError):
            os_env.require_persistent_local_fs(volatile_path, mountinfo_text=mountinfo)

    for remote_path, expected_fs in (
        ("/mnt/nfs/a", "nfs"),
        ("/mnt/nfs4/a", "nfs4"),
        ("/mnt/lustre/a", "lustre"),
        ("/mnt/ceph/a", "ceph"),
        ("/mnt/ssh/a", "fuse.sshfs"),
    ):
        cls = os_env.classify_filesystem_mount(remote_path, mountinfo_text=mountinfo)
        assert cls.locality == "remote_or_unknown"
        assert cls.fstype == expected_fs
        with pytest.raises(StorageConfigurationError):
            os_env.require_persistent_local_fs(remote_path, mountinfo_text=mountinfo)

    # Real host mountinfo check on tmp_path.
    host_cls = os_env.classify_filesystem_mount(tmp_path)
    assert host_cls.fstype != ""
    assert host_cls.mount_point.startswith("/")


def test_classify_filesystem_mount_literal_delimiters_and_raw_bytes() -> None:
    nbsp_mount = "/mnt/a\u00a0b"
    raw_bad_utf8_mount = os.fsdecode(b"/mnt/bad\xffmount")
    mountinfo = "\n".join(
        [
            "10 1 8:1 / / rw,relatime - ext4 /dev/sda1 rw",
            f"11 10 0:22 / {nbsp_mount} rw - nfs server:/nbsp rw",
            f"12 10 0:23 / {raw_bad_utf8_mount} rw - nfs4 server:/bad rw",
            "13 10 8:2 / /mnt/line\u2028sep rw - xfs /dev/sdb1 rw",
        ]
    )

    nbsp_cls = os_env.classify_filesystem_mount(f"{nbsp_mount}/child", mountinfo_text=mountinfo)
    assert nbsp_cls == os_env.MountClassification("nfs", nbsp_mount, "remote_or_unknown", False)
    with pytest.raises(StorageConfigurationError):
        os_env.require_persistent_local_fs(f"{nbsp_mount}/child", mountinfo_text=mountinfo)

    raw_child = os.fsdecode(b"/mnt/bad\xffmount/data")
    raw_cls = os_env.classify_filesystem_mount(raw_child, mountinfo_text=mountinfo)
    assert raw_cls == os_env.MountClassification("nfs4", raw_bad_utf8_mount, "remote_or_unknown", False)
    with pytest.raises(StorageConfigurationError):
        os_env.require_persistent_local_fs(raw_child, mountinfo_text=mountinfo)

    line_sep_cls = os_env.require_persistent_local_fs("/mnt/line\u2028sep/file", mountinfo_text=mountinfo)
    assert line_sep_cls == os_env.MountClassification("xfs", "/mnt/line\u2028sep", "local_persistent", False)
