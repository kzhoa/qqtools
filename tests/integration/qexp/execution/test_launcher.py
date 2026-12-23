"""Integration tests for ``qexp_v2.execution.launcher``."""

from __future__ import annotations

import errno
import math
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.execution.errors import ExecutionError
from qqtools.plugins.qexp.execution.launcher import (
    MAX_LAUNCH_HANDOFF_TIMEOUT_SECONDS,
    MIN_LAUNCH_HANDOFF_TIMEOUT_SECONDS,
    DetachedRunnerLauncher,
    LaunchHandle,
    LaunchHandoffState,
    LaunchHandoffTracker,
    LaunchTicket,
)
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    CapabilityDeniedError,
    FencingToken,
    LaunchId,
    PrincipalCapabilities,
    PrincipalKind,
    ProjectId,
    TaskId,
    ValidationError,
    effective_capabilities,
)
from qqtools.plugins.qexp.machine import HandoffFenceSnapshot


def _make_ticket(
    tmp_path: Path,
    *,
    acq_suffix: str = "1",
    argv: tuple[str, ...] | None = None,
    env: dict[str, str] | None = None,
    timeout_seconds: float = 30.0,
) -> LaunchTicket:
    task_id = TaskId("0123456789ab")
    return LaunchTicket(
        project_id=ProjectId("proj-alpha"),
        task_id=task_id,
        attempt_id=AttemptId(task_id, 1),
        acquisition_id=AcquisitionId(f"acq-{acq_suffix}"),
        fencing_token=FencingToken(7),
        launch_id=LaunchId(f"launch-{acq_suffix}"),
        argv=argv if argv is not None else (sys.executable, "-c", "pass"),
        working_directory=tmp_path,
        env=env,
        handoff_timeout_seconds=timeout_seconds,
    )


def _wait_until(predicate: Any, *, timeout: float = 5.0, interval: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


def _is_alive_non_zombie(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        raw = stat_path.read_text(encoding="ascii", errors="replace")
        close_paren = raw.rfind(")")
        if close_paren >= 0:
            fields = raw[close_paren + 1 :].split()
            if fields and fields[0] in {"Z", "X", "x"}:
                return False
    return True


def _terminate_pid_best_effort(pid: int) -> None:
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except OSError:
        return
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            waited_pid, _ = os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            return
        if waited_pid == pid:
            return
        time.sleep(0.02)


class _RecordingPopen:
    def __init__(self, pid: int = 42424) -> None:
        self.pid = pid
        self.calls: list[tuple[list[str], dict[str, Any]]] = []
        self._exit_code: int | None = None

    def __call__(self, argv: list[str], **kwargs: Any) -> _RecordingPopen:
        self.calls.append((argv, kwargs))
        return self

    def poll(self) -> int | None:
        return self._exit_code


def test_capability_enforcement_rejects_missing_spawn_runner(tmp_path: Path) -> None:
    popen = _RecordingPopen()
    launcher = DetachedRunnerLauncher(popen_factory=popen, start_reaper=False)
    ticket = _make_ticket(tmp_path)
    try:
        for caps in (
            PrincipalCapabilities.NONE,
            effective_capabilities(PrincipalKind.CLI_DRAIN),
            effective_capabilities(PrincipalKind.CLI),
            effective_capabilities(PrincipalKind.RUNNER),
            effective_capabilities(PrincipalKind.WORKER, delegator=PrincipalKind.LIVE_AGENT),
        ):
            with pytest.raises(CapabilityDeniedError) as exc_info:
                launcher.initiate(ticket, capabilities=caps)
            assert exc_info.value.required is PrincipalCapabilities.SPAWN_RUNNER
            assert exc_info.value.granted is caps

        assert popen.calls == []
        snap = launcher.handoff_membership_snapshot()
        assert snap == HandoffFenceSnapshot(membership_rev=0, pending_count=0)
    finally:
        launcher.close()


@pytest.mark.parametrize(
    "bad_timeout",
    [
        0.0,
        0.999,
        -10.0,
        MIN_LAUNCH_HANDOFF_TIMEOUT_SECONDS - 0.01,
        MAX_LAUNCH_HANDOFF_TIMEOUT_SECONDS + 0.01,
        1000.0,
        math.nan,
        math.inf,
        -math.inf,
        True,
        False,
        "30",
    ],
)
def test_launch_ticket_rejects_invalid_timeout(tmp_path: Path, bad_timeout: Any) -> None:
    with pytest.raises(ValidationError):
        _make_ticket(tmp_path, timeout_seconds=bad_timeout)


@pytest.mark.parametrize(
    "bad_argv",
    [
        (),
        ("",),
        (sys.executable, "arg\x00with\x00nul"),
        (sys.executable + "\x00bad",),
        [sys.executable, "-c", "pass"],
        (sys.executable, 123),
    ],
)
def test_launch_ticket_rejects_invalid_argv(tmp_path: Path, bad_argv: Any) -> None:
    with pytest.raises(ValidationError):
        _make_ticket(tmp_path, argv=bad_argv)


def test_launch_ticket_freezes_env_and_accepts_bounds(tmp_path: Path) -> None:
    raw_env = {"FOO": "bar"}
    ticket_min = _make_ticket(tmp_path, env=raw_env, timeout_seconds=MIN_LAUNCH_HANDOFF_TIMEOUT_SECONDS)
    ticket_max = _make_ticket(tmp_path, timeout_seconds=MAX_LAUNCH_HANDOFF_TIMEOUT_SECONDS)

    raw_env["FOO"] = "mutated"
    assert ticket_min.env is not None
    assert ticket_min.env["FOO"] == "bar"
    assert ticket_min.handoff_timeout_seconds == 1.0
    assert ticket_max.handoff_timeout_seconds == 300.0
    with pytest.raises(TypeError):
        ticket_min.env["BAZ"] = "qux"  # type: ignore[index]


def test_real_detached_subprocess_new_session_and_survives_close(tmp_path: Path) -> None:
    ready_file = tmp_path / "child.sid"
    child_script = (
        "import os, pathlib, time;"
        f"pathlib.Path({str(ready_file)!r}).write_text(f'{{os.getpid()}} {{os.getsid(0)}}', encoding='ascii');"
        "time.sleep(30)"
    )
    ticket = _make_ticket(
        tmp_path,
        argv=(sys.executable, "-c", child_script),
        env={**os.environ, "QEXP_LAUNCHER_TEST": "1"},
        timeout_seconds=10.0,
    )
    launcher = DetachedRunnerLauncher(start_reaper=True)
    child_pid: int | None = None
    try:
        handle = launcher.initiate(
            ticket,
            capabilities=effective_capabilities(PrincipalKind.LIVE_AGENT),
        )
        child_pid = handle.pid
        assert handle.state is LaunchHandoffState.PENDING
        assert handle.exit_code is None
        assert _wait_until(ready_file.exists, timeout=5.0)

        reported_pid_s, reported_sid_s = ready_file.read_text(encoding="ascii").split()
        assert int(reported_pid_s) == child_pid
        assert int(reported_sid_s) == child_pid
        assert os.getsid(child_pid) == child_pid
        assert child_pid != os.getsid(0)

        launcher.close(timeout_seconds=1.0)
        time.sleep(0.1)
        assert _is_alive_non_zombie(child_pid)
    finally:
        launcher.close(timeout_seconds=0.5)
        if child_pid is not None:
            _terminate_pid_best_effort(child_pid)


def test_handoff_snapshot_monotonic_rev_and_concurrent_reads(tmp_path: Path) -> None:
    clock = [100.0]
    next_pid = [1000]

    def fake_popen(argv: list[str], **kwargs: Any) -> _RecordingPopen:
        assert kwargs["start_new_session"] is True
        assert kwargs["close_fds"] is True
        assert kwargs["shell"] is False
        assert kwargs["stdin"] is subprocess.DEVNULL
        assert kwargs["stdout"] is subprocess.DEVNULL
        assert kwargs["stderr"] is subprocess.DEVNULL
        next_pid[0] += 1
        return _RecordingPopen(pid=next_pid[0])

    launcher = DetachedRunnerLauncher(
        popen_factory=fake_popen,
        monotonic_fn=lambda: clock[0],
        start_reaper=False,
    )
    tracker = launcher.handoff_tracker()
    caps = effective_capabilities(PrincipalKind.LIVE_AGENT)

    try:
        s0 = launcher.handoff_membership_snapshot()
        assert type(s0) is HandoffFenceSnapshot
        assert s0 == HandoffFenceSnapshot(membership_rev=0, pending_count=0)

        t1 = _make_ticket(tmp_path, acq_suffix="one", timeout_seconds=5.0)
        t2 = _make_ticket(tmp_path, acq_suffix="two", timeout_seconds=5.0)

        h1 = launcher.initiate(t1, capabilities=caps)
        s1 = launcher.handoff_membership_snapshot()
        assert s1 == HandoffFenceSnapshot(membership_rev=1, pending_count=1)

        h2 = launcher.initiate(t2, capabilities=caps)
        s2 = launcher.handoff_membership_snapshot()
        assert s2 == HandoffFenceSnapshot(membership_rev=2, pending_count=2)

        handed = tracker.mark_handed_off(h1.acquisition_id)
        assert handed is not None and handed.state is LaunchHandoffState.HANDED_OFF
        s3 = launcher.handoff_membership_snapshot()
        assert s3 == HandoffFenceSnapshot(membership_rev=3, pending_count=1)

        exited = tracker.mark_exited(h2.acquisition_id, 0)
        assert exited is not None and exited.state is LaunchHandoffState.EXITED
        assert exited.exit_code == 0
        s4 = launcher.handoff_membership_snapshot()
        assert s4 == HandoffFenceSnapshot(membership_rev=4, pending_count=0)

        # Marking exit for an already handed-off launch updates exit status without
        # falsely churning pending handoff fence membership.
        exited_h1 = tracker.mark_exited(h1.acquisition_id, 3)
        assert exited_h1 is not None and exited_h1.state is LaunchHandoffState.EXITED
        assert exited_h1.exit_code == 3
        assert launcher.handoff_membership_snapshot() == s4

        # Concurrent multi-threaded O(1) snapshot reads observe monotonic revisions.
        stop = threading.Event()
        errors: list[BaseException] = []
        reader_counts: list[int] = []

        def reader() -> None:
            local_prev = -1
            reads = 0
            try:
                while not stop.is_set():
                    snap = launcher.handoff_membership_snapshot()
                    assert type(snap) is HandoffFenceSnapshot
                    assert snap.membership_rev >= local_prev
                    assert snap.pending_count >= 0
                    local_prev = snap.membership_rev
                    reads += 1
                reader_counts.append(reads)
            except BaseException as exc:  # pragma: no cover - assertion relay
                errors.append(exc)

        readers = [threading.Thread(target=reader) for _ in range(4)]
        for thread in readers:
            thread.start()

        for idx in range(50):
            ticket = _make_ticket(tmp_path, acq_suffix=f"conc-{idx}", timeout_seconds=5.0)
            handle = launcher.initiate(ticket, capabilities=caps)
            if idx % 2 == 0:
                tracker.mark_handed_off(handle.acquisition_id)
            else:
                tracker.mark_exited(handle.acquisition_id, 0)

        stop.set()
        for thread in readers:
            thread.join(timeout=5.0)
            assert not thread.is_alive()

        assert errors == []
        assert sum(reader_counts) > 0
        final_snap = launcher.handoff_membership_snapshot()
        assert final_snap.membership_rev == s4.membership_rev + 100
        assert final_snap.pending_count == 0
    finally:
        launcher.close()


def test_zombie_reaper_and_deterministic_overdue_detection(tmp_path: Path) -> None:
    launcher = DetachedRunnerLauncher(start_reaper=True)
    tracker = launcher.handoff_tracker()
    caps = effective_capabilities(PrincipalKind.LIVE_AGENT)
    try:
        ticket = _make_ticket(
            tmp_path,
            acq_suffix="short-exit",
            argv=(sys.executable, "-c", "import sys; sys.exit(17)"),
            timeout_seconds=10.0,
        )
        handle = launcher.initiate(ticket, capabilities=caps)
        child_pid = handle.pid

        def is_reaped() -> bool:
            current = tracker.get_handle(handle.acquisition_id)
            return current is not None and current.state is LaunchHandoffState.EXITED

        assert _wait_until(is_reaped, timeout=5.0)
        final_handle = tracker.get_handle(handle.acquisition_id)
        assert final_handle is not None
        assert final_handle.exit_code == 17
        assert launcher.handoff_membership_snapshot().pending_count == 0

        # Confirm the child was actually reaped (no zombie remaining).
        with pytest.raises(ChildProcessError):
            os.waitpid(child_pid, os.WNOHANG)

        # Deterministic overdue expiry on LaunchHandoffTracker.
        manual_tracker = LaunchHandoffTracker()
        task_id = TaskId("0123456789ab")
        h_overdue = LaunchHandle(
            launch_id=LaunchId("launch-overdue-1"),
            acquisition_id=AcquisitionId("acq-overdue-1"),
            project_id=ProjectId("proj-alpha"),
            task_id=task_id,
            attempt_id=AttemptId(task_id, 1),
            pid=99999,
            started_mono=10.0,
            deadline_mono=15.0,
            state=LaunchHandoffState.PENDING,
        )
        h_fresh = LaunchHandle(
            launch_id=LaunchId("launch-fresh-1"),
            acquisition_id=AcquisitionId("acq-fresh-1"),
            project_id=ProjectId("proj-alpha"),
            task_id=task_id,
            attempt_id=AttemptId(task_id, 1),
            pid=99998,
            started_mono=12.0,
            deadline_mono=22.0,
            state=LaunchHandoffState.PENDING,
        )
        manual_tracker.register_handoff(h_overdue)
        manual_tracker.register_handoff(h_fresh)
        assert manual_tracker.snapshot() == HandoffFenceSnapshot(membership_rev=2, pending_count=2)

        assert manual_tracker.expire_overdue(14.999) == ()
        assert not h_overdue.is_overdue(14.999)
        assert h_overdue.is_overdue(15.0)

        expired = manual_tracker.expire_overdue(15.0)
        assert len(expired) == 1
        assert expired[0].acquisition_id == h_overdue.acquisition_id
        assert expired[0].state is LaunchHandoffState.TIMED_OUT
        assert manual_tracker.snapshot() == HandoffFenceSnapshot(membership_rev=3, pending_count=1)
        assert manual_tracker.pending_handles() == (h_fresh,)
    finally:
        launcher.close()


def test_popen_oserror_leaves_zero_dangling_handoff(tmp_path: Path) -> None:
    def failing_popen(argv: list[str], **kwargs: Any) -> Any:
        raise OSError(errno.ENOENT, "No such file or directory")

    launcher = DetachedRunnerLauncher(popen_factory=failing_popen, start_reaper=False)
    ticket = _make_ticket(tmp_path, acq_suffix="missing-bin")
    try:
        with pytest.raises(ExecutionError) as exc_info:
            launcher.initiate(
                ticket,
                capabilities=effective_capabilities(PrincipalKind.LIVE_AGENT),
            )
        assert exc_info.value.code == "spawn_failed"
        assert launcher.handoff_tracker().pending_handles() == ()
        assert launcher.handoff_tracker().get_handle(ticket.acquisition_id) is None
        assert launcher.handoff_membership_snapshot() == HandoffFenceSnapshot(
            membership_rev=0,
            pending_count=0,
        )
    finally:
        launcher.close()


def test_concurrent_reapers_do_not_mark_replacement_launch_exited(tmp_path: Path) -> None:
    barrier = threading.Barrier(2)
    second_reaper_release = threading.Event()
    poll_lock = threading.Lock()
    poll_calls = 0

    class _BarrierProc:
        def __init__(self, pid: int) -> None:
            self.pid = pid

        def poll(self) -> int:
            nonlocal poll_calls
            with poll_lock:
                poll_calls += 1
                is_second = poll_calls == 2
            barrier.wait(timeout=5.0)
            if is_second:
                assert second_reaper_release.wait(timeout=5.0)
            return 11

    class _LiveProc:
        def __init__(self, pid: int) -> None:
            self.pid = pid
            self.exit_code: int | None = None

        def poll(self) -> int | None:
            return self.exit_code

    proc_v1 = _BarrierProc(pid=5001)
    proc_v2 = _LiveProc(pid=5002)
    spawned = [proc_v1, proc_v2]

    def fake_popen(argv: list[str], **kwargs: Any) -> Any:
        return spawned.pop(0)

    launcher = DetachedRunnerLauncher(popen_factory=fake_popen, start_reaper=False)
    tracker = launcher.handoff_tracker()
    caps = effective_capabilities(PrincipalKind.LIVE_AGENT)
    task_id = TaskId("0123456789ab")
    acq_id = AcquisitionId("acq-reused")
    launch_v1_id = LaunchId("launch-v1")
    launch_v2_id = LaunchId("launch-v2")

    def make_ticket(launch_id: LaunchId) -> LaunchTicket:
        return LaunchTicket(
            project_id=ProjectId("proj-alpha"),
            task_id=task_id,
            attempt_id=AttemptId(task_id, 1),
            acquisition_id=acq_id,
            fencing_token=FencingToken(7),
            launch_id=launch_id,
            argv=(sys.executable, "-c", "pass"),
            working_directory=tmp_path,
        )

    try:
        launcher.initiate(make_ticket(launch_v1_id), capabilities=caps)
        reaped: list[int] = []
        reaper_errors: list[BaseException] = []
        first_done = threading.Event()

        def run_reaper() -> None:
            try:
                count = launcher.reap_now()
                reaped.append(count)
            except BaseException as exc:  # pragma: no cover - assertion relay
                reaper_errors.append(exc)
            finally:
                first_done.set()

        t1 = threading.Thread(target=run_reaper)
        t2 = threading.Thread(target=run_reaper)
        t1.start()
        t2.start()

        assert first_done.wait(timeout=5.0)
        # Replacement launch reuses the exact same acquisition_id before the blocked reaper resumes.
        launcher.initiate(make_ticket(launch_v2_id), capabilities=caps)
        second_reaper_release.set()

        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert not t1.is_alive() and not t2.is_alive()
        assert reaper_errors == []
        assert sum(reaped) == 1

        # Stale launch_v1 exit must never mark replacement launch_v2 as exited.
        current = tracker.get_handle(acq_id)
        assert current is not None
        assert current.launch_id == launch_v2_id
        assert current.state is LaunchHandoffState.PENDING
        assert current.exit_code is None
        assert launcher.handoff_membership_snapshot().pending_count == 1

        # Direct expected_launch_id guard also rejects stale updates.
        assert tracker.mark_exited(acq_id, 99, expected_launch_id=launch_v1_id) is None
        still_pending = tracker.get_handle(acq_id)
        assert still_pending is not None and still_pending.state is LaunchHandoffState.PENDING

        # Genuine exit of proc_v2 reaps cleanly.
        proc_v2.exit_code = 0
        assert launcher.reap_now() == 1
        final_handle = tracker.get_handle(acq_id)
        assert final_handle is not None
        assert final_handle.launch_id == launch_v2_id
        assert final_handle.state is LaunchHandoffState.EXITED
        assert final_handle.exit_code == 0
    finally:
        second_reaper_release.set()
        launcher.close()


def test_close_during_inflight_spawn_reaps_child_and_exits_reaper(tmp_path: Path) -> None:
    spawn_entered = threading.Event()
    allow_spawn_finish = threading.Event()
    ready_file = tmp_path / "inflight.ready"
    stop_file = tmp_path / "inflight.stop"
    child_script = (
        "import os, pathlib, sys, time;"
        f"pathlib.Path({str(ready_file)!r}).write_text(str(os.getpid()), encoding='ascii');"
        f"stop = pathlib.Path({str(stop_file)!r});"
        "\nwhile not stop.exists():\n    time.sleep(0.02)\n"
        "sys.exit(23)\n"
    )

    def gated_popen(argv: list[str], **kwargs: Any) -> subprocess.Popen[Any]:
        spawn_entered.set()
        assert allow_spawn_finish.wait(timeout=5.0)
        return subprocess.Popen(argv, **kwargs)

    launcher = DetachedRunnerLauncher(popen_factory=gated_popen, start_reaper=True)
    tracker = launcher.handoff_tracker()
    caps = effective_capabilities(PrincipalKind.LIVE_AGENT)
    ticket = _make_ticket(tmp_path, acq_suffix="inflight", argv=(sys.executable, "-c", child_script))
    reaper = launcher._reaper_thread
    assert reaper is not None and reaper.is_alive()

    spawn_result: list[LaunchHandle] = []
    spawn_errors: list[BaseException] = []
    child_pid: int | None = None

    def run_spawn() -> None:
        try:
            spawn_result.append(launcher.initiate(ticket, capabilities=caps))
        except BaseException as exc:  # pragma: no cover - assertion relay
            spawn_errors.append(exc)

    try:
        spawn_thread = threading.Thread(target=run_spawn)
        spawn_thread.start()
        assert spawn_entered.wait(timeout=5.0)

        # close() during in-flight spawn returns promptly after its bounded wait.
        close_start = time.monotonic()
        launcher.close(timeout_seconds=0.1)
        assert time.monotonic() - close_start < 1.0

        # New launches are rejected immediately once closing starts.
        with pytest.raises(ExecutionError) as exc_info:
            launcher.initiate(_make_ticket(tmp_path, acq_suffix="after-close"), capabilities=caps)
        assert exc_info.value.code == "launcher_closed"

        # Allow the already-started spawn to complete; child must stay alive and tracked.
        allow_spawn_finish.set()
        spawn_thread.join(timeout=5.0)
        assert not spawn_thread.is_alive()
        assert spawn_errors == []
        assert len(spawn_result) == 1
        child_pid = spawn_result[0].pid

        assert _wait_until(ready_file.exists, timeout=5.0)
        assert _is_alive_non_zombie(child_pid)
        assert reaper.is_alive()

        # Once the child exits on its own, the reaper collects it and exits cleanly.
        stop_file.write_text("go", encoding="ascii")
        assert _wait_until(
            lambda: (
                (h := tracker.get_handle(ticket.acquisition_id)) is not None and h.state is LaunchHandoffState.EXITED
            ),
            timeout=5.0,
        )
        final_handle = tracker.get_handle(ticket.acquisition_id)
        assert final_handle is not None and final_handle.exit_code == 23
        with pytest.raises(ChildProcessError):
            os.waitpid(child_pid, os.WNOHANG)

        reaper.join(timeout=5.0)
        assert not reaper.is_alive()
        assert launcher._reaper_thread is None
    finally:
        allow_spawn_finish.set()
        stop_file.write_text("go", encoding="ascii")
        if child_pid is not None:
            _terminate_pid_best_effort(child_pid)


def test_close_with_live_child_returns_promptly_and_reaps_on_exit(tmp_path: Path) -> None:
    ready_file = tmp_path / "live.ready"
    stop_file = tmp_path / "live.stop"
    child_script = (
        "import os, pathlib, sys, time;"
        f"pathlib.Path({str(ready_file)!r}).write_text(str(os.getpid()), encoding='ascii');"
        f"stop = pathlib.Path({str(stop_file)!r});"
        "\nwhile not stop.exists():\n    time.sleep(0.02)\n"
        "sys.exit(9)\n"
    )
    launcher = DetachedRunnerLauncher(start_reaper=True)
    tracker = launcher.handoff_tracker()
    reaper = launcher._reaper_thread
    assert reaper is not None and reaper.is_alive()
    child_pid: int | None = None
    try:
        ticket = _make_ticket(tmp_path, acq_suffix="live-close", argv=(sys.executable, "-c", child_script))
        handle = launcher.initiate(ticket, capabilities=effective_capabilities(PrincipalKind.LIVE_AGENT))
        child_pid = handle.pid
        assert _wait_until(ready_file.exists, timeout=5.0)

        # Should return immediately instead of burning the full 5.0s timeout.
        close_start = time.monotonic()
        launcher.close(timeout_seconds=5.0)
        assert time.monotonic() - close_start < 1.0
        assert _is_alive_non_zombie(child_pid)
        assert reaper.is_alive()

        stop_file.write_text("stop", encoding="ascii")
        assert _wait_until(
            lambda: (
                (h := tracker.get_handle(ticket.acquisition_id)) is not None and h.state is LaunchHandoffState.EXITED
            ),
            timeout=5.0,
        )
        final_handle = tracker.get_handle(ticket.acquisition_id)
        assert final_handle is not None and final_handle.exit_code == 9
        with pytest.raises(ChildProcessError):
            os.waitpid(child_pid, os.WNOHANG)

        reaper.join(timeout=5.0)
        assert not reaper.is_alive()
    finally:
        stop_file.write_text("stop", encoding="ascii")
        if child_pid is not None:
            _terminate_pid_best_effort(child_pid)
