"""Unit tests for Pitch 1 Delivery 1 transient stderr ActivityIndicator and progress callbacks."""

from __future__ import annotations

import argparse
import io
import time

import pytest

from qqtools.plugins.qexp.cli.activity import (
    ActivityIndicator,
    activity_enabled,
    format_agent_lifecycle_status,
    format_bulk_status,
    format_readiness_status,
    format_wait_status,
    suspend_active_activity,
)


class _TtyStringIO(io.StringIO):
    def __init__(self, *, is_tty: bool = True, encoding: str = "utf-8") -> None:
        super().__init__()
        self._is_tty = is_tty
        self._encoding = encoding

    @property
    def encoding(self) -> str:
        return self._encoding

    def isatty(self) -> bool:
        return self._is_tty


def test_activity_enabled_requires_both_ttys_human_non_quiet_and_color(monkeypatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")

    tty_out = _TtyStringIO(is_tty=True)
    tty_err = _TtyStringIO(is_tty=True)
    pipe_out = _TtyStringIO(is_tty=False)
    pipe_err = _TtyStringIO(is_tty=False)

    assert activity_enabled(stdout=tty_out, stderr=tty_err) is True
    # Redirected stdout (`qexp ps > result.txt`) must disable spinner even when stderr is a TTY.
    assert activity_enabled(stdout=pipe_out, stderr=tty_err) is False
    # Redirected stderr (`qexp ps 2> err.log`) must disable spinner.
    assert activity_enabled(stdout=tty_out, stderr=pipe_err) is False
    # JSON and quiet modes disable spinner.
    assert (
        activity_enabled(args=argparse.Namespace(format="json", quiet=False), stdout=tty_out, stderr=tty_err) is False
    )
    assert (
        activity_enabled(args=argparse.Namespace(format="human", quiet=True), stdout=tty_out, stderr=tty_err) is False
    )

    # NO_COLOR=1 and TERM=dumb disable spinner; empty NO_COLOR keeps color helper semantics.
    monkeypatch.setenv("NO_COLOR", "1")
    assert activity_enabled(stdout=tty_out, stderr=tty_err) is False
    monkeypatch.setenv("NO_COLOR", "")
    assert activity_enabled(stdout=tty_out, stderr=tty_err) is True
    monkeypatch.setenv("TERM", "dumb")
    assert activity_enabled(stdout=tty_out, stderr=tty_err) is False


def test_activity_indicator_delay_gate_cooperative_sleep_and_suspend() -> None:
    now = [10.0]
    stream = _TtyStringIO(is_tty=True)

    # Fast operation (<150ms) writes zero bytes.
    with ActivityIndicator("Fast op…", enabled=True, delay_seconds=0.15, stream=stream, clock=lambda: now[0]) as ind:
        ind.update("Still fast…")
        now[0] = 10.10
        ind.update("Done fast…")
    assert stream.getvalue() == ""

    # Slow cooperative sleep animates after delay and clears cleanly on exit.
    sleeps: list[float] = []

    def _fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    with ActivityIndicator(
        "Waiting…",
        enabled=True,
        delay_seconds=0.15,
        interval_seconds=0.1,
        stream=stream,
        ascii_mode=False,
        width=80,
        clock=lambda: now[0],
    ) as ind:
        ind.sleep(0.35, sleep_fn=_fake_sleep)
        assert "Waiting…" in stream.getvalue()
        # Suspending clears the active line before interactive prompt writes.
        with suspend_active_activity():
            assert stream.getvalue().endswith("\r\x1b[2K")
            stream.write("Confirm? [y/N] ")
            ind.update("Should not draw while suspended")
            assert stream.getvalue().endswith("Confirm? [y/N] ")
        ind.update("Resumed…", step=2, total=4)
        assert "2/4" in stream.getvalue()
    assert stream.getvalue().endswith("\r\x1b[2K")


def test_activity_indicator_background_teardown_and_exception_cleanup() -> None:
    stream = _TtyStringIO(is_tty=True)
    with pytest.raises(RuntimeError, match="boom"):
        with ActivityIndicator(
            "Scanning…",
            enabled=True,
            delay_seconds=0.0,
            interval_seconds=0.01,
            background=True,
            stream=stream,
            ascii_mode=False,
            width=80,
        ) as ind:
            ind.publish("Scanning…", step=1, total=4)
            time.sleep(0.05)
            raise RuntimeError("boom")
    # Ticker thread must have stopped and erased the line.
    assert "Scanning…" in stream.getvalue()
    assert stream.getvalue().endswith("\r\x1b[2K")


def test_activity_indicator_status_callback_suppresses_errors_and_formats_events() -> None:
    stream = _TtyStringIO(is_tty=True)
    with ActivityIndicator("Init…", enabled=True, delay_seconds=0.0, stream=stream, clock=lambda: 1.0) as ind:
        # Bad mapper must never raise into domain work.
        cb = ind.status_callback(lambda _ev: (_ for _ in ()).throw(ValueError("bad")))
        cb({"phase": "anything"})

    assert format_readiness_status({"phase": "handshake"}) == ("Starting local agent…", None, None)
    assert format_readiness_status({"phase": "readiness", "ready_count": 1, "total_count": 3}) == (
        "Reconciling projects (1/3 ready)…",
        1,
        3,
    )
    assert format_readiness_status({"phase": "readiness", "ready_count": 3, "total_count": 3}) == (
        "Waiting for agent readiness…",
        None,
        None,
    )
    assert format_readiness_status({"phase": "readiness", "ready_count": 0, "total_count": 0}) == (
        "Waiting for local agent readiness…",
        None,
        None,
    )
    assert format_agent_lifecycle_status({"phase": "stopping", "pid": 4321}) == (
        "Stopping local agent (PID 4321)…",
        None,
        None,
    )
    assert format_agent_lifecycle_status({"phase": "draining", "active_count": 2}) == (
        "Waiting for local drain (2 active)…",
        None,
        None,
    )
    assert format_wait_status({"mode": "single", "phase": "running"}, label="t-1") == (
        "Waiting for t-1 (running)…",
        None,
        None,
    )
    assert format_wait_status(
        {"mode": "multi", "settled": 2, "total": 5, "phase_counts": {"running": 2, "queued": 1}},
        label="group sweep",
    ) == ("Waiting for group sweep (2 running, 1 queued)…", 2, 5)
    assert format_bulk_status("Cancelling tasks", {"phase": "progress", "completed": 4, "total": 10}) == (
        "Cancelling tasks…",
        4,
        10,
    )
