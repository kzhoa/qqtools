"""Pure unit tests for ``qexp_v2.app.cli.{__init__,io_ux,activity,watch}`` (zero subprocess)."""

from __future__ import annotations

import argparse
import ast
import curses
import errno
import io
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.app import cli as cli_pkg
from qqtools.plugins.qexp.app.cli.activity import (
    ASCII_FRAMES,
    BRAILLE_FRAMES,
    DEFAULT_DELAY_SECONDS,
    ERASE_LINE_SEQ,
    ActivityIndicator,
    activity_enabled,
)
from qqtools.plugins.qexp.app.cli.io_ux import (
    ask_yes_no,
    format_human_error,
    format_json_error,
    is_interactive_tty,
    map_exception_to_exit_code,
    pick_ambiguous_target,
)
from qqtools.plugins.qexp.app.cli.watch import (
    ANSI_CLEAR_TO_END,
    ANSI_HIDE_CURSOR,
    ANSI_RESTORE_CURSOR,
    AnsiCanvas,
    WatchFrame,
    WatchLoop,
    can_use_ansi_canvas,
    canonical_payload_signature,
)
from qqtools.plugins.qexp.app.commands.models import (
    AmbiguousTargetError,
    CommandError,
    OperationalError,
    RemediationStep,
    TargetCandidate,
    TimeoutCommandError,
    UsageError,
)
from qqtools.plugins.qexp.kernel.errors import FailClosedError, QexpError, ReasonRef
from qqtools.plugins.qexp.kernel.ids import TaskId

_CLI_DIR = Path(__file__).parents[4] / "src" / "qqtools" / "plugins" / "qexp" / "app" / "cli"
_OWNED_MODULES = ("__init__.py", "io_ux.py", "activity.py", "watch.py")


class _FakeTTY(io.StringIO):
    """Minimal StringIO subclass simulating an interactive TTY stream."""

    def __init__(self, initial: str = "", *, tty: bool = True, encoding: str = "utf-8", fd: int = 1) -> None:
        super().__init__(initial)
        self._tty = tty
        self._encoding = encoding
        self._fd = fd

    @property
    def encoding(self) -> str:
        return self._encoding

    def isatty(self) -> bool:
        return self._tty

    def fileno(self) -> int:
        return self._fd


class _SpyActivity:
    def __init__(self) -> None:
        self.events: list[str] = []

    @contextmanager
    def suspend(self) -> Iterator[None]:
        self.events.append("enter_suspend")
        try:
            yield
        finally:
            self.events.append("exit_suspend")


class _BrokenWriteTTY(_FakeTTY):
    def __init__(self, *, fail_on_call: int, exc: BaseException) -> None:
        super().__init__(tty=True)
        self._fail_on_call = fail_on_call
        self._exc = exc
        self._calls = 0

    def write(self, s: str) -> int:
        self._calls += 1
        if self._calls == self._fail_on_call:
            raise self._exc
        return super().write(s)


class _ClosedTTY:
    def isatty(self) -> bool:
        raise ValueError("I/O operation on closed file")


# ---------------------------------------------------------------------------
# PEP 562 lazy init & static hygiene
# ---------------------------------------------------------------------------


def test_cli_init_is_pep562_lazy_and_static() -> None:
    init_path = _CLI_DIR / "__init__.py"
    tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))

    # Zero top-level imports (other than __future__) and zero importlib usage.
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            pytest.fail(f"Unexpected top-level import in app/cli/__init__.py: {ast.dump(stmt)}")
        if isinstance(stmt, ast.ImportFrom) and stmt.module != "__future__":
            pytest.fail(f"Unexpected top-level from-import in app/cli/__init__.py: {ast.dump(stmt)}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all("importlib" not in alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert "importlib" not in node.module

    assert "ActivityIndicator" in cli_pkg.__all__
    assert "AnsiCanvas" in cli_pkg.__all__
    assert "WatchLoop" in cli_pkg.__all__
    assert "format_human_error" in cli_pkg.__all__
    assert "ask_yes_no" in cli_pkg.__all__
    assert "pick_ambiguous_target" in cli_pkg.__all__
    assert "map_exception_to_exit_code" in cli_pkg.__all__
    assert cli_pkg.ActivityIndicator is ActivityIndicator
    assert cli_pkg.AnsiCanvas is AnsiCanvas
    assert cli_pkg.WatchLoop is WatchLoop
    assert cli_pkg.format_human_error is format_human_error
    assert cli_pkg.ask_yes_no is ask_yes_no
    assert cli_pkg.pick_ambiguous_target is pick_ambiguous_target
    assert cli_pkg.map_exception_to_exit_code is map_exception_to_exit_code
    assert "WatchLoop" in dir(cli_pkg)
    with pytest.raises(AttributeError):
        _ = cli_pkg.nonexistent_symbol_xyz


def test_owned_cli_files_hygiene() -> None:
    for filename in _OWNED_MODULES:
        path = _CLI_DIR / filename
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        assert "qqtools.plugins.qexp" not in source
        assert "qqtools.plugins.qexp." not in source
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".", 1)[0] not in {"rich", "json", "fcntl", "asyncio", "importlib"}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                assert node.module.split(".", 1)[0] not in {"rich", "json", "fcntl", "asyncio", "importlib"}
            elif isinstance(node, ast.Attribute):
                assert node.attr != "resolve"


# ---------------------------------------------------------------------------
# io_ux: errors, exit codes, prompts
# ---------------------------------------------------------------------------


def test_format_human_error_three_line_contract_and_details() -> None:
    err = OperationalError(
        "Failed to submit\ntask\x1b[31m",
        code="submit_failed",
        reason=ReasonRef("project", "not_ready"),
        remediation=(RemediationStep(label="Inspect", command="qexp doctor"),),
        details={"cause": "lock held by another process", "attempt": 2},
    )
    plain = format_human_error(err)
    lines = plain.splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("Error: Failed to submit task")
    assert "\x1b[" not in lines[0]
    assert lines[1] == "Cause: lock held by another process"
    assert lines[2] == "Next: qexp doctor"

    colored = format_human_error(err, color=True)
    clines = colored.splitlines()
    assert len(clines) == 3
    assert clines[0].startswith("\x1b[31mError:\x1b[0m ")
    assert clines[2].startswith("\x1b[2mNext:\x1b[0m qexp doctor")

    detailed = format_human_error(err, details=True)
    dlines = detailed.splitlines()
    assert "Code: submit_failed" in dlines
    assert "Reason: project:not_ready" in dlines
    assert any(line.startswith("Details: ") and '"attempt":2' in line for line in dlines)


def test_format_human_error_variants_and_json_error() -> None:
    usage = UsageError("Bad flag")
    assert format_human_error(usage).splitlines() == [
        "Error: Bad flag",
        "Next: Re-run with --help to check valid arguments.",
    ]

    fc = FailClosedError("unverified", "Coverage unverified", reason=ReasonRef("proj", "dirty"))
    fc_json = format_json_error(fc)
    assert fc_json["ok"] is False
    assert fc_json["error"]["code"] == "unverified"
    assert fc_json["error"]["exit_code"] == 1
    assert fc_json["error"]["reason"] == {"namespace": "proj", "code": "dirty"}
    assert "Code: unverified" in format_human_error(fc, details=True)

    timeout_json = format_json_error(TimeoutError("deadline exceeded"))
    assert timeout_json["error"]["code"] == "command_timeout"
    assert timeout_json["error"]["exit_code"] == 124

    cmd_err = CommandError("boom", code="custom_boom", exit_code=7, details={"cause": "bad state"})
    cmd_json = format_json_error(cmd_err)
    assert cmd_json["ok"] is False
    assert cmd_json["error"]["code"] == "custom_boom"
    assert cmd_json["error"]["exit_code"] == 7
    assert cmd_json["error"]["cause"] == "bad state"


def test_map_exception_to_exit_code() -> None:
    assert map_exception_to_exit_code(KeyboardInterrupt()) == 130
    assert map_exception_to_exit_code(SystemExit(0)) == 0
    assert map_exception_to_exit_code(SystemExit(None)) == 0
    assert map_exception_to_exit_code(SystemExit(True)) == 1
    assert map_exception_to_exit_code(SystemExit(5)) == 5
    assert map_exception_to_exit_code(SystemExit("err")) == 1
    assert map_exception_to_exit_code(argparse.ArgumentError(None, "bad arg")) == 2
    assert map_exception_to_exit_code(UsageError("bad")) == 2
    candidates = (
        TargetCandidate(task_id=TaskId.from_entropy(b"\x01" * 8)),
        TargetCandidate(task_id=TaskId.from_entropy(b"\x02" * 8)),
    )
    assert map_exception_to_exit_code(AmbiguousTargetError("task", candidates)) == 2
    assert map_exception_to_exit_code(TimeoutCommandError("slow")) == 124
    assert map_exception_to_exit_code(TimeoutError("slow")) == 124
    assert map_exception_to_exit_code(OperationalError("fail")) == 1
    assert map_exception_to_exit_code(FailClosedError("fc", "closed")) == 1
    assert map_exception_to_exit_code(QexpError("qe", "err")) == 1
    assert map_exception_to_exit_code(CommandError("custom", exit_code=9)) == 9
    assert map_exception_to_exit_code(RuntimeError("boom")) == 1


def test_is_interactive_tty() -> None:
    assert is_interactive_tty(_FakeTTY(tty=True), _FakeTTY(tty=True)) is True
    assert is_interactive_tty(_FakeTTY(tty=False), _FakeTTY(tty=True)) is False
    assert is_interactive_tty(_FakeTTY(tty=True), _FakeTTY(tty=False)) is False
    assert is_interactive_tty(_ClosedTTY(), _FakeTTY(tty=True)) is False  # type: ignore[arg-type]


def test_ask_yes_no_paths_and_activity_suspend() -> None:
    assert ask_yes_no("Proceed?", yes=True, no_input=True) is True

    with pytest.raises(UsageError) as exc_info:
        ask_yes_no("Proceed?", no_input=True, stdin=_FakeTTY("y\n", tty=True), stderr=_FakeTTY(tty=True))
    assert exc_info.value.code == "confirmation_required"
    assert exc_info.value.exit_code == 2

    with pytest.raises(UsageError) as exc_non_tty:
        ask_yes_no("Proceed?", stdin=_FakeTTY("y\n", tty=False), stderr=_FakeTTY(tty=True))
    assert exc_non_tty.value.code == "confirmation_required"

    spy = _SpyActivity()
    err = _FakeTTY(tty=True)
    assert ask_yes_no("Proceed?", stdin=_FakeTTY("yes\n", tty=True), stderr=err, activity=spy) is True  # type: ignore[arg-type]
    assert spy.events == ["enter_suspend", "exit_suspend"]
    assert "[y/N]" in err.getvalue()

    assert ask_yes_no("Proceed?", default=True, stdin=_FakeTTY("\n", tty=True), stderr=_FakeTTY(tty=True)) is True
    assert ask_yes_no("Proceed?", default=False, stdin=_FakeTTY("\n", tty=True), stderr=_FakeTTY(tty=True)) is False
    assert ask_yes_no("Proceed?", stdin=_FakeTTY("n\n", tty=True), stderr=_FakeTTY(tty=True)) is False

    with pytest.raises(UsageError) as exc_eof:
        ask_yes_no("Proceed?", stdin=_FakeTTY("", tty=True), stderr=_FakeTTY(tty=True))
    assert exc_eof.value.code == "confirmation_eof"

    with pytest.raises(UsageError) as exc_bad:
        ask_yes_no("Proceed?", stdin=_FakeTTY("maybe\n", tty=True), stderr=_FakeTTY(tty=True))
    assert exc_bad.value.code == "invalid_confirmation"


def test_pick_ambiguous_target() -> None:
    tid1 = TaskId.from_entropy(b"\x0a" * 8)
    tid2 = TaskId.from_entropy(b"\x0b" * 8)
    c1 = TargetCandidate(task_id=tid1, name="alpha", phase="running")
    c2 = TargetCandidate(task_id=tid2, name="alpha-2", phase="queued", group_name="sweep")
    err = AmbiguousTargetError("task-alpha", (c1, c2))

    with pytest.raises(AmbiguousTargetError) as exc_no_input:
        pick_ambiguous_target(err, no_input=True, stdin=_FakeTTY("1\n", tty=True), stderr=_FakeTTY(tty=True))
    assert exc_no_input.value.candidates == (c1, c2)
    human_no_input = format_human_error(exc_no_input.value)
    lines = human_no_input.splitlines()
    assert len(lines) == 3
    assert tid1.value not in lines[0] and tid2.value not in lines[0]
    assert lines[1].startswith("Cause: ") and tid1.value in lines[1] and tid2.value in lines[1]
    assert lines[2].startswith("Next: ") and tid1.value not in lines[2] and tid2.value not in lines[2]
    assert human_no_input.count(tid1.value) == 1
    assert human_no_input.count(tid2.value) == 1
    assert "TaskId(" not in human_no_input

    with pytest.raises(AmbiguousTargetError) as exc_non_tty:
        pick_ambiguous_target(err, stdin=_FakeTTY("1\n", tty=False), stderr=_FakeTTY(tty=True))
    assert exc_non_tty.value.candidates == (c1, c2)

    spy = _SpyActivity()
    stderr = _FakeTTY(tty=True)
    picked = pick_ambiguous_target(err, stdin=_FakeTTY("2\n", tty=True), stderr=stderr, activity=spy)  # type: ignore[arg-type]
    assert picked == tid2.value
    assert spy.events == ["enter_suspend", "exit_suspend"]
    assert tid1.value in stderr.getvalue()
    assert tid2.value in stderr.getvalue()

    with pytest.raises(UsageError) as exc_oob:
        pick_ambiguous_target(err, stdin=_FakeTTY("3\n", tty=True), stderr=_FakeTTY(tty=True))
    assert exc_oob.value.code == "invalid_selection"

    with pytest.raises(UsageError) as exc_eof:
        pick_ambiguous_target(err, stdin=_FakeTTY("", tty=True), stderr=_FakeTTY(tty=True))
    assert exc_eof.value.code == "selection_eof"


# ---------------------------------------------------------------------------
# ActivityIndicator
# ---------------------------------------------------------------------------


def test_activity_enabled_gates() -> None:
    tty_out = _FakeTTY(tty=True)
    tty_err = _FakeTTY(tty=True)
    plain_out = _FakeTTY(tty=False)

    assert activity_enabled(stdout=tty_out, stderr=tty_err, env={}) is True
    assert activity_enabled(stdout=tty_out, stderr=tty_err, env={"NO_COLOR": "1"}) is False
    assert activity_enabled(stdout=tty_out, stderr=tty_err, env={"TERM": "dumb"}) is False
    assert activity_enabled(output_format="json", stdout=tty_out, stderr=tty_err, env={}) is False
    assert activity_enabled(quiet=True, stdout=tty_out, stderr=tty_err, env={}) is False
    assert activity_enabled(stdout=plain_out, stderr=tty_err, env={}) is False
    assert activity_enabled(stdout=tty_out, stderr=plain_out, env={}) is False


def test_activity_indicator_delay_gate_suspend_and_erase() -> None:
    now = [10.0]
    err = _FakeTTY(tty=True, encoding="utf-8")
    out = _FakeTTY(tty=True)

    ind = ActivityIndicator(
        "Working…",
        delay_seconds=DEFAULT_DELAY_SECONDS,
        stdout=out,
        stderr=err,
        env={},
        background=False,
        clock=lambda: now[0],
    )
    with ind:
        now[0] = 10.10
        assert ind.tick() is False
        assert err.getvalue() == ""

        now[0] = 10.15
        assert ind.tick() is True
        first = err.getvalue()
        assert first.startswith(ERASE_LINE_SEQ)
        assert BRAILLE_FRAMES[0] in first
        assert "Working…" in first

        with ind.suspend():
            assert err.getvalue().endswith(ERASE_LINE_SEQ)
            assert ind.visible is False
            now[0] = 10.30
            assert ind.tick() is False

        assert ind.tick() is True
        assert BRAILLE_FRAMES[1] in err.getvalue()

    assert err.getvalue().endswith(ERASE_LINE_SEQ)
    assert ind.visible is False


def test_activity_indicator_fast_command_emits_nothing_and_ascii_frames() -> None:
    now = [0.0]
    err_fast = _FakeTTY(tty=True)
    with ActivityIndicator(
        "Fast", stdout=_FakeTTY(tty=True), stderr=err_fast, env={}, background=False, clock=lambda: now[0]
    ):
        now[0] = 0.05
    assert err_fast.getvalue() == ""

    err_ascii = _FakeTTY(tty=True, encoding="ascii")
    ind_ascii = ActivityIndicator(
        "Wait",
        stdout=_FakeTTY(tty=True),
        stderr=err_ascii,
        env={},
        background=False,
        clock=lambda: now[0],
    )
    with ind_ascii:
        now[0] = 0.25
        assert ind_ascii.tick() is True
    assert ASCII_FRAMES[0] in err_ascii.getvalue()
    assert err_ascii.getvalue().endswith(ERASE_LINE_SEQ)


# ---------------------------------------------------------------------------
# watch: can_use_ansi_canvas, AnsiCanvas, WatchLoop
# ---------------------------------------------------------------------------


def test_can_use_ansi_canvas(monkeypatch: pytest.MonkeyPatch) -> None:
    assert can_use_ansi_canvas(_FakeTTY(tty=False), env={"TERM": "xterm-256color"}) is False
    assert can_use_ansi_canvas(_FakeTTY(tty=True), env={"TERM": "dumb"}) is False
    assert can_use_ansi_canvas(_FakeTTY(tty=True), env={}) is False

    monkeypatch.setattr(curses, "setupterm", lambda *, term, fd: None)
    monkeypatch.setattr(curses, "tigetstr", lambda cap: b"\x1b[A" if cap == "cuu1" else b"\x1b[K")
    assert can_use_ansi_canvas(_FakeTTY(tty=True), env={"TERM": "xterm-256color"}) is True

    monkeypatch.setattr(curses, "tigetstr", lambda cap: b"" if cap == "cuu1" else b"\x1b[K")
    assert can_use_ansi_canvas(_FakeTTY(tty=True), env={"TERM": "xterm-256color"}) is False

    def _raise_curses(*, term: str, fd: int) -> None:
        raise curses.error("no term")

    monkeypatch.setattr(curses, "setupterm", _raise_curses)
    assert can_use_ansi_canvas(_FakeTTY(tty=True), env={"TERM": "xterm-256color"}) is False


def test_activity_indicator_background_thread_and_delay_deadline() -> None:
    # Deterministic deadline check: first sleep targets delay_seconds directly (0.15s), then 0.12s.
    now = [100.0]
    sleeps: list[float] = []
    err = _FakeTTY(tty=True)
    ind_ref: list[ActivityIndicator] = []

    def fake_sleep(dt: float) -> None:
        sleeps.append(round(dt, 4))
        now[0] += dt
        if len(sleeps) >= 2:
            ind_ref[0]._stop_event.set()

    ind = ActivityIndicator(
        "Loading",
        delay_seconds=0.15,
        interval_seconds=0.12,
        stdout=_FakeTTY(tty=True),
        stderr=err,
        env={},
        background=True,
        clock=lambda: now[0],
        sleep=fake_sleep,
    )
    ind_ref.append(ind)
    with ind:
        assert ind._thread is not None
        ind._thread.join(timeout=1.0)
    assert sleeps[0] == 0.15
    assert sleeps[1] == 0.12
    assert BRAILLE_FRAMES[0] in err.getvalue()
    assert err.getvalue().endswith(ERASE_LINE_SEQ)

    # Real background thread start/stop race safety under concurrent invocations.
    for _ in range(10):
        live = ActivityIndicator(
            "Race",
            delay_seconds=0.01,
            interval_seconds=0.01,
            stdout=_FakeTTY(tty=True),
            stderr=_FakeTTY(tty=True),
            env={},
            background=True,
        )
        t_start = threading.Thread(target=live.start)
        t_stop = threading.Thread(target=live.stop)
        t_start.start()
        t_stop.start()
        t_start.join(timeout=1.0)
        t_stop.join(timeout=1.0)
        assert live._thread is None


def test_ansi_canvas_redraw_sanitize_and_cursor_restore() -> None:
    out = _FakeTTY(tty=True)
    with AnsiCanvas(out, color=True, ascii_mode=True, width=80, height=20) as canvas:
        canvas.render("line1\x1b[31mfailed\x1b[0m\x1b]0;evil\x07\nline2", spinner=True, spinner_label="watching…")
        canvas.render("lineA\nlineB", spinner=True, spinner_label="watching…")

    rendered = out.getvalue()
    assert rendered.startswith(ANSI_HIDE_CURSOR)
    assert "\x1b[2A" in rendered
    assert ANSI_CLEAR_TO_END in rendered
    assert "line1failed\nline2" in rendered
    assert "[31m" not in rendered
    assert "evil" not in rendered
    assert "failed[0m" not in rendered
    assert "\x1b[32m|\x1b[0m watching..." in rendered
    assert "\x1b[32m/\x1b[0m watching..." in rendered
    assert rendered.endswith(ANSI_RESTORE_CURSOR)

    # color=False omits spinner footer completely; narrow width clips footer without wrapping.
    out_nocolor = _FakeTTY(tty=True)
    with AnsiCanvas(out_nocolor, color=False, ascii_mode=False, width=80, height=20) as c_nc:
        c_nc.render("body", spinner=True)
    assert "watching" not in out_nocolor.getvalue()
    assert not any(g in out_nocolor.getvalue() for g in BRAILLE_FRAMES)

    out_narrow = _FakeTTY(tty=True)
    with AnsiCanvas(out_narrow, color=True, ascii_mode=True, width=8, height=5) as c_nw:
        c_nw.render("hi", spinner=True, spinner_label="very-long-watching-label")
        assert c_nw._rows_drawn == 2
        footer_line = out_narrow.getvalue().splitlines()[-1].replace("\x1b[32m", "").replace("\x1b[0m", "")
        assert len(footer_line) <= 7


def test_watch_loop_ansi_stale_banner_and_cursor_restore() -> None:
    out = _FakeTTY(tty=True)
    err = _FakeTTY(tty=True)
    calls = 0

    def fetch() -> WatchFrame:
        nonlocal calls
        calls += 1
        if calls == 1:
            return WatchFrame(payload={"phase": "running", "step": 1}, rendered_human="task-1 running")
        if calls == 2:
            raise OSError(errno.EAGAIN, "snapshot temporarily unreadable")
        return WatchFrame(payload={"phase": "succeeded", "step": 2}, rendered_human="task-1 succeeded", terminal=True)

    loop = WatchLoop(
        fetch,
        stdout=out,
        stderr=err,
        interval_seconds=0.0,
        use_ansi=True,
        color=True,
        sleep=lambda _dt: None,
    )
    assert loop.mode == "ansi"
    assert loop.run() == 0
    text = out.getvalue()
    assert ANSI_HIDE_CURSOR in text
    assert "Stale view: [Errno 11] snapshot temporarily unreadable" in text
    assert "task-1 running" in text
    assert "task-1 succeeded" in text
    assert text.endswith(ANSI_RESTORE_CURSOR)
    assert err.getvalue() == ""

    # Permanent errors propagate instead of retrying forever (while restoring cursor).
    out_perm = _FakeTTY(tty=True)
    perm_calls = 0

    def fetch_perm() -> WatchFrame:
        nonlocal perm_calls
        perm_calls += 1
        if perm_calls == 1:
            return WatchFrame(payload={"ok": True}, rendered_human="first frame")
        raise FailClosedError("corrupt_index", "index corrupt", retryable=False)

    with pytest.raises(FailClosedError):
        WatchLoop(fetch_perm, stdout=out_perm, use_ansi=True, interval_seconds=0.0, sleep=lambda _dt: None).run()
    assert perm_calls == 2
    assert out_perm.getvalue().endswith(ANSI_RESTORE_CURSOR)

    # PermissionError (non-transient OSError) propagates immediately while restoring cursor.
    out_perm_err = _FakeTTY(tty=True)
    perm_os_calls = 0

    def fetch_perm_err() -> WatchFrame:
        nonlocal perm_os_calls
        perm_os_calls += 1
        if perm_os_calls == 1:
            return WatchFrame(payload={"ok": True}, rendered_human="first frame")
        raise PermissionError(errno.EACCES, "permission denied")

    with pytest.raises(PermissionError):
        WatchLoop(
            fetch_perm_err, stdout=out_perm_err, use_ansi=True, interval_seconds=0.0, sleep=lambda _dt: None
        ).run()
    assert perm_os_calls == 2
    assert out_perm_err.getvalue().endswith(ANSI_RESTORE_CURSOR)

    # NO_COLOR disables color & spinner even if caller explicitly passes color=True.
    out_nc = _FakeTTY(tty=True)
    loop_nc = WatchLoop(
        lambda: WatchFrame(payload={"ok": True}, rendered_human="plain frame", terminal=True),
        stdout=out_nc,
        env={"NO_COLOR": "1"},
        use_ansi=True,
        color=True,
        sleep=lambda _dt: None,
    )
    assert loop_nc._color is False
    assert loop_nc._spinner_enabled is False
    assert loop_nc.run() == 0
    assert not any(g in out_nc.getvalue() for g in BRAILLE_FRAMES)


def test_watch_loop_ansi_degrades_to_append_on_non_epipe_write_error() -> None:
    # Call 1 writes ANSI frame (fails with EIO); subsequent calls succeed (cursor restore + notice + append).
    out = _BrokenWriteTTY(fail_on_call=1, exc=OSError(errno.EIO, "terminal I/O error"))
    err = _FakeTTY(tty=True)
    loop = WatchLoop(
        lambda: WatchFrame(payload={"phase": "running"}, rendered_human="task-1 running", terminal=True),
        stdout=out,
        stderr=err,
        use_ansi=True,
        sleep=lambda _dt: None,
        now_utc=lambda: datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc),
    )
    assert loop.run() == 0
    assert loop.mode == "append"
    assert "switching to append mode" in err.getvalue()
    output = out.getvalue()
    assert "[2026-12-22 12:00:00 UTC]" in output
    assert "task-1 running" in output
    # First render threw before setting _started, so test call=2 failure for cursor restore guarantee:

    out2 = _BrokenWriteTTY(fail_on_call=2, exc=OSError(errno.EIO, "mid-run error"))
    err2 = _FakeTTY(tty=True)
    idx = 0

    def fetch2() -> WatchFrame:
        nonlocal idx
        idx += 1
        return WatchFrame(payload={"step": idx}, rendered_human=f"step-{idx}", terminal=idx >= 2)

    loop2 = WatchLoop(
        fetch2,
        stdout=out2,
        stderr=err2,
        interval_seconds=0.0,
        use_ansi=True,
        color=False,
        sleep=lambda _dt: None,
        now_utc=lambda: datetime(2026, 12, 22, 12, 0, 1, tzinfo=timezone.utc),
    )
    assert loop2.run() == 0
    assert loop2.mode == "append"
    assert ANSI_RESTORE_CURSOR in out2.getvalue()
    assert "switching to append mode" in err2.getvalue()
    assert "[2026-12-22 12:00:01 UTC]" in out2.getvalue()


def test_watch_loop_append_dedups_canonical_payload_and_zero_ansi() -> None:
    frames = [
        WatchFrame(payload={"b": 2, "a": 1}, rendered_human="frame-1"),
        WatchFrame(payload={"a": 1, "b": 2}, rendered_human="frame-1-dup"),
        WatchFrame(payload={"a": 1, "b": 3}, rendered_human="frame-2", terminal=True),
    ]
    assert canonical_payload_signature(frames[0].payload) == canonical_payload_signature(frames[1].payload)
    assert canonical_payload_signature(frames[0].payload) != canonical_payload_signature(frames[2].payload)

    it = iter(frames)
    out = _FakeTTY(tty=False)
    err = _FakeTTY(tty=False)
    loop = WatchLoop(
        lambda: next(it),
        stdout=out,
        stderr=err,
        interval_seconds=0.0,
        env={"TERM": "dumb"},
        sleep=lambda _dt: None,
        now_utc=lambda: datetime(2026, 12, 22, 12, 34, 56, tzinfo=timezone.utc),
    )
    assert loop.mode == "append"
    assert loop.run() == 0
    text = out.getvalue()
    assert "\x1b[" not in text
    assert text.count("[2026-12-22 12:34:56 UTC]") == 2
    assert "frame-1" in text
    assert "frame-1-dup" not in text
    assert "frame-2" in text
    assert not any(glyph in text for glyph in BRAILLE_FRAMES)


def test_watch_loop_handles_interrupt_epipe_stop_event_and_max_iterations() -> None:
    # KeyboardInterrupt restores cursor and returns 130.
    out_int = _FakeTTY(tty=True)
    calls = 0

    def fetch_interrupt() -> WatchFrame:
        nonlocal calls
        calls += 1
        if calls == 1:
            return WatchFrame(payload={"s": 1}, rendered_human="ok")
        raise KeyboardInterrupt

    rc_int = WatchLoop(fetch_interrupt, stdout=out_int, use_ansi=True, interval_seconds=0.0, sleep=lambda _: None).run()
    assert rc_int == 130
    assert out_int.getvalue().endswith(ANSI_RESTORE_CURSOR)

    # BrokenPipeError exits 0 cleanly.
    out_pipe = _BrokenWriteTTY(fail_on_call=1, exc=BrokenPipeError("broken pipe"))
    rc_pipe = WatchLoop(
        lambda: WatchFrame(payload={"s": 1}, rendered_human="ok"),
        stdout=out_pipe,
        use_ansi=True,
        interval_seconds=0.0,
    ).run()
    assert rc_pipe == 0

    # max_iterations stops cleanly and restores cursor.
    out_max = _FakeTTY(tty=True)
    count = 0

    def fetch_count() -> WatchFrame:
        nonlocal count
        count += 1
        return WatchFrame(payload={"n": count}, rendered_human=f"iter-{count}")

    rc_max = WatchLoop(
        fetch_count,
        stdout=out_max,
        use_ansi=True,
        interval_seconds=0.0,
        max_iterations=2,
        sleep=lambda _: None,
    ).run()
    assert rc_max == 0
    assert count == 2
    assert out_max.getvalue().endswith(ANSI_RESTORE_CURSOR)

    # append mode preserves complete frames without height clipping or line wrapping.
    long_body = "\n".join(f"row-{i:02d}-" + ("x" * 100) for i in range(40))
    out_full = _FakeTTY(tty=False)
    WatchLoop(
        lambda: WatchFrame(payload={"big": True}, rendered_human=long_body, terminal=True),
        stdout=out_full,
        env={"TERM": "dumb"},
        width=40,
        height=10,
    ).run()
    assert "omitted" not in out_full.getvalue()
    assert "row-39-" + ("x" * 100) in out_full.getvalue()

    # stop_event interrupts an active append-mode wait promptly.
    ev_live = threading.Event()
    entered = threading.Event()
    out_ev = _FakeTTY(tty=False)

    def fetch_wait() -> WatchFrame:
        entered.set()
        return WatchFrame(payload={"n": 1}, rendered_human="waiting")

    worker_rc: list[int] = []
    t = threading.Thread(
        target=lambda: worker_rc.append(
            WatchLoop(
                fetch_wait,
                stdout=out_ev,
                env={"TERM": "dumb"},
                interval_seconds=10.0,
                stop_event=ev_live,
            ).run()
        )
    )
    t.start()
    assert entered.wait(timeout=1.0)
    ev_live.set()
    t.join(timeout=1.0)
    assert not t.is_alive()
    assert worker_rc == [0]

    # stop_event already set performs zero iterations.
    ev = threading.Event()
    ev.set()
    fetched: list[Any] = []
    rc_stop = WatchLoop(
        lambda: fetched.append(1) or WatchFrame(payload={}, rendered_human="x"),
        stdout=_FakeTTY(tty=False),
        stop_event=ev,
    ).run()
    assert rc_stop == 0
    assert fetched == []


def test_detect_terminal_width_handles_invalid_columns_env() -> None:
    from qqtools.plugins.qexp.app.cli.dispatch import _detect_terminal_width

    assert _detect_terminal_width({"COLUMNS": "104"}) == 104
    assert _detect_terminal_width({"COLUMNS": "20"}) == 40
    # Superscript digits and >4300-digit strings pass str.isdigit() in Python and must fall back safely.
    for bad in ("²", "9" * 5000, "", "-10", "abc", "1234567"):
        width = _detect_terminal_width({"COLUMNS": bad})
        assert isinstance(width, int) and width >= 40


def test_probe_local_agent_context_handles_transitional_and_stale_active_states(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    from qqtools.plugins.qexp.app.cli import dispatch
    from qqtools.plugins.qexp.machine import identity as identity_mod
    from qqtools.plugins.qexp.machine import lifecycle as lifecycle_mod
    from qqtools.plugins.qexp.storage import os_env

    ctx = dispatch.CliRuntimeContext(
        cwd=tmp_path,
        env={},
        runtime_root=tmp_path / "rt",
        expected_machine=None,
        project_arg=None,
        output_format="human",
        details=False,
        quiet=False,
        yes=False,
        no_input=True,
        color=False,
        unicode=True,
        terminal_width=80,
        is_tty=False,
        stdin=io.StringIO(""),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )

    class _FakeCfg:
        machine_name = SimpleNamespace(value="gpu-01")

    monkeypatch.setattr(dispatch, "resolve_machine_paths", lambda _ctx: SimpleNamespace(root=tmp_path / "rt"))
    monkeypatch.setattr(dispatch.MachineConfigStore, "load_readonly", lambda self: _FakeCfg())
    monkeypatch.setattr(
        identity_mod.MachineIdentity,
        "load_readonly",
        lambda self: SimpleNamespace(host_id=SimpleNamespace(value="host-1")),
    )

    # STARTING and EXITING must return None (in transition, NOT falsely stopped).
    for state in ("STARTING", "EXITING"):
        monkeypatch.setattr(
            lifecycle_mod.AgentLifecycleStore,
            "read_lifecycle_readonly",
            lambda self, st=state: SimpleNamespace(state=st, owner=None),
        )
        assert dispatch._probe_local_agent_context(ctx) == (None, "gpu-01")

    # ACTIVE with a dead process must return False; alive -> True; unknown -> None.
    fake_owner = SimpleNamespace(pid=99999, start_ticks=12345, boot_id=SimpleNamespace(value="boot-1"))
    monkeypatch.setattr(
        lifecycle_mod.AgentLifecycleStore,
        "read_lifecycle_readonly",
        lambda self: SimpleNamespace(state="ACTIVE", owner=fake_owner),
    )
    for proc_state, expected in (("alive", True), ("dead", False), ("unknown", None)):
        monkeypatch.setattr(
            os_env,
            "observe_exact_process",
            lambda *a, ps=proc_state, **kw: SimpleNamespace(state=ps),
        )
        assert dispatch._probe_local_agent_context(ctx) == (expected, "gpu-01")


def test_shared_terminal_probes_and_runtime_root_fast_path_parity(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.app.cli import dispatch
    from qqtools.plugins.qexp.app.cli.io_ux import stream_is_tty, stream_prefers_unicode
    from qqtools.plugins.qexp.app.cli.parser import build_fast_parser, build_parser
    from qqtools.plugins.qexp.entry import cli as entry_cli
    from qqtools.plugins.qexp.machine.paths import MachinePaths

    # Pure TTY & Unicode probes shared by dispatch, activity, and watch.
    assert stream_is_tty(None) is False
    assert stream_is_tty(_ClosedTTY()) is False  # type: ignore[arg-type]
    assert stream_is_tty(_FakeTTY(tty=False)) is False
    assert stream_is_tty(_FakeTTY(tty=True)) is True
    assert stream_prefers_unicode(_FakeTTY(encoding="utf-8"), env={"LANG": "C"}) is True
    assert stream_prefers_unicode(_FakeTTY(encoding="ascii"), env={"LANG": "en_US.UTF-8"}) is False
    assert stream_prefers_unicode(io.StringIO(), env={"LC_ALL": "C"}) is False
    assert stream_prefers_unicode(io.StringIO(), env={"LC_CTYPE": "en_US.UTF-8"}) is True
    assert stream_prefers_unicode(io.StringIO(), env={"LANG": "POSIX"}) is False
    assert stream_prefers_unicode(io.StringIO(), env={}) is True

    # --runtime-root help text accurately documents alias semantics.
    for parser in (build_parser(), build_fast_parser()):
        action = next(a for a in parser._actions if "--runtime-root" in a.option_strings)
        assert action.help == "Alias for --machine-runtime-root."

    # Runtime-root precedence parity across entry/cli.py, app/cli/dispatch.py, and machine/paths.py.
    home_dir = tmp_path / "home"
    home_dir.mkdir()
    cwd_dir = tmp_path / "work"
    cwd_dir.mkdir()
    env_rt = tmp_path / "env-rt"
    alias_rt = tmp_path / "alias-rt"
    canon_rt = tmp_path / "canon-rt"

    cases = [
        (
            ["--machine-runtime-root", str(canon_rt), "use", "--show"],
            {"HOME": str(home_dir), "QEXP_MACHINE_RUNTIME_ROOT": str(env_rt)},
            canon_rt,
        ),
        (
            ["--machine-runtime-root", str(canon_rt), "--runtime-root", str(canon_rt), "use", "--show"],
            {"HOME": str(home_dir), "QEXP_MACHINE_RUNTIME_ROOT": str(env_rt)},
            canon_rt,
        ),
        (
            ["--runtime-root", str(alias_rt), "use", "--show"],
            {"HOME": str(home_dir), "QEXP_MACHINE_RUNTIME_ROOT": str(env_rt)},
            alias_rt,
        ),
        (
            ["use", "--show"],
            {"HOME": str(home_dir), "QEXP_MACHINE_RUNTIME_ROOT": str(env_rt)},
            env_rt,
        ),
        (
            ["use", "--show"],
            {"HOME": str(home_dir), "QEXP_MACHINE_RUNTIME_ROOT": "   "},
            home_dir / ".qqtools" / "qexp-machine",
        ),
        (
            ["use", "--show"],
            {"HOME": str(home_dir)},
            home_dir / ".qqtools" / "qexp-machine",
        ),
    ]
    fast_parser = build_fast_parser()
    for argv, env_map, expected_path in cases:
        parsed = fast_parser.parse_args(argv)
        fast_resolved = entry_cli._resolve_fast_runtime_root(parsed, runtime_root=None, cwd=cwd_dir, env=env_map)
        ctx = dispatch._build_runtime_context(
            parsed,
            runtime_root=None,
            stdin=io.StringIO(""),
            stdout=io.StringIO(),
            stderr=io.StringIO(),
            cwd=cwd_dir,
            env=env_map,
            agent_run_handler=None,
        )
        dispatch_resolved = dispatch.resolve_runtime_root(ctx)
        explicit_arg = getattr(parsed, "machine_runtime_root", None) or getattr(parsed, "runtime_root", None)
        machine_resolved = MachinePaths.resolve(explicit_arg, env=env_map, allow_volatile_for_test=True).root
        assert fast_resolved == expected_path
        assert dispatch_resolved == expected_path
        assert machine_resolved == expected_path
