"""Regression tests for B-12/B-13 log follow transient recovery and first-appearance --tail."""

from __future__ import annotations

import errno
import io
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel
from qqtools.plugins.qexp.app.commands import wait_logs as _wl
from qqtools.plugins.qexp.app.commands.models import OperationalError
from qqtools.plugins.qexp.app.queries._task_io import classify_log_os_error

_TID = kernel.TaskId("nt6prjsa14j5")
_AID = kernel.AttemptId(task_id=_TID, attempt_number=1)


def _stub_facade() -> Any:
    return SimpleNamespace(
        run_read_only=lambda fn: fn(),
        project_reader=lambda _root: SimpleNamespace(read_task=lambda *_a, **_kw: None),
        observation_query_store=lambda _root: SimpleNamespace(),
        store=SimpleNamespace(),
    )


def _patch_meta(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        _wl,
        "read_task_log_range",
        lambda *_a, **_kw: SimpleNamespace(attempt_id=_AID.value, reason=None),
    )
    monkeypatch.setattr(_wl.project, "validate_safe_attempt_log_path", lambda *_a, **_kw: None)


def _log_file(tmp_path: Path) -> Path:
    path = tmp_path / ".qexp" / "logs" / _TID.value / f"{_AID.value}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def test_classify_log_os_error_distinguishes_all_categories() -> None:
    assert classify_log_os_error(OSError(errno.ENOENT, "missing")) == ("missing", "log_not_found")
    assert classify_log_os_error(FileNotFoundError("gone")) == ("missing", "log_not_found")
    assert classify_log_os_error(OSError(errno.ELOOP, "symlink")) == ("unsafe", "unsafe_log_path")
    for err in (errno.ESTALE, errno.EIO, errno.EAGAIN, errno.EINTR, errno.EBUSY):
        assert classify_log_os_error(OSError(err, "temp")) == ("transient", "log_transient_error")
    for err in (errno.EACCES, errno.EPERM, errno.EISDIR, errno.ENOTDIR):
        assert classify_log_os_error(OSError(err, "perm")) == ("permanent", "log_unreadable")
    assert classify_log_os_error(PermissionError("denied")) == ("permanent", "log_unreadable")


def test_follow_tail_applies_on_first_appearance_after_enoent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_meta(monkeypatch)
    lp = _log_file(tmp_path)
    orig_read = _wl._read_raw_log_slice
    calls = 0

    def _delayed_create(logs_root: Path, rel: Path, *, offset: int | None, max_bytes: int) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            lp.write_bytes(b"".join(f"line-{i}\n".encode() for i in range(1, 21)))
        return orig_read(logs_root, rel, offset=offset, max_bytes=max_bytes)

    phases = iter(["running", "running", "succeeded"])
    monkeypatch.setattr(_wl, "_read_raw_log_slice", _delayed_create)
    monkeypatch.setattr(
        _wl,
        "inspect_task",
        lambda *_a, **_kw: SimpleNamespace(
            phase=next(phases, "succeeded"),
            current_attempt=SimpleNamespace(attempt_id=_AID.value, phase="running"),
        ),
    )

    out = io.BytesIO()
    err = io.StringIO()
    written = _wl.stream_task_logs(
        _TID,
        shared_root=tmp_path / ".qexp",
        stdout_stream=out,
        stderr_stream=err,
        tail_lines=3,
        follow=True,
        poll_interval_seconds=0.0,
        facade=_stub_facade(),
        sleep_fn=lambda _s: None,
    )
    expected = b"line-18\nline-19\nline-20\n"
    assert out.getvalue() == expected
    assert written == len(expected)
    assert err.getvalue() == ""


def test_follow_tail_existing_empty_file_then_append(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_meta(monkeypatch)
    lp = _log_file(tmp_path)
    lp.write_bytes(b"")
    orig_read = _wl._read_raw_log_slice
    calls = 0

    def _append_later(logs_root: Path, rel: Path, *, offset: int | None, max_bytes: int) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            lp.write_bytes(b"first\nsecond\nthird\n")
        return orig_read(logs_root, rel, offset=offset, max_bytes=max_bytes)

    phases = iter(["running", "succeeded"])
    monkeypatch.setattr(_wl, "_read_raw_log_slice", _append_later)
    monkeypatch.setattr(
        _wl,
        "inspect_task",
        lambda *_a, **_kw: SimpleNamespace(
            phase=next(phases, "succeeded"),
            current_attempt=SimpleNamespace(attempt_id=_AID.value, phase="running"),
        ),
    )

    out = io.BytesIO()
    err = io.StringIO()
    _wl.stream_task_logs(
        _TID,
        shared_root=tmp_path / ".qexp",
        stdout_stream=out,
        stderr_stream=err,
        attempt_id=_AID.value,
        tail_lines=2,
        follow=True,
        poll_interval_seconds=0.0,
        facade=_stub_facade(),
        sleep_fn=lambda _s: None,
    )
    assert out.getvalue() == b"first\nsecond\nthird\n"
    assert err.getvalue() == ""


def test_follow_tail_reapplies_on_rotation_and_truncation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_meta(monkeypatch)
    lp = _log_file(tmp_path)
    lp.write_bytes(b"init-1\ninit-2\ninit-3\n")
    poll = 0

    def _inspect_with_rollover(*_a: Any, **_kw: Any) -> Any:
        nonlocal poll
        poll += 1
        if poll == 1:
            # Force new inode (rotation) after initial tail has been emitted.
            rotated = lp.with_suffix(".new")
            rotated.write_bytes(b"rot-1\nrot-2\nrot-3\nrot-4\n")
            os.replace(rotated, lp)
            return SimpleNamespace(
                phase="running",
                current_attempt=SimpleNamespace(attempt_id=_AID.value, phase="running"),
            )
        if poll == 3:
            # Shrink file in place (truncation) after rotated tail has been emitted.
            lp.write_bytes(b"tr-1\ntr-2\n")
            return SimpleNamespace(
                phase="running",
                current_attempt=SimpleNamespace(attempt_id=_AID.value, phase="running"),
            )
        return SimpleNamespace(
            phase="succeeded" if poll >= 5 else "running",
            current_attempt=SimpleNamespace(attempt_id=_AID.value, phase="running"),
        )

    monkeypatch.setattr(_wl, "inspect_task", _inspect_with_rollover)

    out = io.BytesIO()
    err = io.StringIO()
    _wl.stream_task_logs(
        _TID,
        shared_root=tmp_path / ".qexp",
        stdout_stream=out,
        stderr_stream=err,
        attempt_id=_AID.value,
        tail_lines=2,
        follow=True,
        poll_interval_seconds=0.0,
        facade=_stub_facade(),
        sleep_fn=lambda _s: None,
    )
    assert out.getvalue() == b"init-2\ninit-3\nrot-3\nrot-4\ntr-1\ntr-2\n"
    assert "log rotated" in err.getvalue()
    assert "log truncated" in err.getvalue()


@pytest.mark.parametrize("transient_errno", [errno.ESTALE, errno.EIO])
def test_follow_recovers_from_transient_errors_with_coalesced_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, transient_errno: int
) -> None:
    _patch_meta(monkeypatch)
    lp = _log_file(tmp_path)
    lp.write_bytes(b"part1\n")
    orig_open = os.open
    open_hits = 0

    def _flaky_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        nonlocal open_hits
        if path == lp.name:
            open_hits += 1
            if open_hits in {2, 3, 4}:
                raise OSError(transient_errno, "temporary NFS error")
            if open_hits == 5:
                lp.write_bytes(b"part1\npart2\n")
        return orig_open(path, flags, *args, **kwargs)

    phases = iter(["running", "running", "running", "running", "succeeded"])
    monkeypatch.setattr(os, "open", _flaky_open)
    monkeypatch.setattr(
        _wl,
        "inspect_task",
        lambda *_a, **_kw: SimpleNamespace(
            phase=next(phases, "succeeded"),
            current_attempt=SimpleNamespace(attempt_id=_AID.value, phase="running"),
        ),
    )

    out = io.BytesIO()
    err = io.StringIO()
    written = _wl.stream_task_logs(
        _TID,
        shared_root=tmp_path / ".qexp",
        stdout_stream=out,
        stderr_stream=err,
        follow=True,
        poll_interval_seconds=0.0,
        facade=_stub_facade(),
        sleep_fn=lambda _s: None,
    )
    assert out.getvalue() == b"part1\npart2\n"
    assert written == len(b"part1\npart2\n")
    err_text = err.getvalue()
    assert err_text.count("temporary read error") == 1
    assert err_text.count("recovered reading log") == 1
    assert "after 3 transient error(s)" in err_text


def test_follow_terminal_transient_allows_at_most_one_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_meta(monkeypatch)
    _log_file(tmp_path)
    sleeps: list[float] = []
    monkeypatch.setattr(
        _wl, "_read_raw_log_slice", lambda *_a, **_kw: _wl._LogReadResult(kind="transient", code="log_transient_error")
    )
    monkeypatch.setattr(
        _wl,
        "inspect_task",
        lambda *_a, **_kw: SimpleNamespace(phase="failed", current_attempt=None),
    )
    monkeypatch.setattr(_wl, "list_task_attempts", lambda *_a, **_kw: SimpleNamespace(attempts=()))

    out = io.BytesIO()
    err = io.StringIO()
    with pytest.raises(OperationalError) as exc_info:
        _wl.stream_task_logs(
            _TID,
            shared_root=tmp_path / ".qexp",
            stdout_stream=out,
            stderr_stream=err,
            follow=True,
            poll_interval_seconds=0.01,
            facade=_stub_facade(),
            sleep_fn=lambda s: sleeps.append(s),
        )
    assert exc_info.value.code == "log_transient_error"
    assert len(sleeps) == 1
    assert out.getvalue() == b""
    assert err.getvalue().count("temporary read error") == 1


@pytest.mark.parametrize(
    ("exc", "expected_code"),
    [
        (OSError(errno.EACCES, "denied"), "log_unreadable"),
        (OSError(errno.ELOOP, "symlink"), "unsafe_log_path"),
    ],
)
def test_follow_fails_immediately_on_permanent_and_unsafe_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc: OSError, expected_code: str
) -> None:
    _patch_meta(monkeypatch)
    lp = _log_file(tmp_path)
    lp.write_bytes(b"secret\n")
    orig_open = os.open

    def _fail_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if path == lp.name:
            raise exc
        return orig_open(path, flags, *args, **kwargs)

    sleeps: list[float] = []
    monkeypatch.setattr(os, "open", _fail_open)
    monkeypatch.setattr(
        _wl,
        "inspect_task",
        lambda *_a, **_kw: SimpleNamespace(
            phase="running", current_attempt=SimpleNamespace(attempt_id=_AID.value, phase="running")
        ),
    )

    out = io.BytesIO()
    err = io.StringIO()
    with pytest.raises(OperationalError) as exc_info:
        _wl.stream_task_logs(
            _TID,
            shared_root=tmp_path / ".qexp",
            stdout_stream=out,
            stderr_stream=err,
            follow=True,
            poll_interval_seconds=0.01,
            facade=_stub_facade(),
            sleep_fn=lambda s: sleeps.append(s),
        )
    assert exc_info.value.code == expected_code
    assert sleeps == []
    assert out.getvalue() == b""
    assert expected_code in err.getvalue()


def test_follow_rejects_non_regular_file_immediately(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_meta(monkeypatch)
    lp = _log_file(tmp_path)
    os.mkfifo(lp)
    sleeps: list[float] = []
    monkeypatch.setattr(
        _wl,
        "inspect_task",
        lambda *_a, **_kw: SimpleNamespace(
            phase="running", current_attempt=SimpleNamespace(attempt_id=_AID.value, phase="running")
        ),
    )

    out = io.BytesIO()
    err = io.StringIO()
    with pytest.raises(OperationalError) as exc_info:
        _wl.stream_task_logs(
            _TID,
            shared_root=tmp_path / ".qexp",
            stdout_stream=out,
            stderr_stream=err,
            follow=True,
            poll_interval_seconds=0.01,
            facade=_stub_facade(),
            sleep_fn=lambda s: sleeps.append(s),
        )
    assert exc_info.value.code == "unsafe_log_path"
    assert sleeps == []
    assert out.getvalue() == b""


def test_follow_stdout_preserves_raw_non_utf8_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_meta(monkeypatch)
    lp = _log_file(tmp_path)
    raw = b"\xff\xfealpha\nbeta\x80\n"
    lp.write_bytes(raw)
    orig_read = _wl._read_raw_log_slice
    calls = 0

    def _transient_once(logs_root: Path, rel: Path, *, offset: int | None, max_bytes: int) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _wl._LogReadResult(kind="transient", code="log_transient_error")
        return orig_read(logs_root, rel, offset=offset, max_bytes=max_bytes)

    phases = iter(["running", "succeeded"])
    monkeypatch.setattr(_wl, "_read_raw_log_slice", _transient_once)
    monkeypatch.setattr(
        _wl,
        "inspect_task",
        lambda *_a, **_kw: SimpleNamespace(
            phase=next(phases, "succeeded"),
            current_attempt=SimpleNamespace(attempt_id=_AID.value, phase="running"),
        ),
    )

    out = io.BytesIO()
    err = io.StringIO()
    _wl.stream_task_logs(
        _TID,
        shared_root=tmp_path / ".qexp",
        stdout_stream=out,
        stderr_stream=err,
        follow=True,
        poll_interval_seconds=0.0,
        facade=_stub_facade(),
        sleep_fn=lambda _s: None,
    )
    assert out.getvalue() == raw
    assert "temporary read error" in err.getvalue()
    assert "recovered reading log" in err.getvalue()


def test_follow_terminal_drain_first_appearance_applies_tail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """File appearing for the first time during terminal drain must still apply --tail N."""
    _patch_meta(monkeypatch)
    lp = _log_file(tmp_path)
    poll = 0

    def _create_on_terminal(*_a: Any, **_kw: Any) -> Any:
        nonlocal poll
        poll += 1
        lp.write_bytes(b"".join(f"line-{i}\n".encode() for i in range(1, 11)))
        return SimpleNamespace(phase="succeeded", current_attempt=None)

    monkeypatch.setattr(_wl, "inspect_task", _create_on_terminal)
    monkeypatch.setattr(_wl, "list_task_attempts", lambda *_a, **_kw: SimpleNamespace(attempts=()))

    out = io.BytesIO()
    err = io.StringIO()
    _wl.stream_task_logs(
        _TID,
        shared_root=tmp_path / ".qexp",
        stdout_stream=out,
        stderr_stream=err,
        attempt_id=_AID.value,
        tail_lines=3,
        follow=True,
        poll_interval_seconds=0.0,
        facade=_stub_facade(),
        sleep_fn=lambda _s: None,
    )
    assert out.getvalue() == b"line-8\nline-9\nline-10\n"
    assert err.getvalue() == ""


def test_follow_terminal_drain_handles_same_size_rotation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Same-size inode rotation occurring right before terminal drain must restart and emit new content."""
    _patch_meta(monkeypatch)
    lp = _log_file(tmp_path)
    lp.write_bytes(b"old1\nold2\n")
    poll = 0

    def _rotate_on_terminal(*_a: Any, **_kw: Any) -> Any:
        nonlocal poll
        poll += 1
        rotated = lp.with_suffix(".new")
        rotated.write_bytes(b"new1\nnew2\n")
        os.replace(rotated, lp)
        return SimpleNamespace(phase="succeeded", current_attempt=None)

    monkeypatch.setattr(_wl, "inspect_task", _rotate_on_terminal)
    monkeypatch.setattr(_wl, "list_task_attempts", lambda *_a, **_kw: SimpleNamespace(attempts=()))

    out = io.BytesIO()
    err = io.StringIO()
    _wl.stream_task_logs(
        _TID,
        shared_root=tmp_path / ".qexp",
        stdout_stream=out,
        stderr_stream=err,
        attempt_id=_AID.value,
        follow=True,
        poll_interval_seconds=0.0,
        facade=_stub_facade(),
        sleep_fn=lambda _s: None,
    )
    assert out.getvalue() == b"old1\nold2\nnew1\nnew2\n"
    assert "log rotated" in err.getvalue()


def test_follow_rollover_transient_error_uses_bounded_retry_without_corrupting_cursor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Detect rotation first, then fail transiently during rollover tail acquisition (bounded retry, no corruption)."""
    _patch_meta(monkeypatch)
    lp = _log_file(tmp_path)
    lp.write_bytes(b"init-1\ninit-2\ninit-3\n")
    orig_read = _wl._read_raw_log_slice
    rotated_done = False
    rollover_detected = False

    def _rotate_then_transient(logs_root: Path, rel: Path, *, offset: int | None, max_bytes: int) -> Any:
        nonlocal rollover_detected
        if rotated_done:
            if not rollover_detected:
                # First post-rotation read must succeed so stream_task_logs detects the new inode and logs rotation.
                rollover_detected = True
                return orig_read(logs_root, rel, offset=offset, max_bytes=max_bytes)
            # Subsequent rollover tail acquisition fails transiently.
            return _wl._LogReadResult(kind="transient", code="log_transient_error")
        return orig_read(logs_root, rel, offset=offset, max_bytes=max_bytes)

    def _inspect_rotate_and_finish(*_a: Any, **_kw: Any) -> Any:
        nonlocal rotated_done
        if not rotated_done:
            rotated = lp.with_suffix(".new")
            rotated.write_bytes(b"rot-1\nrot-2\nrot-3\nrot-4\n")
            os.replace(rotated, lp)
            rotated_done = True
        return SimpleNamespace(phase="failed", current_attempt=None)

    sleeps: list[float] = []
    monkeypatch.setattr(_wl, "_read_raw_log_slice", _rotate_then_transient)
    monkeypatch.setattr(_wl, "inspect_task", _inspect_rotate_and_finish)
    monkeypatch.setattr(_wl, "list_task_attempts", lambda *_a, **_kw: SimpleNamespace(attempts=()))

    out = io.BytesIO()
    err = io.StringIO()
    with pytest.raises(OperationalError) as exc_info:
        _wl.stream_task_logs(
            _TID,
            shared_root=tmp_path / ".qexp",
            stdout_stream=out,
            stderr_stream=err,
            attempt_id=_AID.value,
            tail_lines=2,
            follow=True,
            poll_interval_seconds=0.01,
            facade=_stub_facade(),
            sleep_fn=lambda s: sleeps.append(s),
        )
    assert rollover_detected is True
    assert exc_info.value.code == "log_transient_error"
    assert len(sleeps) == 1
    assert out.getvalue() == b"init-2\ninit-3\n"
    assert "log rotated" in err.getvalue()
    assert err.getvalue().count("temporary read error") == 1


def test_follow_terminal_drain_handles_truncation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """In-place truncation occurring right before terminal drain must restart and emit new content."""
    _patch_meta(monkeypatch)
    lp = _log_file(tmp_path)
    lp.write_bytes(b"before-truncate-12345\n")

    def _truncate_on_terminal(*_a: Any, **_kw: Any) -> Any:
        lp.write_bytes(b"short\n")
        return SimpleNamespace(phase="succeeded", current_attempt=None)

    monkeypatch.setattr(_wl, "inspect_task", _truncate_on_terminal)
    monkeypatch.setattr(_wl, "list_task_attempts", lambda *_a, **_kw: SimpleNamespace(attempts=()))

    out = io.BytesIO()
    err = io.StringIO()
    _wl.stream_task_logs(
        _TID,
        shared_root=tmp_path / ".qexp",
        stdout_stream=out,
        stderr_stream=err,
        attempt_id=_AID.value,
        follow=True,
        poll_interval_seconds=0.0,
        facade=_stub_facade(),
        sleep_fn=lambda _s: None,
    )
    assert out.getvalue() == b"before-truncate-12345\nshort\n"
    assert "log truncated" in err.getvalue()


def test_follow_retries_transient_validation_error_with_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Transient OSError from validate_safe_attempt_log_path() must retry in follow mode and recover cleanly."""
    from qqtools.plugins.qexp import project

    monkeypatch.setattr(
        _wl,
        "read_task_log_range",
        lambda *_a, **_kw: SimpleNamespace(attempt_id=_AID.value, reason=None),
    )
    lp = _log_file(tmp_path)
    lp.write_bytes(b"recovered-data\n")
    val_calls = 0

    def _flaky_validate(*_a: Any, **_kw: Any) -> Path:
        nonlocal val_calls
        val_calls += 1
        if val_calls == 1:
            raise OSError(errno.ESTALE, "stale handle")
        return lp

    monkeypatch.setattr(project, "validate_safe_attempt_log_path", _flaky_validate)
    monkeypatch.setattr(
        _wl, "inspect_task", lambda *_a, **_kw: SimpleNamespace(phase="succeeded", current_attempt=None)
    )
    monkeypatch.setattr(_wl, "list_task_attempts", lambda *_a, **_kw: SimpleNamespace(attempts=()))

    out = io.BytesIO()
    err = io.StringIO()
    _wl.stream_task_logs(
        _TID,
        shared_root=tmp_path / ".qexp",
        stdout_stream=out,
        stderr_stream=err,
        attempt_id=_AID.value,
        follow=True,
        poll_interval_seconds=0.0,
        facade=_stub_facade(),
        sleep_fn=lambda _s: None,
    )
    assert val_calls == 2
    assert out.getvalue() == b"recovered-data\n"
    assert err.getvalue().count("temporary read error") == 1
    assert err.getvalue().count("recovered reading log") == 1


def test_follow_terminal_retry_drains_multiple_chunks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """After a single transient terminal retry succeeds, >1 chunk must drain completely."""
    _patch_meta(monkeypatch)
    lp = _log_file(tmp_path)
    payload = b"A" * 100_000 + b"\nEND\n"
    lp.write_bytes(payload)
    orig_read = _wl._read_raw_log_slice
    first_call = True

    def _transient_then_ok(logs_root: Path, rel: Path, *, offset: int | None, max_bytes: int) -> Any:
        nonlocal first_call
        if first_call:
            first_call = False
            return _wl._LogReadResult(kind="transient", code="log_transient_error")
        return orig_read(logs_root, rel, offset=offset, max_bytes=max_bytes)

    monkeypatch.setattr(_wl, "_read_raw_log_slice", _transient_then_ok)
    monkeypatch.setattr(
        _wl, "inspect_task", lambda *_a, **_kw: SimpleNamespace(phase="succeeded", current_attempt=None)
    )
    monkeypatch.setattr(_wl, "list_task_attempts", lambda *_a, **_kw: SimpleNamespace(attempts=()))

    out = io.BytesIO()
    err = io.StringIO()
    written = _wl.stream_task_logs(
        _TID,
        shared_root=tmp_path / ".qexp",
        stdout_stream=out,
        stderr_stream=err,
        attempt_id=_AID.value,
        follow=True,
        poll_interval_seconds=0.0,
        facade=_stub_facade(),
        sleep_fn=lambda _s: None,
    )
    assert out.getvalue() == payload
    assert written == len(payload)
    assert err.getvalue().count("temporary read error") == 1
    assert err.getvalue().count("recovered reading log") == 1


def test_follow_two_separate_transient_episodes_coalesce_independently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_meta(monkeypatch)
    lp = _log_file(tmp_path)
    lp.write_bytes(b"one\n")
    orig_read = _wl._read_raw_log_slice
    calls = 0

    def _two_episodes(logs_root: Path, rel: Path, *, offset: int | None, max_bytes: int) -> Any:
        nonlocal calls
        calls += 1
        if calls in {2, 3, 5, 6}:
            return _wl._LogReadResult(kind="transient", code="log_transient_error")
        if calls == 4:
            lp.write_bytes(b"one\ntwo\n")
        if calls == 7:
            lp.write_bytes(b"one\ntwo\nthree\n")
        return orig_read(logs_root, rel, offset=offset, max_bytes=max_bytes)

    phases = iter(["running"] * 7 + ["succeeded"])
    monkeypatch.setattr(_wl, "_read_raw_log_slice", _two_episodes)
    monkeypatch.setattr(
        _wl,
        "inspect_task",
        lambda *_a, **_kw: SimpleNamespace(
            phase=next(phases, "succeeded"),
            current_attempt=SimpleNamespace(attempt_id=_AID.value, phase="running"),
        ),
    )

    out = io.BytesIO()
    err = io.StringIO()
    _wl.stream_task_logs(
        _TID,
        shared_root=tmp_path / ".qexp",
        stdout_stream=out,
        stderr_stream=err,
        attempt_id=_AID.value,
        follow=True,
        poll_interval_seconds=0.0,
        facade=_stub_facade(),
        sleep_fn=lambda _s: None,
    )
    assert out.getvalue() == b"one\ntwo\nthree\n"
    err_text = err.getvalue()
    assert err_text.count("temporary read error") == 2
    assert err_text.count("recovered reading log") == 2
    assert err_text.count("after 2 transient error(s)") == 2


def test_non_follow_transient_error_and_real_validate_log_path_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real validate_log_path_safe() and non-follow stream_task_logs() must propagate transient errors."""
    from qqtools.plugins.qexp import project
    from qqtools.plugins.qexp.app.queries._task_io import validate_log_path_safe
    from qqtools.plugins.qexp.app.queries.facade import QueryFacade

    shared_root = tmp_path / ".qexp"
    layout = project.ProjectLayout(shared_root)
    layout.logs_dir.mkdir(parents=True, exist_ok=True)
    layout.schema_lock_file.parent.mkdir(parents=True, exist_ok=True)
    layout.schema_lock_file.touch()

    # 1. validate_log_path_safe preserves transient errno classification.
    monkeypatch.setattr(
        project,
        "validate_safe_attempt_log_path",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.ESTALE, "stale handle")),
    )
    path_res, err_code = validate_log_path_safe(layout, _TID, _AID)
    assert path_res is None
    assert err_code == "log_transient_error"

    # 2. stream_task_logs(follow=False) fails fast through REAL read_task_log_range() on ESTALE.
    lp = _log_file(tmp_path)
    lp.write_bytes(b"hello\n")
    monkeypatch.setattr(project, "validate_safe_attempt_log_path", lambda *_a, **_kw: lp)
    orig_open = os.open

    def _estale_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if path == lp.name:
            raise OSError(errno.ESTALE, "stale handle")
        return orig_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", _estale_open)
    facade = QueryFacade(shared_root=shared_root, process_wide_guard=False)
    with pytest.raises(OperationalError) as exc_info:
        _wl.stream_task_logs(
            _TID,
            shared_root=shared_root,
            stdout_stream=io.BytesIO(),
            stderr_stream=io.StringIO(),
            attempt_id=_AID.value,
            follow=False,
            facade=facade,
        )
    assert exc_info.value.code == "log_transient_error"


def test_backward_tail_scan_rejects_mid_scan_inode_rotation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Rotation between backward scan window 1 and window 2 must discard partial scan and retry as transient."""
    lp = _log_file(tmp_path)
    lp.write_bytes(b"line1\nline2\nline3\nline4\nline5\n")
    orig_read = _wl._read_raw_log_slice
    calls = 0

    def _rotate_between_windows(logs_root: Path, rel: Path, *, offset: int | None, max_bytes: int) -> Any:
        nonlocal calls
        calls += 1
        # calls==1: initial size probe (max_bytes=0); calls==2: window 1; calls==3: window 2.
        if calls == 3:
            rotated = lp.with_suffix(".new")
            rotated.write_bytes(b"xxxx1\nxxxx2\nxxxx3\nxxxx4\nxxxx5\n")
            os.replace(rotated, lp)
        return orig_read(logs_root, rel, offset=offset, max_bytes=max_bytes)

    monkeypatch.setattr(_wl, "_read_raw_log_slice", _rotate_between_windows)
    res = _wl._read_tail_lines_raw(
        _stub_facade(),
        tmp_path / ".qexp" / "logs",
        Path(_TID.value) / f"{_AID.value}.log",
        4,
        initial_chunk_bytes=6,
    )
    assert calls >= 3
    assert res.kind == "transient"
    assert res.code == "log_transient_error"
