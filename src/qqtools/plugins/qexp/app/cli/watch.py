"""Pure-stdlib continuous watch loop with ANSI redraw canvas and append fallback.

Covers ``ps -w``, ``queue -w``, and ``show -w`` with zero ``rich`` dependency.
Canonical payload deduplication in ``append`` mode delegates exclusively to
``storage.codec.canonical_json_digest``.
"""

from __future__ import annotations

import curses
import errno
import io
import os
import re
import shutil
import sys
import threading
import time
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, TextIO

from ...kernel.errors import QexpError
from ...storage.codec import canonical_json_digest
from ..commands.models import OperationalError, TimeoutCommandError
from .io_ux import stream_is_tty, stream_prefers_unicode

_ANSI_ESCAPE_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")
_ANSI_SGR_RE = re.compile(r"\x1b\[[0-9;]*m")
_TRANSIENT_ERRNOS: frozenset[int] = frozenset(
    {
        errno.EAGAIN,
        errno.EWOULDBLOCK,
        errno.EINTR,
        errno.ETIMEDOUT,
        errno.ESTALE,
        errno.EBUSY,
        errno.EIO,
        errno.ECONNRESET,
        errno.ECONNREFUSED,
        errno.ECONNABORTED,
        errno.ENETUNREACH,
        errno.EHOSTUNREACH,
    }
)

SPINNER_INTERVAL_SECONDS: float = 0.12
BRAILLE_FRAMES: tuple[str, ...] = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
ASCII_FRAMES: tuple[str, ...] = ("|", "/", "-", "\\")

ANSI_HIDE_CURSOR: str = "\x1b[?25l"
ANSI_RESTORE_CURSOR: str = "\x1b[0m\x1b[?25h"
ANSI_CLEAR_TO_END: str = "\r\x1b[J"


@dataclass(frozen=True, slots=True)
class WatchFrame:
    """One sampled observation frame for :class:`WatchLoop`."""

    payload: Any
    rendered_human: str
    terminal: bool = False


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _scalar_str(val: Any) -> str:
    if isinstance(val, Enum):
        val = val.value
    return str(val or "").strip().lower()


def _is_reliable_terminal_payload(payload: Any) -> bool:
    """Return False when a terminal-looking payload reflects a stale/unverified concurrent transition."""
    if not isinstance(payload, Mapping) and not is_dataclass(payload) and not hasattr(payload, "phase"):
        return True
    cov = _field(payload, "coverage")
    cov_state = _scalar_str(_field(cov, "state")) if cov is not None else ""
    verdict = _scalar_str(_field(cov, "verdict")) if cov is not None else ""
    raw_reason = _field(payload, "reason")
    reason_code = (
        _scalar_str(_field(raw_reason, "code"))
        if raw_reason is not None and not isinstance(raw_reason, str)
        else _scalar_str(raw_reason)
    )
    raw_warnings = _field(payload, "warnings")
    warnings = (
        {str(w).strip().lower() for w in raw_warnings}
        if isinstance(raw_warnings, Sequence) and not isinstance(raw_warnings, (str, bytes))
        else set()
    )
    phase = _scalar_str(_field(payload, "phase"))
    obs_state = _scalar_str(_field(payload, "observation_state"))
    if phase in {"cleaned", "missing"}:
        return not cov_state or cov_state == "verified"
    if (
        cov_state == "unverified"
        or verdict == "stale"
        or reason_code == "concurrent_transition"
        or "concurrent_transition_detected" in warnings
        or obs_state == "unavailable"
    ):
        return False
    return True


def _terminal_size(width: int | None, height: int | None) -> tuple[int, int]:
    if width is not None and height is not None:
        return (max(1, int(width)), max(1, int(height)))
    try:
        size = shutil.get_terminal_size(fallback=(80, 24))
        cols, rows = size.columns, size.lines
    except (OSError, ValueError):
        cols, rows = 80, 24
    return (
        max(1, int(width)) if width is not None else max(1, cols),
        max(1, int(height)) if height is not None else max(1, rows),
    )


def _is_broken_pipe_or_closed(exc: BaseException, stdout: TextIO) -> bool:
    if isinstance(exc, BrokenPipeError):
        return True
    if isinstance(exc, OSError) and exc.errno == errno.EPIPE:
        return True
    return isinstance(exc, ValueError) and (bool(getattr(stdout, "closed", False)) or "closed file" in str(exc).lower())


def _sanitize_frame_text(text: str) -> str:
    """Strip ANSI CSI/OSC escapes and unsafe control characters while preserving newlines."""
    stripped = _ANSI_ESCAPE_RE.sub("", text)
    safe: list[str] = []
    for ch in stripped:
        if ch == "\n":
            safe.append(ch)
            continue
        category = unicodedata.category(ch)
        if ch == "\t" or category in {"Cc", "Cs", "Zl", "Zp"}:
            safe.append(" ")
        elif category == "Cf" and ch not in {"\u200c", "\u200d"}:
            continue
        else:
            safe.append(ch)
    return "".join(safe)


def _sanitize_frame_text_preserve_sgr(text: str) -> str:
    """Strip non-SGR ANSI escapes and unsafe control chars while preserving safe SGR colors."""
    out: list[str] = []
    pos = 0
    for match in _ANSI_ESCAPE_RE.finditer(text):
        seg = text[pos : match.start()]
        if seg:
            out.append(_sanitize_frame_text(seg))
        seq = match.group(0)
        if _ANSI_SGR_RE.fullmatch(seq):
            out.append(seq)
        pos = match.end()
    if pos < len(text):
        out.append(_sanitize_frame_text(text[pos:]))
    return "".join(out)


def _display_width(text: str) -> int:
    return sum(_cell_width(ch) for ch in _ANSI_SGR_RE.sub("", text))


def _clip_to_width(text: str, max_width: int) -> str:
    if max_width <= 0:
        return ""
    clipped: list[str] = []
    used = 0
    for ch in text:
        cw = _cell_width(ch)
        if cw and used + cw > max_width:
            break
        clipped.append(ch)
        used += cw
    return "".join(clipped)


def _is_transient_fetch_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, TimeoutCommandError)):
        return True
    if isinstance(exc, PermissionError):
        return False
    if isinstance(exc, OSError):
        return exc.errno in _TRANSIENT_ERRNOS
    if isinstance(exc, QexpError):
        return bool(exc.retryable)
    if isinstance(exc, OperationalError):
        if exc.details.get("retryable") is True:
            return True
        cause = exc.__cause__
        return isinstance(cause, Exception) and _is_transient_fetch_error(cause)
    return False


def _cell_width(ch: str) -> int:
    category = unicodedata.category(ch)
    if unicodedata.combining(ch) or category in {"Mn", "Me", "Cf"}:
        return 0
    return 2 if unicodedata.east_asian_width(ch) in {"W", "F"} else 1


def _wrap_line(line: str, width: int) -> list[str]:
    rows: list[str] = []
    current: list[str] = []
    current_width = 0
    idx = 0
    n = len(line)
    has_sgr = False
    while idx < n:
        if line[idx] == "\x1b":
            m = _ANSI_SGR_RE.match(line, idx)
            if m is not None:
                seq = m.group(0)
                current.append(seq)
                has_sgr = seq != "\x1b[0m"
                idx = m.end()
                continue
        ch = line[idx]
        idx += 1
        cw = _cell_width(ch)
        if cw > width:
            ch = "\ufffd"
            cw = 1
        if cw and current_width + cw > width:
            if has_sgr:
                current.append("\x1b[0m")
            rows.append("".join(current))
            current = []
            current_width = 0
        current.append(ch)
        current_width += cw
    if has_sgr and current:
        current.append("\x1b[0m")
    rows.append("".join(current))
    return rows


def _fit_lines(text: str, width: int, height: int) -> list[str]:
    wrapped: list[str] = []
    for line in text.split("\n"):
        wrapped.extend(_wrap_line(line, width))
    if not wrapped:
        wrapped = [""]
    if len(wrapped) <= height:
        return wrapped
    if height == 1:
        return [f"... {len(wrapped)} rows omitted"[:width]]
    kept = height - 1
    omitted = len(wrapped) - kept
    return [*wrapped[:kept], f"... {omitted} rows omitted"[:width]]


def _normalize_for_codec(value: Any) -> Any:
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, Enum):
        return _normalize_for_codec(value.value)
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _normalize_for_codec(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {str(k): _normalize_for_codec(v) for k, v in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray, memoryview)):
        return [_normalize_for_codec(item) for item in value]
    return str(value)


def canonical_payload_signature(payload: Any) -> str:
    """Compute a deterministic canonical SHA-256 signature via ``storage.codec``."""
    return canonical_json_digest(_normalize_for_codec(payload))


def can_use_ansi_canvas(stdout: TextIO, env: Mapping[str, str] | None = None) -> bool:
    """Return True when ``stdout`` supports pure-ANSI in-place redraw via terminfo."""
    env_map = os.environ if env is None else env
    term = env_map.get("TERM")
    if not term or term == "dumb":
        return False
    if not stream_is_tty(stdout):
        return False
    try:
        fd = stdout.fileno()
        curses.setupterm(term=term, fd=fd)
        cuu1 = curses.tigetstr("cuu1")
        el = curses.tigetstr("el")
    except (curses.error, OSError, ValueError, io.UnsupportedOperation, AttributeError):
        return False
    return bool(cuu1) and bool(el)


class AnsiCanvas:
    """Pure-ANSI in-place redraw canvas with cursor hiding and guaranteed restoration."""

    def __init__(
        self,
        stdout: TextIO,
        *,
        color: bool = True,
        ascii_mode: bool = False,
        width: int | None = None,
        height: int | None = None,
        preserve_sgr: bool = False,
    ) -> None:
        self._stdout = stdout
        self._color = bool(color)
        self._ascii_mode = bool(ascii_mode)
        self._width = width
        self._height = height
        self._preserve_sgr = bool(preserve_sgr and self._color)
        self._frames = ASCII_FRAMES if self._ascii_mode else BRAILLE_FRAMES
        self._spinner_index = 0
        self._rows_drawn = 0
        self._started = False
        self._closed = False

    @property
    def active(self) -> bool:
        return self._started and not self._closed

    def render(self, text: str, *, spinner: bool = True, spinner_label: str = "watching…") -> None:
        """Redraw ``text`` in place, hiding the cursor on first frame."""
        if self._closed:
            raise RuntimeError("Cannot render to a closed AnsiCanvas.")
        cols, rows = _terminal_size(self._width, self._height)
        wrap_width = max(1, cols - 1)
        show_spinner = bool(spinner and self._color and rows > 1)
        content_height = max(1, rows - 1) if show_spinner else rows
        safe_text = _sanitize_frame_text_preserve_sgr(text) if self._preserve_sgr else _sanitize_frame_text(text)
        lines = _fit_lines(safe_text, wrap_width, content_height)
        if show_spinner:
            glyph = self._frames[self._spinner_index % len(self._frames)]
            self._spinner_index += 1
            glyph_width = _display_width(glyph)
            raw_label = "watching..." if self._ascii_mode and spinner_label == "watching…" else spinner_label
            label = _sanitize_frame_text(raw_label).replace("\n", " ")
            styled_glyph = f"\x1b[32m{glyph}\x1b[0m"
            if label and wrap_width > glyph_width + 1:
                clipped_label = _clip_to_width(label, wrap_width - glyph_width - 1)
                footer = f"{styled_glyph} {clipped_label}" if clipped_label else styled_glyph
            elif wrap_width >= glyph_width:
                footer = styled_glyph
            else:
                footer = ""
            lines.append(footer)

        chunks: list[str] = []
        if not self._started:
            chunks.append(ANSI_HIDE_CURSOR)
            self._started = True
        elif self._rows_drawn > 1:
            chunks.append(f"\x1b[{self._rows_drawn - 1}A")
            chunks.append(ANSI_CLEAR_TO_END)
        else:
            chunks.append(ANSI_CLEAR_TO_END)

        chunks.append("\n".join(lines))
        self._stdout.write("".join(chunks))
        self._stdout.flush()
        self._rows_drawn = len(lines)

    def restore(self) -> None:
        """Restore terminal attributes and cursor visibility if previously hidden."""
        if not self._started:
            return
        self._started = False
        self._rows_drawn = 0
        try:
            self._stdout.write(ANSI_RESTORE_CURSOR)
            self._stdout.flush()
        except (OSError, ValueError):
            pass

    def close(self) -> None:
        """Close the canvas and guarantee cursor restoration."""
        if self._closed:
            return
        self._closed = True
        self.restore()

    def __enter__(self) -> AnsiCanvas:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()


class WatchLoop:
    """Unified continuous watch controller for ``ps -w``, ``queue -w``, and ``show -w``."""

    def __init__(
        self,
        fetch_frame: Callable[[], WatchFrame],
        *,
        stdout: TextIO | None = None,
        stderr: TextIO | None = None,
        interval_seconds: float = 2.0,
        spinner_interval_seconds: float = SPINNER_INTERVAL_SECONDS,
        max_iterations: int | None = None,
        stop_event: threading.Event | None = None,
        env: Mapping[str, str] | None = None,
        use_ansi: bool | None = None,
        color: bool | None = None,
        preserve_sgr: bool | None = None,
        ascii_mode: bool | None = None,
        width: int | None = None,
        height: int | None = None,
        sleep: Callable[[float], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        now_utc: Callable[[], datetime] | None = None,
    ) -> None:
        self._fetch_frame = fetch_frame
        self._stdout = sys.stdout if stdout is None else stdout
        self._stderr = sys.stderr if stderr is None else stderr
        self._env = os.environ if env is None else env
        self._interval_seconds = max(0.0, float(interval_seconds))
        self._spinner_interval_seconds = max(0.01, float(spinner_interval_seconds))
        self._max_iterations = max_iterations
        self._stop_event = stop_event
        self._allow_subticks = sleep is None
        self._sleep = time.sleep if sleep is None else sleep
        self._clock = clock
        self._now_utc = (lambda: datetime.now(timezone.utc)) if now_utc is None else now_utc

        ansi_enabled = can_use_ansi_canvas(self._stdout, env=self._env) if use_ansi is None else bool(use_ansi)
        self._mode: str = "ansi" if ansi_enabled else "append"
        no_color = bool(self._env.get("NO_COLOR"))
        default_color = ansi_enabled and not no_color
        self._color = False if no_color else (default_color if color is None else bool(color))
        self._preserve_sgr = self._color if preserve_sgr is None else bool(preserve_sgr and self._color)
        self._spinner_enabled = bool(self._color and stream_is_tty(self._stdout))
        self._ascii_mode = (
            not stream_prefers_unicode(self._stdout, self._env) if ascii_mode is None else bool(ascii_mode)
        )
        self._width = width
        self._height = height

        self._canvas: AnsiCanvas | None = None
        self._last_signature: str | None = None
        self._last_rendered_text: str | None = None
        self._last_observation_status: str = "healthy"
        self._degraded_notified = False

    @property
    def mode(self) -> str:
        return self._mode

    def _should_stop(self) -> bool:
        return self._stop_event is not None and self._stop_event.is_set()

    def _write_stderr_notice(self, message: str) -> None:
        try:
            self._stderr.write(f"{message}\n")
            self._stderr.flush()
        except (OSError, ValueError):
            pass

    def _append_if_changed(self, payload: Any, rendered_human: str, *, status: str = "healthy") -> None:
        signature = canonical_payload_signature({"status": status, "payload": payload})
        if signature == self._last_signature:
            return
        timestamp = self._now_utc().strftime("%Y-%m-%d %H:%M:%S UTC")
        safe_body = _sanitize_frame_text(rendered_human)
        block = f"[{timestamp}]\n{safe_body}\n\n"
        self._stdout.write(block)
        self._stdout.flush()
        self._last_signature = signature

    def _degrade_to_append(self, exc: Exception) -> None:
        if self._canvas is not None:
            self._canvas.close()
            self._canvas = None
        self._mode = "append"
        self._last_signature = None
        if not self._degraded_notified:
            self._degraded_notified = True
            self._write_stderr_notice(
                f"qexp watch: terminal redraw failed ({type(exc).__name__}); switching to append mode."
            )

    def _emit_ansi(self, text: str, *, spinner: bool) -> None:
        if self._canvas is None:
            self._canvas = AnsiCanvas(
                self._stdout,
                color=self._color,
                ascii_mode=self._ascii_mode,
                width=self._width,
                height=self._height,
                preserve_sgr=self._preserve_sgr,
            )
        self._canvas.render(text, spinner=bool(spinner and self._spinner_enabled))

    def _render_frame(self, payload: Any, text: str, *, terminal: bool, status: str = "healthy") -> int | None:
        if self._mode == "append":
            try:
                self._append_if_changed(payload, text, status=status)
            except BaseException as exc:
                if _is_broken_pipe_or_closed(exc, self._stdout):
                    return 0
                raise
            return None

        try:
            self._emit_ansi(text, spinner=not terminal)
            return None
        except Exception as exc:
            if _is_broken_pipe_or_closed(exc, self._stdout):
                return 0
            self._degrade_to_append(exc)
            try:
                self._append_if_changed(payload, text, status=status)
            except BaseException as fallback_exc:
                if _is_broken_pipe_or_closed(fallback_exc, self._stdout):
                    return 0
                raise
            return None

    def _wait_sleep(self, duration: float) -> bool:
        if duration <= 0:
            return self._should_stop()
        if self._stop_event is not None:
            return self._stop_event.wait(timeout=duration)
        self._sleep(duration)
        return False

    def _wait_interval(self, active_text: str, *, animate: bool) -> int | None:
        if self._interval_seconds <= 0:
            return None
        if not (animate and self._mode == "ansi" and self._allow_subticks and self._spinner_enabled):
            self._wait_sleep(self._interval_seconds)
            return None
        deadline = self._clock() + self._interval_seconds
        while not self._should_stop():
            remaining = deadline - self._clock()
            if remaining <= 0:
                return None
            if self._wait_sleep(min(self._spinner_interval_seconds, remaining)):
                return None
            if self._should_stop() or self._clock() >= deadline:
                return None
            if self._mode != "ansi":
                self._wait_sleep(deadline - self._clock())
                return None
            try:
                self._emit_ansi(active_text, spinner=True)
            except Exception as exc:
                if _is_broken_pipe_or_closed(exc, self._stdout):
                    return 0
                self._degrade_to_append(exc)
        return None

    def run(self) -> int:
        """Run the watch loop until terminal frame, stop signal, max iterations, or exit."""
        if bool(getattr(self._stdout, "closed", False)):
            return 0
        iterations = 0
        last_payload: Any = None
        try:
            while not self._should_stop():
                if self._max_iterations is not None and iterations >= self._max_iterations:
                    return 0
                iterations += 1

                terminal = False
                obs_status = "healthy"
                try:
                    frame = self._fetch_frame()
                except KeyboardInterrupt:
                    return 130
                except Exception as exc:
                    if self._last_rendered_text is None or not _is_transient_fetch_error(exc):
                        raise
                    obs_status = "stale"
                    err_summary = " ".join(str(exc).splitlines()).strip() or type(exc).__name__
                    active_text = f"Stale view: {err_summary}\n{self._last_rendered_text}"
                    payload = last_payload
                else:
                    last_payload = frame.payload
                    payload = frame.payload
                    self._last_rendered_text = frame.rendered_human
                    if self._last_observation_status == "stale":
                        active_text = f"Recovered: observation healthy.\n{frame.rendered_human}"
                    else:
                        active_text = frame.rendered_human
                    terminal = bool(frame.terminal)
                    if terminal and not _is_reliable_terminal_payload(payload):
                        terminal = False
                        obs_status = "stale"
                self._last_observation_status = obs_status

                rc = self._render_frame(payload, active_text, terminal=terminal, status=obs_status)
                if rc is not None:
                    return rc
                if terminal:
                    return 0
                if self._max_iterations is not None and iterations >= self._max_iterations:
                    return 0
                wait_rc = self._wait_interval(active_text, animate=not terminal)
                if wait_rc is not None:
                    return wait_rc
            return 0
        except KeyboardInterrupt:
            return 130
        finally:
            if self._canvas is not None:
                self._canvas.close()
                self._canvas = None


__all__ = (
    "ANSI_CLEAR_TO_END",
    "ANSI_HIDE_CURSOR",
    "ANSI_RESTORE_CURSOR",
    "ASCII_FRAMES",
    "BRAILLE_FRAMES",
    "SPINNER_INTERVAL_SECONDS",
    "AnsiCanvas",
    "WatchFrame",
    "WatchLoop",
    "can_use_ansi_canvas",
    "canonical_payload_signature",
)
