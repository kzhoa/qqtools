"""Delay-gated transient stderr activity indicator for slow interactive CLI commands."""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import TextIO

from .io_ux import stream_is_tty, stream_prefers_unicode

DEFAULT_DELAY_SECONDS: float = 0.15
DEFAULT_INTERVAL_SECONDS: float = 0.12

BRAILLE_FRAMES: tuple[str, ...] = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
ASCII_FRAMES: tuple[str, ...] = ("|", "/", "-", "\\")
ERASE_LINE_SEQ: str = "\r\x1b[2K"

_STDERR_LOCK = threading.RLock()
_ACTIVE_INDICATORS: list[ActivityIndicator] = []


def activity_enabled(
    *,
    output_format: str = "human",
    quiet: bool = False,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    env: Mapping[str, str] | None = None,
    is_tty: bool | None = None,
) -> bool:
    """Return True only when transient stderr spinner output is permitted.

    Requires human output, non-quiet mode, NO_COLOR unset, TERM != ``dumb``,
    and both ``stdout`` and ``stderr`` connected to TTYs (unless ``is_tty``
    is explicitly provided for deterministic tests).
    """
    if output_format != "human" or quiet:
        return False
    env_map = os.environ if env is None else env
    if env_map.get("NO_COLOR"):
        return False
    if env_map.get("TERM") == "dumb":
        return False
    if is_tty is not None:
        return bool(is_tty)
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr
    return stream_is_tty(out_stream) and stream_is_tty(err_stream)


@contextmanager
def suspend_active_activity() -> Iterator[None]:
    """Pause and erase all active in-process indicators around interactive stderr I/O."""
    with _STDERR_LOCK:
        active = list(_ACTIVE_INDICATORS)
        for indicator in active:
            indicator._pause_locked()
    try:
        yield
    finally:
        with _STDERR_LOCK:
            for indicator in reversed(active):
                indicator._resume_locked()


class ActivityIndicator:
    """150ms delay-gated single-line stderr spinner with prompt suspension and cleanup."""

    def __init__(
        self,
        message: str = "",
        *,
        delay_seconds: float = DEFAULT_DELAY_SECONDS,
        interval_seconds: float = DEFAULT_INTERVAL_SECONDS,
        enabled: bool | None = None,
        output_format: str = "human",
        quiet: bool = False,
        stdout: TextIO | None = None,
        stderr: TextIO | None = None,
        env: Mapping[str, str] | None = None,
        is_tty: bool | None = None,
        ascii_mode: bool | None = None,
        color: bool | None = None,
        background: bool = True,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        env_map = os.environ if env is None else env
        self._stdout = sys.stdout if stdout is None else stdout
        self._stderr = sys.stderr if stderr is None else stderr
        self._enabled = (
            activity_enabled(
                output_format=output_format,
                quiet=quiet,
                stdout=self._stdout,
                stderr=self._stderr,
                env=env_map,
                is_tty=is_tty,
            )
            if enabled is None
            else bool(enabled)
        )
        self._delay_seconds = max(0.0, float(delay_seconds))
        self._interval_seconds = max(0.01, float(interval_seconds))
        self._ascii_mode = not stream_prefers_unicode(self._stderr, env_map) if ascii_mode is None else bool(ascii_mode)
        self._color = self._enabled if color is None else bool(color)
        self._background = bool(background) and self._enabled
        self._clock = clock
        self._sleep = sleep
        self._frames = ASCII_FRAMES if self._ascii_mode else BRAILLE_FRAMES

        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._message = str(message)
        self._started_at: float | None = None
        self._frame_index = 0
        self._suspended = 0
        self._visible = False
        self._closed = False
        self._active_registered = False

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def visible(self) -> bool:
        return self._visible

    def _safe_write(self, text: str) -> None:
        try:
            self._stderr.write(text)
            self._stderr.flush()
        except (OSError, ValueError):
            pass

    def _erase_locked(self) -> None:
        if self._visible:
            self._safe_write(ERASE_LINE_SEQ)
            self._visible = False

    def _pause_locked(self) -> None:
        self._suspended += 1
        self._erase_locked()

    def _resume_locked(self) -> None:
        if self._suspended > 0:
            self._suspended -= 1

    def update(self, message: str, *, render_now: bool = False) -> None:
        """Update spinner status text and optionally render if past the delay gate."""
        if not self._enabled or self._closed:
            return
        with self._state_lock:
            self._message = str(message)
        if render_now:
            self.tick()

    def tick(self, now: float | None = None) -> bool:
        """Advance and render one frame when enabled, unsuspended, and past delay gate."""
        if not self._enabled or self._closed:
            return False
        current = self._clock() if now is None else float(now)
        with _STDERR_LOCK:
            if self._closed or self._suspended > 0:
                return False
            with self._state_lock:
                if self._started_at is None:
                    self._started_at = current
                if (current - self._started_at) < self._delay_seconds:
                    return False
                glyph = self._frames[self._frame_index % len(self._frames)]
                self._frame_index += 1
                msg = self._message
            styled_glyph = f"\x1b[32m{glyph}\x1b[0m" if self._color else glyph
            line = f"{ERASE_LINE_SEQ}{styled_glyph} {msg}" if msg else f"{ERASE_LINE_SEQ}{styled_glyph}"
            self._safe_write(line)
            self._visible = True
            return True

    def start(self) -> ActivityIndicator:
        """Start delay tracking and optional background animation thread."""
        if not self._enabled:
            return self
        with _STDERR_LOCK:
            with self._state_lock:
                if self._closed:
                    return self
                if self._started_at is None:
                    self._started_at = self._clock()
                if not self._active_registered:
                    _ACTIVE_INDICATORS.append(self)
                    self._active_registered = True
                if self._background and self._thread is None:
                    self._stop_event.clear()
                    thread = threading.Thread(target=self._ticker_loop, name="qexp-cli-activity", daemon=True)
                    self._thread = thread
                    # Start inside _state_lock so stop() never sees an unstarted Thread.
                    thread.start()
        return self

    def stop(self) -> None:
        """Stop animation, join background thread, and erase any rendered line."""
        with self._state_lock:
            self._closed = True
            self._stop_event.set()
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        with _STDERR_LOCK:
            if self._active_registered:
                try:
                    _ACTIVE_INDICATORS.remove(self)
                except ValueError:
                    pass
                self._active_registered = False
            self._erase_locked()

    def _wait_step(self, seconds: float) -> None:
        if self._sleep is not None:
            self._sleep(seconds)
        else:
            self._stop_event.wait(seconds)

    def _ticker_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._state_lock:
                if self._closed:
                    return
                started = self._started_at
                delay = self._delay_seconds
            if started is not None:
                remaining_delay = (started + delay) - self._clock()
                if remaining_delay > 0:
                    self._wait_step(remaining_delay)
                    continue
            self.tick()
            if self._stop_event.is_set():
                return
            self._wait_step(self._interval_seconds)

    @contextmanager
    def suspend(self) -> Iterator[None]:
        """Pause and erase the spinner around interactive prompts or stderr notices."""
        with _STDERR_LOCK:
            self._pause_locked()
        try:
            yield
        finally:
            with _STDERR_LOCK:
                self._resume_locked()

    def __enter__(self) -> ActivityIndicator:
        return self.start()

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.stop()


__all__ = (
    "ASCII_FRAMES",
    "BRAILLE_FRAMES",
    "DEFAULT_DELAY_SECONDS",
    "DEFAULT_INTERVAL_SECONDS",
    "ERASE_LINE_SEQ",
    "ActivityIndicator",
    "activity_enabled",
    "suspend_active_activity",
)
