"""Delay-gated transient stderr activity indicators for slow interactive qexp CLI commands."""

from __future__ import annotations

import argparse
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any, TextIO

from .output.components import SPINNER_INTERVAL_SECONDS, StatusSpinner
from .output.primitives import is_ascii_mode
from .output.style import should_use_color

DEFAULT_DELAY_SECONDS: float = 0.15

STDERR_LOCK = threading.RLock()
_ACTIVE_INDICATORS: list[ActivityIndicator] = []


def _stream_is_tty(stream: TextIO) -> bool:
    isatty = getattr(stream, "isatty", None)
    if not callable(isatty):
        return False
    try:
        return bool(isatty())
    except (OSError, ValueError):
        return False


def activity_enabled(
    *,
    args: argparse.Namespace | None = None,
    output_format: str = "human",
    quiet: bool = False,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> bool:
    """Return whether transient stderr activity feedback is permitted on this invocation.

    Requires human format, non-quiet mode, BOTH stdout and stderr connected to a TTY,
    and color-eligible stderr (respecting NO_COLOR and TERM=dumb).
    """
    if args is not None:
        output_format = str(getattr(args, "format", output_format))
        quiet = bool(getattr(args, "quiet", quiet))
    if output_format != "human" or quiet:
        return False
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr
    if not (_stream_is_tty(out_stream) and _stream_is_tty(err_stream)):
        return False
    return should_use_color(stream=err_stream, output_format=output_format)


@contextmanager
def suspend_active_activity() -> Iterator[None]:
    """Pause and clear all active in-process activity indicators around interactive stderr I/O."""
    with STDERR_LOCK:
        active = list(_ACTIVE_INDICATORS)
        for indicator in active:
            indicator._pause_locked()
    try:
        yield
    finally:
        with STDERR_LOCK:
            for indicator in reversed(active):
                indicator._resume_locked()


class ActivityIndicator:
    """Delay-gated single-line stderr spinner / step progress bar for slow CLI operations."""

    def __init__(
        self,
        message: str,
        *,
        args: argparse.Namespace | None = None,
        enabled: bool | None = None,
        delay_seconds: float = DEFAULT_DELAY_SECONDS,
        background: bool = False,
        stream: TextIO | None = None,
        stdout: TextIO | None = None,
        ascii_mode: bool | None = None,
        width: int | None = None,
        interval_seconds: float = SPINNER_INTERVAL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        err_stream = sys.stderr if stream is None else stream
        if enabled is None:
            is_enabled = activity_enabled(args=args, stdout=stdout, stderr=err_stream)
        else:
            is_enabled = bool(enabled)
        resolved_ascii = is_ascii_mode({}, stream=err_stream) if ascii_mode is None else bool(ascii_mode)
        self.enabled = is_enabled
        self._background = bool(background) and is_enabled
        self._clock = clock
        self._interval_seconds = interval_seconds
        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._suspended = 0
        self._closed = False
        self._spinner = StatusSpinner(
            message,
            stream=err_stream,
            color=is_enabled,
            ascii_mode=resolved_ascii,
            width=width,
            interval_seconds=interval_seconds,
            delay_seconds=delay_seconds,
            clock=clock,
        )

    def _pause_locked(self) -> None:
        self._suspended += 1
        self._spinner.clear()

    def _resume_locked(self) -> None:
        if self._suspended > 0:
            self._suspended -= 1

    def publish(self, message: str, *, step: int | None = None, total: int | None = None) -> None:
        """Update status state purely in memory without performing any terminal I/O."""
        if not self.enabled or self._closed:
            return
        with self._state_lock:
            self._spinner.set_status(message, step=step, total=total)

    def update(
        self,
        message: str,
        *,
        step: int | None = None,
        total: int | None = None,
        render_now: bool = True,
    ) -> None:
        """Update status state and optionally render immediately in cooperative mode."""
        if not self.enabled or self._closed:
            return
        with self._state_lock:
            self._spinner.set_status(message, step=step, total=total)
        if render_now and not self._background:
            self._render_if_active()

    def _render_if_active(self, now: float | None = None) -> None:
        if not self.enabled or self._closed:
            return
        with STDERR_LOCK:
            if self._closed or self._suspended > 0 or not self._spinner.enabled:
                return
            with self._state_lock:
                self._spinner.render(now)

    def sleep(self, delay: float, *, sleep_fn: Callable[[float], None] | None = None) -> None:
        """Sleep for ``delay`` seconds while cooperatively animating when enabled."""
        active_sleep = time.sleep if sleep_fn is None else sleep_fn
        if not self.enabled or self._closed or delay <= 0:
            active_sleep(delay)
            return
        deadline = self._clock() + delay
        while True:
            now = self._clock()
            self._render_if_active(now)
            remaining = deadline - now
            if remaining <= 0:
                return
            active_sleep(min(self._interval_seconds, remaining))

    @contextmanager
    def suspend(self) -> Iterator[None]:
        """Pause and erase this indicator for the duration of a stderr prompt or notice."""
        with STDERR_LOCK:
            self._pause_locked()
        try:
            yield
        finally:
            with STDERR_LOCK:
                self._resume_locked()

    def status_callback(
        self,
        mapper: Callable[[Mapping[str, Any]], tuple[str, int | None, int | None] | None],
        *,
        in_memory_only: bool = False,
    ) -> Callable[[Mapping[str, Any]], None]:
        """Return a resilient callback mapping structured domain events to spinner updates."""

        def _handle(event: Mapping[str, Any]) -> None:
            if not self.enabled or self._closed:
                return
            try:
                mapped = mapper(event)
                if mapped is None:
                    return
                msg, step, total = mapped
                if in_memory_only:
                    self.publish(msg, step=step, total=total)
                else:
                    self.update(msg, step=step, total=total)
            except Exception:
                return

        return _handle

    def _ticker_loop(self) -> None:
        while not self._stop_event.is_set():
            self._render_if_active()
            if not self._spinner.enabled:
                return
            self._stop_event.wait(self._interval_seconds)

    def __enter__(self) -> ActivityIndicator:
        if not self.enabled:
            return self
        with STDERR_LOCK:
            _ACTIVE_INDICATORS.append(self)
        if self._background:
            self._thread = threading.Thread(
                target=self._ticker_loop,
                name="qexp-cli-activity",
                daemon=True,
            )
            self._thread.start()
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self._closed = True
        self._stop_event.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            # Join outside STDERR_LOCK to prevent deadlocking with a blocked render.
            thread.join(timeout=1.0)
        with STDERR_LOCK:
            try:
                _ACTIVE_INDICATORS.remove(self)
            except ValueError:
                pass
            self._spinner.clear()


def safe_emit_status(
    on_status: Callable[[Mapping[str, Any]], None] | None,
    payload: Mapping[str, Any],
) -> None:
    """Invoke an optional status callback without letting presentation errors abort domain work."""
    if on_status is None:
        return
    try:
        on_status(payload)
    except Exception:
        return


def format_readiness_status(event: Mapping[str, Any]) -> tuple[str, int | None, int | None] | None:
    phase = str(event.get("phase") or "")
    if phase == "handshake":
        return ("Starting local agent…", None, None)
    if phase == "readiness":
        total = event.get("total_count")
        ready = event.get("ready_count")
        agent_state = str(event.get("agent_state") or "")
        if isinstance(total, int) and total > 0 and isinstance(ready, int):
            if ready >= total:
                return ("Waiting for agent readiness…", None, None)
            return (f"Reconciling projects ({ready}/{total} ready)…", ready, total)
        if agent_state and agent_state != "active":
            return ("Waiting for local agent startup…", None, None)
        return ("Waiting for local agent readiness…", None, None)
    return None


def format_agent_lifecycle_status(event: Mapping[str, Any]) -> tuple[str, int | None, int | None] | None:
    phase = str(event.get("phase") or "")
    pid = event.get("pid")
    if phase == "preparing":
        return ("Preparing project…", None, None)
    if phase == "stopping":
        label = f"Stopping local agent (PID {pid})…" if isinstance(pid, int) else "Stopping local agent…"
        return (label, None, None)
    if phase == "idle_job_cleanup":
        return ("Waiting for idle job cleanup…", None, None)
    if phase == "writer_capture":
        return ("Waiting for active writer capture…", None, None)
    if phase == "drain_blockers":
        return ("Checking machine drain blockers…", None, None)
    if phase == "starting" or phase == "handshake":
        return ("Starting local agent…", None, None)
    if phase == "verifying":
        return ("Verifying agent startup…", None, None)
    if phase == "draining":
        active = event.get("active_count")
        if isinstance(active, int) and active > 0:
            return (f"Waiting for local drain ({active} active)…", None, None)
        return ("Waiting for local drain…", None, None)
    if phase == "readiness":
        return format_readiness_status(event)
    return None


def format_wait_status(event: Mapping[str, Any], *, label: str) -> tuple[str, int | None, int | None] | None:
    mode = str(event.get("mode") or "")
    if mode == "single":
        phase = event.get("phase")
        if isinstance(phase, str) and phase:
            return (f"Waiting for {label} ({phase})…", None, None)
        return (f"Waiting for {label}…", None, None)
    if mode == "multi":
        settled = event.get("settled")
        total = event.get("total")
        counts = event.get("phase_counts")
        parts: list[str] = []
        if isinstance(counts, Mapping):
            for key in ("running", "queued", "blocked"):
                val = counts.get(key)
                if isinstance(val, int) and val > 0:
                    parts.append(f"{val} {key}")
        detail = f" ({', '.join(parts)})" if parts else ""
        if isinstance(settled, int) and isinstance(total, int) and total > 0:
            return (f"Waiting for {label}{detail}…", settled, total)
        return (f"Waiting for {label}{detail}…", None, None)
    return None


def format_bulk_status(verb: str, event: Mapping[str, Any]) -> tuple[str, int | None, int | None] | None:
    phase = str(event.get("phase") or "")
    if phase == "discovering":
        return (f"Finding tasks to {verb.lower()}…", None, None)
    if phase == "progress":
        completed = event.get("completed")
        total = event.get("total")
        if isinstance(completed, int) and isinstance(total, int) and total > 0:
            return (f"{verb}…", completed, total)
    return (f"{verb}…", None, None)


__all__ = [
    "ActivityIndicator",
    "DEFAULT_DELAY_SECONDS",
    "STDERR_LOCK",
    "activity_enabled",
    "format_agent_lifecycle_status",
    "format_bulk_status",
    "format_readiness_status",
    "format_wait_status",
    "safe_emit_status",
    "suspend_active_activity",
]
