"""Continuous Task observation commands for qexp."""

from __future__ import annotations

import errno
import sys
import time
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, nullcontext
from typing import Any, TextIO

from .. import observer
from ..cli.output import CliOutput, OutputKind, render
from ..cli.output.components import SPINNER_INTERVAL_SECONDS, Spinner
from ..cli.output.primitives import is_ascii_mode
from ..cli.output.task import resolve_task_progress
from ..progress_format import ProgressEtaTracker
from .logs import (
    _FOLLOW_OBSERVATION_RETRIES,
    _notice,
    _terminal_exit_notice,
    _terminal_follow_notice,
    _terminal_notice_key,
)
from .watch_renderer import WatchRenderer, sanitize_payload_for_frame


def watch_task(
    cfg: Any,
    task_id: str,
    *,
    interval_seconds: int | float = 2,
    details: bool = False,
    follow_retries: bool = False,
    project_line: str | None = None,
    on_first_frame_rendered: Callable[[], None] | None = None,
    on_initial_poll: Callable[[], AbstractContextManager[Any]] | None = None,
    stdout: TextIO = sys.stdout,
    stderr: TextIO | None = None,
    sleep: Callable[[float], None] | None = None,
) -> int:
    """Refresh one compact Task frame until terminal or interruption."""
    if bool(getattr(stdout, "closed", False)):
        return 0
    active_stderr = sys.stderr if stderr is None else stderr
    active_sleep = time.sleep if sleep is None else sleep
    allow_subticks = sleep is None
    renderer = WatchRenderer(stdout=stdout, stderr=active_stderr)
    has_rendered_frame = False
    observation_failures = 0
    wait_notice_key: tuple[Any, ...] | None = None
    terminal_notice_key: tuple[Any, ...] | None = None
    eta_tracker = ProgressEtaTracker()
    ascii_mode = is_ascii_mode({})
    spinner = Spinner(color=renderer._color_enabled, ascii_mode=ascii_mode)

    def _spinner_active() -> bool:
        return renderer._backend != "append" and renderer._color_enabled

    def _build_watch_presentation(eta_seconds: float | None, *, allow_spinner: bool = True) -> dict[str, object]:
        presentation: dict[str, object] = {"details": details} if details else {}
        if project_line is not None:
            presentation["project_line"] = project_line
        if eta_seconds is not None:
            presentation["eta_seconds"] = eta_seconds
        if allow_spinner and _spinner_active():
            presentation["spinner_enabled"] = True
            presentation["spinner_step"] = spinner.step()
            presentation["ascii"] = ascii_mode
        return presentation

    def inspect_watch_task(*, is_first_frame: bool = False) -> Mapping[str, Any]:
        nonlocal observation_failures, wait_notice_key
        first_attempt = is_first_frame
        while True:
            poll_ctx = on_initial_poll() if (first_attempt and on_initial_poll is not None) else nullcontext()
            first_attempt = False
            try:
                with poll_ctx:
                    payload = observer.inspect_current_task(cfg, task_id)
            except observer.CurrentObservationError as exc:
                observation_failures += 1
                if observation_failures > _FOLLOW_OBSERVATION_RETRIES:
                    raise
                key = ("observation-error", type(exc).__name__, str(exc))
                if wait_notice_key != key:
                    _notice(
                        active_stderr,
                        f"Task {task_id!r} observation is temporarily inconsistent; retrying selection.",
                    )
                    wait_notice_key = key
                active_sleep(interval_seconds)
                continue
            observation_failures = 0
            wait_notice_key = None
            return payload

    try:
        first_frame = True
        while True:
            payload = inspect_watch_task(is_first_frame=first_frame)
            first_frame = False
            safe_payload = sanitize_payload_for_frame(payload)
            obs, ver = resolve_task_progress(safe_payload)
            selected = safe_payload.get("selected_attempt")
            attempt_id = selected.get("attempt_id") if isinstance(selected, Mapping) else None
            eta_seconds = eta_tracker.update(
                obs,
                progress_version=ver,
                attempt_id=attempt_id if isinstance(attempt_id, str) else None,
            )
            plain_frame = render(
                CliOutput(
                    OutputKind.TASK_WATCH,
                    safe_payload,
                    _build_watch_presentation(eta_seconds, allow_spinner=False),
                ),
                "human",
            )
            frame = (
                render(
                    CliOutput(
                        OutputKind.TASK_WATCH,
                        safe_payload,
                        _build_watch_presentation(eta_seconds, allow_spinner=True),
                    ),
                    "human",
                )
                if _spinner_active()
                else plain_frame
            )
            try:
                if frame != plain_frame and getattr(renderer.render, "__func__", None) is WatchRenderer.render:
                    renderer.render(payload, frame, fallback_frame=plain_frame)
                else:
                    renderer.render(payload, frame)
                if not has_rendered_frame:
                    has_rendered_frame = True
                    if on_first_frame_rendered is not None:
                        on_first_frame_rendered()
            except BrokenPipeError:
                return 0
            except OSError as exc:
                if exc.errno == errno.EPIPE:
                    return 0
                raise
            except ValueError as exc:
                if bool(getattr(stdout, "closed", False)) or "closed file" in str(exc).lower():
                    return 0
                raise
            is_terminal = bool(payload.get("terminal"))
            is_transition = payload.get("observation_reason") == "concurrent_transition"
            if is_terminal and not is_transition:
                if not follow_retries:
                    _notice(active_stderr, _terminal_exit_notice(payload))
                    return 0
                key = _terminal_notice_key(payload)
                if terminal_notice_key != key:
                    _notice(active_stderr, _terminal_follow_notice(payload))
                    terminal_notice_key = key
            elif not is_transition:
                terminal_notice_key = None
            if (
                _spinner_active()
                and allow_subticks
                and payload.get("phase") == "running"
                and not is_terminal
                and interval_seconds > SPINNER_INTERVAL_SECONDS
            ):
                deadline = time.monotonic() + float(interval_seconds)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    if not _spinner_active():
                        active_sleep(remaining)
                        break
                    active_sleep(min(SPINNER_INTERVAL_SECONDS, remaining))
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    if not _spinner_active():
                        active_sleep(remaining)
                        break
                    tick_frame = render(
                        CliOutput(
                            OutputKind.TASK_WATCH,
                            safe_payload,
                            _build_watch_presentation(eta_seconds, allow_spinner=True),
                        ),
                        "human",
                    )
                    try:
                        if (
                            tick_frame != plain_frame
                            and getattr(renderer.render, "__func__", None) is WatchRenderer.render
                        ):
                            renderer.render(payload, tick_frame, fallback_frame=plain_frame)
                        else:
                            renderer.render(payload, tick_frame)
                    except BrokenPipeError:
                        return 0
                    except OSError as exc:
                        if exc.errno == errno.EPIPE:
                            return 0
                        raise
            else:
                active_sleep(interval_seconds)
    finally:
        renderer.close()


__all__ = ["watch_task"]
