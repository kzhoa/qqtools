"""Continuous Task observation commands for qexp."""

from __future__ import annotations

import errno
import sys
import time
from collections.abc import Callable, Mapping
from typing import Any, TextIO

from .. import observer
from ..cli.output import CliOutput, OutputKind, render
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
    observer_attempt_id: str | None = None,
    project_line: str | None = None,
    on_first_frame_rendered: Callable[[], None] | None = None,
    stdout: TextIO = sys.stdout,
    stderr: TextIO | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Refresh one compact Task frame until terminal or interruption."""
    if bool(getattr(stdout, "closed", False)):
        return 0
    active_stderr = sys.stderr if stderr is None else stderr
    renderer = WatchRenderer(stdout=stdout, stderr=active_stderr)
    seen_observer_attempt = False
    has_rendered_frame = False
    observation_failures = 0
    wait_notice_key: tuple[Any, ...] | None = None
    terminal_notice_key: tuple[Any, ...] | None = None
    eta_tracker = ProgressEtaTracker()

    def inspect_watch_task() -> Mapping[str, Any]:
        nonlocal observation_failures, wait_notice_key
        while True:
            try:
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
                sleep(interval_seconds)
                continue
            observation_failures = 0
            wait_notice_key = None
            return payload

    try:
        while True:
            payload = inspect_watch_task()
            if observer_attempt_id is not None:
                selected = payload.get("selected_attempt")
                selected_id = selected.get("attempt_id") if isinstance(selected, dict) else None
                if selected_id is not None and selected_id != observer_attempt_id:
                    return 0
                if selected_id is None and seen_observer_attempt:
                    return 0
                seen_observer_attempt |= selected_id == observer_attempt_id
            presentation: dict[str, object] = {"details": details} if details else {}
            if project_line is not None:
                presentation["project_line"] = project_line
            safe_payload = sanitize_payload_for_frame(payload)
            obs, ver = resolve_task_progress(safe_payload)
            selected = safe_payload.get("selected_attempt")
            attempt_id = selected.get("attempt_id") if isinstance(selected, Mapping) else None
            eta_seconds = eta_tracker.update(
                obs,
                progress_version=ver,
                attempt_id=attempt_id if isinstance(attempt_id, str) else None,
            )
            if eta_seconds is not None:
                presentation["eta_seconds"] = eta_seconds
            frame = render(CliOutput(OutputKind.TASK_WATCH, safe_payload, presentation), "human")
            try:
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
            sleep(interval_seconds)
    finally:
        renderer.close()


__all__ = ["watch_task"]
