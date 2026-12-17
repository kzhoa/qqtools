"""Shared human-output UI components used across qexp CLI families."""

from __future__ import annotations

import math
import os
import sys
import time
from collections.abc import Callable, Sequence
from typing import TextIO

from ..project_presentation import encode_display_text
from .primitives import _display_width, _truncate_text
from .style import BOLD, CYAN, GREEN, RED, YELLOW, style_bold, style_dim, style_text, style_warning

_LED_BY_STATE: dict[str, tuple[str, str | None]] = {
    "running": ("●", GREEN),
    "starting": ("●", CYAN),
    "ready": ("●", GREEN),
    "healthy": ("●", GREEN),
    "active": ("●", GREEN),
    "online": ("●", GREEN),
    "succeeded": ("✓", GREEN),
    "completed": ("✓", GREEN),
    "degraded": ("●", YELLOW),
    "draining": ("●", YELLOW),
    "paused": ("●", YELLOW),
    "unknown": ("●", YELLOW),
    "blocked": ("●", RED),
    "unverified": ("●", RED),
    "failed": ("●", RED),
    "error": ("●", RED),
    "stopped": ("○", None),
    "inactive": ("○", None),
    "disabled": ("○", None),
    "idle": ("○", None),
    "free": ("○", None),
}

_ASCII_MARKER_BY_STATE: dict[str, tuple[str, str | None]] = {
    "succeeded": ("[ok]", GREEN),
    "completed": ("[ok]", GREEN),
}

BRAILLE_FRAMES: tuple[str, ...] = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
ASCII_FRAMES: tuple[str, ...] = ("|", "/", "-", "\\")
SPINNER_GLYPHS: frozenset[str] = frozenset((*BRAILLE_FRAMES, *ASCII_FRAMES))
SPINNER_INTERVAL_SECONDS: float = 0.12


def format_version_label(version: str) -> str:
    """Render a validated version string with a leading ``v`` for numeric versions."""
    text = encode_display_text(version)
    if text and text[0].isdigit():
        return f"v{text}"
    return text


def status_marker_glyph(state: str, *, ascii_mode: bool) -> str:
    """Return the unstyled status marker glyph for ``state`` (empty if none applies)."""
    key = state.strip().lower()
    entry = _ASCII_MARKER_BY_STATE.get(key) if ascii_mode else _LED_BY_STATE.get(key)
    return entry[0] if entry is not None else ""


def status_led(state: str, *, color: bool, ascii_mode: bool) -> str:
    """Return a status marker plus trailing space for colored TTY output.

    Live states use a 1-character Unicode LED (``●``/``○``) and are omitted in ASCII/non-TTY
    modes; completed states (``succeeded``/``completed``) use green ``✓`` in Unicode TTY and
    degrade to ``[ok]`` in colored ASCII TTY.
    """
    if not color:
        return ""
    key = state.strip().lower()
    entry = _ASCII_MARKER_BY_STATE.get(key) if ascii_mode else _LED_BY_STATE.get(key)
    if entry is None:
        return ""
    glyph, ansi = entry
    if ansi is None:
        return f"{style_dim(glyph, color=True)} "
    return f"{style_text(glyph, ansi, color=True)} "


def spinner_glyph(step: int, *, ascii_mode: bool) -> str:
    """Return the unstyled 1-character spinner glyph for ``step`` in Unicode or ASCII mode."""
    frames = ASCII_FRAMES if ascii_mode else BRAILLE_FRAMES
    return frames[step % len(frames)]


def spinner_frame(
    step: int,
    *,
    color: bool,
    ascii_mode: bool,
    ansi_code: str | None = GREEN,
) -> str:
    """Return a styled spinner glyph for colored TTY output, or ``""`` when uncolored."""
    if not color:
        return ""
    return style_text(spinner_glyph(step, ascii_mode=ascii_mode), ansi_code, color=True)


class Spinner:
    """Clock-driven, thread-free spinner frame selector for live Task watch and wait loops."""

    def __init__(
        self,
        *,
        interval_seconds: float = SPINNER_INTERVAL_SECONDS,
        color: bool = False,
        ascii_mode: bool = False,
        ansi_code: str | None = GREEN,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        self.interval_seconds = float(interval_seconds)
        self.color = color
        self.ascii_mode = ascii_mode
        self.ansi_code = ansi_code
        self._clock = clock
        self._started_at = clock()

    def step(self, now: float | None = None) -> int:
        """Return the monotonic frame index for ``now`` (or the current clock reading)."""
        current = self._clock() if now is None else now
        elapsed = max(0.0, current - self._started_at)
        return int(elapsed / self.interval_seconds)

    def frame(self, now: float | None = None) -> str:
        """Return the styled spinner frame for ``now`` (empty string when uncolored)."""
        return spinner_frame(
            self.step(now),
            color=self.color,
            ascii_mode=self.ascii_mode,
            ansi_code=self.ansi_code,
        )


class StatusSpinner:
    """Single-line stderr spinner driven synchronously during blocking CLI waits."""

    def __init__(
        self,
        message: str,
        *,
        stream: TextIO | None = None,
        color: bool = False,
        ascii_mode: bool = False,
        width: int | None = None,
        interval_seconds: float = SPINNER_INTERVAL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.message = message
        self.stream = sys.stderr if stream is None else stream
        self.enabled = bool(color)
        self.ascii_mode = ascii_mode
        self.width = width
        self._spinner = Spinner(
            interval_seconds=interval_seconds,
            color=color,
            ascii_mode=ascii_mode,
            clock=clock,
        )
        self._clock = clock
        self._rendered = False

    def _columns(self) -> int:
        if isinstance(self.width, int) and self.width > 0:
            return self.width
        try:
            return max(1, os.get_terminal_size(self.stream.fileno()).columns)
        except (AttributeError, OSError, ValueError):
            return 80

    def render(self, now: float | None = None) -> None:
        """Write one single-row carriage-return spinner status line to ``self.stream``."""
        if not self.enabled:
            return
        step = self._spinner.step(now)
        glyph = spinner_frame(
            step,
            color=True,
            ascii_mode=self.ascii_mode,
            ansi_code=self._spinner.ansi_code,
        )
        if not glyph:
            return
        raw_glyph = spinner_glyph(step, ascii_mode=self.ascii_mode)
        # Keep the status strictly within one physical row (columns - 1) so \r\x1b[2K always erases cleanly.
        budget = self._columns() - 1 - _display_width(raw_glyph) - 1
        if budget <= 0:
            line = glyph
        else:
            display_message, truncated = _truncate_text(self.message, budget)
            if truncated and self.ascii_mode and display_message.endswith("…"):
                display_message = display_message[:-1] + "."
            line = f"{glyph} {style_dim(display_message, color=True)}"
        try:
            self.stream.write(f"\r\x1b[2K{line}")
            self.stream.flush()
            self._rendered = True
        except OSError:
            self.enabled = False

    def clear(self) -> None:
        """Erase the active spinner line so final output starts on a clean line."""
        if not self._rendered:
            return
        try:
            self.stream.write("\r\x1b[2K")
            self.stream.flush()
        except OSError:
            pass
        finally:
            self._rendered = False

    def sleep(self, delay: float, *, sleep_fn: Callable[[float], None] = time.sleep) -> None:
        """Sleep for ``delay`` seconds while animating the spinner when enabled."""
        if not self.enabled or delay <= 0:
            sleep_fn(delay)
            return
        deadline = self._clock() + delay
        while True:
            now = self._clock()
            self.render(now)
            remaining = deadline - now
            if remaining <= 0:
                return
            sleep_fn(min(self._spinner.interval_seconds, remaining))


def format_progress_bar(
    percent: float,
    *,
    width: int = 10,
    color: bool = False,
    ascii_mode: bool = False,
    pct_text: str | None = None,
) -> str:
    """Render a framed progress bar with an aligned percentage column."""
    if not isinstance(percent, (int, float)) or isinstance(percent, bool) or not math.isfinite(percent):
        clamped = 0.0
    else:
        clamped = max(0.0, min(100.0, float(percent)))
    raw_label = pct_text if pct_text is not None else f"{int(round(clamped))}%"
    if raw_label == "100.0%":
        raw_label = "100%"
    pct_col = f"{raw_label:>5}"
    is_complete = clamped >= 100.0 and raw_label != "<100%"

    if not ascii_mode:
        half_steps = round((clamped / 100.0) * width * 2)
        if raw_label == "<100%":
            half_steps = min(half_steps, width * 2 - 1)
        full_cells, has_half = divmod(max(0, min(width * 2, half_steps)), 2)
        filled = ("█" * full_cells) + ("▌" if has_half else "")
        empty = "░" * (width - full_cells - has_half)
    else:
        full_cells = round((clamped / 100.0) * width)
        if raw_label == "<100%":
            full_cells = min(full_cells, width - 1)
        full_cells = max(0, min(width, full_cells))
        filled = "#" * full_cells
        empty = "-" * (width - full_cells)

    fill_ansi = GREEN if is_complete else CYAN
    pct_ansi = f"{BOLD}{fill_ansi}"
    bar = (
        f"{style_dim('[', color=color)}"
        f"{style_text(filled, fill_ansi, color=color)}"
        f"{style_dim(empty, color=color)}"
        f"{style_dim(']', color=color)}"
    )
    styled_pct_col = style_text(pct_col, pct_ansi, color=color)
    return f"{bar} {styled_pct_col}"


def format_project_header(
    header: str,
    *,
    width: int = 120,
    color: bool = False,
    wrap: bool = False,
) -> str:
    """Format a ``Project:`` header line, optionally wrapping long headers."""
    if header.startswith("Project: "):
        rest = header[len("Project: ") :]
        if wrap and width > 0 and _display_width(header) >= width:
            return f"{style_bold('Project:', color=color)}\n  {rest}"
        return f"{style_bold('Project:', color=color)} {rest}"
    return style_bold(header, color=color)


def format_path_prompt_block(
    heading: str,
    paths: Sequence[tuple[str | None, str]],
    question: str,
    *,
    color: bool = False,
    ascii_mode: bool = False,
) -> str:
    """Render an interactive confirmation block with tree-rail path connectors."""
    top = "+- " if ascii_mode else "┌─ "
    mid = "|- " if ascii_mode else "├─ "
    bot = "`- " if ascii_mode else "└─ "
    lines = [heading]
    for idx, (label, path) in enumerate(paths):
        conn = style_dim(top if idx == 0 else mid, color=color)
        lbl = style_dim(f"{label}: ", color=color) if label else ""
        p = style_text(path, CYAN, color=color)
        lines.append(f"  {conn}{lbl}{p}")

    bot_conn = style_dim(bot, color=color)
    styled_question = question
    for suffix in ("[y/N] ", "[Y/n] ", "[y/N]", "[Y/n]"):
        if question.endswith(suffix):
            prefix = question[: -len(suffix)]
            styled_question = f"{prefix}{style_dim(suffix, color=color)}"
            break
    lines.append(f"  {bot_conn}{styled_question}")
    return "\n".join(lines)


def cue_line(
    text: str,
    *,
    tone: str = "advisory",
    color: bool,
    ascii_mode: bool,
) -> str:
    """Render an indented secondary cue line with a single-character tinted arrow."""
    arrow = "->" if ascii_mode else "↳"
    if tone == "blocking":
        styled_arrow = style_text(arrow, RED, color=color)
    elif tone == "info":
        styled_arrow = style_dim(arrow, color=color)
    else:
        styled_arrow = style_warning(arrow, color=color)
    return f"  {styled_arrow} {text}"


def version_mismatch_cue_lines(
    cli_version: str,
    *,
    restart_cmd: str,
    width: int,
    color: bool,
    ascii_mode: bool,
) -> list[str]:
    """Render a restrained CLI/Agent version-mismatch cue that wraps cleanly when narrow."""
    arrow = "->" if ascii_mode else "↳"
    dash = "--" if ascii_mode else "—"
    cli_label = format_version_label(cli_version)
    plain_cue = f"  {arrow} CLI is {cli_label} {dash} run {restart_cmd} to switch"
    if _display_width(plain_cue) < width:
        return [
            f"  {style_warning(arrow, color=color)} CLI is {style_bold(cli_label, color=color)} "
            f"{style_dim(f'{dash} run', color=color)} {restart_cmd} {style_dim('to switch', color=color)}"
        ]
    return [
        f"  {style_warning(arrow, color=color)} CLI is {style_bold(cli_label, color=color)} "
        f"{style_dim(f'{dash} restart to switch:', color=color)}",
        f"    {restart_cmd}",
    ]


def wrap_joined_segments(
    parts: Sequence[str],
    *,
    width: int,
    color: bool,
) -> list[str]:
    """Join short metadata segments with `` · `` and wrap cleanly on segment boundaries."""
    if not parts:
        return []
    sep_plain = " · "
    sep_styled = style_dim(sep_plain, color=color)
    sep_width = _display_width(sep_plain)
    lines: list[str] = []
    current: list[str] = []
    current_width = 0
    for part in parts:
        part_width = _display_width(part)
        if current and current_width + sep_width + part_width >= width:
            lines.append(sep_styled.join(current))
            current = [part]
            current_width = part_width
        else:
            current_width = (current_width + sep_width + part_width) if current else part_width
            current.append(part)
    if current:
        lines.append(sep_styled.join(current))
    return lines


def agent_hero_line(
    state: str,
    *,
    subject: str = "qexp agent",
    version: str | None = None,
    pid: int | None = None,
    unknown_version: bool = False,
    suffix: str | None = None,
    color: bool,
    ascii_mode: bool,
) -> str:
    """Render a monochrome-first agent status hero line with a 1-character TTY LED."""
    version_part = f" {format_version_label(version)}" if version is not None else ""
    state_word = style_dim(state, color=color) if state == "stopped" else state
    dot = status_led(state, color=color, ascii_mode=ascii_mode)
    parts = [f"{style_bold(subject, color=color)}{version_part}", f"{dot}{state_word}"]
    if pid is not None:
        parts.append(style_dim(f"PID {pid}", color=color))
    if unknown_version:
        parts.append(style_dim("(version unknown)", color=color))
    if suffix:
        parts.append(style_dim(suffix, color=color))
    return "  ".join(parts)


__all__ = [
    "ASCII_FRAMES",
    "BRAILLE_FRAMES",
    "SPINNER_GLYPHS",
    "SPINNER_INTERVAL_SECONDS",
    "Spinner",
    "StatusSpinner",
    "agent_hero_line",
    "cue_line",
    "format_path_prompt_block",
    "format_progress_bar",
    "format_project_header",
    "format_version_label",
    "spinner_frame",
    "spinner_glyph",
    "status_led",
    "status_marker_glyph",
    "version_mismatch_cue_lines",
    "wrap_joined_segments",
]
