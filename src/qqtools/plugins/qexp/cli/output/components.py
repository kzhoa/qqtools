"""Shared human-output UI components used across qexp CLI families."""

from __future__ import annotations

import math
import os
import re
import sys
import time
from collections.abc import Callable, Sequence
from typing import Literal, TextIO

from ..project_presentation import encode_display_text
from .primitives import _cluster_width, _display_width, _graphemes, _truncate_text
from .style import BOLD, CYAN, GREEN, RED, YELLOW, style_bold, style_dim, style_text, style_warning

_ANSI_SGR_RE = re.compile(r"\x1b\[[0-9;]*m")

_LED_BY_STATE: dict[str, tuple[str, str | None]] = {
    "running": ("●", GREEN),
    "starting": ("●", CYAN),
    "ready": ("●", GREEN),
    "healthy": ("●", GREEN),
    "active": ("●", GREEN),
    "enabled": ("●", GREEN),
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


def _visible_width(text: str) -> int:
    """Return display width ignoring ANSI SGR escape sequences."""
    return _display_width(_ANSI_SGR_RE.sub("", text))


def rail_indent(*, color: bool, ascii_mode: bool) -> str:
    """Return the 2-space indent matching a column-0 Unicode LED rail, or empty string."""
    return "  " if (color and not ascii_mode) else ""


def style_num(value: object, *, color: bool) -> str:
    """Emphasize a capacity numeral or ratio using monochrome bold contrast."""
    return style_bold(str(value), color=color)


def _normalize_ascii_text(text: str) -> str:
    """Replace common Unicode punctuation with ASCII equivalents and keep text 7-bit clean."""
    normalized = text.replace("…", "...").replace("—", "--").replace("·", "|")
    return normalized.encode("ascii", "replace").decode("ascii")


def _left_truncate_text(text: str, max_width: int, ellipsis: str) -> str:
    """Keep the right-hand tail of ``text`` within ``max_width`` display columns."""
    if _display_width(text) <= max_width:
        return text
    ellipsis_width = _display_width(ellipsis)
    if max_width <= ellipsis_width:
        return ellipsis[:max_width]
    budget = max_width - ellipsis_width
    kept: list[str] = []
    used = 0
    for cluster in reversed(_graphemes(text)):
        cw = _cluster_width(cluster)
        if used + cw > budget:
            break
        kept.append(cluster)
        used += cw
    kept.reverse()
    return ellipsis + "".join(kept)


def format_display_path(
    path: str,
    *,
    max_width: int | None,
    mode: Literal["middle", "left"] = "middle",
    ascii_mode: bool = False,
) -> str:
    """Elide a long display path on segment boundaries without crushing its basename.

    Uses segment-aware middle-ellipsis by default (preserving the leading mount root and as
    many trailing segments as fit) and degrades gracefully to left-ellipsis when narrow.
    Never truncates when ``max_width`` is ``None`` or non-positive.
    """
    text = encode_display_text(path)
    if max_width is None or max_width <= 0:
        return text
    text_width = _display_width(text)
    if text_width <= max_width:
        return text

    ellipsis = "..." if ascii_mode else "…"
    is_abs = text.startswith("/")
    parts = [part for part in text.split("/") if part]
    if len(parts) <= 1:
        candidate = _left_truncate_text(text, max_width, ellipsis)
        return candidate if _display_width(candidate) < text_width else text

    if mode == "middle" and len(parts) >= 3:
        left_anchor = f"/{parts[0]}" if is_abs else parts[0]
        tail: list[str] = []
        best: str | None = None
        for seg in reversed(parts[1:]):
            trial_tail = [seg, *tail]
            candidate = f"{left_anchor}/{ellipsis}/{'/'.join(trial_tail)}"
            if _display_width(candidate) <= max_width:
                tail = trial_tail
                best = candidate
            else:
                break
        if best is not None and _display_width(best) < text_width:
            return best

    # Graceful fallback to left-ellipsis so the project basename is preserved.
    tail = []
    best = None
    for seg in reversed(parts):
        trial_tail = [seg, *tail]
        candidate = f"{ellipsis}/{'/'.join(trial_tail)}"
        if _display_width(candidate) <= max_width:
            tail = trial_tail
            best = candidate
        else:
            break
    if best is not None and _display_width(best) < text_width:
        return best

    # Extreme narrow fallback: left-truncate full path safely by grapheme width so ellipsis is never dropped.
    candidate = _left_truncate_text(text, max_width, ellipsis)
    return candidate if _display_width(candidate) < text_width else text


def format_display_paths(
    paths: Sequence[str],
    *,
    max_width: int | None,
    mode: Literal["middle", "left"] = "middle",
    ascii_mode: bool = False,
) -> list[str]:
    """Elide a sequence of paths while guaranteeing distinct inputs never collide."""
    sanitized = [encode_display_text(p) for p in paths]
    rendered = [format_display_path(p, max_width=max_width, mode=mode, ascii_mode=ascii_mode) for p in sanitized]
    if max_width is None or max_width <= 0 or len(rendered) <= 1:
        return rendered

    groups: dict[str, list[int]] = {}
    for idx, item in enumerate(rendered):
        groups.setdefault(item, []).append(idx)
    for indices in groups.values():
        if len(indices) <= 1:
            continue
        distinct_originals = {sanitized[i] for i in indices}
        if len(distinct_originals) <= 1:
            continue
        # Fall back to full sanitized paths for colliding distinct rows so identity is never lost.
        for i in indices:
            rendered[i] = sanitized[i]
    return rendered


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
        delay_seconds: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.message = message
        self.step: int | None = None
        self.total: int | None = None
        self.stream = sys.stderr if stream is None else stream
        self.enabled = bool(color)
        self.ascii_mode = ascii_mode
        self.width = width
        self.delay_seconds = max(0.0, float(delay_seconds))
        self._spinner = Spinner(
            interval_seconds=interval_seconds,
            color=color,
            ascii_mode=ascii_mode,
            clock=clock,
        )
        self._clock = clock
        self._rendered = False

    def set_status(self, message: str, *, step: int | None = None, total: int | None = None) -> None:
        """Update the spinner message and optional deterministic progress without resetting clock."""
        self.message = message
        if total is not None and total > 0 and step is not None:
            self.step = max(0, min(int(total), int(step)))
            self.total = int(total)
        else:
            self.step = None
            self.total = None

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
        current = self._clock() if now is None else now
        if self.delay_seconds > 0 and (current - self._spinner._started_at) < self.delay_seconds:
            return
        frame_step = self._spinner.step(current)
        glyph = spinner_frame(
            frame_step,
            color=True,
            ascii_mode=self.ascii_mode,
            ansi_code=self._spinner.ansi_code,
        )
        if not glyph:
            return
        raw_glyph = spinner_glyph(frame_step, ascii_mode=self.ascii_mode)
        columns = self._columns()
        # Keep the status strictly within one physical row (columns - 1) so \r\x1b[2K always erases cleanly.
        max_row = columns - 1
        glyph_width = _display_width(raw_glyph)

        prefix_styled = glyph
        prefix_width = glyph_width

        if self.step is not None and self.total is not None and self.total > 0:
            count_text = f"{self.step}/{self.total}"
            if columns >= 60:
                bar_styled, bar_width = _format_activity_progress_bar(
                    self.step,
                    self.total,
                    width=10,
                    color=True,
                    ascii_mode=self.ascii_mode,
                )
                if glyph_width + 1 + bar_width <= max_row:
                    prefix_styled = f"{glyph} {bar_styled}"
                    prefix_width = glyph_width + 1 + bar_width
            else:
                if glyph_width + 1 + len(count_text) <= max_row:
                    count_ansi = f"{BOLD}{GREEN if self.step >= self.total else CYAN}"
                    prefix_styled = f"{glyph} {style_text(count_text, count_ansi, color=True)}"
                    prefix_width = glyph_width + 1 + len(count_text)

        sep = "  " if (self.step is not None and self.total is not None and self.total > 0 and columns >= 60) else " "
        budget = max_row - prefix_width - len(sep)
        if budget <= 0:
            line = prefix_styled
        else:
            raw_message = _normalize_ascii_text(self.message) if self.ascii_mode else self.message
            display_message, truncated = _truncate_text(raw_message, budget)
            if truncated and self.ascii_mode and display_message.endswith("…"):
                display_message = display_message[:-1] + "."
            line = f"{prefix_styled}{sep}{style_dim(display_message, color=True)}"
        try:
            self.stream.write(f"\r\x1b[2K{line}")
            self.stream.flush()
            self._rendered = True
        except (OSError, ValueError):
            self.enabled = False

    def clear(self) -> None:
        """Erase the active spinner line so final output starts on a clean line."""
        if not self._rendered:
            return
        try:
            self.stream.write("\r\x1b[2K")
            self.stream.flush()
        except (OSError, ValueError):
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


def _format_activity_progress_bar(
    step: int,
    total: int,
    *,
    width: int = 10,
    color: bool = True,
    ascii_mode: bool = False,
) -> tuple[str, int]:
    """Render an activity step/item progress bar and return ``(styled_text, visible_width)``.

    Prevents a visually full bar while ``step < total`` without altering task percentage bars.
    """
    completed = max(0, min(total, step))
    percent = (completed / total) * 100.0
    raw_label = f"{completed}/{total}"
    pct_col = f"{raw_label:>5}"
    is_complete = completed >= total

    if not ascii_mode:
        half_steps = round((percent / 100.0) * width * 2)
        if not is_complete:
            half_steps = min(half_steps, width * 2 - 1)
        full_cells, has_half = divmod(max(0, min(width * 2, half_steps)), 2)
        filled = ("█" * full_cells) + ("▌" if has_half else "")
        empty = "░" * (width - full_cells - has_half)
    else:
        full_cells = round((percent / 100.0) * width)
        if not is_complete:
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
    visible_width = (width + 2) + 1 + len(pct_col)
    return f"{bar} {styled_pct_col}", visible_width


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
    ascii_mode: bool = False,
    elide: bool = True,
) -> str:
    """Format a ``Project:`` header line, eliding long paths on interactive TTY or wrapping."""
    if header.startswith("Project: "):
        rest = header[len("Project: ") :]
        if wrap and width > 0 and _display_width(header) >= width:
            if color and elide:
                raw_path = rest
                suffix = ""
                if rest.endswith(")") and " (" in rest:
                    candidate_path, candidate_suffix = rest.rsplit(" (", 1)
                    if "/" in candidate_path:
                        raw_path = candidate_path
                        suffix = f" ({candidate_suffix}"
                if "/" in raw_path:
                    prefix_width = _display_width("Project: ")
                    suffix_width = _display_width(suffix)
                    budget = width - prefix_width - suffix_width - 1
                    if budget >= 24:
                        elided = format_display_path(
                            raw_path,
                            max_width=budget,
                            mode="middle",
                            ascii_mode=ascii_mode,
                        )
                        if _display_width(f"Project: {elided}{suffix}") < width:
                            return f"{style_bold('Project:', color=color)} {elided}{suffix}"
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
    prefix: str = "",
) -> list[str]:
    """Join short metadata segments with `` · `` and wrap cleanly on segment boundaries."""
    if not parts:
        return []
    sep_plain = " · "
    sep_styled = style_dim(sep_plain, color=color)
    sep_width = _display_width(sep_plain)
    prefix_width = _visible_width(prefix)
    lines: list[str] = []
    current: list[str] = []
    current_width = prefix_width
    for part in parts:
        part_width = _visible_width(part)
        if current and current_width + sep_width + part_width >= width:
            lines.append(f"{prefix}{sep_styled.join(current)}")
            current = [part]
            current_width = prefix_width + part_width
        else:
            current_width = (current_width + sep_width + part_width) if current else (prefix_width + part_width)
            current.append(part)
    if current:
        lines.append(f"{prefix}{sep_styled.join(current)}")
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
    """Render a monochrome-first agent status hero line with a column-0 TTY LED rail."""
    version_part = f" {format_version_label(version)}" if version is not None else ""
    state_word = style_dim(state, color=color) if state == "stopped" else state
    dot = status_led(state, color=color, ascii_mode=ascii_mode)
    sep = style_dim(" · ", color=color)
    parts = [f"{dot}{style_bold(subject, color=color)}{version_part}", state_word]
    if pid is not None:
        parts.append(style_dim(f"PID {pid}", color=color))
    if unknown_version:
        parts.append(style_dim("(version unknown)", color=color))
    if suffix:
        parts.append(style_dim(suffix, color=color))
    return sep.join(parts)


__all__ = [
    "ASCII_FRAMES",
    "BRAILLE_FRAMES",
    "SPINNER_GLYPHS",
    "SPINNER_INTERVAL_SECONDS",
    "Spinner",
    "StatusSpinner",
    "agent_hero_line",
    "cue_line",
    "format_display_path",
    "format_display_paths",
    "format_path_prompt_block",
    "format_progress_bar",
    "format_project_header",
    "format_version_label",
    "rail_indent",
    "spinner_frame",
    "spinner_glyph",
    "status_led",
    "status_marker_glyph",
    "style_num",
    "version_mismatch_cue_lines",
    "wrap_joined_segments",
]
