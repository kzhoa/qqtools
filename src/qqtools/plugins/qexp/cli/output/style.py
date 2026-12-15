"""Semantic TTY color helpers applied strictly after text sanitization."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from typing import Any

from .primitives import _display_width

GREEN = "\x1b[32m"
CYAN = "\x1b[36m"
YELLOW = "\x1b[33m"
RED = "\x1b[31m"
BOLD = "\x1b[1m"
DIM = "\x1b[2m"
RESET = "\x1b[0m"

_RICH_STYLE_BY_STATE: dict[str, str] = {
    "succeeded": "green",
    "completed": "green",
    "complete": "green",
    "healthy": "green",
    "active": "green",
    "ready": "green",
    "online": "green",
    "enabled": "green",
    "free": "green",
    "converged": "green",
    "current": "green",
    "fresh": "green",
    "ok": "green",
    "running": "cyan",
    "starting": "cyan",
    "claimed": "cyan",
    "busy": "cyan",
    "queued": "yellow",
    "blocked": "yellow",
    "pending": "yellow",
    "draining": "yellow",
    "paused": "yellow",
    "waiting": "yellow",
    "waiting_ack": "yellow",
    "orphaned": "yellow",
    "stale": "yellow",
    "disabled": "yellow",
    "stopped": "yellow",
    "partial": "yellow",
    "incomplete": "yellow",
    "uninitialized": "yellow",
    "retrying": "yellow",
    "progressing": "yellow",
    "skipped": "yellow",
    "failed": "red",
    "degraded": "red",
    "cancelled": "red",
    "error": "red",
    "unhealthy": "red",
    "unavailable": "red",
    "inaccessible": "red",
    "rejected": "red",
    "expired": "red",
    "conflict": "red",
    "conflicting": "red",
    "unverified": "red",
    "stalled": "red",
    "exceeded": "red",
    "revoked": "red",
    "invalid": "red",
    "missing": "red",
    "idle": "dim",
}

_ANSI_BY_RICH_STYLE: dict[str, str] = {
    "green": GREEN,
    "cyan": CYAN,
    "yellow": YELLOW,
    "red": RED,
    "dim": DIM,
}

_STATE_LABELS = ("State:", "Attempt phase:", "Phase:")
_DIM_PREFIXES = (
    "Next:",
    "To retry:",
    "To enable scheduling:",
    "More:",
    "Continue with:",
    "Details:",
    "Diagnostics:",
    "Stop reason:",
    "Report age:",
    "Show:",
    "Logs:",
    "Inspect:",
    "Read-only preview:",
    "If you still want to cancel it, run:",
)


def should_use_color(
    *,
    stream: Any = None,
    output_format: str = "human",
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return whether trusted ANSI styling should be emitted on ``stream``."""
    if output_format != "human":
        return False
    environment = os.environ if env is None else env
    if environment.get("NO_COLOR"):
        return False
    if environment.get("TERM") == "dumb":
        return False
    isatty = getattr(stream, "isatty", None)
    return bool(callable(isatty) and isatty())


def state_rich_style(value: str) -> str | None:
    """Return the semantic Rich style name for a canonical state token."""
    return _RICH_STYLE_BY_STATE.get(value.strip().lower())


def state_ansi(value: str) -> str | None:
    """Return the semantic ANSI SGR sequence for a canonical state token."""
    style_name = state_rich_style(value)
    return _ANSI_BY_RICH_STYLE.get(style_name) if style_name is not None else None


def style_text(text: str, ansi_code: str | None, *, color: bool) -> str:
    """Wrap sanitized ``text`` with ``ansi_code`` when ``color`` is enabled."""
    if not color or ansi_code is None or not text:
        return text
    return f"{ansi_code}{text}{RESET}"


def style_bold(text: str, *, color: bool) -> str:
    """Style sanitized heading/primary text with bold ANSI attributes."""
    return style_text(text, BOLD, color=color)


def style_bold_state(text: str, state: str, *, color: bool) -> str:
    """Style sanitized heading text with bold + semantic state ANSI color."""
    if not color or not text:
        return text
    ansi_code = state_ansi(state)
    if ansi_code is None:
        return style_bold(text, color=True)
    return f"{BOLD}{ansi_code}{text}{RESET}"


def style_state(value: str, *, color: bool) -> str:
    """Style a sanitized state token with its semantic ANSI color."""
    return style_text(value, state_ansi(value), color=color)


def style_warning(text: str, *, color: bool) -> str:
    """Style sanitized warning text with yellow ANSI attributes."""
    return style_text(text, YELLOW, color=color)


def style_error(text: str, *, color: bool) -> str:
    """Style sanitized error text with red ANSI attributes."""
    return style_text(text, RED, color=color)


def style_dim(text: str, *, color: bool) -> str:
    """Style sanitized metadata/divider text with dim ANSI attributes."""
    return style_text(text, DIM, color=color)


def style_padded_state(value: str, width: int, *, color: bool) -> str:
    """Style a sanitized state cell without disturbing trailing column padding."""
    padding = " " * max(0, width - _display_width(value))
    return f"{style_text(value, state_ansi(value), color=color)}{padding}"


def _is_divider_line(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and all(char in "- " for char in stripped) and "-" in stripped


def split_styled_segments(line: str) -> list[tuple[str, str | None]]:
    """Split one already-sanitized line into ``(text, rich_style)`` spans."""
    if _is_divider_line(line):
        return [(line, "dim")]
    stripped = line.lstrip(" ")
    indent = line[: len(line) - len(stripped)]
    if stripped.startswith("Warning: "):
        return [(f"{indent}Warning:", "yellow"), (stripped[len("Warning:") :], None)]
    for prefix in _DIM_PREFIXES:
        if stripped == prefix or stripped.startswith(f"{prefix} "):
            return [(line, "dim")]
    for label in _STATE_LABELS:
        if stripped.startswith(f"{label} "):
            rest = stripped[len(label) :]
            value_stripped = rest.lstrip(" ")
            gap = rest[: len(rest) - len(value_stripped)]
            style_name = state_rich_style(value_stripped)
            if style_name is not None:
                return [(f"{indent}{label}{gap}", None), (value_stripped, style_name)]
            head, sep, tail = value_stripped.partition(" ")
            head_style = state_rich_style(head)
            if head_style is not None and sep:
                return [(f"{indent}{label}{gap}", None), (head, head_style), (f"{sep}{tail}", None)]
    return [(line, None)]


def style_key_value_line(line: str, *, color: bool) -> str:
    """Apply trusted ANSI styles to an already-sanitized line."""
    if not color:
        return line
    parts: list[str] = []
    for text, style_name in split_styled_segments(line):
        ansi_code = _ANSI_BY_RICH_STYLE.get(style_name) if style_name is not None else None
        parts.append(style_text(text, ansi_code, color=True))
    return "".join(parts)


def style_continuation(text: str, *, color: bool) -> str:
    """Style a 1-line or 2-line continuation hint with dim ANSI attributes."""
    if not color or not text:
        return text
    return "\n".join(style_dim(line, color=True) for line in text.split("\n"))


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
    """Format a `Project:` header line, optionally wrapping long headers."""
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


def style_lines(text: str, *, color: bool) -> str:
    if not color or not text:
        return text
    styled: list[str] = []
    dim_continuation = False
    for line in text.splitlines():
        if dim_continuation and line.startswith("  "):
            styled.append(style_dim(line, color=True))
            dim_continuation = False
            continue
        dim_continuation = line.strip() == "Continue with:"
        styled.append(style_key_value_line(line, color=True))
    return "\n".join(styled)


__all__ = [
    "style_bold",
    "style_bold_state",
    "style_continuation",
    "style_dim",
    "style_error",
    "style_lines",
    "style_state",
    "style_warning",
    "BOLD",
    "CYAN",
    "DIM",
    "GREEN",
    "RED",
    "RESET",
    "YELLOW",
    "format_path_prompt_block",
    "format_progress_bar",
    "format_project_header",
    "should_use_color",
    "split_styled_segments",
    "state_ansi",
    "state_rich_style",
    "style_key_value_line",
    "style_padded_state",
    "style_text",
]
