"""Semantic TTY color helpers applied strictly after text sanitization."""

from __future__ import annotations

import os
from collections.abc import Mapping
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
    "running": "green",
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
_STATE_MARKER_PREFIXES = frozenset(
    ("●", "✓", "[ok]", "⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏", "|", "/", "-", "\\")
)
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
            if sep and head in _STATE_MARKER_PREFIXES:
                tail_head, tail_sep, tail_rest = tail.partition(" ")
                tail_style = state_rich_style(tail_head)
                if tail_style is not None:
                    segments: list[tuple[str, str | None]] = [
                        (f"{indent}{label}{gap}", None),
                        (f"{head}{sep}{tail_head}", tail_style),
                    ]
                    if tail_sep:
                        segments.append((f"{tail_sep}{tail_rest}", None))
                    return segments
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
    "should_use_color",
    "split_styled_segments",
    "state_ansi",
    "state_rich_style",
    "style_key_value_line",
    "style_padded_state",
    "style_text",
]
