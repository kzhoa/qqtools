"""Pure-stdlib ANSI §6.4 visual language components for ``qexp`` CLI output.

Zero ``rich`` imports. Reuses ``app.formatting`` for duration formatting and
safe display-text escaping.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

from ...formatting import encode_display_text, format_duration

GREEN: Final[str] = "\x1b[32m"
CYAN: Final[str] = "\x1b[36m"
YELLOW: Final[str] = "\x1b[33m"
RED: Final[str] = "\x1b[31m"
BOLD: Final[str] = "\x1b[1m"
DIM: Final[str] = "\x1b[2m"
RESET: Final[str] = "\x1b[0m"

_COLOR_CODES: Final[dict[str, str]] = {
    "green": GREEN,
    "cyan": CYAN,
    "yellow": YELLOW,
    "red": RED,
    "bold": BOLD,
    "dim": DIM,
}

_ANSI_SGR_RE: Final[re.Pattern[str]] = re.compile(r"\x1b\[[0-9;]*m")
_EM_DASH: Final[str] = "\u2014"
_ELLIPSIS: Final[str] = "\u2026"

SPINNER_FRAMES_UNICODE: Final[tuple[str, ...]] = (
    "\u280b",
    "\u2819",
    "\u2839",
    "\u2838",
    "\u283c",
    "\u2834",
    "\u2826",
    "\u2827",
    "\u2807",
    "\u280f",
)
SPINNER_FRAMES_ASCII: Final[tuple[str, ...]] = ("|", "/", "-", "\\")

_LED_BY_STATE: Final[dict[str, tuple[str, str | None]]] = {
    "running": ("\u25cf", GREEN),
    "starting": ("\u25cf", CYAN),
    "ready": ("\u25cf", GREEN),
    "healthy": ("\u25cf", GREEN),
    "active": ("\u25cf", GREEN),
    "enabled": ("\u25cf", GREEN),
    "online": ("\u25cf", GREEN),
    "succeeded": ("\u2713", GREEN),
    "completed": ("\u2713", GREEN),
    "ok": ("\u2713", GREEN),
    "accepted": ("\u2713", GREEN),
    "claimed": ("\u25cf", CYAN),
    "queued": ("\u25cf", YELLOW),
    "pending": ("\u25cf", YELLOW),
    "degraded": ("\u25cf", YELLOW),
    "draining": ("\u25cf", YELLOW),
    "paused": ("\u25cf", YELLOW),
    "unknown": ("\u25cf", YELLOW),
    "blocked": ("\u25cf", RED),
    "unverified": ("\u25cf", RED),
    "failed": ("\u25cf", RED),
    "error": ("\u25cf", RED),
    "cancelled": ("\u25cb", None),
    "stopped": ("\u25cb", None),
    "inactive": ("\u25cb", None),
    "disabled": ("\u25cb", None),
    "idle": ("\u25cb", None),
    "free": ("\u25cb", None),
}

_ASCII_MARKER_BY_STATE: Final[dict[str, tuple[str, str | None]]] = {
    "succeeded": ("[ok]", GREEN),
    "completed": ("[ok]", GREEN),
}

_STATE_COLOR_NAMES: Final[dict[str, str]] = {
    "running": "green",
    "starting": "cyan",
    "ready": "green",
    "healthy": "green",
    "active": "green",
    "enabled": "green",
    "online": "green",
    "succeeded": "green",
    "completed": "green",
    "degraded": "yellow",
    "draining": "yellow",
    "paused": "yellow",
    "queued": "yellow",
    "pending": "yellow",
    "unknown": "yellow",
    "blocked": "red",
    "unverified": "red",
    "failed": "red",
    "cancelled": "red",
    "error": "red",
    "stopped": "dim",
    "inactive": "dim",
    "disabled": "dim",
    "idle": "dim",
    "free": "dim",
}


def strip_ansi(text: str) -> str:
    """Remove ANSI SGR escape sequences from ``text``."""
    return _ANSI_SGR_RE.sub("", text)


def _is_variation_selector(char: str) -> bool:
    codepoint = ord(char)
    return 0xFE00 <= codepoint <= 0xFE0F or 0xE0100 <= codepoint <= 0xE01EF


def _is_emoji_modifier(char: str) -> bool:
    return 0x1F3FB <= ord(char) <= 0x1F3FF


def graphemes(text: str) -> list[str]:
    """Group combining marks, variation selectors, regional indicators, and ZWJ sequences."""
    clusters: list[str] = []
    current = ""
    joined = False
    regional_count = 0
    for char in text:
        if not current:
            current = char
            joined = False
            regional_count = 1 if 0x1F1E6 <= ord(char) <= 0x1F1FF else 0
            continue
        if joined:
            current += char
            joined = False
            continue
        if char == "\u200d":
            current += char
            joined = True
            continue
        if (
            unicodedata.combining(char)
            or _is_variation_selector(char)
            or _is_emoji_modifier(char)
            or unicodedata.category(char) in {"Mn", "Mc", "Me"}
        ):
            current += char
            continue
        if 0x1F1E6 <= ord(char) <= 0x1F1FF and regional_count == 1:
            current += char
            regional_count = 2
            continue
        clusters.append(current)
        current = char
        regional_count = 1 if 0x1F1E6 <= ord(char) <= 0x1F1FF else 0
    if current:
        clusters.append(current)
    return clusters


def char_width(char: str) -> int:
    """Return terminal display column width for a single Unicode scalar."""
    category = unicodedata.category(char)
    if (
        char == "\u200d"
        or unicodedata.combining(char)
        or _is_variation_selector(char)
        or _is_emoji_modifier(char)
        or category in {"Mn", "Me", "Cf"}
        or category.startswith("C")
    ):
        return 0
    return 2 if unicodedata.east_asian_width(char) in {"W", "F"} else 1


def cluster_width(cluster: str) -> int:
    """Return terminal display column width for one grapheme cluster."""
    if "\u200d" in cluster:
        return max((char_width(char) for char in cluster), default=1)
    return sum(char_width(char) for char in cluster)


def display_width(text: str) -> int:
    """Return visible terminal width of ``text``, ignoring ANSI SGR sequences."""
    return sum(cluster_width(cluster) for cluster in graphemes(strip_ansi(text)))


def pad_text(text: str, width: int, *, align: Literal["left", "right"] = "left") -> str:
    """Pad ``text`` to ``width`` visible terminal columns."""
    padding = " " * max(0, width - display_width(text))
    return f"{padding}{text}" if align == "right" else f"{text}{padding}"


def truncate_text(text: str, limit: int, *, ellipsis: str = _ELLIPSIS) -> str:
    """Truncate ``text`` cleanly on grapheme boundaries to at most ``limit`` columns."""
    if display_width(text) <= limit:
        return text
    if limit <= 0:
        return ""
    ellipsis_width = display_width(ellipsis)
    if limit <= ellipsis_width:
        return ellipsis[:limit]
    budget = limit - ellipsis_width
    selected: list[str] = []
    used = 0
    for cluster in graphemes(text):
        cw = cluster_width(cluster)
        if used + cw > budget:
            break
        selected.append(cluster)
        used += cw
    return "".join(selected) + ellipsis


def left_truncate_text(text: str, limit: int, *, ellipsis: str = _ELLIPSIS) -> str:
    """Keep the right-hand tail of ``text`` within ``limit`` display columns."""
    if display_width(text) <= limit:
        return text
    if limit <= 0:
        return ""
    ellipsis_width = display_width(ellipsis)
    if limit <= ellipsis_width:
        return ellipsis[:limit]
    budget = limit - ellipsis_width
    kept: list[str] = []
    used = 0
    for cluster in reversed(graphemes(text)):
        cw = cluster_width(cluster)
        if used + cw > budget:
            break
        kept.append(cluster)
        used += cw
    kept.reverse()
    return ellipsis + "".join(kept)


def truncate_middle_text(text: str, limit: int, *, ellipsis: str = _ELLIPSIS) -> str:
    """Truncate the middle of ``text`` on grapheme boundaries to at most ``limit`` columns.

    Args:
        text: Input string to truncate.
        limit: Maximum visible display columns allowed.
        ellipsis: Separator inserted between the kept head and tail.

    Returns:
        Original ``text`` when it fits within ``limit``, otherwise a middle-elided
        string whose visible ``display_width`` is at most ``max(0, limit)``.
    """
    if limit <= 0:
        return ""
    if display_width(text) <= limit:
        return text
    ellipsis_width = display_width(ellipsis)
    if limit <= ellipsis_width:
        kept_ellipsis: list[str] = []
        used_ellipsis = 0
        for cluster in graphemes(ellipsis):
            cw = cluster_width(cluster)
            if used_ellipsis + cw > limit:
                break
            kept_ellipsis.append(cluster)
            used_ellipsis += cw
        return "".join(kept_ellipsis)
    budget = limit - ellipsis_width
    head_budget = 0 if budget <= 1 else max(1, budget // 3)
    clusters = graphemes(text)
    head: list[str] = []
    head_used = 0
    for cluster in clusters:
        cw = cluster_width(cluster)
        if head_used + cw > head_budget:
            break
        head.append(cluster)
        head_used += cw
    tail_budget = budget - head_used
    tail: list[str] = []
    tail_used = 0
    for cluster in reversed(clusters[len(head) :]):
        cw = cluster_width(cluster)
        if tail_used + cw > tail_budget:
            break
        tail.append(cluster)
        tail_used += cw
    tail.reverse()
    return "".join(head) + ellipsis + "".join(tail)


def wrap_text(text: str, width: int) -> list[str]:
    """Wrap plain ``text`` onto lines fitting within ``width`` display columns."""
    if width <= 0 or display_width(text) <= width:
        return [text]
    lines: list[str] = []
    current = ""
    for word in text.split(" "):
        candidate = f"{current} {word}" if current else word
        if display_width(candidate) <= width:
            current = candidate
            continue
        if current:
            lines.append(current)
        current = word
        while display_width(current) > width:
            clusters = graphemes(current)
            used = 0
            split_at = 0
            for index, cluster in enumerate(clusters):
                cw = cluster_width(cluster)
                if used + cw > width:
                    break
                used += cw
                split_at = index + 1
            if split_at == 0:
                split_at = 1
            lines.append("".join(clusters[:split_at]))
            current = "".join(clusters[split_at:])
    if current or not lines:
        lines.append(current)
    return lines


def sanitize_text(value: object, *, empty: str = _EM_DASH) -> str:
    """Sanitize arbitrary display value, preserving honest empty placeholders."""
    if value is None or value == "":
        return empty
    return encode_display_text(str(value))


@dataclass(frozen=True, slots=True)
class StyleContext:
    """Pure-stdlib ANSI styling and terminal capability context for §6.4 rendering."""

    color: bool = False
    unicode: bool = True
    width: int = 120
    is_tty: bool = False

    @property
    def active_color(self) -> bool:
        """True only when color styling is permitted on an interactive TTY."""
        return bool(self.color and self.is_tty)

    @property
    def led_rail_active(self) -> bool:
        """True when the column-0 Unicode LED rail should be rendered."""
        return bool(self.color and self.unicode and self.is_tty)

    @property
    def ellipsis(self) -> str:
        return _ELLIPSIS if self.unicode else "..."

    @property
    def dash(self) -> str:
        return _EM_DASH if self.unicode else "--"

    @property
    def separator(self) -> str:
        return " \u00b7 " if self.unicode else " | "

    def placeholder(self, value: object = None) -> str:
        """Format unknown/empty values with ``—`` (Unicode) or ``--`` (ASCII)."""
        return format_placeholder(value, empty=self.dash)

    def _wrap(self, code: str | None, text: str) -> str:
        if not self.active_color or code is None or not text:
            return text
        return f"{code}{text}{RESET}"

    def bold(self, text: str) -> str:
        return self._wrap(BOLD, text)

    def dim(self, text: str) -> str:
        return self._wrap(DIM, text)

    def style_num(self, value: object) -> str:
        return self.bold(str(value))

    def accent(self, text: str, *, color_name: str = "yellow") -> str:
        return self._wrap(_COLOR_CODES.get(color_name, YELLOW), text)

    def fg(self, color_name: str, text: str) -> str:
        return self._wrap(_COLOR_CODES.get(color_name.strip().lower()), text)

    def state_text(self, state: str, *, label: str | None = None) -> str:
        text = state if label is None else label
        color_name = _STATE_COLOR_NAMES.get(state.strip().lower())
        return self._wrap(_COLOR_CODES.get(color_name) if color_name is not None else None, text)

    @staticmethod
    def strip_ansi(text: str) -> str:
        return strip_ansi(text)

    @staticmethod
    def display_width(text: str) -> int:
        return display_width(text)


def format_placeholder(value: object, *, empty: str = _EM_DASH) -> str:
    """Return ``—`` for unknown/``None``/empty string while preserving explicit ``0``/``none``."""
    if value is None or value == "":
        return empty
    if isinstance(value, bool):
        return "yes" if value else "no"
    return encode_display_text(str(value))


def format_version_label(version: str) -> str:
    """Render a version string with a leading ``v`` for numeric versions."""
    text = encode_display_text(version)
    if text and text[0].isdigit():
        return f"v{text}"
    return text


def status_marker_glyph(state: str, *, unicode: bool = True) -> str:
    """Return the unstyled marker glyph for ``state`` (empty if none applies)."""
    key = state.strip().lower()
    entry = _LED_BY_STATE.get(key) if unicode else _ASCII_MARKER_BY_STATE.get(key)
    return entry[0] if entry is not None else ""


def status_led(state: str, style: StyleContext) -> str:
    """Return the column-0 LED marker plus trailing space when active, else ``""``."""
    if not style.active_color:
        return ""
    key = state.strip().lower()
    entry = _LED_BY_STATE.get(key) if style.unicode else _ASCII_MARKER_BY_STATE.get(key)
    if entry is None:
        return ""
    glyph, ansi = entry
    if ansi is None:
        return f"{style.dim(glyph)} "
    return f"{ansi}{glyph}{RESET} "


def rail_indent(line: str, style: StyleContext) -> str:
    """Indent supporting lines by 2 spaces when the column-0 LED rail is active."""
    if not line:
        return ""
    return f"  {line}" if style.led_rail_active else line


def list_anchor(active: bool, style: StyleContext) -> str:
    """Return indented list anchor glyph for enrolled-project rows."""
    if style.led_rail_active:
        marker = f"{GREEN}\u25cf{RESET}" if active else style.dim("\u25cb")
        return f"  {marker} "
    return "  * " if active else "  - "


def spinner_glyph(step: int, style: StyleContext) -> str:
    """Return the unstyled spinner glyph for ``step`` in Unicode or ASCII mode."""
    frames = SPINNER_FRAMES_UNICODE if style.unicode else SPINNER_FRAMES_ASCII
    return frames[step % len(frames)]


def _elide_eligible(style: StyleContext | None, *, max_width: int | None, allow_elide: bool) -> bool:
    return (
        allow_elide and max_width is not None and max_width > 0 and style is not None and style.is_tty and style.color
    )


def _format_display_path_sanitized(
    text: str,
    *,
    max_width: int | None,
    style: StyleContext | None = None,
    allow_elide: bool = True,
    mode: Literal["middle", "left"] = "middle",
) -> str:
    """Elide an already-escaped path on segment boundaries, keeping the basename intact."""
    if not _elide_eligible(style, max_width=max_width, allow_elide=allow_elide):
        return text
    assert max_width is not None and style is not None
    text_width = display_width(text)
    if text_width <= max_width:
        return text

    ellipsis = _ELLIPSIS if style.unicode else "..."
    is_abs = text.startswith("/")
    parts = [part for part in text.split("/") if part]
    if len(parts) <= 1:
        # Preserve complete basename segments instead of slicing character-by-character.
        return text

    if mode == "middle" and len(parts) >= 3:
        left_anchor = f"/{parts[0]}" if is_abs else parts[0]
        tail: list[str] = []
        best: str | None = None
        for segment in reversed(parts[1:]):
            trial_tail = [segment, *tail]
            candidate = f"{left_anchor}/{ellipsis}/{'/'.join(trial_tail)}"
            if display_width(candidate) <= max_width:
                tail = trial_tail
                best = candidate
            else:
                break
        if best is not None and display_width(best) < text_width:
            return best

    tail = []
    best = None
    for segment in reversed(parts):
        trial_tail = [segment, *tail]
        candidate = f"{ellipsis}/{'/'.join(trial_tail)}"
        if display_width(candidate) <= max_width:
            tail = trial_tail
            best = candidate
        else:
            break
    if best is not None and display_width(best) < text_width:
        return best

    # Even the tightest elision must keep the complete basename segment intact.
    basename_candidate = f"{ellipsis}/{parts[-1]}"
    if display_width(basename_candidate) < text_width:
        return basename_candidate
    return text


def format_display_path(
    path: str,
    *,
    max_width: int | None,
    style: StyleContext | None = None,
    allow_elide: bool = True,
    mode: Literal["middle", "left"] = "middle",
) -> str:
    """Elide long paths on segment boundaries without dropping or slicing basenames.

    Elides only on eligible colored TTY contexts (``style.is_tty and style.color``)
    when ``allow_elide`` is ``True`` and ``max_width`` is positive.
    """
    sanitized = encode_display_text(path)
    return _format_display_path_sanitized(
        sanitized,
        max_width=max_width,
        style=style,
        allow_elide=allow_elide,
        mode=mode,
    )


def format_display_paths(
    paths: Sequence[str],
    *,
    max_width: int | None,
    style: StyleContext | None = None,
    allow_elide: bool = True,
    mode: Literal["middle", "left"] = "middle",
) -> list[str]:
    """Elide a sequence of paths while guaranteeing distinct inputs never collide."""
    sanitized = [encode_display_text(path) for path in paths]
    if not _elide_eligible(style, max_width=max_width, allow_elide=allow_elide):
        return sanitized
    rendered = [
        _format_display_path_sanitized(path, max_width=max_width, style=style, allow_elide=True, mode=mode)
        for path in sanitized
    ]
    if len(rendered) <= 1:
        return rendered
    groups: dict[str, list[int]] = {}
    for index, item in enumerate(rendered):
        groups.setdefault(item, []).append(index)
    for indices in groups.values():
        if len(indices) <= 1:
            continue
        distinct_originals = {sanitized[idx] for idx in indices}
        if len(distinct_originals) <= 1:
            continue
        for idx in indices:
            rendered[idx] = sanitized[idx]
    return rendered


@dataclass(frozen=True, slots=True)
class Hero:
    """Conversational §6.4 hero header with optional column-0 LED rail."""

    state: str
    title: str
    scalar: str | None = None
    subtitle: str | None = None
    meta: tuple[str, ...] = ()


def render_hero(hero: Hero, style: StyleContext) -> str:
    """Render a §6.4 hero header line plus optional supporting subtitle."""
    led = status_led(hero.state, style)
    sep = style.dim(style.separator)
    sep_w = display_width(style.separator)
    state_label = style.dim(hero.state) if hero.state.strip().lower() == "stopped" else encode_display_text(hero.state)
    segments = [f"{led}{style.bold(encode_display_text(hero.title))}", state_label]
    if hero.scalar is not None and hero.scalar != "":
        segments.append(style.style_num(encode_display_text(hero.scalar)))
    for item in hero.meta:
        if item:
            segments.append(style.dim(encode_display_text(item)))
    cont_indent = " " * display_width(led) if led else ""
    cont_w = len(cont_indent)
    lines: list[str] = []
    cur = segments[0]
    cur_w = display_width(cur)
    for seg in segments[1:]:
        seg_w = display_width(seg)
        if cur_w + sep_w + seg_w <= style.width:
            cur = f"{cur}{sep}{seg}"
            cur_w += sep_w + seg_w
        else:
            lines.append(cur)
            cur = f"{cont_indent}{seg}"
            cur_w = cont_w + seg_w
    lines.append(cur)
    if hero.subtitle:
        sub = encode_display_text(hero.subtitle)
        lines.append(rail_indent(style.dim(sub), style) if led else style.dim(sub))
    return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class Cue:
    """Indented understated secondary cue line (``  › ...`` / ``  -> ...``)."""

    text: str
    command: str | None = None
    tone: Literal["advisory", "blocking", "info"] = "advisory"


def render_cue(cue: Cue, style: StyleContext) -> str:
    """Render a cue where only the arrow carries accent color."""
    arrow_glyph = "\u203a" if style.unicode else "->"
    if cue.tone == "blocking":
        arrow = style.fg("red", arrow_glyph)
    elif cue.tone == "info":
        arrow = style.dim(arrow_glyph)
    else:
        arrow = style.accent(arrow_glyph, color_name="yellow")
    body = encode_display_text(cue.text)
    lead_w = 2 + display_width(arrow_glyph) + 1
    cont_indent = " " * lead_w
    if not cue.command:
        if style.width >= 70 or lead_w + display_width(body) <= style.width:
            return f"  {arrow} {style.dim(body)}"
        avail = max(16, style.width - lead_w)
        chunks = wrap_text(body, avail)
        return "\n".join(
            f"  {arrow} {style.dim(chunk)}" if idx == 0 else f"{cont_indent}{style.dim(chunk)}"
            for idx, chunk in enumerate(chunks)
        )
    cmd = cue.command
    dash = style.dash
    plain_single = f"  {arrow_glyph} {body} {dash} {cmd}"
    if display_width(plain_single) <= style.width:
        return f"  {arrow} {style.dim(f'{body} {dash}')} {cmd}"
    if style.width >= 70 or lead_w + display_width(body) <= style.width:
        return f"  {arrow} {style.dim(body)}\n    {cmd}"
    avail = max(16, style.width - lead_w)
    chunks = wrap_text(body, avail)
    body_lines = [
        f"  {arrow} {style.dim(chunk)}" if idx == 0 else f"{cont_indent}{style.dim(chunk)}"
        for idx, chunk in enumerate(chunks)
    ]
    return "\n".join([*body_lines, f"    {cmd}"])


@dataclass(frozen=True, slots=True)
class ContextLine:
    """Parallel `` · ``-joined context metadata line that wraps on segment boundaries."""

    items: tuple[str, ...]
    indent: bool = True


def render_context_line(context: ContextLine, style: StyleContext) -> str:
    """Join context items with `` · `` (ASCII `` | ``) and wrap cleanly at ``style.width``."""
    parts = [part for part in context.items if part]
    if not parts:
        return ""
    sep_plain = style.separator
    sep_styled = style.dim(sep_plain)
    sep_width = display_width(sep_plain)
    prefix = "  " if (context.indent and style.led_rail_active) else ""
    prefix_width = display_width(prefix)
    lines: list[str] = []
    current: list[str] = []
    current_width = prefix_width
    for part in parts:
        part_width = display_width(part)
        if current and current_width + sep_width + part_width > style.width:
            lines.append(f"{prefix}{sep_styled.join(current)}")
            current = [part]
            current_width = prefix_width + part_width
        else:
            current_width = (current_width + sep_width + part_width) if current else (prefix_width + part_width)
            current.append(part)
    if current:
        lines.append(f"{prefix}{sep_styled.join(current)}")
    return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class CardItem:
    """One labeled card entry used when tables degrade at narrow terminal widths."""

    fields: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class CardList:
    """Stacked card layout preserving full copyable IDs at narrow widths."""

    items: tuple[CardItem, ...]
    empty_message: str = "No results."


def render_card_list(cards: CardList, style: StyleContext) -> str:
    """Render stacked cards without truncating copyable values."""
    if not cards.items:
        return style.dim(cards.empty_message)
    blocks: list[str] = []
    for item in cards.items:
        lines = [f"{style.bold(f'{encode_display_text(label)}:')} {value}" for label, value in item.fields]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


@dataclass(frozen=True, slots=True)
class TableColumn:
    """Schema descriptor for one ``Table`` column."""

    header: str
    max_width: int | None = None
    copyable_id: bool = False
    align: Literal["left", "right"] = "left"
    no_truncate: bool = False


@dataclass(frozen=True, slots=True)
class Table:
    """Width-aware table that never truncates copyable Task ID or non-truncatable columns."""

    columns: tuple[TableColumn, ...]
    rows: tuple[tuple[Any, ...], ...]
    empty_message: str = "No results."
    prune_empty: bool = False
    card_fallback: bool = True


def _format_cell(
    value: Any,
    *,
    copyable_id: bool,
    no_truncate: bool = False,
    max_width: int | None,
    ellipsis: str,
    empty: str = _EM_DASH,
) -> str:
    text = format_placeholder(value, empty=empty)
    if copyable_id or no_truncate or max_width is None or max_width <= 0:
        return text
    return truncate_text(text, max_width, ellipsis=ellipsis)


def _shrink_non_copyable_columns(
    columns: Sequence[TableColumn],
    widths: list[int],
    text_rows: list[list[str]],
    max_total: int,
    ellipsis: str,
) -> bool:
    gap = 2 * max(0, len(columns) - 1)
    while sum(widths) + gap > max_total:
        candidates = [
            idx
            for idx, col in enumerate(columns)
            if not col.copyable_id and not col.no_truncate and widths[idx] > max(display_width(col.header), 6)
        ]
        if not candidates:
            return False
        widest = max(candidates, key=lambda idx: widths[idx])
        target = widths[widest] - 1
        widths[widest] = target
        for row in text_rows:
            row[widest] = truncate_text(row[widest], target, ellipsis=ellipsis)
    return True


def render_table(table: Table, style: StyleContext) -> str:
    """Render a responsive table; degrades to ``CardList`` rather than clipping copyable IDs."""
    if not table.rows:
        return style.dim(table.empty_message)

    columns = list(table.columns)
    raw_rows = [list(row) for row in table.rows]
    if table.prune_empty:
        keep = [
            idx
            for idx in range(len(columns))
            if idx == 0
            or columns[idx].copyable_id
            or any(row[idx] is not None and row[idx] not in ("", _EM_DASH, "--") for row in raw_rows)
        ]
        columns = [columns[idx] for idx in keep]
        raw_rows = [[row[idx] for idx in keep] for row in raw_rows]

    text_rows = [
        [
            _format_cell(
                row[idx],
                copyable_id=col.copyable_id,
                no_truncate=col.no_truncate,
                max_width=col.max_width,
                ellipsis=style.ellipsis,
                empty=style.dash,
            )
            for idx, col in enumerate(columns)
        ]
        for row in raw_rows
    ]
    widths = [
        max(display_width(col.header), *(display_width(row[idx]) for row in text_rows))
        for idx, col in enumerate(columns)
    ]
    gap = 2 * max(0, len(columns) - 1)
    fits = sum(widths) + gap <= style.width
    if not fits:
        fits = _shrink_non_copyable_columns(columns, widths, text_rows, style.width, style.ellipsis)
    if not fits and table.card_fallback:
        cards = tuple(
            CardItem(fields=tuple((col.header, row[idx]) for idx, col in enumerate(columns))) for row in text_rows
        )
        return render_card_list(CardList(items=cards, empty_message=table.empty_message), style)

    header_line = "  ".join(
        style.bold(pad_text(col.header, widths[idx], align=col.align)) for idx, col in enumerate(columns)
    ).rstrip()
    divider_char = "\u2500" if style.unicode else "-"
    divider_line = style.dim("  ".join(divider_char * width for width in widths))
    body_lines = [
        "  ".join(pad_text(row[idx], widths[idx], align=col.align) for idx, col in enumerate(columns)).rstrip()
        for row in text_rows
    ]
    return "\n".join([header_line, divider_line, *body_lines])


def format_progress_percent(current: int, total: int) -> str:
    """Format integer progress percent with a strict ``<100%`` rounding guard."""
    if total <= 0:
        return _EM_DASH
    clamped = max(0, min(total, current))
    if clamped == total:
        return "100%"
    pct = (100 * clamped + total // 2) // total
    return "<100%" if pct >= 100 else f"{pct}%"


@dataclass(frozen=True, slots=True)
class ProgressBar:
    """Compact deterministic progress bar descriptor."""

    current: int
    total: int
    width: int = 10
    label: str | None = None


def render_progress_bar(
    current: int,
    total: int,
    *,
    width: int = 10,
    style: StyleContext | None = None,
    label: str | None = None,
    label_width: int = 5,
    show_bar: bool | None = None,
) -> str:
    """Render ``[█████░░░░░]   2/4`` when the bar is shown (default: width >= 60), else compact ``2/4``."""
    active_style = StyleContext() if style is None else style
    safe_total = max(0, int(total))
    if safe_total <= 0:
        return active_style.dash
    completed = max(0, min(safe_total, int(current)))
    count_text = label if label is not None else f"{completed}/{safe_total}"
    is_complete = completed >= safe_total
    fill_color = "green" if is_complete else "cyan"
    use_bar = active_style.width >= 60 if show_bar is None else show_bar
    if not use_bar:
        return count_text

    ratio = completed / safe_total
    bar_width = max(1, int(width))
    if active_style.unicode:
        half_steps = round(ratio * bar_width * 2)
        if not is_complete:
            half_steps = min(half_steps, bar_width * 2 - 1)
        half_steps = max(0, min(bar_width * 2, half_steps))
        full_cells, has_half = divmod(half_steps, 2)
        filled = ("\u2588" * full_cells) + ("\u258c" if has_half else "")
        empty = "\u2591" * (bar_width - full_cells - has_half)
    else:
        full_cells = round(ratio * bar_width)
        if not is_complete:
            full_cells = min(full_cells, bar_width - 1)
        full_cells = max(0, min(bar_width, full_cells))
        filled = "#" * full_cells
        empty = "-" * (bar_width - full_cells)

    bar = (
        f"{active_style.dim('[')}{active_style.fg(fill_color, filled)}{active_style.dim(empty)}{active_style.dim(']')}"
    )
    pad_width = max(0, int(label_width))
    count_col = f"{count_text:>{pad_width}}" if pad_width > 0 else count_text
    styled_count = active_style.bold(active_style.fg(fill_color, count_col))
    return f"{bar} {styled_count}"


@dataclass(frozen=True, slots=True)
class Legend:
    """Compact key/description legend footer."""

    items: tuple[tuple[str, str], ...]
    title: str | None = None


def render_legend(legend: Legend, style: StyleContext) -> str:
    """Render a compact numbered/keyed legend block."""
    if not legend.items:
        return ""
    lines: list[str] = []
    if legend.title:
        lines.append(style.bold(encode_display_text(legend.title)))
    for key, description in legend.items:
        lines.append(f"  {style.dim(f'{encode_display_text(key)}')} {encode_display_text(description)}")
    return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class Section:
    """Titled key/value details block reserved for ``--details`` and Admin views."""

    title: str
    fields: tuple[tuple[str, Any], ...]


def render_kv_details(section: Section, style: StyleContext) -> str:
    """Render a titled key/value section preserving explicit zeros and honest ``—``."""
    if not section.fields:
        return ""
    label_width = max(display_width(encode_display_text(label)) for label, _ in section.fields)
    lines = [style.bold(encode_display_text(section.title))]
    for label, value in section.fields:
        safe_label = encode_display_text(label)
        padded = pad_text(safe_label, label_width)
        lines.append(f"  {style.dim(f'{padded}:')} {style.placeholder(value)}")
    return "\n".join(lines)


__all__ = (
    "BOLD",
    "CYAN",
    "DIM",
    "GREEN",
    "RED",
    "RESET",
    "SPINNER_FRAMES_ASCII",
    "SPINNER_FRAMES_UNICODE",
    "YELLOW",
    "CardItem",
    "CardList",
    "ContextLine",
    "Cue",
    "Hero",
    "Legend",
    "ProgressBar",
    "Section",
    "StyleContext",
    "Table",
    "TableColumn",
    "char_width",
    "cluster_width",
    "display_width",
    "encode_display_text",
    "format_display_path",
    "format_display_paths",
    "format_duration",
    "format_placeholder",
    "format_progress_percent",
    "format_version_label",
    "graphemes",
    "left_truncate_text",
    "list_anchor",
    "pad_text",
    "rail_indent",
    "render_card_list",
    "render_context_line",
    "render_cue",
    "render_hero",
    "render_kv_details",
    "render_legend",
    "render_progress_bar",
    "render_table",
    "sanitize_text",
    "spinner_glyph",
    "status_led",
    "status_marker_glyph",
    "strip_ansi",
    "truncate_middle_text",
    "truncate_text",
    "wrap_text",
)
