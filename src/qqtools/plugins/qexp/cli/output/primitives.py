"""Pure formatting and validation primitives used by qexp output families."""

from __future__ import annotations

import math
import unicodedata
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

_EM_DASH = "—"
_ELLIPSIS = "…"


def _is_variation_selector(char: str) -> bool:
    codepoint = ord(char)
    return 0xFE00 <= codepoint <= 0xFE0F or 0xE0100 <= codepoint <= 0xE01EF


def _is_emoji_modifier(char: str) -> bool:
    return 0x1F3FB <= ord(char) <= 0x1F3FF


def _graphemes(text: str) -> list[str]:
    """Group combining marks, variation selectors, and ZWJ sequences."""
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


def _char_width(char: str) -> int:
    if char == "\u200d" or unicodedata.combining(char) or _is_variation_selector(char) or _is_emoji_modifier(char):
        return 0
    if unicodedata.category(char).startswith("C"):
        return 0
    return 2 if unicodedata.east_asian_width(char) in {"W", "F"} else 1


def _cluster_width(cluster: str) -> int:
    if "\u200d" in cluster:
        return max((_char_width(char) for char in cluster), default=1)
    return sum(_char_width(char) for char in cluster)


def _display_width(text: str) -> int:
    return sum(_cluster_width(cluster) for cluster in _graphemes(text))


def _pad(value: str, width: int) -> str:
    return value + (" " * max(0, width - _display_width(value)))


def _sanitize(value: object, *, empty: str = _EM_DASH) -> str:
    """Return printable text with line separators and terminal controls escaped."""
    if value is None or value == "":
        return empty
    text = str(value).replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    text = text.replace("\u2028", " ").replace("\u2029", " ")
    output: list[str] = []
    for char in text:
        codepoint = ord(char)
        category = unicodedata.category(char)
        if char == "\t":
            output.append("\\t")
        elif codepoint == 0x1B:
            output.append("\\x1b")
        elif char == "\u200d" or unicodedata.combining(char) or _is_variation_selector(char):
            output.append(char)
        elif codepoint < 0x20 or 0x7F <= codepoint <= 0x9F or category.startswith("C"):
            output.append(f"\\x{codepoint:02x}")
        else:
            output.append(char)
    return "".join(output)


def _truncate_text(text: str, limit: int) -> tuple[str, bool]:
    """Truncate text cleanly by grapheme display width, returning (text, truncated)."""
    if _display_width(text) <= limit:
        return text, False
    if limit <= 0:
        return "", True
    if limit <= _display_width(_ELLIPSIS):
        return _ELLIPSIS, True
    remaining = limit - _display_width(_ELLIPSIS)
    selected: list[str] = []
    used = 0
    for cluster in _graphemes(text):
        width = _cluster_width(cluster)
        if used + width > remaining:
            break
        selected.append(cluster)
        used += width
    return "".join(selected) + _ELLIPSIS, True


def _wrap_text(text: str, width: int) -> list[str]:
    if width <= 0:
        return [text]
    if _display_width(text) <= width:
        return [text]
    lines: list[str] = []
    current = ""
    for word in text.split(" "):
        candidate = f"{current} {word}" if current else word
        if _display_width(candidate) <= width:
            current = candidate
            continue
        if current:
            lines.append(current)
        current = word
        while _display_width(current) > width:
            clusters = _graphemes(current)
            used = 0
            split_at = 0
            for index, cluster in enumerate(clusters):
                cluster_width = _cluster_width(cluster)
                if used + cluster_width > width:
                    break
                used += cluster_width
                split_at = index + 1
            if split_at == 0:
                split_at = 1
            lines.append("".join(clusters[:split_at]))
            current = "".join(clusters[split_at:])
    if current or not lines:
        lines.append(current)
    return lines


def _format_duration(seconds: int | float | None, *, empty: str = _EM_DASH) -> str:
    """Format elapsed seconds compactly for human Task views (e.g. 12s, 4m 10s, 2h 15m)."""
    if seconds is None or isinstance(seconds, bool) or not math.isfinite(seconds) or seconds < 0:
        return empty
    total = int(seconds)
    if total < 60:
        return f"{total}s"
    if total < 3600:
        minutes, secs = divmod(total, 60)
        return f"{minutes}m {secs:02d}s"
    if total < 86400:
        hours, rem = divmod(total, 3600)
        minutes = rem // 60
        return f"{hours}h {minutes:02d}m"
    days, rem = divmod(total, 86400)
    hours = rem // 3600
    return f"{days}d {hours:02d}h"


def _format_bounded_list(items: Sequence[Any], *, limit: int = 10, empty: str = _EM_DASH) -> str:
    """Format a bounded list with explicit truncation count instead of raw Python repr."""
    if not items:
        return empty
    rendered = [_sanitize(item, empty=empty) for item in items[:limit]]
    if len(items) <= limit:
        return ", ".join(rendered)
    return f"{', '.join(rendered)} {_ELLIPSIS} and {len(items) - limit} more"


def _parse_iso_timestamp(value: object) -> datetime | None:
    """Parse one timezone-aware ISO-8601 timestamp into UTC."""
    if not isinstance(value, str):
        return None
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError, OverflowError):
        return None
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        return None
    return stamp.astimezone(timezone.utc)


def _value(value: Any) -> str:
    if value is None or value == "":
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, Mapping):
        return "none" if not value else ", ".join(f"{key}={_value(item)}" for key, item in value.items())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return "none" if not value else ", ".join(_value(item) for item in value)
    return str(value)


def _present(value: Any) -> bool:
    """Return whether a value carries a useful human-facing fact.

    ``False`` and numeric zero are meaningful state, while empty optional
    collections and ``None`` are presentation noise.  Keeping this rule in
    the primitive lets family renderers omit empty rows without changing the
    canonical JSON payload.
    """
    return value is not None and value != "" and value != () and value != [] and value != {}


def _table(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    *,
    empty_message: str = "No results.",
    value_formatter: Callable[[Any], str] = _value,
    column_limits: Sequence[int | None] | None = None,
    cell_styler: Callable[[int, str, str], str] | None = None,
    divider_styler: Callable[[str], str] | None = None,
) -> str:
    if not rows:
        return empty_message
    text_rows: list[list[str]] = []
    for row in rows:
        formatted = [value_formatter(value) for value in row]
        if column_limits is not None:
            for index, cell in enumerate(formatted):
                limit = column_limits[index] if index < len(column_limits) else None
                if limit is not None:
                    formatted[index], _ = _truncate_text(cell, limit)
        text_rows.append(formatted)
    widths = [_display_width(header) for header in headers]
    for row in text_rows:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], _display_width(value))
    if column_limits is not None:
        for index, limit in enumerate(column_limits):
            if index < len(widths) and limit is not None:
                widths[index] = min(limit, widths[index])

    def render_plain(row: Sequence[str]) -> str:
        return "  ".join(_pad(value, widths[index]) for index, value in enumerate(row)).rstrip()

    def render_data(row: Sequence[str]) -> str:
        cells: list[str] = []
        for index, value in enumerate(row):
            padded = _pad(value, widths[index])
            cells.append(cell_styler(index, value, padded) if cell_styler is not None else padded)
        return "  ".join(cells).rstrip()

    divider = render_plain(["-" * width for width in widths])
    if divider_styler is not None:
        divider = divider_styler(divider)
    return "\n".join([render_plain(headers), divider, *map(render_data, text_rows)])


def _details(*sections: Sequence[tuple[str, Any]]) -> str:
    """Render conditional detail sections while retaining section spacing."""
    rendered_sections = []
    for section in sections:
        rows = [f"{label}: {_value(value)}" for label, value in section if _present(value)]
        if rows:
            rendered_sections.append("\n".join(rows))
    return "\n\n".join(rendered_sections)


def _section(title: str, fields: Sequence[tuple[str, Any]]) -> str:
    """Render one titled, indented human-facing detail section."""
    body = _details(fields)
    if not body:
        return ""
    return f"{title}\n" + "\n".join(f"  {line}" for line in body.splitlines())


def _operation(action: Any, status: Any, fields: Sequence[tuple[str, Any]]) -> str:
    return _details((("Action", action), ("Status", status), *fields))


def _task_summary(tasks: Sequence[Mapping[str, Any]], *, group: str | None = None, machine: str | None = None) -> str:
    selected = [
        task
        for task in tasks
        if (group is None or task.get("group") == group) and (machine is None or task.get("home_machine") == machine)
    ]
    counts = Counter(task.get("phase") or "unknown" for task in selected)
    return _value(dict(sorted(counts.items())))


def _queue_summary(tasks: Sequence[Mapping[str, Any]], group: str | None) -> str:
    counts = Counter(task.get("queue_scope") or "unknown" for task in tasks if task.get("group") == group)
    return _value(dict(sorted(counts.items())))


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(value).__name__}")
    return value


def _sequence(value: Any, label: str) -> Sequence[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{label} must be a sequence, got {type(value).__name__}")
    return value


def _required(value: Mapping[str, Any], key: str, label: str) -> Any:
    if key not in value:
        raise ValueError(f"{label} is missing required key {key!r}")
    return value[key]


def _required_mapping(value: Mapping[str, Any], key: str, label: str) -> Mapping[str, Any]:
    return _mapping(_required(value, key, label), f"{label}.{key}")


def _required_sequence(value: Mapping[str, Any], key: str, label: str) -> Sequence[Any]:
    return _sequence(_required(value, key, label), f"{label}.{key}")


def _required_int(value: Mapping[str, Any], key: str, label: str) -> int:
    item = _required(value, key, label)
    if type(item) is not int:
        raise TypeError(f"{label}.{key} must be an integer")
    return item


def _required_bool(value: Mapping[str, Any], key: str, label: str) -> bool:
    item = _required(value, key, label)
    if type(item) is not bool:
        raise TypeError(f"{label}.{key} must be a boolean")
    return item


__all__ = [
    "_ELLIPSIS",
    "_EM_DASH",
    "_char_width",
    "_cluster_width",
    "_details",
    "_display_width",
    "_format_bounded_list",
    "_format_duration",
    "_graphemes",
    "_is_emoji_modifier",
    "_is_variation_selector",
    "_mapping",
    "_operation",
    "_pad",
    "_parse_iso_timestamp",
    "_present",
    "_queue_summary",
    "_required",
    "_required_bool",
    "_required_int",
    "_required_mapping",
    "_required_sequence",
    "_sanitize",
    "_section",
    "_sequence",
    "_table",
    "_task_summary",
    "_truncate_text",
    "_value",
    "_wrap_text",
]
