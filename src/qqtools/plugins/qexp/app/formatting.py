"""Pure-stdlib L4.05 presentation formatting leaf for ``qexp.app``.

Zero imports from any ``qexp`` module so ``app/notifications``, ``app/progress``,
``app/commands``, and ``app/cli`` can share these helpers without reverse edges.
"""

from __future__ import annotations

import math
import unicodedata

_EM_DASH = "\u2014"


def format_duration(seconds: int | float | None, *, empty: str = _EM_DASH) -> str:
    """Format elapsed seconds compactly (e.g. ``12s``, ``4m 10s``, ``2h 15m``, ``3d 04h``)."""
    if seconds is None or isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        return empty
    if not math.isfinite(seconds) or seconds < 0:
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


def encode_display_text(value: str) -> str:
    """Escape backslashes, controls, line separators, and Unicode ``Cf`` format chars."""
    if not isinstance(value, str):
        raise TypeError("display text must be a string")

    encoded: list[str] = []
    for character in value:
        codepoint = ord(character)
        if character == "\\":
            encoded.append("\\\\")
        elif character == "\n":
            encoded.append("\\n")
        elif character == "\r":
            encoded.append("\\r")
        elif character == "\t":
            encoded.append("\\t")
        elif codepoint <= 0x1F or 0x7F <= codepoint <= 0x9F:
            encoded.append(f"\\x{codepoint:02x}")
        elif character in {"\u2028", "\u2029"} or unicodedata.category(character) == "Cf":
            escape = "u" if codepoint <= 0xFFFF else "U"
            width = 4 if codepoint <= 0xFFFF else 8
            encoded.append(f"\\{escape}{codepoint:0{width}x}")
        else:
            encoded.append(character)
    return "".join(encoded)


__all__ = (
    "encode_display_text",
    "format_duration",
)
