"""Generate cross-platform, font-independent SVG logos for qqtools.

Converts the wordmark glyphs from local TTF/OTF fonts into pure SVG ``<path>``
outlines using ``fontTools`` so the rendered logo is identical across operating
systems, browsers, GitHub, PyPI, and PDF exports.

Generates both light and dark SVGs for all four palettes (``flame``, ``cobalt``,
``teal``, ``indigo``) and writes the primary README lockups to
``logo-light.svg`` and ``logo-dark.svg``.

Example:
    python3 scripts/generate_logo.py
    python3 scripts/generate_logo.py --primary-palette cobalt
    python3 scripts/generate_logo.py --bold-font /path/to/Inter-Bold.ttf --regular-font /path/to/Inter-Medium.ttf
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

DEFAULT_BOLD_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
DEFAULT_REGULAR_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


@dataclass(frozen=True)
class Palette:
    light_start: str
    light_end: str
    dark_start: str
    dark_end: str


PALETTES: dict[str, Palette] = {
    "flame": Palette("#EE4C2C", "#F97316", "#FF6B4A", "#FB923C"),
    "cobalt": Palette("#2563EB", "#06B6D4", "#3B82F6", "#22D3EE"),
    "teal": Palette("#0D9488", "#10B981", "#14B8A6", "#34D399"),
    "indigo": Palette("#4F46E5", "#8B5CF6", "#6366F1", "#A78BFA"),
}


def text_to_svg_path(
    text: str,
    font_path: str | Path,
    font_size: float,
    start_x: float,
    baseline_y: float,
    tracking: float = 0.0,
) -> tuple[str, float]:
    """Outline ``text`` from ``font_path`` into an SVG path ``d`` string."""
    font = TTFont(str(font_path))
    upem = font["head"].unitsPerEm
    scale = font_size / upem
    cmap = font.getBestCmap()
    glyph_set = font.getGlyphSet()
    hmtx = font["hmtx"].metrics

    kern: dict[tuple[str, str], int] = {}
    if "kern" in font:
        for table in font["kern"].kernTables:
            kern.update(table.kernTable)

    commands: list[str] = []
    x = start_x
    prev_glyph: str | None = None
    for ch in text:
        gname = cmap[ord(ch)]
        if prev_glyph is not None and (prev_glyph, gname) in kern:
            x += kern[(prev_glyph, gname)] * scale
        pen = SVGPathPen(glyph_set)
        tpen = TransformPen(pen, (scale, 0, 0, -scale, x, baseline_y))
        glyph_set[gname].draw(tpen)
        d = pen.getCommands()
        if d:
            commands.append(d)
        advance_width, _ = hmtx[gname]
        x += advance_width * scale + tracking
        prev_glyph = gname
    return " ".join(commands), x


def render_logo_svg(
    *,
    view_w: int,
    qq_d: str,
    tools_d: str,
    primary: str,
    secondary: str,
    accent_start: str,
    accent_end: str,
    dot_bg: str,
    grad_id: str,
    pivot_angle: float = 38.5,
) -> str:
    """Render the Twin-q Monogram horizontal lockup as pure-path SVG."""
    rad = math.radians(pivot_angle)
    cx2 = round(40.0 + 16.0 * math.cos(rad), 2)
    cy2 = round(30.0 + 16.0 * math.sin(rad), 2)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {view_w} 96" width="{view_w}" height="96" role="img" aria-label="qqtools">
  <defs>
    <linearGradient id="{grad_id}" gradientUnits="userSpaceOnUse" x1="{cx2 - 16:.1f}" y1="{cy2 - 16:.1f}" x2="{cx2 + 16:.1f}" y2="{cy2 + 16:.1f}">
      <stop offset="0%" stop-color="{accent_start}"/>
      <stop offset="100%" stop-color="{accent_end}"/>
    </linearGradient>
  </defs>

  <!-- Twin geometric interlocking 'q' monogram (shared central stem, pivoted at (40, 30)) -->
  <g transform="translate(10, 12)">
    <circle cx="24" cy="30" r="16" fill="none" stroke="{primary}" stroke-width="6.5"/>
    <line x1="40" y1="30" x2="40" y2="62" stroke="{primary}" stroke-width="6.5" stroke-linecap="round"/>

    <circle cx="{cx2}" cy="{cy2}" r="16" fill="none" stroke="url(#{grad_id})" stroke-width="6.5"/>

    <circle cx="40" cy="30" r="3" fill="{dot_bg}"/>
  </g>

  <!-- Outlined pure-path wordmark (zero font dependency across platforms) -->
  <path d="{qq_d}" fill="{primary}"/>
  <path d="{tools_d}" fill="{secondary}"/>
</svg>
"""


def write_palette_pair(
    output_dir: Path,
    prefix: str,
    palette_name: str,
    palette: Palette,
    *,
    view_w: int,
    qq_d: str,
    tools_d: str,
    pivot_angle: float = 38.5,
) -> list[Path]:
    light_path = output_dir / f"{prefix}-light.svg"
    dark_path = output_dir / f"{prefix}-dark.svg"
    light_path.write_text(
        render_logo_svg(
            view_w=view_w,
            qq_d=qq_d,
            tools_d=tools_d,
            primary="#0F172A",
            secondary="#475569",
            accent_start=palette.light_start,
            accent_end=palette.light_end,
            dot_bg="#FFFFFF",
            grad_id=f"qqtools-{palette_name}-light",
            pivot_angle=pivot_angle,
        ),
        encoding="utf-8",
    )
    dark_path.write_text(
        render_logo_svg(
            view_w=view_w,
            qq_d=qq_d,
            tools_d=tools_d,
            primary="#F8FAFC",
            secondary="#94A3B8",
            accent_start=palette.dark_start,
            accent_end=palette.dark_end,
            dot_bg="#0D1117",
            grad_id=f"qqtools-{palette_name}-dark",
            pivot_angle=pivot_angle,
        ),
        encoding="utf-8",
    )
    return [light_path, dark_path]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate outlined SVG logos for qqtools.")
    parser.add_argument("--bold-font", default=DEFAULT_BOLD_FONT, help="TTF/OTF font path for 'qq'.")
    parser.add_argument("--regular-font", default=DEFAULT_REGULAR_FONT, help="TTF/OTF font path for 'tools'.")
    parser.add_argument("--font-size", type=float, default=50.0, help="Wordmark font size in SVG user units.")
    parser.add_argument("--pivot-angle", type=float, default=38.5, help="Second circle angle (deg) around (40, 30).")
    parser.add_argument(
        "--primary-palette",
        choices=tuple(PALETTES),
        default="flame",
        help="Palette used for canonical logo-light.svg and logo-dark.svg.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("static"), help="Output directory for generated SVGs.")
    args = parser.parse_args()

    qq_d, x_after_qq = text_to_svg_path(
        "qq",
        args.bold_font,
        font_size=args.font_size,
        start_x=96.0,
        baseline_y=64.0,
        tracking=-1.5,
    )
    tools_d, x_end = text_to_svg_path(
        "tools",
        args.regular_font,
        font_size=args.font_size,
        start_x=x_after_qq + 1.0,
        baseline_y=64.0,
        tracking=-1.0,
    )
    view_w = round(x_end + 14.0)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    colorways_dir = args.output_dir / "colorways"
    colorways_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, palette in PALETTES.items():
        written.extend(
            write_palette_pair(
                colorways_dir,
                f"logo-{name}",
                name,
                palette,
                view_w=view_w,
                qq_d=qq_d,
                tools_d=tools_d,
                pivot_angle=args.pivot_angle,
            )
        )
    written.extend(
        write_palette_pair(
            args.output_dir,
            "logo",
            args.primary_palette,
            PALETTES[args.primary_palette],
            view_w=view_w,
            qq_d=qq_d,
            tools_d=tools_d,
            pivot_angle=args.pivot_angle,
        )
    )
    print(f"Generated {len(written)} SVG files in {args.output_dir} (viewBox 0 0 {view_w} 96).")


if __name__ == "__main__":
    main()
