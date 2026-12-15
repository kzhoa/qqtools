from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp.cli.output.primitives import format_progress_bar as primitives_format_progress_bar
from qqtools.plugins.qexp.cli.output.primitives import is_ascii_mode
from qqtools.plugins.qexp.cli.output.style import (
    BOLD,
    CYAN,
    DIM,
    GREEN,
    RESET,
    format_path_prompt_block,
    format_progress_bar,
    format_project_header,
    style_bold,
    style_continuation,
    style_dim,
    style_lines,
    style_text,
)


def _stream(*, is_tty: bool | None = True, encoding: str | None = "utf-8") -> SimpleNamespace:
    if is_tty is None:
        return SimpleNamespace(encoding=encoding)
    return SimpleNamespace(isatty=lambda: is_tty, encoding=encoding)


def test_is_ascii_mode_honors_explicit_override_and_term(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    assert is_ascii_mode({"ascii": True}, stream=_stream(is_tty=True, encoding="utf-8")) is True
    assert is_ascii_mode({"ascii": False}, stream=_stream(is_tty=False, encoding="ascii")) is False

    monkeypatch.setenv("TERM", "dumb")
    assert is_ascii_mode({}, stream=_stream(is_tty=True, encoding="utf-8")) is True
    assert is_ascii_mode({"color": True}, stream=_stream(is_tty=True, encoding="utf-8")) is True


def test_is_ascii_mode_checks_encoding_color_and_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    assert is_ascii_mode({}, stream=_stream(is_tty=True, encoding="ascii")) is True
    assert is_ascii_mode({"color": True}, stream=_stream(is_tty=True, encoding="latin-1")) is True
    assert is_ascii_mode({"color": True}, stream=_stream(is_tty=False, encoding="utf-8")) is False
    assert is_ascii_mode({}, stream=_stream(is_tty=False, encoding="utf-8")) is True
    assert is_ascii_mode({}, stream=_stream(is_tty=None, encoding="utf-8")) is True
    assert is_ascii_mode({}, stream=_stream(is_tty=True, encoding="UTF-8")) is False
    assert is_ascii_mode({}, stream=_stream(is_tty=True, encoding=None)) is False


@pytest.mark.parametrize(
    ("percent", "pct_text", "expected_unicode", "expected_ascii"),
    [
        (0, None, "[░░░░░░░░░░]    0%", "[----------]    0%"),
        (6, None, "[▌░░░░░░░░░]    6%", "[#---------]    6%"),
        (53, None, "[█████▌░░░░]   53%", "[#####-----]   53%"),
        (86, None, "[████████▌░]   86%", "[#########-]   86%"),
        (100, None, "[██████████]  100%", "[##########]  100%"),
        (100, "100.0%", "[██████████]  100%", "[##########]  100%"),
        (99.9, "<100%", "[█████████▌] <100%", "[#########-] <100%"),
        (float("nan"), None, "[░░░░░░░░░░]    0%", "[----------]    0%"),
        (float("inf"), None, "[░░░░░░░░░░]    0%", "[----------]    0%"),
        (-12.5, None, "[░░░░░░░░░░]    0%", "[----------]    0%"),
        (140.0, None, "[██████████]  100%", "[##########]  100%"),
    ],
)
def test_format_progress_bar_plain_modes(
    percent: float,
    pct_text: str | None,
    expected_unicode: str,
    expected_ascii: str,
) -> None:
    unicode_bar = format_progress_bar(percent, color=False, ascii_mode=False, pct_text=pct_text)
    ascii_bar = format_progress_bar(percent, color=False, ascii_mode=True, pct_text=pct_text)
    assert unicode_bar == expected_unicode
    assert ascii_bar == expected_ascii
    assert "\x1b" not in unicode_bar
    assert "\x1b" not in ascii_bar
    assert primitives_format_progress_bar(percent, color=False, ascii_mode=False, pct_text=pct_text) == expected_unicode


def test_format_progress_bar_colors_incomplete_vs_complete() -> None:
    incomplete = format_progress_bar(53, color=True, ascii_mode=False)
    assert incomplete == (f"{DIM}[{RESET}{CYAN}█████▌{RESET}{DIM}░░░░{RESET}{DIM}]{RESET} {BOLD}{CYAN}  53%{RESET}")

    almost = format_progress_bar(100, color=True, ascii_mode=False, pct_text="<100%")
    assert almost == f"{DIM}[{RESET}{CYAN}█████████▌{RESET}{DIM}]{RESET} {BOLD}{CYAN}<100%{RESET}"

    complete = format_progress_bar(100, color=True, ascii_mode=False, pct_text="100.0%")
    assert complete == f"{DIM}[{RESET}{GREEN}██████████{RESET}{DIM}]{RESET} {BOLD}{GREEN} 100%{RESET}"

    zero = format_progress_bar(math.nan, color=True, ascii_mode=True)
    assert zero == f"{DIM}[{RESET}{DIM}----------{RESET}{DIM}]{RESET} {BOLD}{CYAN}   0%{RESET}"


def test_format_project_header_responsive_wrap_and_color() -> None:
    short = "Project: /work/proj"
    assert format_project_header(short, width=80, color=False, wrap=True) == short
    assert (
        format_project_header(short, width=80, color=True, wrap=True)
        == f"{style_bold('Project:', color=True)} /work/proj"
    )

    long_header = "Project: /very/long/shared/workspace/path/project-alpha"
    wrapped = format_project_header(long_header, width=40, color=False, wrap=True)
    assert wrapped == "Project:\n  /very/long/shared/workspace/path/project-alpha"
    assert "\x1b" not in wrapped

    wrapped_colored = format_project_header(long_header, width=40, color=True, wrap=True)
    assert wrapped_colored == f"{style_bold('Project:', color=True)}\n  /very/long/shared/workspace/path/project-alpha"

    not_wrapped = format_project_header(long_header, width=40, color=False, wrap=False)
    assert not_wrapped == long_header

    plain_title = "Machine status"
    assert format_project_header(plain_title, width=10, color=False, wrap=True) == plain_title
    assert format_project_header(plain_title, width=10, color=True, wrap=True) == style_bold(plain_title, color=True)


def test_format_path_prompt_block_single_and_multi_path() -> None:
    single = format_path_prompt_block(
        "Initialize project?",
        [(None, "/work/proj/.qexp")],
        "Proceed? [y/N] ",
        color=False,
        ascii_mode=False,
    )
    assert single == "Initialize project?\n  ┌─ /work/proj/.qexp\n  └─ Proceed? [y/N] "
    assert single.endswith(" ")
    assert "\x1b" not in single

    multi_ascii = format_path_prompt_block(
        "Initialize project?",
        [("Git root", "/work/proj"), ("Project", "/work/proj/.qexp")],
        "Proceed? [Y/n] ",
        color=False,
        ascii_mode=True,
    )
    assert multi_ascii == (
        "Initialize project?\n  +- Git root: /work/proj\n  |- Project: /work/proj/.qexp\n  `- Proceed? [Y/n] "
    )

    colored = format_path_prompt_block(
        "Initialize project?",
        [("Git root", "/work/proj"), (None, "/work/proj/.qexp")],
        "Proceed? [y/N] ",
        color=True,
        ascii_mode=False,
    )
    expected = "\n".join(
        [
            "Initialize project?",
            f"  {style_dim('┌─ ', color=True)}{style_dim('Git root: ', color=True)}{style_text('/work/proj', CYAN, color=True)}",
            f"  {style_dim('├─ ', color=True)}{style_text('/work/proj/.qexp', CYAN, color=True)}",
            f"  {style_dim('└─ ', color=True)}Proceed? {style_dim('[y/N] ', color=True)}",
        ]
    )
    assert colored == expected


def test_style_dim_prefixes_continuation_and_multiline_continue_with() -> None:
    prefixes = (
        "Show: qexp show t1",
        "Logs: qexp logs t1",
        "Inspect: qexp inspect t1",
        "Read-only preview: qexp status",
        "If you still want to cancel it, run: qexp cancel t1",
    )
    for line in prefixes:
        assert style_lines(line, color=True) == style_dim(line, color=True)
        assert style_lines(line, color=False) == line

    one_line = "Continue with: qexp ps"
    two_line = "Continue with:\n  qexp run --project /very/long/path"
    assert style_continuation(one_line, color=False) == one_line
    assert style_continuation(two_line, color=False) == two_line
    assert style_continuation(one_line, color=True) == style_dim(one_line, color=True)
    assert style_continuation(two_line, color=True) == (
        f"{style_dim('Continue with:', color=True)}\n{style_dim('  qexp run --project /very/long/path', color=True)}"
    )

    block = "State: running\nContinue with:\n  qexp run --project /very/long/path\n  not a continuation"
    styled_lines = style_lines(block, color=True).splitlines()
    assert styled_lines[1] == style_dim("Continue with:", color=True)
    assert styled_lines[2] == style_dim("  qexp run --project /very/long/path", color=True)
    assert styled_lines[3] == "  not a continuation"
