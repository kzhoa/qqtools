from __future__ import annotations

import io
import math
import re
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render
from qqtools.plugins.qexp.cli.output.components import (
    ASCII_FRAMES,
    BRAILLE_FRAMES,
    Spinner,
    StatusSpinner,
    format_display_path,
    format_display_paths,
    format_path_prompt_block,
    format_progress_bar,
    format_project_header,
    rail_indent,
    spinner_frame,
    spinner_glyph,
    status_led,
    style_num,
)
from qqtools.plugins.qexp.cli.output.primitives import _display_width, is_ascii_mode
from qqtools.plugins.qexp.cli.output.primitives import format_progress_bar as primitives_format_progress_bar
from qqtools.plugins.qexp.cli.output.setup import _render_project_list
from qqtools.plugins.qexp.cli.output.style import (
    BOLD,
    CYAN,
    DIM,
    GREEN,
    RESET,
    split_styled_segments,
    style_bold,
    style_continuation,
    style_dim,
    style_key_value_line,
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
    assert wrapped_colored.startswith(f"{style_bold('Project:', color=True)} ")
    assert "project-alpha" in wrapped_colored
    assert "…" in wrapped_colored
    assert "\n" not in wrapped_colored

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


def test_status_led_uses_green_for_running_and_checkmark_for_succeeded() -> None:
    assert status_led("running", color=True, ascii_mode=False) == f"{GREEN}●{RESET} "
    assert status_led("running", color=True, ascii_mode=True) == ""
    assert status_led("succeeded", color=True, ascii_mode=False) == f"{GREEN}✓{RESET} "
    assert status_led("succeeded", color=True, ascii_mode=True) == f"{GREEN}[ok]{RESET} "
    assert status_led("completed", color=True, ascii_mode=False) == f"{GREEN}✓{RESET} "
    assert status_led("completed", color=True, ascii_mode=True) == f"{GREEN}[ok]{RESET} "
    assert status_led("succeeded", color=False, ascii_mode=False) == ""
    assert status_led("succeeded", color=False, ascii_mode=True) == ""


def test_spinner_primitives_status_spinner_and_watch_surfaces() -> None:
    assert spinner_glyph(0, ascii_mode=False) == BRAILLE_FRAMES[0]
    assert spinner_glyph(11, ascii_mode=False) == BRAILLE_FRAMES[1]
    assert spinner_glyph(2, ascii_mode=True) == ASCII_FRAMES[2]
    assert spinner_frame(0, color=True, ascii_mode=False) == f"{GREEN}⠋{RESET}"
    assert spinner_frame(1, color=True, ascii_mode=True) == f"{GREEN}/{RESET}"
    assert spinner_frame(0, color=False, ascii_mode=False) == ""

    now = [10.0]
    spinner = Spinner(interval_seconds=0.1, color=True, ascii_mode=False, clock=lambda: now[0])
    assert spinner.step() == 0
    assert spinner.frame() == f"{GREEN}⠋{RESET}"
    now[0] = 10.25
    assert spinner.step() == 2
    assert spinner.frame() == f"{GREEN}⠹{RESET}"

    # StatusSpinner animates on colored TTY and clears cleanly; disabled mode sleeps once without writing.
    stream = io.StringIO()
    sleeps: list[float] = []

    def _fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    active = StatusSpinner(
        "Waiting for t-1...",
        stream=stream,
        color=True,
        ascii_mode=False,
        interval_seconds=0.1,
        clock=lambda: now[0],
    )
    active.sleep(0.25, sleep_fn=_fake_sleep)
    assert len(sleeps) == 3
    assert f"{GREEN}⠋{RESET}" in stream.getvalue()
    assert f"{GREEN}⠙{RESET}" in stream.getvalue()
    active.clear()
    assert stream.getvalue().endswith("\r\x1b[2K")

    disabled_stream = io.StringIO()
    disabled_sleeps: list[float] = []
    disabled = StatusSpinner("Waiting...", stream=disabled_stream, color=False)
    disabled.sleep(1.5, sleep_fn=disabled_sleeps.append)
    disabled.clear()
    assert disabled_sleeps == [1.5]
    assert disabled_stream.getvalue() == ""

    # State lines with leading markers/spinner glyphs style green in both Rich and ANSI watch renderers.
    assert split_styled_segments("State: ⠹ running") == [("State: ", None), ("⠹ running", "green")]
    assert split_styled_segments("State: ● running") == [("State: ", None), ("● running", "green")]
    assert split_styled_segments("State: ✓ succeeded") == [("State: ", None), ("✓ succeeded", "green")]
    assert split_styled_segments("State: [ok] succeeded") == [("State: ", None), ("[ok] succeeded", "green")]
    assert style_key_value_line("State: ⠹ running", color=True) == f"State: {GREEN}⠹ running{RESET}"

    # StatusSpinner truncates long messages to fit one physical row so \r\x1b[2K always erases cleanly.
    narrow_stream = io.StringIO()
    narrow_spinner = StatusSpinner(
        "Waiting for group " + ("a" * 64) + " (3 tasks)...",
        stream=narrow_stream,
        color=True,
        ascii_mode=False,
        width=40,
        clock=lambda: 0.0,
    )
    narrow_spinner.render(0.0)
    raw_written = narrow_stream.getvalue()
    plain_written = raw_written.replace("\r\x1b[2K", "").replace(GREEN, "").replace(DIM, "").replace(RESET, "")
    assert len(plain_written) <= 39
    assert plain_written.endswith("…")

    # Task show uses ● for running and ✓ / [ok] for succeeded on colored TTY, plain when uncolored.
    def _task_show_payload(projection: str) -> dict[str, object]:
        return {
            "task": {
                "task_id": "t-1",
                "name": "train",
                "group_name": None,
                "depends_on_task_ids": [],
                "spec": {"command": ["python", "train.py"], "requested_gpus": 1},
                "state": {"projection": projection, "reason": None},
                "placement": {"mode": "machines", "machines": ["g1"]},
                "scheduling": None if projection == "succeeded" else {"queue_rank": 1, "paused": False},
                "control": {"cancellation_operation_id": None},
            },
            "dependency_gate": {"state": "ready", "reasons": {}},
            "attempts": [],
            "progress": {"status": "no_report"},
        }

    show_running_tty = render(
        CliOutput(OutputKind.TASK_SHOW, _task_show_payload("running"), {"color": True, "ascii": False}),
        "human",
    )
    assert f"State: {GREEN}● running{RESET}" in show_running_tty
    show_succeeded_tty = render(
        CliOutput(OutputKind.TASK_SHOW, _task_show_payload("succeeded"), {"color": True, "ascii": False}),
        "human",
    )
    assert f"State: {GREEN}✓ succeeded{RESET}" in show_succeeded_tty
    show_succeeded_ascii = render(
        CliOutput(OutputKind.TASK_SHOW, _task_show_payload("succeeded"), {"color": True, "ascii": True}),
        "human",
    )
    assert f"State: {GREEN}[ok] succeeded{RESET}" in show_succeeded_ascii
    show_succeeded_plain = render(
        CliOutput(OutputKind.TASK_SHOW, _task_show_payload("succeeded"), {"color": False, "ascii": False}),
        "human",
    )
    assert "State: succeeded" in show_succeeded_plain
    assert "✓" not in show_succeeded_plain

    # show --details and single-Task wait also use ● / ✓ / [ok] consistently on colored TTY.
    show_details_tty = render(
        CliOutput(
            OutputKind.TASK_SHOW,
            _task_show_payload("succeeded"),
            {"color": True, "ascii": False, "details": True},
        ),
        "human",
    )
    assert f"State: {GREEN}✓ succeeded{RESET}" in show_details_tty
    wait_payload = {
        "schema_version": 1,
        "task_id": "t-1",
        "project": {"project_id": "p-1", "shared_root": "/shared/proj/.qexp"},
        "selected_attempt_number": 1,
        "selected_attempt_id": "att-1",
        "outcome": "succeeded",
        "reason": None,
        "task_exit_code": 0,
        "error": None,
    }
    wait_tty = render(CliOutput(OutputKind.TASK_WAIT, wait_payload, {"color": True, "ascii": False}), "human")
    assert f"Wait: 1 {GREEN}✓{RESET} {GREEN}succeeded{RESET}" in wait_tty
    wait_ascii = render(CliOutput(OutputKind.TASK_WAIT, wait_payload, {"color": True, "ascii": True}), "human")
    assert f"Wait: 1 {GREEN}[ok]{RESET} {GREEN}succeeded{RESET}" in wait_ascii
    wait_plain = render(CliOutput(OutputKind.TASK_WAIT, wait_payload, {"color": False, "ascii": False}), "human")
    assert wait_plain.splitlines()[0] == "Wait: 1 succeeded"

    # Task watch renders spinner for running and ✓ / [ok] upon reaching terminal succeeded.
    watch_payload = {
        "schema_version": 1,
        "revision": 1,
        "task_id": "t-1",
        "name": "train",
        "phase": "running",
        "reason": None,
        "terminal": False,
        "observation_state": "no_report",
        "observation_reason": None,
        "progress": {"status": "no_report"},
        "selected_attempt": {
            "attempt_id": "att-1",
            "attempt_number": 1,
            "phase": "running",
            "machine_name": "g1",
            "log_path": None,
        },
    }
    watch_with_spinner = render(
        CliOutput(
            OutputKind.TASK_WATCH,
            watch_payload,
            {"spinner_enabled": True, "spinner_step": 3, "ascii": False},
        ),
        "human",
    )
    assert "State: ⠸ running" in watch_with_spinner
    watch_succeeded = render(
        CliOutput(
            OutputKind.TASK_WATCH,
            {**watch_payload, "phase": "succeeded", "terminal": True},
            {"spinner_enabled": True, "spinner_step": 3, "ascii": False},
        ),
        "human",
    )
    assert "State: ✓ succeeded" in watch_succeeded
    watch_succeeded_ascii = render(
        CliOutput(
            OutputKind.TASK_WATCH,
            {**watch_payload, "phase": "succeeded", "terminal": True},
            {"spinner_enabled": True, "spinner_step": 3, "ascii": True},
        ),
        "human",
    )
    assert "State: [ok] succeeded" in watch_succeeded_ascii
    watch_plain = render(CliOutput(OutputKind.TASK_WATCH, watch_payload, {}), "human")
    assert "State: running" in watch_plain
    assert "⠸" not in watch_plain

    # ps --watch renders spinning green Running heading; one-shot ps keeps static green dot.
    ps_payload = {
        "schema_version": 1,
        "machine": {
            "initialized": True,
            "machine_name": "g1",
            "agent_state": "active",
            "gpu_slots": [{"gpu_id": 0, "task_id": "t-1"}],
            "cpu_lane": {"capacity_slots": 4, "reserved_slots": 0, "free_slots": 4},
        },
        "projects": [
            {
                "project_id": "p-1",
                "project_root": "/shared/proj",
                "shared_root": "/shared/proj/.qexp",
                "status": "complete",
                "counts_exact": True,
                "observed_total": 1,
                "counts": {"running": 1, "queued": 0, "blocked": 0, "failed": 0, "succeeded": 0, "cancelled": 0},
                "tasks": [
                    {
                        "task_id": "t-1",
                        "name": "train",
                        "phase": "running",
                        "lane": "gpu",
                        "requested_gpus": 1,
                    }
                ],
            }
        ],
    }
    ps_watch_tty = render(
        CliOutput(OutputKind.SUMMARY, ps_payload, {"color": True, "ascii": False, "spinner_step": 4}),
        "human",
    )
    assert f"{GREEN}⠼{RESET} {BOLD}{GREEN}Running (1){RESET}" in ps_watch_tty
    ps_watch_ascii = render(
        CliOutput(OutputKind.SUMMARY, ps_payload, {"color": True, "ascii": True, "spinner_step": 1}),
        "human",
    )
    assert f"{GREEN}/{RESET} {BOLD}{GREEN}Running (1){RESET}" in ps_watch_ascii
    ps_watch_plain = render(
        CliOutput(OutputKind.SUMMARY, ps_payload, {"color": False, "ascii": False, "spinner_step": 4}),
        "human",
    )
    assert "● Running (1)" in ps_watch_plain
    assert "⠼" not in ps_watch_plain

    # queue --watch prefixes watch footer with green spinner only when GPUs are reserved and colored.
    queue_payload = {
        "schema_version": 1,
        "scheduling_model": "ranked_queue_v1",
        "active_features": ["ranked-queue-v1"],
        "observed_at": "2026-12-17T00:00:00Z",
        "observation_budget": {
            "file_reads_consumed": 1,
            "task_hydrations_consumed": 1,
            "bytes_consumed": 128,
            "elapsed_ms": 2,
        },
        "project": {"project_id": "p-1", "path": "/shared/proj", "selection_source": "cwd"},
        "completeness": "complete",
        "filters": {"worker": None, "group": None},
        "summary": {"machine_count": 1, "visible_gpus": 1, "reserved_visible_gpus": 1, "queued_tasks": 0},
        "machines": [
            {
                "machine_name": "g1",
                "freshness": "fresh",
                "resource_freshness": "fresh",
                "visible_gpu_ids": [0],
                "reserved_gpu_ids": [0],
                "unreserved_gpu_ids": [],
                "draining_gpu_ids": [],
                "gpu_slots": [
                    {"gpu_id": 0, "state": "reserved_this_project", "task_id": "t-1", "reservation_id": "r1"}
                ],
                "waiting_candidates": [],
                "external_blockers": [],
            }
        ],
        "shared_pools": [],
        "dependency_waiting": [],
        "cpu_waiting": [],
        "next_actions": [],
    }
    queue_watch_tty = render(
        CliOutput(
            OutputKind.QUEUE,
            queue_payload,
            {"color": True, "ascii": False, "watch_interval": 2.0, "spinner_step": 2},
        ),
        "human",
    )
    assert f"{GREEN}[  t-1   ]{RESET}" in queue_watch_tty
    assert f"{GREEN}⠹{RESET} {DIM}Watching every 2s · Ctrl-C to stop{RESET}" in queue_watch_tty
    queue_watch_plain = render(
        CliOutput(
            OutputKind.QUEUE,
            queue_payload,
            {"color": False, "ascii": False, "watch_interval": 2.0, "spinner_step": 2},
        ),
        "human",
    )
    assert "Watching every 2s · Ctrl-C to stop" in queue_watch_plain
    assert "⠹" not in queue_watch_plain

    # Machine-wide CPU-lane occupancy and foreign-Project GPU reservations must not trigger false-positive queue animation.
    cpu_only_queue = {
        **queue_payload,
        "summary": {"machine_count": 1, "visible_gpus": 1, "reserved_visible_gpus": 0, "queued_tasks": 0},
        "machines": [
            {
                **queue_payload["machines"][0],
                "reserved_gpu_ids": [],
                "unreserved_gpu_ids": [0],
                "gpu_slots": [{"gpu_id": 0, "state": "unreserved"}],
                "cpu_lane": {"observable": True, "capacity_slots": 4, "reserved_slots": 1},
            }
        ],
    }
    cpu_watch = render(
        CliOutput(
            OutputKind.QUEUE,
            cpu_only_queue,
            {"color": True, "ascii": False, "watch_interval": 2.0, "spinner_step": 1},
        ),
        "human",
    )
    assert "⠙" not in cpu_watch

    other_proj_queue = {
        **queue_payload,
        "machines": [
            {
                **queue_payload["machines"][0],
                "gpu_slots": [{"gpu_id": 0, "state": "reserved_other_project"}],
            }
        ],
    }
    other_proj_watch = render(
        CliOutput(
            OutputKind.QUEUE,
            other_proj_queue,
            {"color": True, "ascii": False, "watch_interval": 2.0, "spinner_step": 1},
        ),
        "human",
    )
    assert "⠙" not in other_proj_watch


def test_format_display_path_elision_collision_and_project_list_anchors() -> None:
    long_path = "/inspire/hdd/tenant_predefaa-9a1b-4522-bb10-8850f313be13/global_user/6168-liuweiqi/proj/lieformer"
    assert format_display_path(long_path, max_width=None) == long_path
    assert format_display_path("/short/proj", max_width=40) == "/short/proj"

    mid = format_display_path(long_path, max_width=42)
    assert mid.startswith("/inspire/…/")
    assert mid.endswith("/proj/lieformer")
    assert _display_width(mid) <= 42

    mid_ascii = format_display_path(long_path, max_width=42, ascii_mode=True)
    assert mid_ascii.startswith("/inspire/.../")
    assert "…" not in mid_ascii
    assert _display_width(mid_ascii) <= 42

    # Narrow budget degrades gracefully from middle-ellipsis to left-ellipsis without crushing basename.
    narrow = format_display_path(long_path, max_width=18)
    assert narrow == "…/proj/lieformer"
    assert _display_width(narrow) <= 18

    # Extreme narrow fallback keeps leading ellipsis even when bare basename would fit.
    extreme = format_display_path("/a/verylongbasename", max_width=17)
    assert extreme.startswith("…")
    assert _display_width(extreme) <= 17
    extreme_ascii = format_display_path("/inspire/hdd/proj/lieformer", max_width=11, ascii_mode=True)
    assert extreme_ascii.startswith("...")
    assert _display_width(extreme_ascii) <= 11

    # format_project_header respects elide=False (--details) and ascii_mode=True.
    long_hdr = f"Project: {long_path}"
    hdr_details = format_project_header(long_hdr, width=60, color=True, wrap=True, elide=False)
    assert long_path in hdr_details
    hdr_ascii = format_project_header(long_hdr, width=60, color=True, wrap=True, ascii_mode=True)
    assert "…" not in hdr_ascii and "..." in hdr_ascii

    # Collision safety: distinct paths that would elide identically fall back to full sanitized paths.
    p_a = "/inspire/hdd/tenant-aaa-1111111111111111/global_user/proj/lieformer"
    p_b = "/inspire/hdd/tenant-bbb-2222222222222222/global_user/proj/lieformer"
    disambiguated = format_display_paths([p_a, p_b], max_width=32)
    assert disambiguated == [p_a, p_b]

    # Helpers: rail_indent and style_num.
    assert rail_indent(color=True, ascii_mode=False) == "  "
    assert rail_indent(color=True, ascii_mode=True) == ""
    assert rail_indent(color=False, ascii_mode=False) == ""
    assert style_num(4, color=True) == f"{BOLD}4{RESET}"
    assert style_num(0, color=False) == "0"

    # project list: semantic LED anchors + middle-elision on colored Unicode TTY; plain/details preserve full paths.
    payload = {
        "projects": [
            {"shared_root": f"{long_path}/.qexp", "machine_name": "g2", "effective_enabled": True, "status": "ok"},
            {
                "shared_root": "/inspire/hdd/tenant_predefaa-9a1b-4522-bb10-8850f313be13/global_user/6168-liuweiqi/proj/archive/.qexp",
                "machine_name": "g2",
                "effective_enabled": False,
                "status": "ok",
            },
        ]
    }
    tty = _render_project_list(payload, {"color": True, "ascii": False, "terminal_width": 80})
    tty_lines = tty.splitlines()
    assert f"  {GREEN}●{RESET} " in tty_lines[1]
    assert "/inspire/…/" in tty_lines[1]
    assert f"  {DIM}○{RESET} " in tty_lines[2]

    plain = _render_project_list(
        payload, {"color": False, "ascii": False, "terminal_width": 80, "saved_project_root": long_path}
    )
    assert "\x1b[" not in plain
    assert f"  * {long_path}" in plain.splitlines()[1]
    assert plain.splitlines()[2].startswith("  - /inspire/hdd/")

    details = _render_project_list(payload, {"color": True, "ascii": False, "terminal_width": 80, "details": True})
    assert long_path in details

    # Unknown effective_enabled ("—") still gets a 4-column semantic LED anchor in colored Unicode TTY.
    unknown_payload = {
        "projects": [{"shared_root": "/shared/unknown/.qexp", "machine_name": "g2", "effective_enabled": None}]
    }
    unknown_tty = _render_project_list(unknown_payload, {"color": True, "ascii": False, "terminal_width": 80})
    assert "●" in unknown_tty.splitlines()[1]


def test_status_spinner_delay_progress_bar_width_and_ascii_contract() -> None:
    ansi_re = re.compile(r"\x1b\[[0-9;]*m")
    now = [100.0]
    stream = io.StringIO()
    spinner = StatusSpinner(
        "Checking project storage…",
        stream=stream,
        color=True,
        ascii_mode=False,
        width=80,
        delay_seconds=0.15,
        clock=lambda: now[0],
    )
    # Before delay_seconds elapses: zero bytes written.
    spinner.render(100.10)
    assert stream.getvalue() == ""
    # After delay_seconds elapses: renders cleanly.
    spinner.set_status("Checking project storage…", step=2, total=4)
    spinner.render(100.20)
    out = stream.getvalue()
    plain = ansi_re.sub("", out.replace("\r\x1b[2K", ""))
    assert "[█████░░░░░]" in plain
    assert "2/4" in plain
    assert _display_width(plain) <= 79

    # Wide counts and incomplete-bar cap (999/1000 must not look 100% full; 1000/1000 is full).
    for step, total in ((0, 1), (0, 200), (100, 200), (999, 1000), (1000, 1000)):
        s = io.StringIO()
        sp = StatusSpinner("Cancelling tasks…", stream=s, color=True, ascii_mode=False, width=80, clock=lambda: 1.0)
        sp.set_status("Cancelling tasks…", step=step, total=total)
        sp.render(1.0)
        rendered = s.getvalue().replace("\r\x1b[2K", "")
        assert not rendered.endswith("\x1b")  # no torn ANSI escape
        vis = ansi_re.sub("", rendered)
        assert _display_width(vis) <= 79
        assert f"{step}/{total}" in vis
        if step < total:
            assert "[██████████]" not in vis
        else:
            assert "[██████████]" in vis

    # 59 vs 60 column transition: 59 drops bar to compact k/N; 60 shows bar.
    s59, s60 = io.StringIO(), io.StringIO()
    sp59 = StatusSpinner("Checking…", stream=s59, color=True, ascii_mode=False, width=59, clock=lambda: 1.0)
    sp59.set_status("Checking…", step=2, total=4)
    sp59.render(1.0)
    vis59 = ansi_re.sub("", s59.getvalue().replace("\r\x1b[2K", ""))
    assert "[" not in vis59 and "2/4" in vis59 and _display_width(vis59) <= 58

    sp60 = StatusSpinner("Checking…", stream=s60, color=True, ascii_mode=False, width=60, clock=lambda: 1.0)
    sp60.set_status("Checking…", step=2, total=4)
    sp60.render(1.0)
    vis60 = ansi_re.sub("", s60.getvalue().replace("\r\x1b[2K", ""))
    assert "[" in vis60 and "2/4" in vis60 and _display_width(vis60) <= 59

    # Strict ASCII mode: zero Unicode whether truncated or untruncated.
    s_ascii = io.StringIO()
    sp_ascii = StatusSpinner(
        "Checking — stage · loading…", stream=s_ascii, color=True, ascii_mode=True, width=80, clock=lambda: 1.0
    )
    sp_ascii.set_status("Checking — stage · loading…", step=1, total=4)
    sp_ascii.render(1.0)
    vis_ascii = ansi_re.sub("", s_ascii.getvalue().replace("\r\x1b[2K", ""))
    assert all(ord(ch) < 128 for ch in vis_ascii)
    assert "[###-------]" in vis_ascii or "[##--------]" in vis_ascii
    assert "--" in vis_ascii and "|" in vis_ascii and "..." in vis_ascii

    # Closed stream (ValueError) disables cleanly without raising.
    closed_stream = io.StringIO()
    closed_stream.close()
    sp_closed = StatusSpinner("Working…", stream=closed_stream, color=True, clock=lambda: 1.0)
    sp_closed.render(1.0)
    assert sp_closed.enabled is False
    sp_closed.clear()
