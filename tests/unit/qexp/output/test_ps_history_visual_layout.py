"""Visual layout and progress-bar regression tests for `qexp ps`, `qexp history`, and `qexp show`."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone

import pytest

from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render
from qqtools.plugins.qexp.cli.output.primitives import _display_width

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _machine(name: str = "g2") -> dict[str, object]:
    return {
        "initialized": True,
        "machine_name": name,
        "agent_state": "running",
        "gpu_slots": [
            {"gpu_id": 0, "task_id": "8mjnp9t5vnpc"},
            {"gpu_id": 1, "task_id": "8mjnp9t5vnpc"},
            {"gpu_id": 2, "task_id": None},
            {"gpu_id": 3, "task_id": None},
        ],
        "cpu_lane": {"reserved_slots": 0, "capacity": 8},
    }


def _iso_ago(seconds: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(seconds=seconds)).isoformat()


@pytest.mark.parametrize(
    ("note", "expected_plain_fragments"),
    [
        (
            "train · 86% · 5,399/6,250 batch · batch_time=0.1448, e_mae=0.0123",
            ["train", "[████████▌░]   86%", "5,399/6,250 batch", "· batch_time=0.1448, e_mae=0.0123"],
        ),
        (
            "train · <100% · 6,249/6,250 batch",
            ["train", "[█████████▌] <100%", "6,249/6,250 batch"],
        ),
        (
            "train · 120/1000 step (12.0%) · loss=0.4",
            ["train", "[█░░░░░░░░░] 12.0%", "120/1000 step", "· loss=0.4"],
        ),
        (
            "train · 1000/1000 step (100.0%)",
            ["train", "[██████████]  100%", "1000/1000 step"],
        ),
        (
            "epoch 3/10 (30%)",
            ["[███░░░░░░░]   30%", "epoch 3/10"],
        ),
        (
            "train · 1,200 step · loss=0.4",
            ["train  1,200 step · loss=0.4"],
        ),
        (
            "unavailable (no report yet)",
            ["unavailable (no report yet)"],
        ),
    ],
)
def test_ps_progress_note_all_five_shapes_utf8_and_color(note: str, expected_plain_fragments: list[str]) -> None:
    payload = {
        "schema_version": 1,
        "machine": _machine(),
        "projects": [
            {
                "project_id": "proj-1",
                "project_root": "/shared/proj",
                "shared_root": "/shared/proj/.qexp",
                "status": "complete",
                "counts_exact": True,
                "observed_total": 1,
                "counts": {"running": 1, "queued": 0, "blocked": 0, "failed": 0, "succeeded": 0, "cancelled": 0},
                "tasks": [
                    {
                        "task_id": "8mjnp9t5vnpc",
                        "name": "LF-SPEC-01-B4",
                        "phase": "running",
                        "lane": "gpu",
                        "requested_gpus": 2,
                        "claim_machine": "g2",
                        "group": "lf-spec-01",
                        "started_at": _iso_ago(600),
                        "note": note,
                    }
                ],
            }
        ],
    }
    colored = render(
        CliOutput(OutputKind.SUMMARY, payload, {"color": True, "ascii": False, "terminal_width": 140}),
        "human",
    )
    plain = _strip_ansi(colored)
    for fragment in expected_plain_fragments:
        assert fragment in plain
    if "unavailable" in note:
        assert "\x1b[2munavailable (no report yet)\x1b[0m" in colored
        assert "[" not in plain.split("↳", 1)[1]
    elif "1,200 step" in note:
        assert "\x1b[36mtrain\x1b[0m  1,200 step · loss=0.4" in colored
    elif "100.0%" in note:
        assert "100.0%" not in plain
        assert "\x1b[32m██████████\x1b[0m" in colored
    elif "<100%" in note:
        assert "\x1b[36m█████████▌\x1b[0m" in colored

    ascii_plain = render(
        CliOutput(OutputKind.SUMMARY, payload, {"color": False, "ascii": True, "terminal_width": 140}),
        "human",
    )
    assert "\x1b" not in ascii_plain
    assert "->" in ascii_plain
    assert "↳" not in ascii_plain
    assert "Running (1)" in ascii_plain
    assert "● Running" not in ascii_plain
    assert json.loads(render(CliOutput(OutputKind.SUMMARY, payload, {}), "json")) == payload


@pytest.mark.parametrize("width", [80, 120, 140])
def test_ps_layout_margins_alignment_and_narrow_fallback(width: int) -> None:
    long_project = (
        "/inspire/hdd/tenant_predefaa-9a1b-4522-bb10-8850f313be13/global_user/6168-liuweiqi/"
        "research/projects/lieformer-equivariant-experiments/run-01"
    )
    long_name = "LF-SPEC-01-B4 Stochastic f=4 Intermediate Drop p=0.15 with extra long suffix for testing"
    long_reason = (
        "CUDA out of memory while allocating 12.4 GiB tensor on device 0 during forward pass of equivariant block"
    )
    payload = {
        "schema_version": 1,
        "machine": _machine(),
        "projects": [
            {
                "project_id": "proj-1",
                "project_root": long_project,
                "shared_root": f"{long_project}/.qexp",
                "status": "complete",
                "counts_exact": True,
                "observed_total": 5,
                "counts": {"running": 2, "queued": 2, "blocked": 0, "failed": 1, "succeeded": 0, "cancelled": 0},
                "tasks": [
                    {
                        "task_id": "8mjnp9t5vnpc",
                        "name": long_name,
                        "phase": "running",
                        "lane": "gpu",
                        "requested_gpus": 16 if width == 80 else 2,
                        "claim_machine": "gpu-node-12" if width == 80 else "g2",
                        "group": "lf-spec-01-stage1-s233",
                        "started_at": _iso_ago(1122),
                        "note": "train · 86% · 5,399/6,250 batch · batch_time=0.1448, e_mae=0.0123",
                    },
                    {
                        "task_id": "6w1x7pv9f8q5",
                        "name": "short-run",
                        "phase": "running",
                        "lane": "gpu",
                        "requested_gpus": 4,
                        "claim_machine": "g1",
                        "group": "shr-k-full-04",
                        "started_at": _iso_ago(3205),
                        "note": "unavailable (no report yet)",
                    },
                    {
                        "task_id": "hbtbampeprtn",
                        "name": "queued-cap",
                        "phase": "queued",
                        "lane": "gpu",
                        "requested_gpus": 2,
                        "placement": {"mode": "machines", "machines": ["g2"]},
                        "group": "lf-spec-01-stage1-s233",
                        "note": "pending (not started)",
                    },
                    {
                        "task_id": "72rvjjhs6xjx",
                        "name": "queued-paused",
                        "phase": "queued",
                        "lane": "gpu",
                        "requested_gpus": 2,
                        "placement": {"mode": "machines", "machines": ["g2"]},
                        "group": "lf-spec-01-stage1-s233",
                        "paused": True,
                    },
                    {
                        "task_id": "1mayv8gkx96w",
                        "name": long_name,
                        "phase": "failed",
                        "lane": "gpu",
                        "requested_gpus": 4,
                        "claim_machine": "g1",
                        "group": "shr-k-full-04",
                        "exit_code": 1,
                        "reason": long_reason,
                    },
                ],
            }
        ],
    }

    plain = render(CliOutput(OutputKind.SUMMARY, payload, {"color": False, "terminal_width": width}), "human")
    assert "\x1b" not in plain
    assert plain.startswith(f"Project: {long_project}\n")
    for line in plain.splitlines():
        if line.startswith("Project:") or line.strip().startswith(("Next:", "To retry:")):
            continue
        assert _display_width(line) < width, f"Line exceeded {width - 1} cols at width={width}: {line!r}"

    colored = render(
        CliOutput(OutputKind.SUMMARY, payload, {"color": True, "ascii": False, "terminal_width": width}),
        "human",
    )
    colored_plain = _strip_ansi(colored)
    assert colored.splitlines()[0].startswith("\x1b[1mProject:\x1b[0m /inspire/…/")
    assert colored.splitlines()[0].endswith("/run-01")
    assert _display_width(colored_plain.splitlines()[0]) < width
    assert "\x1b[1m8mjnp9t5vnpc\x1b[0m  " in colored
    assert "(" not in colored_plain.split("Running (2)", 1)[1].splitlines()[1]  # no outer parens around name
    assert "\x1b[2mpending (not started)\x1b[0m" in colored
    assert "\x1b[33mpaused\x1b[0m" in colored

    if width == 80:
        # At 80 cols with long group + machine + elapsed, name_budget < 16 so metadata moves cleanly to line 2
        assert "\n    16 GPU  gpu-node-12  " in colored_plain
    else:
        # At 120/140 cols, metadata stays on line 1 with 2-space separation and no premature 60-char note cap
        assert "2 GPU  g2  [lf-spec-01-stage1-s233]" in colored_plain
        assert "tensor on device 0 during forward pass" in colored_plain


@pytest.mark.parametrize("width", [80, 120, 140])
def test_history_state_first_column_alignment(width: int) -> None:
    payload = {
        "items": [
            {
                "task_id": "2tdg29a6s7ms",
                "name": "SHR-K-FULL-04 K6-v3 (R50 Uncapped + Vacuum-Sink + balanced_rm)",
                "phase": "cancelled",
                "lane": "gpu",
                "requested_gpus": 4,
                "claim_machine": "g1",
                "group": "shr-k-full-04",
            },
            {
                "task_id": "1mayv8gkx96w",
                "name": "short-fail",
                "phase": "failed",
                "lane": "gpu",
                "requested_gpus": 4,
                "claim_machine": "g1",
                "group": "shr-k-full-04",
                "reason": "nonzero_exit",
            },
            {
                "task_id": "6pekvg4rx82x",
                "name": "LF-SPEC-01-A1",
                "phase": "succeeded",
                "lane": "gpu",
                "requested_gpus": 2,
                "claim_machine": "g2",
                "group": "lf-spec-01-stage1-s233",
                "started_at": _iso_ago(9000),
                "finished_at": _iso_ago(120),
            },
        ],
        "consistency": "live",
        "index_generation": "0" * 32,
        "stop_reason": "exhausted",
    }
    colored = render(
        CliOutput(
            OutputKind.HISTORY,
            payload,
            {"color": True, "ascii": False, "terminal_width": width, "project_root": "/shared/proj"},
        ),
        "human",
    )
    plain = _strip_ansi(colored)
    lines = plain.splitlines()
    row_lines = [
        line
        for line in lines
        if not line.startswith("Next:") and any(tid in line for tid in ("2tdg29a6s7ms", "1mayv8gkx96w", "6pekvg4rx82x"))
    ]
    assert len(row_lines) == 3
    # State column appears immediately after task_id, before name, and is aligned across rows
    assert row_lines[0].index("cancelled") == row_lines[1].index("failed") == row_lines[2].index("succeeded")
    assert row_lines[1].index("failed") < row_lines[1].index("short-fail")
    for line in lines:
        if line.startswith(("Project:", "Next:", "More:")):
            continue
        assert _display_width(line) < width


def test_task_show_structured_progress_bars_and_gather_dim_next() -> None:
    show_payload = {
        "task": {
            "task_id": "8mjnp9t5vnpc",
            "name": "LF-SPEC-01-B4",
            "group_name": "lf-spec-01",
            "depends_on_task_ids": [],
            "spec": {"lane": "gpu", "requested_gpus": 2, "command": ["python", "train.py"]},
            "state": {"projection": "running", "reason": "running"},
            "placement": {"mode": "machines", "machines": ["g2"]},
            "scheduling": {"queue_rank": 1, "paused": False},
            "control": {"cancellation_operation_id": None},
        },
        "attempts": [
            {
                "attempt": {
                    "attempt_id": "att-1",
                    "attempt_number": 1,
                    "machine_name": "g2",
                    "phase": "running",
                    "timestamps": {"running_at": _iso_ago(120)},
                }
            }
        ],
        "submission": {"original_submitting_machine": "g2"},
        "dependency_gate": {},
        "progress": {"status": "unavailable", "observation_state": "unavailable", "reason": "no_snapshot"},
        "selected_progress_protocol_version": 3,
        "progress_scoped": {
            "status": "available",
            "observation_state": "available",
            "protocol_version": 3,
            "reported_at": _iso_ago(5),
            "advanced_at": _iso_ago(5),
            "progress": {
                "activity": {"stage": "train", "current": 6249, "total": 6250, "unit": "batch"},
                "overall": {"label": "epochs", "current": 3, "total": 10, "unit": "epoch"},
            },
        },
    }
    compact_tty = render(
        CliOutput(OutputKind.TASK_SHOW, show_payload, {"color": True, "ascii": False, "details": False}),
        "human",
    )
    compact_plain = _strip_ansi(compact_tty)
    assert "Progress: \x1b[36mtrain\x1b[0m" in compact_tty
    assert "[█████████▌] <100%  6,249/6,250 batch" in compact_plain
    assert "Overall: epochs: [███░░░░░░░]   30%  3/10 epoch" in compact_plain

    compact_ascii = render(
        CliOutput(OutputKind.TASK_SHOW, show_payload, {"color": False, "ascii": True, "details": False}),
        "human",
    )
    assert "\x1b" not in compact_ascii
    assert "[#########-]" not in compact_ascii
    assert "Progress: train · <100% · 6,249/6,250 batch" in compact_ascii
    assert "Overall: epochs: 30% · 3/10 epoch" in compact_ascii

    compact_colored_ascii = render(
        CliOutput(OutputKind.TASK_SHOW, show_payload, {"color": True, "ascii": True, "details": False}),
        "human",
    )
    assert "[#########-]" in _strip_ansi(compact_colored_ascii)
    assert "<100%" in _strip_ansi(compact_colored_ascii)

    details_tty = render(
        CliOutput(OutputKind.TASK_SHOW, show_payload, {"color": True, "ascii": False, "details": True}),
        "human",
    )
    details_plain = _strip_ansi(details_tty)
    assert "Progress: [█████████▌] <100%  6,249/6,250 batch" in details_plain
    assert "Overall: epochs: [███░░░░░░░]   30%  3/10 epoch" in details_plain

    details_ascii = render(
        CliOutput(OutputKind.TASK_SHOW, show_payload, {"color": False, "ascii": True, "details": True}),
        "human",
    )
    assert "\x1b" not in details_ascii
    assert "[#########-]" not in details_ascii
    assert "Overall: epochs: 30% · 3/10 epoch" in details_ascii

    gather_payload = {
        "schema_version": 1,
        "action": "task_gather",
        "dry_run": False,
        "counts": {"accepted": 1, "skipped": 0, "failed": 0},
        "accepted": [
            {
                "task_id": "8mjnp9t5vnpc",
                "task_name": "LF-SPEC-01-B4",
                "requested_gpus": 2,
                "machine_name": "g2",
                "next_command": "qexp queue --worker g2",
            }
        ],
        "skipped": [],
        "failed": [],
    }
    gather_colored = render(CliOutput(OutputKind.TASK_QUEUE_CONTROL, gather_payload, {"color": True}), "human")
    assert "\x1b[2mNext: qexp queue --worker g2\x1b[0m" in gather_colored
    gather_plain = render(CliOutput(OutputKind.TASK_QUEUE_CONTROL, gather_payload, {"color": False}), "human")
    assert "\x1b" not in gather_plain
    assert "Next: qexp queue --worker g2" in gather_plain


def _summary_payload(tasks: list[dict[str, object]], counts: dict[str, int]) -> dict[str, object]:
    return {
        "schema_version": 1,
        "machine": _machine(),
        "projects": [
            {
                "project_id": "proj-1",
                "project_root": "/tmp/proj",
                "shared_root": "/tmp/proj/.qexp",
                "status": "complete",
                "counts_exact": True,
                "observed_total": len(tasks),
                "counts": counts,
                "tasks": tasks,
            }
        ],
    }


def test_ps_inline_note_aligns_when_elapsed_missing() -> None:
    payload = _summary_payload(
        tasks=[
            {
                "task_id": "t1",
                "name": "one",
                "phase": "queued",
                "lane": "gpu",
                "requested_gpus": 1,
                "placement": {"mode": "machines", "machines": ["g2"]},
                "queued_at": _iso_ago(60),
                "paused": True,
            },
            {
                "task_id": "t2",
                "name": "two",
                "phase": "queued",
                "lane": "gpu",
                "requested_gpus": 1,
                "placement": {"mode": "machines", "machines": ["g2"]},
                "paused": True,
            },
        ],
        counts={"running": 0, "queued": 2, "blocked": 0, "succeeded": 0, "failed": 0, "cancelled": 0},
    )
    rendered = render(
        CliOutput(OutputKind.SUMMARY, payload, {"color": False, "ascii": False, "terminal_width": 120}),
        "human",
    )
    row_lines = [line for line in rendered.splitlines() if "paused" in line]
    assert len(row_lines) == 2
    assert row_lines[0].index("paused") == row_lines[1].index("paused")


def test_task_show_sanitizes_structured_bar_unit() -> None:
    show_payload = {
        "task": {
            "task_id": "8mjnp9t5vnpc",
            "name": "unit-sanitize",
            "group_name": None,
            "depends_on_task_ids": [],
            "spec": {"lane": "gpu", "requested_gpus": 1, "command": ["python", "train.py"]},
            "state": {"projection": "running", "reason": "running"},
            "placement": {"mode": "machines", "machines": ["g2"]},
            "scheduling": {"queue_rank": 1, "paused": False},
            "control": {"cancellation_operation_id": None},
        },
        "attempts": [
            {
                "attempt": {
                    "attempt_id": "att-1",
                    "attempt_number": 1,
                    "machine_name": "g2",
                    "phase": "running",
                    "timestamps": {"running_at": _iso_ago(30)},
                }
            }
        ],
        "submission": {"original_submitting_machine": "g2"},
        "dependency_gate": {},
        "progress": {"status": "unavailable", "observation_state": "unavailable", "reason": "no_snapshot"},
        "selected_progress_protocol_version": 3,
        "progress_scoped": {
            "status": "available",
            "observation_state": "available",
            "protocol_version": 3,
            "reported_at": _iso_ago(2),
            "advanced_at": _iso_ago(2),
            "progress": {
                "activity": {"stage": "train", "current": 5, "total": 10, "unit": "batch\x1b[31m\x07"},
                "overall": {"label": "epochs", "current": 1, "total": 2, "unit": "epoch\x1b[31m\x07"},
            },
        },
    }
    rendered = render(
        CliOutput(OutputKind.TASK_SHOW, show_payload, {"color": True, "ascii": False, "details": False}),
        "human",
    )
    assert "\x07" not in rendered
    assert "\x1b[31m" not in rendered
    plain = _strip_ansi(rendered)
    assert "5/10 batch" in plain
    assert "1/2 epoch" in plain


def test_ps_dynamic_bar_width_for_long_pct_text() -> None:
    payload = _summary_payload(
        tasks=[
            {
                "task_id": "t1",
                "phase": "running",
                "lane": "gpu",
                "requested_gpus": 1,
                "claim_machine": "g2",
                "started_at": _iso_ago(10),
                "note": "train · 125.0% · 125/100 step",
            },
            {
                "task_id": "t2",
                "phase": "running",
                "lane": "gpu",
                "requested_gpus": 1,
                "claim_machine": "g2",
                "started_at": _iso_ago(10),
                "note": "eval (99.95%)",
            },
        ],
        counts={"running": 2, "queued": 0, "blocked": 0, "succeeded": 0, "failed": 0, "cancelled": 0},
    )
    width = 26
    rendered = render(
        CliOutput(OutputKind.SUMMARY, payload, {"color": False, "ascii": True, "terminal_width": width}),
        "human",
    )
    note_lines = [line for line in rendered.splitlines() if "->" in line]
    assert len(note_lines) == 2
    for line in note_lines:
        assert _display_width(line) < width


def test_ps_failed_note_bypasses_progress_parser() -> None:
    payload = _summary_payload(
        tasks=[
            {
                "task_id": "t-oom",
                "phase": "failed",
                "lane": "gpu",
                "requested_gpus": 1,
                "claim_machine": "g2",
                "started_at": _iso_ago(120),
                "finished_at": _iso_ago(60),
                "exit_code": 1,
                "reason": "OOM (99%)",
            },
            {
                "task_id": "t-sep",
                "phase": "failed",
                "lane": "gpu",
                "requested_gpus": 1,
                "claim_machine": "g2",
                "started_at": _iso_ago(120),
                "finished_at": _iso_ago(60),
                "exit_code": 2,
                "reason": "stage · detail",
            },
        ],
        counts={"running": 0, "queued": 0, "blocked": 0, "succeeded": 0, "failed": 2, "cancelled": 0},
    )
    rendered = render(
        CliOutput(OutputKind.SUMMARY, payload, {"color": True, "ascii": False, "terminal_width": 120}),
        "human",
    )
    failed_section = rendered.split("t-oom", 1)[1]
    assert "\x1b[36m" not in failed_section
    assert "\x1b[31mexit 1: OOM (99%)\x1b[0m" in failed_section
    assert "\x1b[31mexit 2: stage · detail\x1b[0m" in failed_section
    plain = _strip_ansi(rendered)
    assert "exit 1: OOM (99%)" in plain
    assert "exit 2: stage · detail" in plain


def test_ps_failed_row_layout_short_one_line_vs_long_two_line() -> None:
    short_payload = _summary_payload(
        tasks=[
            {
                "task_id": "061w9fpmd9vx",
                "phase": "failed",
                "lane": "cpu",
                "requested_cpus": 1,
                "claim_machine": "g2",
                "started_at": _iso_ago(10),
                "finished_at": _iso_ago(10),
                "exit_code": 1,
                "reason": "nonzero_exit",
            }
        ],
        counts={"running": 0, "queued": 0, "blocked": 0, "succeeded": 0, "failed": 1, "cancelled": 0},
    )
    short_rendered = render(
        CliOutput(OutputKind.SUMMARY, short_payload, {"color": False, "ascii": True, "terminal_width": 120}),
        "human",
    )
    short_lines = [
        line
        for line in short_rendered.splitlines()
        if "061w9fpmd9vx" in line and not line.strip().startswith(("Next:", "To retry:"))
    ]
    assert len(short_lines) == 1
    assert "exit 1: nonzero_exit" in short_lines[0]

    long_payload = _summary_payload(
        tasks=[
            {
                "task_id": "061w9fpmd9vx",
                "phase": "failed",
                "lane": "cpu",
                "requested_cpus": 1,
                "claim_machine": "g2",
                "started_at": _iso_ago(10),
                "finished_at": _iso_ago(10),
                "exit_code": 1,
                "reason": "x" * 120,
            }
        ],
        counts={"running": 0, "queued": 0, "blocked": 0, "succeeded": 0, "failed": 1, "cancelled": 0},
    )
    long_rendered = render(
        CliOutput(OutputKind.SUMMARY, long_payload, {"color": False, "ascii": True, "terminal_width": 120}),
        "human",
    )
    long_lines = long_rendered.splitlines()
    row_idx = next(idx for idx, line in enumerate(long_lines) if "061w9fpmd9vx" in line)
    assert "exit 1:" not in long_lines[row_idx]
    assert long_lines[row_idx + 1].startswith("    -> exit 1:")
