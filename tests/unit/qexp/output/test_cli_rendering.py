from __future__ import annotations

import json
from io import StringIO

import pytest

from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render
from qqtools.plugins.qexp.cli.output.admin import _upgrade_table
from qqtools.plugins.qexp.cli.output.primitives import _display_width, _format_bounded_list, _format_duration, _table
from qqtools.plugins.qexp.cli.output.style import should_use_color


class _FakeStream(StringIO):
    def __init__(self, *, tty: bool) -> None:
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


def test_tables_align_wide_characters_and_combining_marks() -> None:
    rendered = _table(
        ("Name", "State"),
        [("实验A", "running"), ("e\u0301clair", "queued"), ("ascii", "done")],
    )
    lines = rendered.splitlines()
    col2_offsets = [
        _display_width(line[: line.index(token)])
        for line, token in zip(lines, ("State", "-------", "running", "queued", "done"), strict=True)
    ]
    assert col2_offsets == [8, 8, 8, 8, 8]

    upgrade = _upgrade_table(
        [
            {
                "project_id": "项目一" * 10,
                "upgrade": {
                    "phase": "running",
                    "state": "active",
                    "pending": 1,
                    "admission_blocked": False,
                    "blockers": ["阻碍一", "阻碍二"],
                },
            }
        ],
        nested=True,
    )
    upgrade_lines = upgrade.splitlines()
    assert len(upgrade_lines) == 3
    assert "…" in upgrade_lines[2]
    assert "Phase" in upgrade_lines[0]


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (None, "—"),
        (-1, "—"),
        (False, "—"),
        (float("nan"), "—"),
        (0, "0s"),
        (12.9, "12s"),
        (185, "3m 05s"),
        (250, "4m 10s"),
        (8100, "2h 15m"),
        (93600, "1d 02h"),
    ],
)
def test_duration_uses_human_readable_units(seconds: object, expected: str) -> None:
    assert _format_duration(seconds) == expected  # type: ignore[arg-type]


def test_format_bounded_list_avoids_python_repr_and_shows_count() -> None:
    assert _format_bounded_list([]) == "—"
    assert _format_bounded_list(["t1", "t2"]) == "t1, t2"
    truncated = _format_bounded_list([f"t{i}" for i in range(1, 13)], limit=10)
    assert "[" not in truncated
    assert "t10 … and 2 more" in truncated


def test_submission_preview_quotes_shell_arguments() -> None:
    payload = {
        "schema_version": 1,
        "mode": "command",
        "outcome": "preview",
        "project": {"path": "/work/proj", "source": "cli"},
        "group": {"name": None, "source": "none", "disposition": "none"},
        "operation": None,
        "idempotency_key": "k1",
        "task_ids": [],
        "preview": {
            "tasks": [
                {
                    "name": "train",
                    "command": ["python", "train.py", "--msg", "hello world"],
                    "requested_gpus": 1,
                    "requested_cpus": 0,
                    "placement": {"mode": "machines", "machines": ["gpu-1"]},
                    "working_directory": "/work/proj",
                }
            ],
            "group_action": "none",
            "worker_additions": [],
            "evidence_gaps": [],
        },
        "error": None,
        "activation": None,
    }
    human = render(CliOutput(OutputKind.SUBMISSION, payload), "human")
    assert "cmd: python train.py --msg 'hello world'" in human


def test_group_retry_and_legacy_task_list_format_lists_without_python_repr() -> None:
    retry_payload = {
        "action": "retry",
        "outcome": "completed",
        "group": "sweep",
        "retried_task_ids": [f"t{i}" for i in range(1, 13)],
        "retried_count": 12,
        "skipped": {"blocked": [], "orphaned": [], "other": []},
    }
    retry_text = render(CliOutput(OutputKind.GROUP_RETRY, retry_payload), "human")
    assert "['t1'" not in retry_text
    assert "t10 … and 2 more" in retry_text

    task_rows = [
        {
            "task_id": "task-1",
            "name": "",
            "phase": "blocked",
            "reason": None,
            "gpus": 1,
            "group": None,
            "placement": {"mode": "machines", "machines": ["gpu-1"]},
            "queue_rank": 1,
            "paused": False,
            "current_attempt_id": None,
            "claim_machine": None,
            "dependency_state": "blocked",
            "depends_on_task_ids": [f"dep-{i}" for i in range(1, 8)],
        }
    ]
    task_text = render(CliOutput(OutputKind.TASK_LIST, task_rows), "human")
    assert "['dep-1'" not in task_text
    assert "blocked: dep-1, dep-2, dep-3, dep-4, dep-5 … and 2 more" in task_text
    assert "—" in task_text


def test_task_show_renders_elapsed_and_task_watch_renders_state() -> None:
    finished_payload = {
        "task": {
            "task_id": "task-1",
            "name": "train",
            "group_name": None,
            "depends_on_task_ids": [],
            "spec": {"command": ["python", "train.py"], "requested_gpus": 1},
            "placement": {"mode": "machines", "machines": ["gpu-1"]},
            "scheduling": {"queue_rank": 1, "paused": False, "paused_at": None, "gather": None},
            "state": {"projection": "succeeded", "reason": "completed"},
            "control": {"cancellation_operation_id": None},
            "attempt_control": {"current_attempt_id": "att-1"},
        },
        "attempts": [
            {
                "attempt": {
                    "attempt_id": "att-1",
                    "attempt_number": 1,
                    "machine_name": "gpu-1",
                    "phase": "succeeded",
                    "exit_code": 0,
                    "timestamps": {
                        "running_at": "2026-10-03T12:00:00Z",
                        "finished_at": "2026-10-03T12:04:10Z",
                    },
                }
            }
        ],
        "dependency_gate": {},
        "progress": {},
    }
    show_text = render(CliOutput(OutputKind.TASK_SHOW, finished_payload), "human")
    assert "Elapsed: 4m 10s" in show_text

    running_payload = {
        **finished_payload,
        "task": {
            **finished_payload["task"],
            "state": {"projection": "running", "reason": "running"},
        },
        "attempts": [
            {
                "attempt": {
                    "attempt_id": "att-1",
                    "attempt_number": 1,
                    "machine_name": "gpu-1",
                    "phase": "running",
                    "timestamps": {"running_at": "2026-10-03T12:00:00Z"},
                }
            }
        ],
    }
    running_text = render(
        CliOutput(OutputKind.TASK_SHOW, running_payload, {"observation_time": "2026-10-03T14:15:00Z"}),
        "human",
    )
    assert "Elapsed: 2h 15m" in running_text

    watch_payload = {
        "task_id": "task-1",
        "name": "train",
        "phase": "running",
        "reason": None,
        "revision": 2,
        "terminal": False,
        "observation_state": "no_report",
        "observation_reason": "no_snapshot",
        "selected_attempt": {
            "attempt_id": "att-1",
            "attempt_number": 1,
            "phase": "running",
            "machine_name": "gpu-1",
            "log_path": "/tmp/att-1.log",
        },
        "progress": {"status": "no_report", "observation_state": "no_report"},
    }
    watch_text = render(CliOutput(OutputKind.TASK_WATCH, watch_payload), "human")
    assert "State: running" in watch_text
    assert "Phase: running" not in watch_text


def test_should_use_color_respects_tty_no_color_term_and_json() -> None:
    tty = _FakeStream(tty=True)
    non_tty = _FakeStream(tty=False)
    assert should_use_color(stream=tty, output_format="human", env={}) is True
    assert should_use_color(stream=non_tty, output_format="human", env={}) is False
    assert should_use_color(stream=tty, output_format="json", env={}) is False
    assert should_use_color(stream=tty, output_format="human", env={"NO_COLOR": "1"}) is False
    assert should_use_color(stream=tty, output_format="human", env={"TERM": "dumb"}) is False


def test_semantic_tty_coloring_escapes_untrusted_ansi_before_styling() -> None:
    payload = [
        {
            "task_id": "task-1",
            "name": "bad\x1b[31m_name",
            "phase": "succeeded",
            "reason": None,
            "gpus": 1,
            "group": "g",
            "placement": {"mode": "machines", "machines": ["gpu-1"]},
            "queue_rank": None,
            "paused": False,
            "current_attempt_id": None,
            "claim_machine": None,
        }
    ]
    colored = render(CliOutput(OutputKind.TASK_LIST, payload, {"color": True}), "human")
    assert "\\x1b[31m_name" in colored
    assert "\x1b[32msucceeded\x1b[0m" in colored
    json_rendered = render(CliOutput(OutputKind.TASK_LIST, payload, {"color": True}), "json")
    assert "\x1b" not in json_rendered
    assert json.loads(json_rendered) == payload


def test_table_column_limits_follow_retained_columns() -> None:
    table = _table(
        ("ID", "Empty", "Name", "Task"),
        [("1", None, "abcdef", "task-123")],
        prune_empty=True,
        column_limits=(None, 1, 4),
        card_width=80,
    )
    assert table.splitlines() == ["ID: 1", "Name: abc…", "Task: task-123"]
