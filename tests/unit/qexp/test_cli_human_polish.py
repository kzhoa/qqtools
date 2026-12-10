"""Unit tests for Phase 2 CLI human-first output, history, admin migrate, qread, and qcgen."""

from __future__ import annotations

from unittest import mock

import pytest

from qqtools.plugins.qexp.cli.command_spec import ContextKind
from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render
from qqtools.plugins.qexp.cli.parser import build_parser


def _base_machine() -> dict[str, object]:
    return {
        "initialized": True,
        "machine_name": "g3",
        "agent_state": "running",
        "gpu_slots": [{"gpu_id": 0, "task_id": "lf-stab-01-mix-c"}, {"gpu_id": 1, "task_id": None}],
        "cpu_lane": {"reserved_slots": 0, "capacity": 4},
    }


def test_ps_active_and_failed_uses_history_hint_and_implicit_project_line() -> None:
    payload = {
        "schema_version": 1,
        "machine": _base_machine(),
        "projects": [
            {
                "project_id": "proj-1",
                "project_root": "/shared/proj",
                "shared_root": "/shared/proj/.qexp",
                "status": "complete",
                "counts_exact": True,
                "observed_total": 14,
                "counts": {"running": 1, "queued": 1, "blocked": 0, "failed": 1, "succeeded": 12, "cancelled": 0},
                "tasks": [
                    {
                        "task_id": "lf-stab-01-mix-c",
                        "name": "mix-c",
                        "phase": "running",
                        "lane": "gpu",
                        "requested_gpus": 1,
                        "note": "epoch 3/10 (30%)",
                    },
                    {
                        "task_id": "lf-stab-02-mix-d",
                        "name": "mix-d",
                        "phase": "queued",
                        "lane": "gpu",
                        "requested_gpus": 1,
                    },
                    {
                        "task_id": "lf-stab-00-baseline",
                        "name": "baseline",
                        "phase": "failed",
                        "lane": "gpu",
                        "requested_gpus": 1,
                        "exit_code": 1,
                        "reason": "CUDA out of memory",
                    },
                ],
            }
        ],
    }
    payload["machine"]["ready_scan_stalls"] = [
        {"project_id": "proj-1", "lane": "gpu", "scope": "shared", "stage": "traversal"},
        {"project_id": "other", "lane": "gpu", "scope": "home", "stage": "dependency"},
    ]
    text = render(
        CliOutput(
            OutputKind.SUMMARY,
            payload,
            {"project_line": "Project: /shared/proj (from parent directory)", "implicit_directory": "/shared/proj"},
        ),
        "human",
    )
    assert text.startswith("Project: /shared/proj (from parent directory)\n")
    assert "Ready scan stalled (gpu, shared, traversal)" in text
    assert "Ready scan stalled (gpu, home, dependency)" not in text
    assert "Running (1)" in text
    assert "Queued (1)" in text
    assert "Failed (1)" in text
    assert "blocked=0" not in text
    assert "qexp ps --all" not in text
    assert "qexp history" in text


def test_ps_idle_preserves_recent_terminal_tasks_and_partial_never_claims_idle() -> None:
    idle_payload = {
        "schema_version": 1,
        "machine": _base_machine(),
        "projects": [
            {
                "project_id": "proj-1",
                "project_root": "/shared/proj",
                "shared_root": "/shared/proj/.qexp",
                "status": "complete",
                "counts_exact": True,
                "observed_total": 12,
                "counts": {"running": 0, "queued": 0, "blocked": 0, "failed": 0, "succeeded": 12, "cancelled": 0},
                "tasks": [
                    {
                        "task_id": "lf-prep-04-merge",
                        "name": "merge",
                        "phase": "succeeded",
                        "lane": "cpu",
                        "requested_cpus": 1,
                    }
                ],
            }
        ],
    }
    idle_text = render(CliOutput(OutputKind.SUMMARY, idle_payload, {"implicit_directory": "/shared/proj"}), "human")
    assert "Recent completed (1):" in idle_text
    assert "lf-prep-04-merge" in idle_text
    assert "qexp history" in idle_text

    partial_payload = {
        "schema_version": 1,
        "machine": _base_machine(),
        "projects": [
            {
                "project_id": "proj-1",
                "project_root": "/shared/proj",
                "shared_root": "/shared/proj/.qexp",
                "status": "partial",
                "counts_exact": False,
                "observation_state": "building",
                "observed_total": 0,
                "tasks": [],
            }
        ],
    }
    partial_text = render(CliOutput(OutputKind.SUMMARY, partial_payload, {}), "human")
    assert "Observation partial" in partial_text
    assert "No active tasks" not in partial_text
    assert "No tasks yet" not in partial_text


def test_cancel_state_changed_since_preview_never_pipes_mutating_command() -> None:
    payload = {
        "schema_version": 1,
        "project_id": "proj-1",
        "action": "cancel",
        "accepted": [{"task_id": "lf-stab-02-mix-d", "reason": "cancelled"}],
        "skipped": [{"task_id": "lf-stab-01-mix-c", "reason": "state_changed_since_preview"}],
        "failed": [],
    }
    text = render(CliOutput(OutputKind.BATCH_MUTATION, payload, {}), "human")
    assert "changed since preview" in text
    assert "already running" not in text
    assert "--include-running" not in text
    assert "--all" not in text
    lines = text.splitlines()
    next_line = next(line for line in lines if line.startswith("Next:"))
    assert "qexp show lf-stab-01-mix-c" in next_line
    assert "|" not in next_line
    assert "qexp cancel lf-stab-01-mix-c" not in next_line
    assert any("If you still want to cancel it, run: qexp cancel lf-stab-01-mix-c" in line for line in lines)


def test_project_list_and_use_human_output_hide_internal_columns_by_default() -> None:
    payload = {
        "revision": 7,
        "registry_revision": 7,
        "inventory_revision": 7,
        "projects": [
            {
                "project_id": "uuid-1234",
                "shared_root": "/shared/proj/.qexp",
                "machine_name": "g3",
                "status": "active",
                "enabled": True,
                "effective_enabled": True,
                "inventory_enabled": True,
                "inventory_converged": True,
                "mount_available": True,
                "registry_revision": 7,
                "inventory_revision": 7,
            }
        ],
    }
    text = render(CliOutput(OutputKind.PROJECT_LIST, payload, {"saved_project_root": "/shared/proj"}), "human")
    assert "Registry revision" not in text
    assert "uuid-1234" not in text
    assert "* /shared/proj" in text
    assert "default context" in text

    healthy = payload["projects"][0]
    mismatch = {
        **healthy,
        "project_id": "uuid-5678",
        "shared_root": "/shared/mismatch/.qexp",
        "status": "name_mismatch",
    }
    mixed = {**payload, "projects": [mismatch, healthy]}
    mixed_text = render(CliOutput(OutputKind.PROJECT_LIST, mixed), "human")
    assert [line for line in mixed_text.splitlines() if line.startswith("Next:")] == ["Next: qexp ps -p /shared/proj"]

    ctx_text = render(
        CliOutput(OutputKind.CONTEXT, {"action": "selected", "shared_root": "/shared/proj/.qexp", "changed": True}),
        "human",
    )
    assert "Selected default project: /shared/proj" in ctx_text


def test_admin_migrate_parser_bypasses_project_cfg_and_renders_honest_states() -> None:
    parser = build_parser()
    parsed = parser.parse_args(["admin", "migrate", "/shared/proj", "--dry-run"])
    assert parsed.command_spec.handler == "admin_migrate"
    assert parsed.command_spec.context is ContextKind.NONE

    blocked = render(
        CliOutput(
            OutputKind.OFFLINE_MIGRATION,
            {
                "project": "/shared/proj",
                "dry_run": True,
                "state": "blocked",
                "blocker": "machine g4 still has an active registration reservation",
                "renames": None,
                "phase": None,
            },
        ),
        "human",
    )
    assert "[blocked]" in blocked
    assert "[not checked]" in blocked
    assert "[manual]" in blocked
    assert "[verified]" not in blocked

    ready_with_rt = render(
        CliOutput(
            OutputKind.OFFLINE_MIGRATION,
            {
                "project": "/shared/proj/.qexp",
                "dry_run": True,
                "state": "ready",
                "blocker": None,
                "renames": 3,
                "phase": None,
            },
            {"machine_runtime_root": "/tmp/custom-rt"},
        ),
        "human",
    )
    assert (
        "--machine-runtime-root /tmp/custom-rt admin migrate /shared/proj/.qexp --exclusive-storage --machines-drained"
        in ready_with_rt
    )

    completed_dot_qexp = render(
        CliOutput(
            OutputKind.OFFLINE_MIGRATION,
            {
                "project": "/shared/proj/.qexp",
                "dry_run": False,
                "state": "completed",
                "blocker": None,
                "renames": 3,
                "phase": None,
            },
            {"machine_runtime_root": "/tmp/custom-rt"},
        ),
        "human",
    )
    assert ".qexp/.qexp" not in completed_dot_qexp
    assert "Rename map: /shared/proj/.qexp/upgrades/task-id-v140/rename_map.json" in completed_dot_qexp
    assert "--machine-runtime-root /tmp/custom-rt project register" in completed_dot_qexp


def test_history_empty_intermediate_page_preserves_continuation_and_plumbing_parity() -> None:
    text = render(
        CliOutput(
            OutputKind.HISTORY,
            {
                "items": [],
                "next_cursor": "tok123",
                "consistency": "live",
                "index_generation": "0" * 32,
                "stop_reason": "budget_exhausted",
                "order": "phase_changed_at-desc-v1",
            },
            {
                "project_root": "/shared/proj",
                "continuation_command": "qexp history --group g1 --cursor tok123",
            },
        ),
        "human",
    )
    assert "No completed tasks match this filter." not in text
    assert "No matching tasks in this page" in text
    assert "More: qexp history --group g1 --cursor tok123" in text

    parser = build_parser()
    sub = parser.parse_args(["run", "-n", "exp1", "--", "true"])
    assert sub.name == "exp1"
    tl = parser.parse_args(["task", "list", "--order", "latest", "--page-size", "10"])
    assert tl.order == "latest"


def test_qread_and_qcgen_cli_hygiene(tmp_path, capsys) -> None:
    from qqtools.cli import qread
    from qqtools.plugins.qConfigGen import main as qcgen_main

    rc = qread.main(["--g16", str(tmp_path / "missing.log"), "-o", str(tmp_path / "out.json")])
    assert rc == 1
    captured = capsys.readouterr()
    assert "Warining" not in captured.out
    assert "Warining" not in captured.err
    assert "Warning:" in captured.err
    assert "input file not found" in captured.err

    with pytest.raises(SystemExit) as help_exit:
        qcgen_main.main(["--help"])
    assert help_exit.value.code == 0
    assert "--output" in capsys.readouterr().out

    with (
        mock.patch("qqtools.plugins.qConfigGen.main.pretty.install"),
        mock.patch("qqtools.plugins.qConfigGen.main.print_formatted_text"),
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_global_params", side_effect=KeyboardInterrupt),
    ):
        assert qcgen_main.main([]) == 130


@pytest.mark.parametrize("width", (80, 120))
@pytest.mark.parametrize("tty", (False, True))
def test_run_help_groups_at_terminal_width(width, tty, monkeypatch):
    from tests.helpers.qexp.porcelain_journey import Journey

    monkeypatch.setenv("COLUMNS", str(width))
    journey = Journey("run")
    help_result = journey("run", "--help", tty=tty)
    assert help_result.code == 0
    basic, advanced = help_result.out.split("Basic Options:", 1)[1].split("Advanced Options:", 1)
    assert "--name" in basic and "--gpus" in basic and "--dry-run" in basic
    assert "--home-machine" in advanced and "--no-live-progress" in advanced and "--idempotency-key" in advanced
    assert "Example: qexp run --gpus 1 -- python train.py" in " ".join(help_result.out.split())
    assert all(len(line) <= width for line in help_result.out.splitlines())


def test_ps_machine_header_indents_one_gpu_per_line_and_highlights_notices() -> None:
    payload = {
        "schema_version": 1,
        "machine": {
            "initialized": True,
            "machine_name": "g2",
            "agent_state": "running",
            "gpu_slots": [
                {"gpu_id": 0, "task_id": "lf-run-5p4afpq942"},
                {"gpu_id": 1, "task_id": "lf-run-5p4afpq942"},
                {"gpu_id": 2, "task_id": "lf-run-843c3vye2j"},
                {"gpu_id": 3, "task_id": None},
            ],
            "cpu_lane": {"reserved_slots": 0, "capacity": 2},
        },
        "projects": [
            {
                "project_id": "proj-1",
                "project_root": "/shared/lieformer",
                "shared_root": "/shared/lieformer/.qexp",
                "status": "partial",
                "counts_exact": False,
                "observation_state": "degraded",
                "binding_state": "draining",
                "drain_blocker_count": None,
                "observed_total": 0,
                "tasks": [],
            }
        ],
    }
    plain = render(CliOutput(OutputKind.SUMMARY, payload, {"color": False, "terminal_width": 120}), "human")
    assert "\x1b" not in plain
    lines = plain.splitlines()
    assert lines[:9] == [
        "Project: /shared/lieformer",
        "",
        "Machine: g2 (agent running)",
        "  GPUs (3/4 in use, 1 free):",
        "    GPU 0  busy  lf-run-5p4afpq942",
        "    GPU 1  busy  lf-run-5p4afpq942",
        "    GPU 2  busy  lf-run-843c3vye2j",
        "    GPU 3  free",
        "  CPUs: 0/2 in use",
    ]
    assert "\n\nLocal binding is draining.\n\nObservation partial (index degraded; task counts unavailable)." in plain

    colored = render(CliOutput(OutputKind.SUMMARY, payload, {"color": True, "terminal_width": 120}), "human")
    assert "\x1b[1mProject:\x1b[0m /shared/lieformer" in colored
    assert "\x1b[1mMachine:\x1b[0m \x1b[1mg2\x1b[0m (agent \x1b[36mrunning\x1b[0m)" in colored
    assert "\x1b[36mbusy\x1b[0m  lf-run-5p4afpq942" in colored
    assert "GPU 3  \x1b[32mfree\x1b[0m" in colored
    assert "\x1b[33mLocal binding is draining.\x1b[0m" in colored
    assert "\x1b[33mObservation partial\x1b[0m (index \x1b[31mdegraded\x1b[0m; task counts unavailable)." in colored


def test_ps_aligns_task_columns_and_styles_section_headings_and_why_state() -> None:
    payload = {
        "schema_version": 1,
        "machine": _base_machine(),
        "projects": [
            {
                "project_id": "proj-1",
                "project_root": "/shared/proj",
                "shared_root": "/shared/proj/.qexp",
                "status": "complete",
                "counts_exact": True,
                "observed_total": 3,
                "counts": {"running": 2, "queued": 0, "blocked": 0, "failed": 1, "succeeded": 0, "cancelled": 0},
                "tasks": [
                    {
                        "task_id": "t-short",
                        "name": "short",
                        "phase": "running",
                        "lane": "gpu",
                        "requested_gpus": 1,
                        "note": "epoch 1/10",
                    },
                    {
                        "task_id": "t-much-longer-id",
                        "name": "long",
                        "phase": "running",
                        "lane": "gpu",
                        "requested_gpus": 2,
                        "note": "epoch 2/10",
                    },
                    {
                        "task_id": "t-fail",
                        "name": "fail",
                        "phase": "failed",
                        "lane": "gpu",
                        "requested_gpus": 1,
                        "exit_code": 1,
                        "reason": "OOM",
                    },
                ],
            }
        ],
    }
    plain = render(CliOutput(OutputKind.SUMMARY, payload, {"color": False, "terminal_width": 120}), "human")
    running_rows = [line for line in plain.splitlines() if "t-short" in line or "t-much-longer-id" in line]
    assert len(running_rows) == 2
    assert running_rows[0].index("1 GPU") == running_rows[1].index("2 GPU")
    assert "    Next: qexp why t-fail" in plain
    assert "    To retry: qexp retry t-fail" in plain

    colored = render(CliOutput(OutputKind.SUMMARY, payload, {"color": True, "terminal_width": 120}), "human")
    assert "\x1b[1m\x1b[36mRunning (2)\x1b[0m" in colored
    assert "\x1b[1m\x1b[31mFailed (1)\x1b[0m" in colored
    assert "\x1b[31mexit 1: OOM\x1b[0m" in colored

    why_payload = {
        "schema_version": 1,
        "project_id": "proj-1",
        "project_root": "/shared/proj",
        "shared_root": "/shared/proj/.qexp",
        "task": {
            "task_id": "t-fail",
            "name": "fail",
            "spec": {"command": ["python", "train.py"]},
            "state": {"projection": "failed", "reason": "nonzero_exit"},
            "placement_policy": {"home_machine": "g2"},
            "attempt_control": {"current_attempt_number": 1},
            "attempts": [{"attempt": {"attempt_number": 1, "machine_name": "g2", "result": {"exit_code": 1}}}],
        },
        "log_tail": ["RuntimeError: CUDA out of memory"],
        "next_actions": [],
    }
    why_colored = render(CliOutput(OutputKind.TASK_WHY, why_payload, {"color": True}), "human")
    assert "State:    \x1b[31mfailed\x1b[0m (exit code 1 on g2)" in why_colored
    assert "\x1b[1mLast 1 lines of log:\x1b[0m" in why_colored


def test_project_list_aligns_columns_and_colors_states_on_tty() -> None:
    payload = {
        "revision": 7,
        "registry_revision": 7,
        "inventory_revision": 7,
        "projects": [
            {
                "project_id": "p1",
                "shared_root": "/shared/a/.qexp",
                "machine_name": "g2",
                "status": "active",
                "enabled": True,
                "effective_enabled": True,
                "inventory_enabled": True,
                "inventory_converged": True,
                "mount_available": True,
                "registry_revision": 7,
                "inventory_revision": 7,
            },
            {
                "project_id": "p2",
                "shared_root": "/shared/longer-project/.qexp",
                "machine_name": "gpu-node-12",
                "status": "active",
                "binding_state": "draining",
                "drain_blocker_count": 2,
                "enabled": False,
                "effective_enabled": False,
                "inventory_enabled": False,
                "inventory_converged": True,
                "mount_available": True,
                "registry_revision": 7,
                "inventory_revision": 7,
            },
        ],
    }
    plain = render(
        CliOutput(OutputKind.PROJECT_LIST, payload, {"saved_project_root": "/shared/a", "color": False}), "human"
    )
    rows = [line for line in plain.splitlines() if "/shared/" in line and not line.startswith("Next:")]
    assert len(rows) == 2
    assert rows[0].index("g2") == rows[1].index("gpu-node-12")
    assert rows[0].index("enabled") == rows[1].index("draining")
    assert "\n\nNext: qexp ps -p /shared/a" in plain

    colored = render(
        CliOutput(OutputKind.PROJECT_LIST, payload, {"saved_project_root": "/shared/a", "color": True}), "human"
    )
    assert "\x1b[32menabled\x1b[0m" in colored
    assert "\x1b[33mdraining\x1b[0m" in colored

    normalized = render(
        CliOutput(OutputKind.PROJECT_LIST, payload, {"saved_project_root": "/shared/a/.qexp/", "color": False}),
        "human",
    )
    assert "* /shared/a" in normalized
    assert "default context" in normalized
