"""Regression tests for §2.3.2 long-path wrapping and §2.4 unified color/dim styling."""

from __future__ import annotations

import re

from qqtools.plugins.qexp.cli.output.admin import _render_clean, _render_doctor
from qqtools.plugins.qexp.cli.output.agent import _render_agent_status
from qqtools.plugins.qexp.cli.output.group import (
    _render_group_list,
    _render_group_machines,
    _render_group_operation,
    _render_group_retry,
    _render_group_show,
)
from qqtools.plugins.qexp.cli.output.intake import _render as _render_intake
from qqtools.plugins.qexp.cli.output.machine import _render_machine_show, _render_machines, _render_status
from qqtools.plugins.qexp.cli.output.plumbing import _render_project_binding
from qqtools.plugins.qexp.cli.output.queue import _is_ascii_mode, render_queue
from qqtools.plugins.qexp.cli.output.setup import (
    _render_machine_init,
    _render_project_list,
    _render_project_operation,
    _render_project_register,
)
from qqtools.plugins.qexp.cli.output.style import BOLD, DIM, GREEN, RED, RESET, YELLOW
from qqtools.plugins.qexp.cli.output.submission import _render_submission
from qqtools.plugins.qexp.cli.output.task_list import render_task_page

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _sample_queue_payload(project_path: str = "/very/long/path/to/my/deeply/nested/project/workspace") -> dict:
    return {
        "schema_version": 1,
        "completeness": "complete",
        "project": {"path": project_path},
        "summary": {
            "machine_count": 0,
            "reserved_visible_gpus": 0,
            "visible_gpus": 0,
            "queued_tasks": 0,
        },
        "machines": [],
        "shared_pools": [],
        "dependency_waiting": [],
        "cpu_waiting": [],
        "next_actions": ["qexp machine list"],
    }


def test_queue_project_header_wrap_and_dim_next() -> None:
    payload = _sample_queue_payload()
    plain = render_queue(payload, {"color": False, "terminal_width": 50})
    assert "\x1b[" not in plain
    assert f"Project: {payload['project']['path']}" in plain.splitlines()

    colored = render_queue(payload, {"color": True, "ascii": False, "terminal_width": 50})
    lines = colored.splitlines()
    assert lines[0].startswith(f"{BOLD}Project:{RESET} /very/…/")
    assert lines[0].endswith("/workspace")
    assert len(_strip_ansi(lines[0])) < 50
    assert f"{DIM}Next:  qexp machine list{RESET}" in lines
    assert _is_ascii_mode({"ascii": True}) is True
    assert _is_ascii_mode({"ascii": False}) is False


def test_intake_color_dots_labels_and_plain_invariance() -> None:
    report = {
        "schema_version": 1,
        "kind": "machine_status",
        "scope": "project",
        "machine": "g2",
        "intake": "ready",
        "reason": "Ready for scheduling",
        "agent": "running",
        "heartbeat_age_seconds": 3,
        "requires_action": False,
        "recovery": "none",
        "roster_known": True,
        "gpus": {"visible": 4},
        "projects": [{"path": "/tmp/proj", "enabled": True, "intake": "ready", "requires_action": False}],
        "project": {
            "path": "/tmp/proj",
            "intake": "ready",
            "requires_action": False,
            "recovery": "none",
            "reason": "Ready",
        },
        "issues": [],
        "capabilities": {"idle_job": {"status": "healthy", "code": "running", "reason": "ok"}},
        "next_action": "qexp ps",
    }
    plain = _render_intake(report, {"color": False})
    assert "\x1b[" not in plain
    assert "●" not in plain
    assert plain.splitlines() == [
        "Machine g2 · Ready for scheduling",
        "Project proj · Ready",
        "Agent · running · heartbeat 3s ago",
        "4 visible GPUs (not a free GPU count) · 1/1 projects ready",
        "Next: qexp ps",
    ]

    tty = _render_intake(report, {"color": True, "ascii": False})
    tty_lines = tty.splitlines()
    assert tty_lines[0].startswith(f"{GREEN}●{RESET} {BOLD}Machine{RESET} g2")
    assert "Ready for scheduling" in tty_lines[0]
    assert f"{GREEN}Ready for scheduling" not in tty_lines[0]
    assert tty_lines[2].startswith(f"{GREEN}●{RESET} {BOLD}Agent{RESET}")
    assert tty_lines[3].startswith(f"  {BOLD}4{RESET} visible GPUs {DIM}(not a free GPU count){RESET}")
    assert f"{BOLD}1/1{RESET} projects ready" in tty_lines[3]
    assert f"{DIM}Next: qexp ps{RESET}" in tty_lines[-1]

    tty_ascii = _render_intake(report, {"color": True, "ascii": True})
    assert "●" not in tty_ascii
    assert f"{BOLD}Machine{RESET} g2" in tty_ascii
    assert "Ready for scheduling" in tty_ascii


def test_group_renderers_style_dividers_states_and_hints() -> None:
    list_payload = {
        "items": [
            {
                "group": {
                    "name": "g-main",
                    "dispatch_state": "paused",
                    "worker_set": {},
                    "reason": "manual",
                }
            }
        ],
        "next_cursor": "c1",
        "stop_reason": "limit",
    }
    plain_list = _render_group_list(
        list_payload, {"color": False, "continuation_command": "qexp group list --cursor c1"}
    )
    assert "\x1b[" not in plain_list

    colored_list = _render_group_list(
        list_payload,
        {"color": True, "terminal_width": 30, "continuation_command": "qexp group list --cursor c1"},
    )
    assert f"{YELLOW}paused{RESET}" in colored_list
    assert f"{DIM}Stop reason: limit{RESET}" in colored_list
    assert f"{DIM}Continue with:{RESET}\n{DIM}  qexp group list --cursor c1{RESET}" in colored_list

    show_payload = {
        "group": {"name": "g-main", "dispatch_state": "active", "worker_set": {}},
    }
    colored_show = _render_group_show(show_payload, {"color": True})
    assert f"{BOLD}Group{RESET}" in colored_show
    assert f"{GREEN}active{RESET}" in colored_show

    op_out = _render_group_operation(
        {"action": "group_pause", "outcome": "paused", "name": "g-main", "follow_up_command": "qexp group show g-main"},
        {"color": True},
    )
    assert f"{DIM}Next: qexp group show g-main{RESET}" in op_out

    retry_out = _render_group_retry(
        {
            "outcome": "retried",
            "group": "g-main",
            "retried_count": 1,
            "retried_task_ids": ["t1"],
            "skipped": {"blocked": [], "orphaned": [], "other": []},
            "follow_up_command": "qexp ps",
        },
        {"color": True},
    )
    assert f"{DIM}Next: qexp ps{RESET}" in retry_out

    machines_out = _render_group_machines(
        {
            "machines": [
                {
                    "machine_name": "g2",
                    "scheduling_role": "primary",
                    "gpu_usage": "1/4",
                    "gpu_limit_gpus": 2,
                    "state": "active",
                    "agent": "running",
                }
            ]
        },
        {"color": True},
    )
    assert f"{DIM}---" in machines_out
    assert f"{GREEN}active{RESET}" in machines_out


def test_submission_dry_run_long_path_and_committed_hints() -> None:
    long_path = "/inspire/hdd/tenant/user/proj/very-long-project-directory"
    preview_payload = {
        "outcome": "preview",
        "mode": "command",
        "project": {"path": long_path},
        "preview": {
            "tasks": [{"name": "train", "command": ["python", "train.py"], "requested_gpus": 1}],
            "group_action": "none",
            "evidence_gaps": [],
        },
    }
    plain_preview = _render_submission(preview_payload, {"color": False})
    assert "\x1b[" not in plain_preview
    assert plain_preview.splitlines()[0] == "Dry run — 1 task would be submitted (nothing written):"
    assert plain_preview.splitlines()[1] == f"  Project: {long_path}"

    colored_preview = _render_submission(preview_payload, {"color": True})
    assert colored_preview.splitlines()[0] == f"{BOLD}Dry run — 1 task would be submitted (nothing written):{RESET}"
    assert colored_preview.splitlines()[1] == f"  {DIM}Project:{RESET} {long_path}"

    committed_payload = {
        "outcome": "committed",
        "mode": "manifest",
        "project": {"path": long_path},
        "task_ids": ["t-123"],
        "activation": {"outcome": "started"},
        "diagnostic_recovery": {
            "state": "blocked",
            "reason": "locked",
            "machine_runtime_root": "/tmp/rt",
            "next_action": "qexp admin doctor",
        },
    }
    colored_committed = _render_submission(committed_payload, {"color": True})
    assert f"{DIM}Next: " in colored_committed
    assert f"{DIM}Read-only preview: qexp admin doctor{RESET}" in colored_committed

    cmd_committed = {**committed_payload, "mode": "command", "task_id": "t-123", "porcelain": False}
    colored_cmd = _render_submission(cmd_committed, {"color": True, "porcelain": False})
    assert f"{DIM}Next: " in colored_cmd or f"{DIM}Show: " in colored_cmd


def test_setup_register_and_next_hints() -> None:
    reg_payload = {
        "projects": [
            {
                "shared_root": "/inspire/hdd/proj/lieformer/.qexp",
                "machine_name": "g2",
                "status": "registered",
            }
        ]
    }
    plain_reg = _render_project_register(reg_payload, {"color": False})
    assert "\x1b[" not in plain_reg
    assert plain_reg.splitlines()[:2] == [
        "Registered on g2 (enabled):",
        "  /inspire/hdd/proj/lieformer",
    ]

    colored_reg = _render_project_register(reg_payload, {"color": True})
    lines = colored_reg.splitlines()
    assert lines[0] == f"Registered on {BOLD}g2{RESET} ({GREEN}enabled{RESET}):"
    assert lines[1] == "  /inspire/hdd/proj/lieformer"
    assert lines[2].startswith(f"{DIM}Next: ")
    assert lines[3].startswith(f"{DIM}Next: ")

    empty_list = _render_project_list({"projects": []}, {"color": True})
    assert f"{DIM}Next: " in empty_list

    op_out = _render_project_operation(
        {"action": "project_initialized", "shared_root": "/tmp/proj/.qexp", "status": "completed"},
        {"color": True},
    )
    assert f"{DIM}Next: " in op_out

    init_out = _render_machine_init(
        {"machine_runtime_root": "/tmp/rt", "agent_name": "g2", "agent_mode": "shared", "action": "initialized"},
        {"color": True},
    )
    assert f"{DIM}Next: " in init_out


def test_agent_status_long_paths_and_maintenance_blockers_wrap() -> None:
    long_path = "/inspire/hdd/tenant/global_user/proj/extremely_long_project_name_for_wrapping"
    payload = {
        "agent_state": "active",
        "agent_name": "g2",
        "machine_runtime_root": "/tmp/rt",
        "pid": 1234,
        "project_readiness": {"state": "observed", "enabled_count": 1},
        "projects": [
            {
                "project_id": "p1",
                "shared_root": f"{long_path}/.qexp",
                "state": "enabled",
                "machine_name": "g2",
                "registration_generation": 1,
                "write_eligible": True,
                "eligibility": {"state": "valid"},
            }
        ],
        "maintenance_blockers": {
            "items": [
                {
                    "project_id": "p1",
                    "kind": "cleanup",
                    "target_id": "task-abcdef123456",
                    "state": "blocked",
                    "retry_count": 2,
                    "failure_type": "io_error",
                    "failure_code": "permission_denied",
                }
            ]
        },
    }
    rendered = _render_agent_status(payload, {"color": False, "terminal_width": 80})
    lines = rendered.splitlines()
    assert f"  - {long_path}" in lines
    assert "    ready" in lines
    assert f"  {long_path}:" in lines
    assert any(line.startswith("    cleanup target=task-abcdef123456") for line in lines)


def test_machine_task_list_admin_and_plumbing_polish() -> None:
    long_path = "/inspire/hdd/tenant/global_user/proj/very_long_project_workspace_path"
    machines_out = _render_machines(
        {"machines": []},
        {"color": True, "ascii": False, "terminal_width": 40, "project_path": long_path},
    )
    assert machines_out.splitlines()[0].startswith(f"{BOLD}Project:{RESET} ")
    assert "…" in machines_out.splitlines()[0]
    assert len(_strip_ansi(machines_out.splitlines()[0])) < 40

    status_out = _render_status(
        {
            "project": {"path": long_path},
            "local_participation": {
                "state": "registered",
                "binding": {"machine_name": "g2", "enabled": True, "write_eligibility": "valid"},
            },
            "local_agent": {"state": "running"},
            "task_observation": {"state": "fresh"},
            "next_actions": [],
            "primary_action": {"command": "qexp ps", "explanation": "Inspect queue."},
        },
        {"color": True, "ascii": False, "terminal_width": 40},
    )
    assert status_out.splitlines()[0].startswith(f"{BOLD}Project:{RESET} ")
    assert "…" in status_out.splitlines()[0]
    assert "(bound as g2 · enabled)" in status_out.splitlines()[0]
    assert f"{DIM}Next: qexp ps{RESET}" in status_out

    show_out = _render_machine_show({"machine_name": "g2", "project": long_path, "complete": True}, {"color": True})
    assert _strip_ansi(show_out)

    page_out = render_task_page(
        {"items": [], "next_cursor": "c1", "stop_reason": "limit"},
        {"color": True, "terminal_width": 30, "continuation_command": "qexp ps --cursor c1"},
    )
    assert f"{DIM}Continue with:{RESET}\n{DIM}  qexp ps --cursor c1{RESET}" in page_out

    doc_out = _render_doctor(
        {"repaired": [], "blocked": ["x"], "outcome": "blocked"},
        {"color": True, "project_path": long_path},
    )
    assert f"{DIM}Next: " in doc_out

    clean_out = _render_clean(
        {"dry_run": True, "candidates": ["t1"], "skipped": {}},
        {"color": True, "project_path": long_path},
    )
    assert f"{DIM}Next: " in clean_out

    binding_out = _render_project_binding(
        {
            "project_root": long_path,
            "machine_runtime_root": "/tmp/rt",
            "local_registry": {"machine_name": "g2", "enabled": True},
            "shared_registration": {"write_eligibility": "valid"},
            "convergence": {"status": "converged", "write_eligible": True},
        },
        {"color": True},
    )
    assert f"{DIM}Next: " in binding_out
