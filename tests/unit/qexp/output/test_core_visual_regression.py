"""Visual regression suite enforcing 100% coverage of CORE_COMMAND_FAMILIES."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.cli.command_spec import CORE_COMMAND_FAMILIES
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.cli.output.agent import (
    _render_agent_operation,
    _render_agent_status,
    _render_cpu_lane,
    _render_gpu_policy,
)
from qqtools.plugins.qexp.cli.output.intake import _render as _render_intake
from qqtools.plugins.qexp.cli.output.lifecycle import _render_doctor, _render_down, _render_up
from qqtools.plugins.qexp.cli.output.machine import _render_machines, _render_status
from qqtools.plugins.qexp.cli.output.plumbing import _render_task_log_read
from qqtools.plugins.qexp.cli.output.porcelain import (
    _render_batch_mutation,
    _render_history,
    _render_multi_wait,
    _render_summary,
    _render_task_why,
)
from qqtools.plugins.qexp.cli.output.queue import render_queue
from qqtools.plugins.qexp.cli.output.setup import (
    _render_context,
    _render_machine_init,
    _render_project_operation,
    _render_project_register,
)
from qqtools.plugins.qexp.cli.output.style import BOLD, DIM, GREEN, RED, RESET, YELLOW
from qqtools.plugins.qexp.cli.output.submission import _render_submission
from qqtools.plugins.qexp.cli.output.task import _render_task_show


def _assert_plain_and_ascii_clean(plain: str, ascii_text: str) -> None:
    assert "\x1b[" not in plain
    for glyph in ("●", "○"):
        assert glyph not in plain
    for glyph in ("●", "○", "↳"):
        assert glyph not in ascii_text


def _case_status() -> None:
    payload: dict[str, Any] = {
        "schema_version": 1,
        "kind": "status",
        "scope": "machine",
        "machine": "gpu-1",
        "machine_runtime_root": "/runtime",
        "intake": "ready",
        "reason": "Ready to accept tasks",
        "agent": "running",
        "heartbeat_age_seconds": 4,
        "requires_action": False,
        "recovery": "none",
        "roster_known": True,
        "gpus": {"visible": 2},
        "projects": [{"path": "/shared/proj", "enabled": True, "intake": "ready", "requires_action": False}],
        "project": None,
        "issues": [],
        "capabilities": {"idle_job": {"status": "disabled"}},
        "next_action": None,
    }
    pres = {
        "terminal_width": 120,
        "default_runtime_root": "/runtime",
        "local_agent": {"pid": 4321, "cli_version": "1.4.8", "agent_version": "1.4.8", "version_mismatch": False},
    }
    plain = _render_intake(payload, {**pres, "color": False, "ascii": False})
    tty = _render_intake(payload, {**pres, "color": True, "ascii": False})
    ascii_out = _render_intake(payload, {**pres, "color": False, "ascii": True})
    _assert_plain_and_ascii_clean(plain, ascii_out)
    assert plain.splitlines() == [
        "Machine gpu-1 · Ready to accept tasks",
        "Agent v1.4.8 · running · PID 4321 · heartbeat 4s ago",
        "2 visible GPUs (not a free GPU count) · 1/1 projects ready",
    ]
    assert tty.splitlines()[0].startswith(f"{GREEN}●{RESET} {BOLD}Machine{RESET} gpu-1")
    assert "Ready to accept tasks" in tty.splitlines()[0]
    assert tty.splitlines()[1].startswith(f"{GREEN}●{RESET} {BOLD}Agent{RESET} v1.4.8")
    assert tty.splitlines()[2].startswith(f"  {BOLD}2{RESET} visible GPUs")


def _case_doctor() -> None:
    payload: dict[str, Any] = {
        "schema_version": 7,
        "action": "doctor",
        "status": "blocked",
        "project": "/shared/proj",
        "machine_runtime_root": "/runtime",
        "registration_state": "registered",
        "enabled_project_count": 1,
        "agent_state": "stopped",
        "drain": None,
        "findings": [
            {
                "code": "agent_stopped",
                "message": "The local agent is stopped.",
                "disposition": "Start the local agent.",
                "command": "qexp agent start",
            }
        ],
        "affected_projects": [],
        "remediation": [],
        "maintenance": False,
        "repair": {"status": "not_requested"},
        "capabilities": {"idle_job": {"status": "disabled"}},
        "next_action": "qexp agent start",
    }
    plain = _render_doctor(payload, {"color": False, "ascii": False})
    tty = _render_doctor(payload, {"color": True, "ascii": False})
    ascii_out = _render_doctor(payload, {"color": False, "ascii": True})
    _assert_plain_and_ascii_clean(plain, ascii_out)
    assert plain.splitlines() == [
        "Project /shared/proj · needs attention",
        "1 Project enabled on this machine.",
        "Local agent · stopped",
        "  ↳ The local agent is stopped.",
        "Start the local agent.",
        "Next: qexp agent start",
    ]
    assert f"{YELLOW}●{RESET} {BOLD}Project{RESET} /shared/proj{DIM} · {RESET}needs attention" == tty.splitlines()[0]
    assert f"  {YELLOW}↳{RESET} The local agent is stopped." == tty.splitlines()[3]
    assert f"{YELLOW}Project /shared/proj" not in tty
    assert f"{DIM}○{RESET} {BOLD}Local agent{RESET}{DIM} · {RESET}{DIM}stopped{RESET}" == tty.splitlines()[2]
    assert f"{DIM}Next: qexp agent start{RESET}" == tty.splitlines()[-1]


def _case_agent_status() -> None:
    payload = {
        "agent_state": "active",
        "agent_name": "gpu-1",
        "machine_runtime_root": "/runtime",
        "pid": 4321,
        "cli_version": "1.4.8",
        "agent_version": "1.4.6",
        "version_mismatch": True,
        "project_readiness": {"state": "observed", "enabled_count": 1},
        "projects": [],
    }
    pres = {"terminal_width": 120, "default_runtime_root": "/runtime"}
    plain = _render_agent_status(payload, {**pres, "color": False, "ascii": False})
    tty = _render_agent_status(payload, {**pres, "color": True, "ascii": False})
    ascii_out = _render_agent_status(payload, {**pres, "color": False, "ascii": True})
    _assert_plain_and_ascii_clean(plain, ascii_out)
    assert plain.splitlines() == [
        "qexp agent v1.4.6 · running · PID 4321",
        "  ↳ CLI is v1.4.8 — run qexp agent restart to switch",
        "",
        "Machine gpu-1 · Projects 1 enabled",
    ]
    assert (
        f"{GREEN}●{RESET} {BOLD}qexp agent{RESET} v1.4.6{DIM} · {RESET}running{DIM} · {RESET}{DIM}PID 4321{RESET}"
        == tty.splitlines()[0]
    )
    assert f"  {YELLOW}↳{RESET} CLI is {BOLD}v1.4.8{RESET}" in tty.splitlines()[1]
    assert f"  Machine gpu-1{DIM} · {RESET}Projects {BOLD}1{RESET} enabled" == tty.splitlines()[3]


def _case_agent_start() -> None:
    payload = {
        "action": "started",
        "outcome": "started",
        "machine_runtime_root": "/runtime",
        "configured_agent_mode": "daemon",
        "inventory_revision": 1,
        "projects": [],
    }
    plain = _render_agent_operation(payload, {"color": False, "ascii": False})
    ascii_out = _render_agent_operation(payload, {"color": False, "ascii": True})
    _assert_plain_and_ascii_clean(plain, ascii_out)
    assert plain.splitlines() == [
        "Agent started.",
        "MachineRuntime root: /runtime",
        "Mode: daemon",
        "Machine-only daemon ready with no enabled Projects.",
    ]


def _case_agent_restart() -> None:
    payload = {
        "action": "restarted",
        "outcome": "restarted",
        "agent_name": "gpu-1",
        "machine_runtime_root": "/runtime",
        "pid": 5678,
        "previous_pid": 4321,
        "agent_state": "active",
        "configured_agent_mode": "daemon",
        "ready": True,
        "project_readiness": {"state": "observed", "enabled_count": 1, "fresh_count": 1},
    }
    plain = _render_agent_operation(payload, {"color": False, "ascii": False, "agent_version": "1.4.8"})
    tty = _render_agent_operation(payload, {"color": True, "ascii": False, "agent_version": "1.4.8"})
    ascii_out = _render_agent_operation(payload, {"color": False, "ascii": True, "agent_version": "1.4.8"})
    _assert_plain_and_ascii_clean(plain, ascii_out)
    assert plain.splitlines() == [
        "Agent restarted.",
        "qexp agent v1.4.8 · running · PID 5678 · (was PID 4321)",
        "MachineRuntime root: /runtime",
        "Mode: daemon",
        "Project readiness verified for 1 enabled Project.",
    ]
    assert f"{GREEN}●{RESET} {BOLD}qexp agent{RESET} v1.4.8{DIM} · {RESET}running" in tty


def _case_agent_stop() -> None:
    payload = {"action": "stopped", "outcome": "stopped", "agent_name": "gpu-1", "previous_pid": 4321}
    plain = _render_agent_operation(payload, {"color": False, "ascii": False})
    tty = _render_agent_operation(payload, {"color": True, "ascii": False})
    ascii_out = _render_agent_operation(payload, {"color": False, "ascii": True})
    _assert_plain_and_ascii_clean(plain, ascii_out)
    assert plain.splitlines() == ["qexp agent · stopped", "Machine gpu-1 · previous PID 4321"]
    assert f"{DIM}○{RESET} {BOLD}qexp agent{RESET}{DIM} · {RESET}{DIM}stopped{RESET}" == tty.splitlines()[0]
    assert tty.splitlines()[1].startswith("  Machine gpu-1")


def _case_gpus() -> None:
    payload = {
        "mode": "explicit",
        "agent_running": True,
        "visible_status": "available",
        "discovered_gpu_ids": [0, 1],
        "visible_gpu_ids": [0, 1],
        "reserved_gpu_ids": [0],
        "unreserved_gpu_ids": [1],
        "draining_gpu_ids": [1],
        "warnings": [],
    }
    plain = _render_gpu_policy(payload, {"details": False, "machine_name": "gpu-1", "color": False, "ascii": False})
    tty = _render_gpu_policy(payload, {"details": False, "machine_name": "gpu-1", "color": True, "ascii": False})
    ascii_out = _render_gpu_policy(payload, {"details": False, "machine_name": "gpu-1", "color": False, "ascii": True})
    _assert_plain_and_ascii_clean(plain, ascii_out)
    assert plain.splitlines() == [
        "Machine: gpu-1 (agent running)",
        "Visible: 0, 1 (mode: explicit · discovered: 0, 1)",
        "In use: 0 (1 free)",
        "Draining: 1",
    ]
    assert f"{GREEN}●{RESET} running" in tty
    assert f"{BOLD}Draining:{RESET} 1" in tty
    assert f"{YELLOW}Draining:" not in tty


def _case_cpus() -> None:
    payload = {"action": "shown", "machine_runtime_root": "/runtime", "cpu_lane": {"capacity": 8, "revision": 1}}
    plain = _render_cpu_lane(payload, {"details": False, "machine_name": "gpu-1", "color": False, "ascii": False})
    tty = _render_cpu_lane(payload, {"details": False, "machine_name": "gpu-1", "color": True, "ascii": False})
    ascii_out = _render_cpu_lane(payload, {"details": False, "machine_name": "gpu-1", "color": False, "ascii": True})
    _assert_plain_and_ascii_clean(plain, ascii_out)
    assert plain.splitlines() == ["Machine: gpu-1", "CPU capacity: 8 slots"]
    assert f"{BOLD}Machine:{RESET} {BOLD}gpu-1{RESET}" in tty


def _case_machine_list() -> None:
    payload = {
        "machines": [
            {
                "machine": {"machine_name": "gpu-1"},
                "state": {
                    "freshness": "fresh",
                    "agent": {"heartbeat_at": "2026-12-17T00:00:00Z"},
                    "gpu": {"free_gpu_ids": [1], "visible_gpu_ids": [0, 1]},
                },
            }
        ]
    }
    plain = _render_machines(payload, {"color": False, "ascii": False, "terminal_width": 120})
    tty = _render_machines(payload, {"color": True, "ascii": False, "terminal_width": 120})
    ascii_out = _render_machines(payload, {"color": False, "ascii": True, "terminal_width": 120})
    _assert_plain_and_ascii_clean(plain, ascii_out)
    assert plain.splitlines() == [
        "Machine  State   Freshness  GPUs",
        "-------  ------  ---------  --------------",
        "gpu-1    online  current    1/2 unreserved",
    ]
    assert f"{GREEN}online{RESET}" in tty


def _case_agent_init() -> None:
    payload = {
        "action": "initialized",
        "agent_name": "gpu-1",
        "agent_mode": "daemon",
        "machine_runtime_root": "/runtime",
    }
    pres = {"default_runtime_root": "/runtime", "machine_runtime_root": "/runtime"}
    plain = _render_machine_init(payload, {**pres, "color": False, "ascii": False})
    tty = _render_machine_init(payload, {**pres, "color": True, "ascii": False})
    ascii_out = _render_machine_init(payload, {**pres, "color": False, "ascii": True})
    _assert_plain_and_ascii_clean(plain, ascii_out)
    assert plain.splitlines() == [
        "Initialized machine gpu-1 (agent mode: daemon).",
        "No project is registered yet and the agent is not running.",
        "From the intended new project directory:",
        "Next: qexp project init .",
        "For an existing project:",
        "Next: qexp project register .",
    ]
    assert f"{DIM}Next: qexp project init .{RESET}" in tty


def _case_project_init() -> None:
    payload = {"action": "project_initialized", "shared_root": "/shared/proj/.qexp", "status": "completed"}
    plain = _render_project_operation(payload, {"color": False, "ascii": False})
    tty = _render_project_operation(payload, {"color": True, "ascii": False})
    ascii_out = _render_project_operation(payload, {"color": False, "ascii": True})
    _assert_plain_and_ascii_clean(plain, ascii_out)
    assert plain.splitlines() == [
        "Initialized project at /shared/proj.",
        "Next: qexp project register /shared/proj",
    ]
    assert f"{DIM}Next: qexp project register /shared/proj{RESET}" in tty


def _case_project_register() -> None:
    payload = {"projects": [{"shared_root": "/shared/proj/.qexp", "machine_name": "gpu-1", "status": "registered"}]}
    plain = _render_project_register(payload, {"color": False, "ascii": False})
    tty = _render_project_register(payload, {"color": True, "ascii": False})
    ascii_out = _render_project_register(payload, {"color": False, "ascii": True})
    _assert_plain_and_ascii_clean(plain, ascii_out)
    assert plain.splitlines() == [
        "Registered on gpu-1 (enabled):",
        "  /shared/proj",
        "Next: qexp ps -p /shared/proj",
        "Next: qexp use /shared/proj",
    ]
    assert f"{DIM}Next: qexp ps -p /shared/proj{RESET}" in tty


def _case_up() -> None:
    payload = {
        "action": "up",
        "status": "timeout",
        "project_id": "p1",
        "project": "/shared/proj",
        "machine_name": "gpu-1",
        "agent_started": False,
        "steps": [],
        "projects": [{"reason": "waiting_for_snapshot"}],
        "affected_projects": [{"path": "/shared/other", "reason": "unreachable"}],
        "next_action": "qexp doctor -p /shared/proj",
    }
    plain = _render_up(payload, {"color": False, "ascii": False})
    tty = _render_up(payload, {"color": True, "ascii": False})
    ascii_out = _render_up(payload, {"color": False, "ascii": True})
    _assert_plain_and_ascii_clean(plain, ascii_out)
    assert plain.splitlines() == [
        "Project /shared/proj · timed out on gpu-1",
        "The local agent was already running.",
        "Readiness: waiting for snapshot.",
        "  ↳ Other Project /shared/other: unreachable. Idle Job follows local training dispatch.",
        "Next: qexp doctor -p /shared/proj",
    ]
    assert f"{YELLOW}●{RESET} {BOLD}Project{RESET} /shared/proj{DIM} · {RESET}timed out on gpu-1" == tty.splitlines()[0]
    assert f"  {YELLOW}↳{RESET} Other Project /shared/other:" in tty.splitlines()[3]
    assert f"{YELLOW}Project /shared/proj" not in tty
    assert f"{DIM}Next: qexp doctor -p /shared/proj{RESET}" == tty.splitlines()[-1]


def _case_down() -> None:
    payload = {
        "action": "down",
        "status": "draining",
        "project_id": "p1",
        "project": "/shared/proj",
        "machine_name": "gpu-1",
        "enabled": False,
        "maintenance": False,
        "enabled_project_count": 0,
        "reason": None,
        "drain": {
            "counts": {"active": 1},
            "examples": {"active": ["task-1"]},
            "inspection_complete": True,
            "blockers": [],
            "errors": [],
        },
        "agent_stop": {"status": "blocked", "reason": "active_work", "blockers": ["task-1"]},
        "next_action": "qexp down --wait --stop-agent",
    }
    plain = _render_down(payload, {"color": False, "ascii": False})
    tty = _render_down(payload, {"color": True, "ascii": False})
    ascii_out = _render_down(payload, {"color": False, "ascii": True})
    _assert_plain_and_ascii_clean(plain, ascii_out)
    assert plain.splitlines() == [
        "Project /shared/proj · disabled on gpu-1",
        "  ↳ Local work is still draining.",
        "  1 active GPU reservations (task-1)",
        "0 Projects enabled on this machine.",
        "  ↳ Local agent stop blocked by active work.",
        "  task-1",
        "Next: qexp down --wait --stop-agent",
    ]
    assert (
        f"{DIM}○{RESET} {BOLD}Project{RESET} /shared/proj{DIM} · {RESET}{DIM}disabled{RESET} on gpu-1"
        == tty.splitlines()[0]
    )
    assert f"  {YELLOW}↳{RESET} Local work is still draining." == tty.splitlines()[1]
    assert f"{YELLOW}Local work is still draining." not in tty
    assert f"  {YELLOW}↳{RESET} Local agent stop blocked by active work." == tty.splitlines()[4]
    assert f"{DIM}Next: qexp down --wait --stop-agent{RESET}" == tty.splitlines()[-1]


def _case_project_status() -> None:
    payload = {
        "project": {"path": "/shared/proj"},
        "local_participation": {
            "state": "registered",
            "binding": {"machine_name": "gpu-1", "enabled": True, "write_eligibility": "valid"},
        },
        "local_agent": {"state": "running"},
        "task_observation": {"state": "fresh"},
        "next_actions": [],
        "primary_action": {"command": "qexp ps", "explanation": "Inspect queue."},
    }
    plain = _render_status(payload, {"color": False, "ascii": False, "terminal_width": 120})
    tty = _render_status(payload, {"color": True, "ascii": False, "terminal_width": 120})
    ascii_out = _render_status(payload, {"color": False, "ascii": True, "terminal_width": 120})
    _assert_plain_and_ascii_clean(plain, ascii_out)
    assert plain.splitlines() == [
        "Project: /shared/proj (bound as gpu-1 · enabled)",
        "Local enrollment: registered",
        "The Task observation index cannot provide a current overview.",
        "Agent: running",
        "Task observation index: fresh",
        "",
        "Next: qexp ps",
        "Inspect queue.",
    ]
    assert f"{DIM}Next: qexp ps{RESET}" in tty


def _case_use() -> None:
    payload = {"action": "selected", "shared_root": "/shared/proj/.qexp", "changed": True}
    plain = _render_context(payload, {"color": False, "ascii": False})
    tty = _render_context(payload, {"color": True, "ascii": False})
    ascii_out = _render_context(payload, {"color": False, "ascii": True})
    _assert_plain_and_ascii_clean(plain, ascii_out)
    assert plain == "Selected default project: /shared/proj (used when running qexp outside a project directory)."
    assert "/shared/proj" in tty


def _case_ps() -> None:
    payload = {
        "schema_version": 1,
        "scope": "project",
        "machine": {"machine_name": "gpu-1", "agent_state": "running", "gpus": [], "cpus": None},
        "projects": [
            {
                "project_root": "/shared/proj",
                "bound_machine_name": "gpu-1",
                "counts": {"running": 0, "queued": 0, "blocked": 0, "failed": 0, "succeeded": 0, "cancelled": 0},
                "tasks": [],
                "recent_terminal": [],
                "observation": {"state": "fresh", "complete": True},
            }
        ],
    }
    plain = _render_summary(payload, {"color": False, "ascii": False, "terminal_width": 120})
    tty = _render_summary(payload, {"color": True, "ascii": False, "terminal_width": 120})
    ascii_out = _render_summary(payload, {"color": False, "ascii": True, "terminal_width": 120})
    _assert_plain_and_ascii_clean(plain, ascii_out)
    assert plain.splitlines() == [
        "Project: /shared/proj",
        "",
        "Machine: gpu-1 (agent running)",
        "  GPUs: —",
        "  CPUs: —",
        "",
        "Observation partial (index unknown; task counts unavailable).",
        "",
        "Next: qexp ps --details --project /shared/proj",
        "Next: qexp project status --project /shared/proj",
    ]
    assert f"{BOLD}Project:{RESET} /shared/proj" in tty


def _case_queue() -> None:
    payload = {
        "schema_version": 1,
        "scheduling_model": "ranked_queue_v1",
        "active_features": [],
        "completeness": "complete",
        "observation_budget": {},
        "observed_at": "2026-12-17T00:00:00Z",
        "filters": {},
        "project": {"path": "/shared/proj"},
        "summary": {"machine_count": 0, "reserved_visible_gpus": 0, "visible_gpus": 0, "queued_tasks": 0},
        "machines": [],
        "shared_pools": [],
        "dependency_waiting": [],
        "cpu_waiting": [],
        "next_actions": ["qexp machine list"],
    }
    plain = render_queue(payload, {"color": False, "ascii": False, "terminal_width": 120})
    tty = render_queue(payload, {"color": True, "ascii": False, "terminal_width": 120})
    ascii_out = render_queue(payload, {"color": False, "ascii": True, "terminal_width": 120})
    _assert_plain_and_ascii_clean(plain, ascii_out)
    assert plain.splitlines() == [
        "Project: /shared/proj",
        "QUEUE    0 machines · 0/0 GPUs reserved · 0 queued",
        "",
        "No registered machines in this Project.",
        "",
        "Next:  qexp machine list",
    ]
    assert f"{BOLD}Project:{RESET} /shared/proj" in tty
    assert f"{DIM}Next:  qexp machine list{RESET}" in tty


def _case_show() -> None:
    payload = {
        "task": {
            "task_id": "t-1234567890ab",
            "name": "train-alpha",
            "group_name": None,
            "depends_on_task_ids": [],
            "spec": {"command": ["python", "train.py"], "requested_gpus": 1},
            "placement": {"mode": "machines", "machines": ["gpu-1"]},
            "scheduling": None,
            "state": {"projection": "running", "reason": None},
            "control": {"cancellation_operation_id": None},
            "attempt_control": {"current_attempt_id": "att-1"},
        },
        "attempts": [],
    }
    plain = _render_task_show(payload, {"color": False, "ascii": False, "terminal_width": 80})
    tty = _render_task_show(payload, {"color": True, "ascii": False, "terminal_width": 80})
    ascii_out = _render_task_show(payload, {"color": False, "ascii": True, "terminal_width": 80})
    _assert_plain_and_ascii_clean(plain, ascii_out)
    assert plain.splitlines() == [
        "Task: t-1234567890ab (train-alpha)",
        "State: running",
        "Resources: 1 GPU",
        "Machine: gpu-1",
        "Progress: unavailable",
        "",
        "Next: qexp logs t-1234567890ab -f",
        "Next: qexp show t-1234567890ab --details",
    ]
    assert f"{DIM}Next: qexp logs t-1234567890ab -f{RESET}" in tty


def _case_why() -> None:
    payload = {
        "task": {
            "task": {
                "task_id": "t-1234567890ab",
                "name": "train-alpha",
                "spec": {"requested_gpus": 1},
                "placement": {"mode": "machines", "machines": ["gpu-1"]},
                "state": {"projection": "queued", "reason": "gpu_capacity"},
                "attempt_control": {},
            },
            "attempts": [],
        },
        "dependencies": [],
        "blocking_reasons": ["Waiting for GPU capacity on gpu-1."],
        "next_actions": ["qexp queue"],
    }
    plain = _render_task_why(payload, {"color": False, "ascii": False, "terminal_width": 80})
    tty = _render_task_why(payload, {"color": True, "ascii": False, "terminal_width": 80})
    ascii_out = _render_task_why(payload, {"color": False, "ascii": True, "terminal_width": 80})
    _assert_plain_and_ascii_clean(plain, ascii_out)
    assert plain.splitlines() == [
        "Task:     t-1234567890ab (train-alpha)",
        "State:    queued",
        "Reason:   gpu_capacity",
        "Placement: gpu-1",
        "Command:  —",
        "",
        "Next: qexp project status",
        "Next: qexp show t-1234567890ab --details",
    ]
    assert f"{DIM}Next: qexp project status{RESET}" in tty


def _case_history() -> None:
    payload = {"items": [], "next_cursor": None, "stop_reason": "end", "project": {"path": "/shared/proj"}}
    plain = _render_history(
        payload, {"color": False, "ascii": False, "terminal_width": 80, "project_header": "Project: /shared/proj"}
    )
    tty = _render_history(
        payload, {"color": True, "ascii": False, "terminal_width": 80, "project_header": "Project: /shared/proj"}
    )
    ascii_out = _render_history(
        payload, {"color": False, "ascii": True, "terminal_width": 80, "project_header": "Project: /shared/proj"}
    )
    _assert_plain_and_ascii_clean(plain, ascii_out)
    assert plain.splitlines() == [
        "Project: —",
        "No completed tasks match this filter.",
        "Next: qexp ps",
    ]
    assert f"{DIM}Next: qexp ps{RESET}" in tty


def _case_logs() -> None:
    payload = {
        "task_id": "t-1234567890ab",
        "attempt_id": "att-1",
        "stream": "stdout",
        "log_path": "/shared/proj/.qexp/logs/att-1.out",
        "content": "",
        "exists": False,
        "truncated": False,
    }
    plain = _render_task_log_read(payload, {"color": False, "ascii": False})
    ascii_out = _render_task_log_read(payload, {"color": False, "ascii": True})
    _assert_plain_and_ascii_clean(plain, ascii_out)
    assert plain.splitlines() == [
        "Log Slice",
        "  Task ID: t-1234567890ab",
        "  Attempt: #None (att-1)",
        "  Log path: /shared/proj/.qexp/logs/att-1.out",
        "  Range: None..None (None bytes)",
    ]


def _case_run() -> None:
    payload = {
        "outcome": "committed",
        "mode": "command",
        "project": {"path": "/shared/proj"},
        "task_ids": ["t-1234567890ab"],
        "activation": {"outcome": "failed", "follow_up_command": "qexp agent start"},
        "error": {"message": "agent did not start"},
        "scheduling_readiness": [],
    }
    pres = {
        "porcelain_run": True,
        "task": {"name": "train"},
        "resource_summary": "1 GPU",
        "machine_name": "gpu-1",
    }
    plain = _render_submission(payload, {**pres, "color": False, "ascii": False})
    tty = _render_submission(payload, {**pres, "color": True, "ascii": False})
    ascii_out = _render_submission(payload, {**pres, "color": False, "ascii": True})
    _assert_plain_and_ascii_clean(plain, ascii_out)
    assert plain.splitlines() == [
        "Submitted t-1234567890ab (train) · 1 GPU · gpu-1",
        "Warning: Task is saved (do not resubmit), but the local agent did not start: agent did not start.",
        "Next: qexp agent start",
        "Next: qexp show t-1234567890ab --project /shared/proj",
    ]
    assert f"{YELLOW}Warning:{RESET} Task is saved (do not resubmit)" in tty
    assert f"{YELLOW}Warning: Task is saved" not in tty


def _case_clone() -> None:
    payload = {
        "outcome": "committed",
        "mode": "command",
        "project": {"path": "/shared/proj"},
        "task_ids": ["t-new123456789"],
        "activation": {"outcome": "already_running"},
        "scheduling_readiness": [
            {
                "task_id": "t-new123456789",
                "reason": "project_intake_blocked",
                "message": "Project intake is blocked.",
                "next_action": "qexp doctor",
            }
        ],
    }
    pres = {
        "porcelain_run": True,
        "cloned_from": "t-old123456789",
        "task": {"name": "train-v2"},
        "resource_summary": "1 GPU",
        "machine_name": "gpu-1",
    }
    plain = _render_submission(payload, {**pres, "color": False, "ascii": False})
    tty = _render_submission(payload, {**pres, "color": True, "ascii": False})
    ascii_out = _render_submission(payload, {**pres, "color": False, "ascii": True})
    _assert_plain_and_ascii_clean(plain, ascii_out)
    assert plain.splitlines() == [
        "Cloned t-old123456789 -> t-new123456789 (train-v2) · 1 GPU · gpu-1",
        "Warning: Project intake is blocked.",
        "  qexp doctor",
        "Next: qexp show t-new123456789 --project /shared/proj",
    ]
    assert f"{YELLOW}Warning:{RESET} Project intake is blocked." in tty
    assert f"{YELLOW}Warning: Project intake is blocked." not in tty


def _case_cancel() -> None:
    payload = {
        "action": "cancel",
        "accepted": [{"task_id": "t-1234567890ab", "name": "train"}],
        "skipped": [],
        "failed": [],
        "next_actions": ["qexp ps"],
    }
    plain = _render_batch_mutation(payload, {"color": False, "ascii": False})
    tty = _render_batch_mutation(payload, {"color": True, "ascii": False})
    ascii_out = _render_batch_mutation(payload, {"color": False, "ascii": True})
    _assert_plain_and_ascii_clean(plain, ascii_out)
    assert plain.splitlines() == [
        "Cancelled 1 task:",
        "  cancelled  t-1234567890ab",
        "",
        "Next: qexp ps",
    ]
    assert f"{DIM}Next: qexp ps{RESET}" in tty


def _case_retry() -> None:
    payload = {
        "action": "retry",
        "accepted": [{"task_id": "t-1234567890ab", "name": "train"}],
        "skipped": [],
        "failed": [],
        "next_actions": ["qexp ps"],
    }
    plain = _render_batch_mutation(payload, {"color": False, "ascii": False})
    tty = _render_batch_mutation(payload, {"color": True, "ascii": False})
    ascii_out = _render_batch_mutation(payload, {"color": False, "ascii": True})
    _assert_plain_and_ascii_clean(plain, ascii_out)
    assert plain.splitlines() == [
        "Retried 1 task:",
        "  retried    t-1234567890ab",
        "",
        "Next: qexp logs t-1234567890ab -f",
        "Next: qexp ps",
    ]
    assert f"{DIM}Next: qexp logs t-1234567890ab -f\nNext: qexp ps{RESET}" in tty


def _case_wait() -> None:
    payload = {
        "schema_version": 1,
        "project_id": "p1",
        "aggregate_exit_code": 0,
        "results": [{"task_id": "t-1234567890ab", "outcome": "succeeded", "reason": None, "exit_code": 0}],
    }
    plain = _render_multi_wait(payload, {"color": False, "ascii": False})
    tty = _render_multi_wait(payload, {"color": True, "ascii": False})
    ascii_out = _render_multi_wait(payload, {"color": False, "ascii": True})
    _assert_plain_and_ascii_clean(plain, ascii_out)
    assert plain.splitlines() == [
        "Wait: 1 succeeded",
        "",
        "Task ID         Outcome    Reason  Exit Code",
        "--------------  ---------  ------  ---------",
        "t-1234567890ab  succeeded  —       0",
        "",
        "Aggregate exit code: 0",
    ]
    assert f"{GREEN}succeeded{RESET}" in tty


CORE_VISUAL_CASES: dict[tuple[str, ...], Callable[[], None]] = {
    # F1: Agent & Machine Health
    ("status",): _case_status,
    ("doctor",): _case_doctor,
    ("agent", "status"): _case_agent_status,
    ("agent", "start"): _case_agent_start,
    ("agent", "restart"): _case_agent_restart,
    ("agent", "stop"): _case_agent_stop,
    ("gpus",): _case_gpus,
    ("cpus",): _case_cpus,
    ("machine", "list"): _case_machine_list,
    # F2: Setup & Project Lifecycle
    ("agent", "init"): _case_agent_init,
    ("project", "init"): _case_project_init,
    ("project", "register"): _case_project_register,
    ("up",): _case_up,
    ("down",): _case_down,
    ("project", "status"): _case_project_status,
    ("use",): _case_use,
    # F3: Task Observation & Triage
    ("ps",): _case_ps,
    ("queue",): _case_queue,
    ("show",): _case_show,
    ("why",): _case_why,
    ("history",): _case_history,
    ("logs",): _case_logs,
    # F4: Task Submission & Mutation
    ("run",): _case_run,
    ("clone",): _case_clone,
    ("cancel",): _case_cancel,
    ("retry",): _case_retry,
    ("wait",): _case_wait,
}


def test_core_command_families_have_100_percent_visual_regression_coverage() -> None:
    expected = {cmd for commands in CORE_COMMAND_FAMILIES.values() for cmd in commands}
    assert set(CORE_VISUAL_CASES) == expected


@pytest.mark.parametrize(
    ("command_path", "check_fn"),
    sorted(CORE_VISUAL_CASES.items()),
    ids=lambda item: " ".join(item) if isinstance(item, tuple) else "check",
)
def test_core_command_visual_regression(command_path: tuple[str, ...], check_fn: Callable[[], None]) -> None:
    check_fn()


def test_dispatch_through_f2_setup_and_f1_agent_stop_receipts(tmp_path: Path, capsys) -> None:
    runtime = MachineRuntime(tmp_path / "rt")
    proj = tmp_path / "proj"
    proj.mkdir()

    assert main(["--machine-runtime-root", str(runtime.root), "agent", "init", "--machine", "gpu-1"]) == 0
    init_out = capsys.readouterr().out
    assert init_out.splitlines()[0] == "Initialized machine gpu-1 (agent mode: daemon)."

    assert main(["project", "init", str(proj)]) == 0
    proj_init_out = capsys.readouterr().out
    assert f"Initialized project at {proj}." in proj_init_out

    assert main(["--machine-runtime-root", str(runtime.root), "agent", "stop"]) == 0
    stop_out = capsys.readouterr().out
    assert stop_out.splitlines() == [
        "qexp agent · stopped · (already stopped)",
        "Machine gpu-1",
    ]
    assert main(["--machine-runtime-root", str(runtime.root), "agent", "stop", "--json"]) == 0
    stop_json = json.loads(capsys.readouterr().out)
    assert stop_json["action"] == "already_stopped"
    assert "agent_version" not in stop_json

    # Real porcelain_logs dispatch error notice (logs is a raw stream command; non-raw UX is error/notice output).
    assert main(["--machine-runtime-root", str(runtime.root), "logs", "-p", str(proj), "missing-task-id"]) == 1
    logs_captured = capsys.readouterr()
    assert logs_captured.out == ""
    assert "\x1b[" not in logs_captured.err
    assert logs_captured.err.splitlines() == [
        "qexp: Task 'missing-task-id' was not found.",
        "Next: qexp ps",
    ]
