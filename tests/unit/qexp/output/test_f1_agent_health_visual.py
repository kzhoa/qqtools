"""Dispatch-through and renderer visual regression tests for F1 (Agent & Machine Health)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.intake_evidence import (
    LocalAgentEvidence,
    _pid_start_time_ticks,
    local_agent_presentation,
    read_local_agent_evidence,
)
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.cli.output.agent import _render_agent_operation, _render_gpu_policy
from qqtools.plugins.qexp.cli.output.intake import _render as _render_intake
from qqtools.plugins.qexp.cli.output.style import BOLD, DIM, GREEN, RESET, YELLOW


def _seed_live_agent_status(
    runtime: MachineRuntime,
    *,
    runtime_id: str,
    agent_version: str | None = "1.4.6",
    instance_id: str = "inst-f1",
) -> int:
    pid = os.getpid()
    ticks = _pid_start_time_ticks(pid)
    assert ticks is not None
    runtime.paths["pid"].write_text(f"{pid}\n", encoding="utf-8")
    machine_agent: dict[str, Any] = {
        "state": "active",
        "runtime_id": runtime_id,
        "instance_id": instance_id,
        "pid": pid,
        "pid_start_time_ticks": ticks,
        "ready": True,
    }
    if agent_version is not None:
        machine_agent["agent_version"] = agent_version
    status_path = runtime.paths["agent"] / "status.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps({"schema_version": 1, "machine_agent": machine_agent}), encoding="utf-8")
    return pid


def _base_intake_report(**overrides: Any) -> dict[str, Any]:
    report: dict[str, Any] = {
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
        "projects": [
            {"path": "/shared/a", "enabled": True, "intake": "ready", "requires_action": False},
            {"path": "/shared/b", "enabled": True, "intake": "ready", "requires_action": False},
        ],
        "project": None,
        "issues": [],
        "capabilities": {"idle_job": {"status": "healthy", "code": "running", "reason": "ok", "detail": {}}},
        "next_action": None,
    }
    report.update(overrides)
    return report


def test_read_local_agent_evidence_verifies_identity_version_and_stopped_states(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "rt")
    initialize_machine(runtime, "gpu-1", agent_mode="daemon")
    runtime_id = runtime.observe_instance_id()

    stopped = read_local_agent_evidence(runtime, runtime_id)
    assert stopped == LocalAgentEvidence(state="stopped", process={})
    assert local_agent_presentation(stopped, cli_version="1.4.8") == {
        "pid": None,
        "cli_version": "1.4.8",
        "agent_version": None,
        "version_mismatch": None,
    }

    pid = _seed_live_agent_status(runtime, runtime_id=runtime_id, agent_version="1.4.6")
    live = read_local_agent_evidence(runtime, runtime_id)
    assert live.state == "running"
    assert live.pid == pid
    assert live.instance_id == "inst-f1"
    assert live.agent_version == "1.4.6"
    assert local_agent_presentation(live, cli_version="1.4.8") == {
        "pid": pid,
        "cli_version": "1.4.8",
        "agent_version": "1.4.6",
        "version_mismatch": True,
    }

    # Wrong runtime_id rejects attribution and returns unknown.
    wrong_rt = read_local_agent_evidence(runtime, "other-runtime-id")
    assert wrong_rt == LocalAgentEvidence(state="unknown", process={})

    # Empty instance_id or float pid is rejected (matching publication_matches_identity).
    status_path = runtime.paths["agent"] / "status.json"
    raw = json.loads(status_path.read_text(encoding="utf-8"))
    raw["machine_agent"]["instance_id"] = ""
    status_path.write_text(json.dumps(raw), encoding="utf-8")
    assert read_local_agent_evidence(runtime, runtime_id) == LocalAgentEvidence(state="unknown", process={})

    raw["machine_agent"]["instance_id"] = "inst-f1"
    raw["machine_agent"]["pid"] = float(pid)
    status_path.write_text(json.dumps(raw), encoding="utf-8")
    assert read_local_agent_evidence(runtime, runtime_id) == LocalAgentEvidence(state="unknown", process={})


def test_status_and_doctor_visual_language_mismatch_action_cue_and_narrow_ascii() -> None:
    report = _base_intake_report()
    mismatch_pres = {
        "color": False,
        "ascii": False,
        "terminal_width": 120,
        "default_runtime_root": "/runtime",
        "local_agent": {
            "pid": 4321,
            "cli_version": "1.4.8",
            "agent_version": "1.4.6",
            "version_mismatch": True,
        },
    }
    plain = _render_intake(report, mismatch_pres)
    assert plain.splitlines() == [
        "Machine gpu-1 · Ready to accept tasks",
        "Agent v1.4.6 · running · PID 4321 · heartbeat 4s ago",
        "  ↳ CLI is v1.4.8 — run qexp agent restart to switch",
        "2 visible GPUs (not a free GPU count) · 2/2 projects ready",
        "Idle job · Healthy (running)",
    ]

    # Colored Unicode TTY: column-0 LED rail + bold noun only + bold numerals, no full-line yellow/green prose.
    tty = _render_intake(
        _base_intake_report(intake="degraded", reason="1 of 2 projects ready", requires_action=True),
        {**mismatch_pres, "color": True},
    )
    tty_lines = tty.splitlines()
    assert tty_lines[0].startswith(f"{YELLOW}●{RESET} {BOLD}Machine{RESET} gpu-1")
    assert "1 of 2 projects ready" in tty_lines[0]
    assert f"{YELLOW}1 of 2 projects ready" not in tty_lines[0]
    assert tty_lines[1].startswith(f"{GREEN}●{RESET} {BOLD}Agent{RESET} v1.4.6")
    assert f"{YELLOW}↳{RESET} CLI is {BOLD}v1.4.8{RESET}" in tty_lines[2]
    assert f"  {YELLOW}↳{RESET} Action required" in tty_lines
    assert f"{YELLOW}Action required" not in tty

    # Stopped agent uses dim hollow circle at column 0, never yellow.
    stopped_tty = _render_intake(
        _base_intake_report(
            agent="stopped", heartbeat_age_seconds=None, gpus=None, capabilities={"idle_job": {"status": "disabled"}}
        ),
        {"color": True, "ascii": False, "terminal_width": 120},
    )
    assert f"{DIM}○{RESET} {BOLD}Agent{RESET}{DIM} · {RESET}{DIM}stopped{RESET}" in stopped_tty
    assert YELLOW not in stopped_tty

    # ASCII + narrow 80-col wraps custom runtime restart command cleanly.
    narrow_ascii = _render_intake(
        _base_intake_report(machine_runtime_root="/custom/runtime/root"),
        {
            **mismatch_pres,
            "color": False,
            "ascii": True,
            "terminal_width": 80,
            "default_runtime_root": "/default/runtime",
        },
    )
    assert "  -> CLI is v1.4.8 -- restart to switch:" in narrow_ascii.splitlines()
    assert "    qexp --machine-runtime-root /custom/runtime/root agent restart" in narrow_ascii.splitlines()
    for glyph in ("●", "○", "↳", "—"):
        assert glyph not in narrow_ascii


def test_agent_stop_and_gpus_follow_restrained_visual_language() -> None:
    stopped = _render_agent_operation(
        {"action": "stopped", "outcome": "stopped", "agent_name": "gpu-1", "previous_pid": 4321},
        {"color": True, "ascii": False, "terminal_width": 120},
    )
    stopped_lines = stopped.splitlines()
    assert f"{DIM}○{RESET} {BOLD}qexp agent{RESET}{DIM} · {RESET}{DIM}stopped{RESET}" == stopped_lines[0]
    assert stopped_lines[1].startswith("  Machine gpu-1")
    assert "previous PID 4321" in stopped_lines[1]
    assert "Configured mode:" not in stopped
    assert YELLOW not in stopped

    already = _render_agent_operation(
        {"action": "already_stopped", "outcome": "already_stopped", "agent_name": "gpu-1"},
        {"color": False, "ascii": True, "terminal_width": 120},
    )
    assert already.splitlines() == [
        "qexp agent · stopped · (already stopped)",
        "Machine gpu-1",
    ]

    # Concurrent restart right after stop_machine_agent must never falsely report stopped.
    concurrent = _render_agent_operation(
        {
            "action": "stopped",
            "outcome": "stopped",
            "agent_name": "gpu-1",
            "agent_state": "active",
            "is_running": True,
            "pid": 9999,
        },
        {"color": True, "ascii": False, "terminal_width": 120},
    )
    assert (
        f"{GREEN}●{RESET} {BOLD}qexp agent{RESET}{DIM} · {RESET}running"
        f"{DIM} · {RESET}{DIM}PID 9999{RESET}{DIM} · {RESET}{DIM}(restarted concurrently){RESET}"
        == concurrent.splitlines()[0]
    )
    assert f"  {YELLOW}↳{RESET} Stop completed, but another agent process is now running." == concurrent.splitlines()[1]

    # Multiline persisted stop_reason must be sanitized to a single line.
    escaped = _render_agent_operation(
        {
            "action": "already_stopped",
            "outcome": "already_stopped",
            "agent_name": "gpu-1",
            "stop_reason": "test\nsecond line",
        },
        {"color": False, "ascii": False, "terminal_width": 120},
    )
    assert len(escaped.splitlines()) == 3
    assert escaped.splitlines()[2].startswith("Stop reason: ")
    assert "\n" not in escaped.splitlines()[2]

    restarted = _render_agent_operation(
        {
            "action": "restarted",
            "outcome": "restarted",
            "agent_name": "gpu-1",
            "machine_runtime_root": "/runtime",
            "pid": 5678,
            "previous_pid": 4321,
            "agent_state": "active",
            "configured_agent_mode": "daemon",
            "ready": True,
            "project_readiness": {"state": "observed", "enabled_count": 2, "fresh_count": 2},
        },
        {"color": False, "ascii": False, "terminal_width": 120, "agent_version": "1.4.8"},
    )
    assert restarted.splitlines()[:3] == [
        "Agent restarted.",
        "qexp agent v1.4.8 · running · PID 5678 · (was PID 4321)",
        "MachineRuntime root: /runtime",
    ]

    gpus_tty = _render_gpu_policy(
        {
            "mode": "explicit",
            "agent_running": False,
            "visible_status": "available",
            "discovered_gpu_ids": [0, 1],
            "visible_gpu_ids": [0, 1],
            "reserved_gpu_ids": [],
            "unreserved_gpu_ids": [0, 1],
            "draining_gpu_ids": [1],
            "warnings": [{"message": "Configured GPU 2 is not currently visible."}],
        },
        {"details": False, "machine_name": "gpu-1", "color": True, "ascii": False},
    )
    assert f"{DIM}○{RESET} {DIM}stopped{RESET}" in gpus_tty
    assert f"{BOLD}Draining:{RESET} 1" in gpus_tty
    assert f"{YELLOW}Draining:" not in gpus_tty
    assert f"{YELLOW}stopped" not in gpus_tty
    assert f"{YELLOW}Warning:{RESET} Configured GPU 2 is not currently visible." in gpus_tty
    assert f"{YELLOW}Warning: Configured GPU 2" not in gpus_tty


def test_dispatch_through_status_and_doctor_surface_version_mismatch_without_mutating_json(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    runtime = MachineRuntime(tmp_path / "rt")
    initialize_machine(runtime, "gpu-1", agent_mode="daemon")
    runtime_id = runtime.observe_instance_id()
    pid = _seed_live_agent_status(runtime, runtime_id=runtime_id, agent_version="1.4.6")

    monkeypatch.setattr("qqtools.plugins.qexp.cli.intake.__version__", "1.4.8")
    monkeypatch.setattr("qqtools.plugins.qexp.cli.lifecycle_doctor.__version__", "1.4.8")

    # 1. Human status through real dispatch honors default_runtime_root omission and terminal_width wrapping.
    monkeypatch.setattr("qqtools.plugins.qexp.cli.dispatch.replayable_default_runtime_root", lambda: str(runtime.root))
    assert main(["status", "--machine-runtime-root", str(runtime.root)]) == 0
    status_human = capsys.readouterr().out
    assert f"Agent v1.4.6 · running · PID {pid}" in status_human
    assert "  -> CLI is v1.4.8 -- run qexp agent restart to switch" in status_human.splitlines()
    assert "--machine-runtime-root" not in status_human.splitlines()[2]

    # Narrow 80-col real dispatch with non-default runtime root wraps onto an indented copyable line.
    monkeypatch.setattr("qqtools.plugins.qexp.cli.dispatch.replayable_default_runtime_root", lambda: "/other/default")
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.dispatch.shutil.get_terminal_size",
        lambda fallback=(120, 24): os.terminal_size((80, 24)),
    )
    assert main(["status", "--machine-runtime-root", str(runtime.root)]) == 0
    narrow_status = capsys.readouterr().out
    assert "  -> CLI is v1.4.8 -- restart to switch:" in narrow_status.splitlines()
    assert f"    qexp --machine-runtime-root {runtime.root} agent restart" in narrow_status.splitlines()

    # 2. JSON status remains strictly L0 (no leaked version/presentation fields).
    assert main(["status", "--machine-runtime-root", str(runtime.root), "--json"]) == 0
    status_json = json.loads(capsys.readouterr().out)
    assert "agent_version" not in status_json
    assert "cli_version" not in status_json
    assert "local_agent" not in status_json

    # 3. Human machine doctor through real dispatch also surfaces the exact same mismatch cue.
    # Exit code is 1 here because no scheduler diagnostic snapshot is seeded for the synthetic live PID.
    assert main(["doctor", "--machine-runtime-root", str(runtime.root)]) == 1
    doctor_human = capsys.readouterr().out
    assert f"Agent v1.4.6 · running · PID {pid}" in doctor_human
    assert "CLI is v1.4.8" in doctor_human

    # 4. JSON doctor remains strictly L0.
    assert main(["doctor", "--machine-runtime-root", str(runtime.root), "--json"]) == 1
    doctor_json = json.loads(capsys.readouterr().out)
    assert "agent_version" not in doctor_json
    assert "local_agent" not in doctor_json
