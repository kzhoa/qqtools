"""Unit tests for CLI and running Agent version attribution and Style A output."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.agent import helpers, lifecycle
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.helpers import _active_machine_identity, _pid_start_time_ticks, _publish_process_status
from qqtools.plugins.qexp.agent.intake import assess_machine
from qqtools.plugins.qexp.agent.lifecycle import get_machine_agent_status
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.cli import local_handlers
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.cli.output.agent import _render_agent_status
from qqtools.plugins.qexp.cli.output.core import CliOutput, OutputKind, render
from qqtools.plugins.qexp.cli.output.style import BOLD, DIM, GREEN, RED, RESET, YELLOW
from qqtools.plugins.qexp.config_types import MAX_AGENT_VERSION_LENGTH, validate_agent_version
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json


def _base_status_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "action": "status",
        "machine_runtime_root": "/runtime",
        "runtime_id": "rt-123456",
        "requested_policy_revision": 3,
        "agent_state": "active",
        "agent_name": "gpu-1",
        "configured_agent_mode": "daemon",
        "pid": 4321,
        "registry_revision": 1,
        "cli_version": "1.4.7",
        "agent_version": "1.4.7",
        "version_mismatch": False,
        "projects": [
            {
                "project_id": "proj-a",
                "shared_root": "/shared/a/.qexp",
                "machine_name": "gpu-1",
                "registration_generation": "gen-1",
                "enabled": True,
                "effective_enabled": True,
                "state": "enabled",
                "eligibility": {"state": "eligible"},
                "write_eligible": True,
            },
            {
                "project_id": "proj-b",
                "shared_root": "/shared/b/.qexp",
                "machine_name": "gpu-1",
                "registration_generation": "gen-2",
                "enabled": False,
                "effective_enabled": False,
                "state": "disabled",
                "eligibility": {"state": "eligible"},
                "write_eligible": False,
            },
        ],
        "upgrade": {"projects": []},
        "project_readiness": {
            "state": "observed",
            "enabled_count": 2,
            "checked_count": 2,
            "fresh_count": 2,
            "affected_projects": [],
            "reason": None,
        },
        "gpu_policy": {
            "mode": "auto",
            "source": "discovery",
            "revision": 1,
            "configured_gpu_ids": None,
            "discovered_gpu_ids": [0],
            "visible_gpu_ids": [0],
            "undiscovered_configured_gpu_ids": [],
            "reserved_gpu_ids": [],
            "unreserved_gpu_ids": [0],
            "draining_gpu_ids": [],
            "discovery_status": "available",
            "visible_status": "available",
            "warnings": [],
            "agent_running": True,
        },
    }
    payload.update(overrides)
    return payload


def _seed_verified_active_agent(
    runtime: MachineRuntime,
    *,
    agent_version: object = "1.4.7",
    include_version_key: bool = True,
    instance_id: str = "inst-current",
    runtime_id: str | None = None,
) -> tuple[int, str, int]:
    pid = os.getpid()
    ticks = _pid_start_time_ticks(pid)
    assert ticks is not None
    runtime.paths["pid"].write_text(str(pid), encoding="utf-8")
    record: dict[str, Any] = {
        "supports_project_recovery": True,
        "instance_id": instance_id,
        "pid": pid,
        "pid_start_time_ticks": ticks,
        "state": "active",
        "waiting_for_first_registration": False,
        "runtime_id": runtime.observe_instance_id() if runtime_id is None else runtime_id,
        "ready": True,
    }
    if include_version_key:
        record["agent_version"] = agent_version
    atomic_replace(runtime.paths["agent"] / "status.json", {"machine_agent": record})
    return pid, instance_id, ticks


@pytest.mark.parametrize(
    "bad_value",
    [
        None,
        147,
        True,
        ["1.4.7"],
        {"version": "1.4.7"},
        "",
        " ",
        "1.4.7\n1.4.8",
        "1.4.7 1.4.8",
        "1.4.7\x1b[31m",
        "1.4.7\x7f",
        "1.4.7\x85",
        "1.4.7\u2028",
        "1" * (MAX_AGENT_VERSION_LENGTH + 1),
    ],
)
def test_validate_agent_version_rejects_malformed_or_unbounded_values(bad_value: object) -> None:
    assert validate_agent_version(bad_value) is None


def test_validate_agent_version_accepts_bounded_single_line_labels() -> None:
    assert validate_agent_version("1.4.7") == "1.4.7"
    assert validate_agent_version("1.5.0.dev0+g21b562ee") == "1.5.0.dev0+g21b562ee"
    exact_max = "v" + ("1" * (MAX_AGENT_VERSION_LENGTH - 1))
    assert validate_agent_version(exact_max) == exact_max


def test_publish_process_status_writes_agent_version_only_when_active(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1", agent_mode="daemon")
    pid = os.getpid()
    ticks = _pid_start_time_ticks(pid)
    assert ticks is not None

    _publish_process_status(
        runtime,
        instance_id="inst-1",
        pid=pid,
        start_ticks=ticks,
        waiting_for_first_registration=False,
        runtime_id=runtime.observe_instance_id(),
        agent_version="1.4.7",
    )
    active_doc = read_json(runtime.paths["agent"] / "status.json")["machine_agent"]
    assert active_doc["agent_version"] == "1.4.7"
    # Existing status readers tolerate the additive agent_version field.
    runtime.paths["pid"].write_text(str(pid), encoding="utf-8")
    assert _active_machine_identity(runtime) == (pid, "inst-1", ticks)
    intake = assess_machine(runtime)
    assert intake["agent"] == "running"

    # Stopped publication must not retain or emit agent_version.
    _publish_process_status(
        runtime,
        instance_id="inst-1",
        pid=pid,
        start_ticks=ticks,
        waiting_for_first_registration=False,
        state="stopped",
        runtime_id=runtime.observe_instance_id(),
        agent_version="1.4.7",
    )
    stopped_doc = read_json(runtime.paths["agent"] / "status.json")["machine_agent"]
    assert "agent_version" not in stopped_doc


def test_get_machine_agent_status_attributes_version_only_on_full_verified_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1", agent_mode="daemon")

    # Verified active record -> attributed.
    pid, inst, ticks = _seed_verified_active_agent(runtime, agent_version="1.4.6")
    assert get_machine_agent_status(runtime)["agent_version"] == "1.4.6"

    # Older Agent without agent_version -> None.
    _seed_verified_active_agent(runtime, include_version_key=False)
    assert get_machine_agent_status(runtime)["agent_version"] is None

    # Malformed version value -> None.
    _seed_verified_active_agent(runtime, agent_version="1.4.6\x1b[31m")
    assert get_machine_agent_status(runtime)["agent_version"] is None

    # Wrong runtime_id -> None.
    _seed_verified_active_agent(runtime, agent_version="1.4.6", runtime_id="other-runtime")
    assert get_machine_agent_status(runtime)["agent_version"] is None

    # Replacement between the two status.json reads -> None (never misattribute old version).
    _seed_verified_active_agent(runtime, agent_version="1.4.6", instance_id="inst-old")
    monkeypatch.setattr(lifecycle, "_active_machine_identity", lambda _rt: (pid, "inst-new", ticks))
    assert get_machine_agent_status(runtime)["agent_version"] is None
    monkeypatch.undo()

    # PID reuse (start ticks mismatch) -> None, even when probe_local_pid=False.
    _seed_verified_active_agent(runtime, agent_version="1.4.6")
    monkeypatch.setattr(helpers, "_pid_start_time_ticks", lambda _pid: ticks + 99)
    assert get_machine_agent_status(runtime)["agent_version"] is None
    assert get_machine_agent_status(runtime, probe_local_pid=False)["agent_version"] is None
    monkeypatch.undo()

    # Stopped status with a lingering/injected agent_version -> None.
    runtime.paths["pid"].unlink(missing_ok=True)
    atomic_replace(
        runtime.paths["agent"] / "status.json",
        {
            "machine_agent": {
                "state": "stopped",
                "pid": None,
                "instance_id": inst,
                "pid_start_time_ticks": ticks,
                "runtime_id": runtime.observe_instance_id(),
                "agent_version": "1.4.6",
            }
        },
    )
    stopped_status = get_machine_agent_status(runtime)
    assert stopped_status["agent_state"] == "stopped"
    assert stopped_status["agent_version"] is None


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"cli_version": None}, "cli_version"),
        ({"cli_version": "bad\nver"}, "cli_version"),
        ({"agent_version": "bad\x1bver"}, "agent_version"),
        ({"agent_version": "1" * (MAX_AGENT_VERSION_LENGTH + 1)}, "agent_version"),
        ({"cli_version": "1.4.7", "agent_version": "1.4.6", "version_mismatch": False}, "version_mismatch"),
        ({"cli_version": "1.4.7", "agent_version": "1.4.7", "version_mismatch": True}, "version_mismatch"),
        ({"cli_version": "1.4.7", "agent_version": "1.4.6", "version_mismatch": 1}, "version_mismatch"),
        ({"cli_version": "1.4.7", "agent_version": None, "version_mismatch": False}, "version_mismatch"),
    ],
)
def test_validate_agent_status_rejects_inconsistent_or_malformed_version_fields(
    overrides: dict[str, Any], match: str
) -> None:
    payload = _base_status_payload(**overrides)
    with pytest.raises(ValueError, match=match):
        render(CliOutput(OutputKind.AGENT_STATUS, payload), "json")


def test_validate_agent_status_rejects_partial_cli_version_fields() -> None:
    payload = _base_status_payload()
    payload.pop("version_mismatch")
    with pytest.raises(ValueError, match="together"):
        render(CliOutput(OutputKind.AGENT_STATUS, payload), "json")


def test_render_agent_status_style_a_all_states_plain_and_details() -> None:
    presentation = {"color": False, "ascii": False, "terminal_width": 120, "default_runtime_root": "/runtime"}

    # 1. Same version (quiet, no mismatch cue, no redundant bound-as).
    same = _render_agent_status(_base_status_payload(), presentation)
    assert same.splitlines() == [
        "qexp agent v1.4.7 · running · PID 4321",
        "Machine gpu-1 · GPUs 0 reserved, 1 unreserved · Projects 2 enabled",
        "",
        "  - /shared/a · ready",
        "  - /shared/b · disabled for new work",
    ]
    assert "agent restart" not in same

    # 2. Mismatch: CLI newer than Agent (1.4.7 vs 1.4.6).
    cli_newer = _render_agent_status(
        _base_status_payload(cli_version="1.4.7", agent_version="1.4.6", version_mismatch=True),
        presentation,
    )
    assert cli_newer.splitlines() == [
        "qexp agent v1.4.6 · running · PID 4321",
        "  ↳ CLI is v1.4.7 — run qexp agent restart to switch",
        "",
        "Machine gpu-1 · GPUs 0 reserved, 1 unreserved · Projects 2 enabled",
        "  - /shared/a · ready",
        "  - /shared/b · disabled for new work",
    ]

    # 3. Mismatch: CLI older than Agent (1.4.6 vs 1.4.7) — neutral wording, no upgrade inference.
    cli_older = _render_agent_status(
        _base_status_payload(cli_version="1.4.6", agent_version="1.4.7", version_mismatch=True),
        presentation,
    )
    assert cli_older.splitlines()[:2] == [
        "qexp agent v1.4.7 · running · PID 4321",
        "  ↳ CLI is v1.4.6 — run qexp agent restart to switch",
    ]
    assert "upgrade" not in cli_older.lower()

    # 4. Legacy / unknown running Agent.
    unknown = _render_agent_status(
        _base_status_payload(cli_version="1.4.7", agent_version=None, version_mismatch=None),
        presentation,
    )
    assert unknown.splitlines()[:2] == [
        "qexp agent · running · PID 4321 · (version unknown)",
        "Machine gpu-1 · CLI v1.4.7 · GPUs 0 reserved, 1 unreserved · Projects 2 enabled",
    ]
    assert "agent restart" not in unknown

    # 5. Unverified process (pid set, not active).
    unverified = _render_agent_status(
        _base_status_payload(
            agent_state="stopped",
            pid=4321,
            cli_version="1.4.7",
            agent_version=None,
            version_mismatch=None,
        ),
        presentation,
    )
    assert unverified.splitlines()[:2] == [
        "qexp agent · unverified · PID 4321",
        "Machine gpu-1 · CLI v1.4.7 · GPUs 0 reserved, 1 unreserved · Projects 2 enabled",
    ]
    assert "agent restart" not in unverified

    # 6. Stopped (pid None, not active).
    stopped = _render_agent_status(
        _base_status_payload(
            agent_state="stopped",
            pid=None,
            cli_version="1.4.7",
            agent_version=None,
            version_mismatch=None,
        ),
        presentation,
    )
    assert stopped.splitlines()[:2] == [
        "qexp agent · stopped",
        "Machine gpu-1 · CLI v1.4.7 · GPUs 0 reserved, 1 unreserved · Projects 2 enabled",
    ]
    assert "agent restart" not in stopped

    # 7. --details preserves Style A hero/cue and has no dead duplicate Version line.
    detailed = _render_agent_status(
        _base_status_payload(
            cli_version="1.4.7",
            agent_version="1.4.6",
            version_mismatch=True,
            version="legacy-should-be-ignored",
        ),
        {**presentation, "details": True},
    )
    assert detailed.splitlines()[:2] == [
        "qexp agent v1.4.6 · running · PID 4321",
        "  ↳ CLI is v1.4.7 — run qexp agent restart to switch",
    ]
    assert "Runtime ID: rt-123456" in detailed
    assert "Version:" not in detailed


def test_render_agent_status_visual_language_color_ascii_and_wrapping() -> None:
    mismatch_payload = _base_status_payload(
        machine_runtime_root="/custom/runtime/root",
        cli_version="1.4.7",
        agent_version="1.4.6",
        version_mismatch=True,
    )

    # Colored Unicode TTY: column-0 LED rail and 1-char arrow are tinted; words/versions stay monochrome.
    tty = _render_agent_status(
        mismatch_payload,
        {"color": True, "ascii": False, "terminal_width": 120, "default_runtime_root": "/custom/runtime/root"},
    )
    tty_lines = tty.splitlines()
    assert tty_lines[0].startswith(f"{GREEN}●{RESET} {BOLD}qexp agent{RESET} v1.4.6")
    assert "running" in tty_lines[0]
    assert f"{DIM}PID 4321{RESET}" in tty_lines[0]
    assert f"{YELLOW}v1.4.6" not in tty_lines[0]
    assert f"{YELLOW}↳{RESET} CLI is {BOLD}v1.4.7{RESET}" in tty_lines[1]

    # Stopped TTY uses dim hollow circle at column 0, never yellow.
    stopped_tty = _render_agent_status(
        _base_status_payload(agent_state="stopped", pid=None, agent_version=None, version_mismatch=None),
        {"color": True, "ascii": False, "terminal_width": 120, "default_runtime_root": "/runtime"},
    )
    assert stopped_tty.splitlines()[0] == f"{DIM}○{RESET} {BOLD}qexp agent{RESET}{DIM} · {RESET}{DIM}stopped{RESET}"
    assert YELLOW not in stopped_tty.splitlines()[0]

    # Unverified TTY tints only the column-0 red dot, not the word.
    unverified_tty = _render_agent_status(
        _base_status_payload(agent_state="stopped", pid=4321, agent_version=None, version_mismatch=None),
        {"color": True, "ascii": False, "terminal_width": 120, "default_runtime_root": "/runtime"},
    )
    assert unverified_tty.splitlines()[0].startswith(f"{RED}●{RESET} {BOLD}qexp agent{RESET}{DIM} · {RESET}unverified")

    # ASCII + narrow 80-col with non-default runtime root wraps cleanly and preserves --machine-runtime-root.
    narrow_ascii = _render_agent_status(
        mismatch_payload,
        {"color": False, "ascii": True, "terminal_width": 80, "default_runtime_root": "/default/runtime"},
    )
    narrow_lines = narrow_ascii.splitlines()
    assert narrow_lines[0] == "qexp agent v1.4.6 · running · PID 4321"
    assert narrow_lines[1] == "  -> CLI is v1.4.7 -- restart to switch:"
    assert narrow_lines[2] == "    qexp --machine-runtime-root /custom/runtime/root agent restart"
    assert "●" not in narrow_ascii and "○" not in narrow_ascii and "↳" not in narrow_ascii


def test_cli_status_json_and_payload_isolation_for_stop_and_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1", agent_mode="daemon")
    _seed_verified_active_agent(runtime, agent_version="1.4.6")
    monkeypatch.setattr(local_handlers, "__version__", "1.4.7")

    # --json and --format json both emit the 3 top-level fields.
    for flag in (["--json"], ["--format", "json"]):
        assert main(["--machine-runtime-root", str(runtime.root), "agent", "status", *flag]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["cli_version"] == "1.4.7"
        assert payload["agent_version"] == "1.4.6"
        assert payload["version_mismatch"] is True

    # agent stop --json must NOT leak version fields.
    monkeypatch.setattr(local_handlers, "stop_machine_agent", lambda _rt: False)
    assert main(["--machine-runtime-root", str(runtime.root), "agent", "stop", "--json"]) == 0
    stop_payload = json.loads(capsys.readouterr().out)
    for key in ("cli_version", "agent_version", "version_mismatch"):
        assert key not in stop_payload

    # agent restart --json must NOT leak version fields.
    class _FakeProc:
        pid = os.getpid()
        previous_pid = 111

    monkeypatch.setattr(local_handlers, "restart_machine_agent", lambda _rt: _FakeProc())
    assert main(["--machine-runtime-root", str(runtime.root), "agent", "restart", "--json"]) == 0
    restart_payload = json.loads(capsys.readouterr().out)
    for key in ("cli_version", "agent_version", "version_mismatch"):
        assert key not in restart_payload
