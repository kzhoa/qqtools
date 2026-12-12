"""Integration tests for L1 v1-to-v2 local inventory migration (QQTOOLS-COMPAT-0035)."""

from __future__ import annotations

import json
import shlex
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent.bindings import ProjectBinding
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.inventory import decode_inventory
from qqtools.plugins.qexp.agent.inventory_migration import BACKUP_DIR_NAME
from qqtools.plugins.qexp.agent.lifecycle import (
    MachineAgentStartError,
    get_machine_agent_status,
    run_machine_agent_loop,
    stop_machine_agent,
)
from qqtools.plugins.qexp.agent.readiness import capture_readiness_snapshot, evaluate_readiness
from qqtools.plugins.qexp.agent.setup import (
    initialize_machine,
    initialize_project,
    register_projects,
    set_project_enablement,
)
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _cli(runtime: MachineRuntime, *args: str) -> list[str]:
    return ["--machine-runtime-root", str(runtime.root), *args]


def _run_cli(runtime: MachineRuntime, capsys, *args: str, expected_code: int = 0) -> str:
    code = main(_cli(runtime, *args))
    out = capsys.readouterr()
    assert code == expected_code, out
    return out.out


def _downgrade_inventory_to_v1(
    runtime: MachineRuntime,
    *,
    revision: int,
    entries: list[dict],
) -> bytes:
    atomic_replace(
        runtime.paths["inventory"],
        {"inventory": {"version": 1, "revision": revision, "entries": entries}},
    )
    return runtime.paths["inventory"].read_bytes()


def test_l1_restart_migrates_v1_inventory_with_no_project_selected_and_second_restart_is_noop(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "g1", agent_mode="daemon")
    p_enabled = tmp_path / "proj-enabled"
    p_disabled = tmp_path / "proj-disabled"
    p_inv_only = tmp_path / "proj-inv-only"
    initialize_project(p_enabled)
    initialize_project(p_disabled)
    register_projects(runtime, [p_enabled, p_disabled])
    set_project_enablement(runtime, p_disabled, enabled=False)

    _reg_rev, bindings = runtime.load_registry()
    by_root = {b.shared_root: b for b in bindings}
    b_enabled = by_root[(p_enabled / ".qexp").resolve()]
    b_disabled = by_root[(p_disabled / ".qexp").resolve()]

    raw_v1 = _downgrade_inventory_to_v1(
        runtime,
        revision=4,
        entries=[
            {"project_id": b_enabled.project_id, "shared_root": str(b_enabled.shared_root), "enabled": True},
            {
                "project_id": b_disabled.project_id,
                "shared_root": str(b_disabled.shared_root),
                "enabled": False,
                "name_source": "explicit",
                "name_override": "g1",
            },
            {
                "project_id": "inv-only-id",
                "shared_root": str((p_inv_only / ".qexp").resolve()),
                "enabled": False,
                "name_source": "default",
                "name_override": None,
            },
        ],
    )
    registry_before = runtime.paths["registry"].read_bytes()

    try:
        # Read-only status and doctor do not mutate v1 and emit no false READY
        status_json = json.loads(_run_cli(runtime, capsys, "status", "--json"))
        assert not status_json["roster_known"]
        assert status_json["intake"] != "ready"
        assert status_json["issues"][0]["code"] == "unsupported_version"
        assert status_json["issues"][0]["migration_eligible"] is True
        assert runtime.paths["inventory"].read_bytes() == raw_v1

        doctor_json = json.loads(_run_cli(runtime, capsys, "doctor", "--json", expected_code=1))
        assert doctor_json["status"] == "blocked"
        assert shlex.split(doctor_json["next_action"])[-2:] == ["agent", "start"]
        assert runtime.paths["inventory"].read_bytes() == raw_v1

        # L1 journey: qexp agent restart converts v1 -> v2 automatically
        started_at = time.monotonic()
        restart_out = json.loads(_run_cli(runtime, capsys, "agent", "restart", "--json"))
        elapsed = time.monotonic() - started_at
        assert elapsed < 30.0
        assert restart_out["is_running"] is True
        assert runtime.paths["registry"].read_bytes() == registry_before

        # Verify v2 file, single revision advance (4 -> 5), and private byte-exact backup
        rev, entries = decode_inventory(read_json(runtime.paths["inventory"]))
        assert rev == 5
        assert [(e.project_id, e.enabled) for e in entries] == sorted(
            [
                (b_enabled.project_id, True),
                (b_disabled.project_id, False),
                ("inv-only-id", False),
            ]
        )
        backups = list((runtime.root / BACKUP_DIR_NAME).iterdir())
        assert len(backups) == 1
        assert backups[0].read_bytes() == raw_v1
        assert stat.S_IMODE(backups[0].lstat().st_mode) & 0o777 == 0o600

        # Wait for fresh readiness on the registered enabled project (and verify disabled/inventory-only entries)
        deadline = time.monotonic() + 10.0
        payload = {}
        while time.monotonic() < deadline:
            payload = json.loads(_run_cli(runtime, capsys, "status", "--json"))
            by_pid = {p["project_id"]: p for p in payload.get("projects", [])}
            if by_pid.get(b_enabled.project_id, {}).get("intake") == "ready":
                break
            time.sleep(0.05)
        assert by_pid[b_enabled.project_id]["intake"] == "ready"
        assert by_pid[b_disabled.project_id]["intake"] == "inactive"
        assert by_pid["inv-only-id"]["intake"] == "inactive"

        # Without an unregistered inventory-only entry, status --check --json passes overall too
        _run_cli(runtime, capsys, "project", "remove", "inv-only-id")
        check_deadline = time.monotonic() + 10.0
        check_code = 1
        check_payload: dict = {}
        while time.monotonic() < check_deadline:
            check_code = main(_cli(runtime, "status", "--check", "--json"))
            check_payload = json.loads(capsys.readouterr().out)
            if check_code == 0 and check_payload["check"]["passed"] is True:
                break
            time.sleep(0.05)
        assert check_code == 0 and check_payload["check"]["passed"] is True
        assert check_payload["intake"] == "ready"

        # Second restart is a strict no-op on inventory revision and backup
        _run_cli(runtime, capsys, "agent", "restart", "--json")
        assert decode_inventory(read_json(runtime.paths["inventory"]))[0] == 6
        assert list((runtime.root / BACKUP_DIR_NAME).iterdir()) == backups
    finally:
        stop_machine_agent(runtime)


def test_cold_start_agent_start_migrates_v1_without_concurrent_inventory_change(tmp_path: Path, capsys) -> None:
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "g1", agent_mode="daemon")
    project = tmp_path / "proj"
    initialize_project(project)
    register_projects(runtime, [project])
    _, bindings = runtime.load_registry()
    binding = bindings[0]

    raw_v1 = _downgrade_inventory_to_v1(
        runtime,
        revision=2,
        entries=[
            {
                "project_id": binding.project_id,
                "shared_root": str(binding.shared_root),
                "enabled": True,
                "name_source": "explicit",
                "name_override": "g1",
            }
        ],
    )

    try:
        out = json.loads(_run_cli(runtime, capsys, "agent", "start", "--json"))
        assert out["ready"] is True
        assert out["inventory_revision"] == 3
        assert out["captured_inventory_revision"] == 3
        assert "concurrent_inventory_change" not in out["reasons"]
        assert list((runtime.root / BACKUP_DIR_NAME).iterdir())[0].read_bytes() == raw_v1
    finally:
        stop_machine_agent(runtime)


def test_cold_start_empty_v1_daemon_migrates_and_becomes_ready(tmp_path: Path, capsys) -> None:
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "g1", agent_mode="daemon")
    raw_v1 = _downgrade_inventory_to_v1(runtime, revision=1, entries=[])

    try:
        out = json.loads(_run_cli(runtime, capsys, "agent", "start", "--json"))
        assert out["ready"] is True
        assert out["inventory_revision"] == 2
        assert decode_inventory(read_json(runtime.paths["inventory"])) == (2, [])
        assert list((runtime.root / BACKUP_DIR_NAME).iterdir())[0].read_bytes() == raw_v1
    finally:
        stop_machine_agent(runtime)


def test_blocked_v1_start_and_transactions_emit_no_false_ready(tmp_path: Path, capsys) -> None:
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "g1", agent_mode="daemon")
    project = tmp_path / "proj"
    initialize_project(project)
    register_projects(runtime, [project])
    _, bindings = runtime.load_registry()
    binding = bindings[0]

    raw_v1 = _downgrade_inventory_to_v1(
        runtime,
        revision=1,
        entries=[
            {
                "project_id": binding.project_id,
                "shared_root": str(binding.shared_root),
                "enabled": True,
                "name_source": "explicit",
                "name_override": "wrong-machine",
            }
        ],
    )

    out = json.loads(_run_cli(runtime, capsys, "agent", "start", "--json", expected_code=2))
    assert out["ready"] is False
    assert out["roster_issues"][0]["migration_blocker"] == "name_conflict"
    assert not get_machine_agent_status(runtime)["is_running"]
    assert runtime.paths["inventory"].read_bytes() == raw_v1

    # Also verify capture_readiness_snapshot + registration-transaction.json blocks eligible v1
    raw_eligible = _downgrade_inventory_to_v1(
        runtime,
        revision=1,
        entries=[{"project_id": binding.project_id, "shared_root": str(binding.shared_root), "enabled": True}],
    )
    runtime.paths["registration_transaction"].write_text('{"registration_transaction": {"version": 1}}')
    snap = capture_readiness_snapshot(runtime)
    assert snap["inventory_converged"] is False
    readiness = evaluate_readiness(runtime, snap)
    assert readiness["ready"] is False
    assert runtime.paths["inventory"].read_bytes() == raw_eligible

    # Foreground run_machine_agent_loop also fails before migration on malformed registration_transaction
    with pytest.raises(RuntimeError):
        run_machine_agent_loop(runtime)
    assert runtime.paths["inventory"].read_bytes() == raw_eligible


def test_enablement_mismatch_refuses_auto_l1_and_repairs_via_guarded_doctor_fix(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "g1", agent_mode="daemon")
    project = tmp_path / "proj"
    initialize_project(project)
    register_projects(runtime, [project])
    set_project_enablement(runtime, project, enabled=False)
    _, bindings = runtime.load_registry()
    binding = bindings[0]

    # Simulate pre-upgrade crash where v1 inventory stayed enabled=True while registry committed enabled=False
    raw_v1 = _downgrade_inventory_to_v1(
        runtime,
        revision=3,
        entries=[{"project_id": binding.project_id, "shared_root": str(binding.shared_root), "enabled": True}],
    )

    # Automatic L1 start refuses without partial writes
    start_out = json.loads(_run_cli(runtime, capsys, "agent", "start", "--json", expected_code=2))
    assert start_out["ready"] is False
    assert runtime.paths["inventory"].read_bytes() == raw_v1

    # Default doctor is read-only and exposes repair_available
    doc_out = json.loads(_run_cli(runtime, capsys, "doctor", "--json", expected_code=1))
    assert doc_out["repair_available"] is True
    assert doc_out["repair"]["status"] == "not_requested"
    assert runtime.paths["inventory"].read_bytes() == raw_v1

    # Non-interactive doctor --fix refuses without changing files
    fix_non_interactive = json.loads(_run_cli(runtime, capsys, "doctor", "--fix", "--json", expected_code=1))
    assert fix_non_interactive["repair"]["status"] == "confirmation_required"
    assert runtime.paths["inventory"].read_bytes() == raw_v1

    # Stale plan race during confirmation refuses cleanly
    monkeypatch.setattr("qqtools.plugins.qexp.cli.lifecycle_doctor._is_interactive_repair", lambda _args: True)

    def mutate_during_prompt(_prompt: str, default_yes: bool = False) -> bool:
        _downgrade_inventory_to_v1(
            runtime,
            revision=4,
            entries=[{"project_id": binding.project_id, "shared_root": str(binding.shared_root), "enabled": True}],
        )
        return True

    monkeypatch.setattr("qqtools.plugins.qexp.cli.lifecycle_doctor.ask_yes_no", mutate_during_prompt)
    stale_fix = json.loads(_run_cli(runtime, capsys, "doctor", "--fix", "--json", expected_code=1))
    assert stale_fix["repair"]["status"] == "failed"
    assert decode_inventory_or_v1_revision(runtime.paths["inventory"]) == 4

    # Confirmed interactive doctor --fix converts v1 -> v2 using authoritative registry enabled=False
    monkeypatch.setattr("qqtools.plugins.qexp.cli.lifecycle_doctor._is_interactive_repair", lambda _args: True)
    monkeypatch.setattr("qqtools.plugins.qexp.cli.lifecycle_doctor.ask_yes_no", lambda *a, **kw: True)
    applied_fix = json.loads(_run_cli(runtime, capsys, "doctor", "--fix", "--json", expected_code=0))
    assert applied_fix["repair"]["status"] == "applied"
    assert applied_fix["repair"]["inventory_converted"] is True
    assert applied_fix["repair"]["intake_verified"] is False
    assert applied_fix["agent"] == "stopped"
    rev, entries = decode_inventory(read_json(runtime.paths["inventory"]))
    assert rev == 5
    assert len(entries) == 1 and entries[0].enabled is False


def decode_inventory_or_v1_revision(path: Path) -> int:
    return read_json(path)["inventory"]["revision"]


def test_running_training_continues_uninterrupted_across_l1_v1_migration_restart(tmp_path: Path, capsys) -> None:
    from qqtools.plugins.qexp.runtime.resources.cpu_lane import set_cpu_lane_capacity

    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "g1", agent_mode="daemon")
    set_cpu_lane_capacity(runtime.root, capacity=2)
    project = tmp_path / "proj"
    initialize_project(project)
    register_projects(runtime, [project])
    _, bindings = runtime.load_registry()
    binding = bindings[0]

    marker = tmp_path / "training-started.txt"
    finish_gate = tmp_path / "allow-finish.txt"
    try:
        # Start agent, submit a real workload that stays alive across agent restart
        _run_cli(runtime, capsys, "agent", "start", "--json")
        script = (
            f"from pathlib import Path; import time; "
            f"Path({str(marker)!r}).write_text('running'); "
            f"deadline = time.monotonic() + 20.0; "
            f"[time.sleep(0.05) for _ in iter(lambda: not Path({str(finish_gate)!r}).exists() and time.monotonic() < deadline, False)]"
        )
        submit = json.loads(
            _run_cli(
                runtime,
                capsys,
                "run",
                "-p",
                str(project),
                "--gpus",
                "0",
                "--cpus",
                "1",
                "--no-activate",
                "--json",
                "--",
                sys.executable,
                "-c",
                script,
            )
        )
        task_id = submit["task_ids"][0]

        deadline = time.monotonic() + 10.0
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert marker.exists()

        # Simulate v1 inventory surviving upgrade on disk while workload is actively running
        _downgrade_inventory_to_v1(
            runtime,
            revision=1,
            entries=[{"project_id": binding.project_id, "shared_root": str(binding.shared_root), "enabled": True}],
        )

        # Restart agent (L1 upgrade step): migrates v1->v2 while training process remains alive
        restart_out = json.loads(_run_cli(runtime, capsys, "agent", "restart", "--json"))
        assert restart_out["is_running"] is True
        assert decode_inventory(read_json(runtime.paths["inventory"]))[0] == 2

        # Confirm the training process is still alive (not terminated or drained!)
        task_before = json.loads(_run_cli(runtime, capsys, "show", task_id, "-p", str(project), "--json"))
        assert task_before["task"]["state"]["projection"] == "running"

        # Allow training to complete and verify restarted agent publishes terminal result
        finish_gate.write_text("done", encoding="utf-8")
        deadline = time.monotonic() + 15.0
        terminal_state = None
        while time.monotonic() < deadline:
            task_after = json.loads(_run_cli(runtime, capsys, "show", task_id, "-p", str(project), "--json"))
            terminal_state = task_after["task"]["state"]["projection"]
            if terminal_state == "succeeded":
                break
            time.sleep(0.1)
        assert terminal_state == "succeeded"
    finally:
        finish_gate.write_text("done", encoding="utf-8")
        stop_machine_agent(runtime)
