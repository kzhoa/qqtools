"""The overview's generated upgrade action works with a nondefault runtime."""

import json
import shlex

import pytest

from qqtools.plugins.qexp import init_shared_root, layout
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_admin import register_project
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.agent.upgrade_discovery import discover_registered_upgrades
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.commands.status import project_status
from qqtools.plugins.qexp.runtime.paths import shared_paths
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.upgrade import UpgradeCoordinator

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def test_generated_upgrade_inspection_command_targets_registered_project(tmp_path, capsys):
    runtime = MachineRuntime(tmp_path / "nondefault machine's root")
    initialize_machine(runtime, "gpu-1", agent_mode="daemon")
    cfg = init_shared_root(tmp_path / "selected project" / ".qexp", "gpu-1", runtime_root=tmp_path / "partition")
    binding = register_project(runtime, cfg.shared_root, "gpu-1").binding
    journal = {
        "upgrade": {
            "version": 1,
            "project_id": binding.project_id,
            "shared_root": str(cfg.shared_root),
            "pause": {},
            "revision": 1,
            "updated_at": "2026-11-24T00:00:00Z",
            "migrations": {
                "task-dependencies-v2": {
                    "name": "task-dependencies-v2",
                    "state": "repair_required",
                    "phase": "backfill",
                    "admission_blocked": False,
                    "error": "diagnostic fixture requiring repair",
                }
            },
        }
    }
    atomic_replace(shared_paths(cfg.shared_root)["upgrade_journal"], journal)
    result = project_status(cfg, selection_source="explicit", machine_runtime=runtime)
    command = shlex.split(result["next_actions"][0])
    assert command[:3] == ["qexp", "--machine-runtime-root", str(runtime.root)]
    assert command[-2:] == ["--project", binding.project_id]
    assert main([*command[1:], "--format", "json"]) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert binding.project_id in json.dumps(inspected)
    assert inspected["root_state"] == "ready"
    assert "repair_required" in json.dumps(inspected)
    assert any("task-dependencies-v2" in reason and "unsupported" in reason for reason in inspected["blockers"])


@pytest.mark.parametrize("damage", ["capability", "schema_version", "group_activation"])
def test_upgrade_status_reports_root_admission_failures(tmp_path, capsys, damage):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "partition")
    binding = register_project(runtime, cfg.shared_root, "gpu-1").binding
    paths = shared_paths(cfg.shared_root)
    if damage == "capability":
        path = paths["schema"] / "version.json"
        value = read_json(path)
        value["schema"]["required_capabilities"].append("unknown-extension")
        atomic_replace(path, value)
    elif damage == "schema_version":
        atomic_replace(paths["schema"] / "version.json", {"schema": {"version": 6}})
    else:
        (cfg.shared_root / "operations/group-service-v1/layout.json").unlink()
    direct = UpgradeCoordinator(cfg).status()
    assert direct["root_state"] == "unverified"
    assert direct["state"] == "repair_required"
    assert direct["pending"] and direct["admission_blocked"]
    with pytest.raises(RuntimeError):
        binding.root_config()
    discovered = discover_registered_upgrades(runtime, force=True)["projects"][0]
    assert discovered["state"] == "repair_required"
    assert discovered["pending"] and discovered["admission_blocked"]
    assert (
        main(
            [
                "--machine-runtime-root",
                str(runtime.root),
                "admin",
                "upgrade",
                "status",
                "--project",
                binding.project_id,
                "--format",
                "json",
            ]
        )
        == 0
    )
    status = json.loads(capsys.readouterr().out)
    assert status["state"] == "repair_required"
    assert status["pending"] and status["admission_blocked"]
    assert status["blockers"]


@pytest.mark.parametrize("record", ["schema", "group_layout"])
def test_upgrade_status_preserves_transient_io_failure(tmp_path, monkeypatch, record):
    from qqtools.plugins.qexp.runtime import project_format
    from qqtools.plugins.qexp.runtime.group_discovery import locator

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "partition")
    register_project(runtime, cfg.shared_root, "gpu-1")
    if record == "schema":
        record_path = shared_paths(cfg.shared_root)["schema"] / "version.json"
        module, reader = project_format, "read_json_limited"
    else:
        record_path = locator.group_service_root(cfg.shared_root) / "layout.json"
        module, reader = locator, "_read_json"
    read = getattr(module, reader)

    def fail_read(path, **kwargs):
        if path == record_path:
            raise OSError("transient storage failure")
        return read(path, **kwargs)

    monkeypatch.setattr(module, reader, fail_read)
    direct = UpgradeCoordinator(cfg).status()
    assert direct["state"] == "inaccessible"
    assert direct["pending"] and not direct["admission_blocked"]
    assert any("transient storage failure" in blocker for blocker in direct["blockers"])

    discovered = discover_registered_upgrades(runtime, force=True)["projects"][0]
    assert discovered["state"] == "inaccessible"
    assert discovered["pending"] and not discovered["admission_blocked"]
    assert any("transient storage failure" in blocker for blocker in discovered["blockers"])


def test_project_status_distinguishes_unavailable_attempt_log_from_upgrade_work(tmp_path, capsys):
    from qqtools.plugins.qexp.runtime.attempt_logs import new_generation

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg = init_shared_root(tmp_path / "project/.qexp", "gpu-1", runtime_root=tmp_path / "partition")
    binding = register_project(runtime, cfg.shared_root, "gpu-1").binding
    generation = cfg.shared_root / "schema/attempt-log-generation.json"
    value = new_generation()
    value["attempt_log_generation"]["previously_verified_generation"] = read_json(generation)["attempt_log_generation"][
        "generation"
    ]
    atomic_replace(generation, value)
    assert (
        main(
            [
                "--machine-runtime-root",
                str(runtime.root),
                "admin",
                "upgrade",
                "status",
                "--project",
                binding.project_id,
                "--format",
                "json",
            ]
        )
        == 0
    )
    status = json.loads(capsys.readouterr().out)
    assert status["attempt_logs"]["reason"] == "current_attempt_log_unavailable"
    assert status["state"] == "idle" and status["pending"] is False
