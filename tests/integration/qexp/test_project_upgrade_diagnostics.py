"""The overview's generated upgrade action works with a nondefault runtime."""

import json
import shlex

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_admin import register_project
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.commands.status import project_status
from qqtools.plugins.qexp.runtime.paths import shared_paths
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.upgrade import UpgradeCoordinator
from qqtools.plugins.qexp.runtime.upgrade import production as upgrade_production
from qqtools.plugins.qexp.runtime.upgrade.machine import discover_registered_upgrades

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
    assert "repair_required" in json.dumps(inspected)
    assert any("task-dependencies-v2" in reason and "1.3.35" in reason for reason in inspected["blockers"])


@pytest.mark.parametrize("damage", ["capability", "manifest", "group_activation"])
def test_upgrade_status_reports_root_admission_failures(tmp_path, capsys, damage):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "partition")
    binding = register_project(runtime, cfg.shared_root, "gpu-1").binding
    paths = shared_paths(cfg.shared_root)
    if damage == "capability":
        path = paths["schema"] / "version.json"
        value = read_json(path)
        value["schema"]["required_capabilities"].remove("task-dependencies-v2")
        atomic_replace(path, value)
    elif damage == "manifest":
        (paths["upgrade"] / "protocol-manifest.json").unlink()
    else:
        (paths["schema"] / "group-service.json").unlink()
    direct = UpgradeCoordinator(cfg).status()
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


def test_upgrade_status_preserves_transient_manifest_io_failure(tmp_path, monkeypatch):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "partition")
    register_project(runtime, cfg.shared_root, "gpu-1")
    manifest_path = shared_paths(cfg.shared_root)["upgrade"] / "protocol-manifest.json"
    read = upgrade_production.read_json

    def fail_manifest_read(path):
        if path == manifest_path:
            raise OSError("transient manifest storage failure")
        return read(path)

    monkeypatch.setattr(upgrade_production, "read_json", fail_manifest_read)
    direct = UpgradeCoordinator(cfg).status()
    assert direct["state"] == "inaccessible"
    assert direct["pending"] and not direct["admission_blocked"]
    assert any("transient manifest storage failure" in blocker for blocker in direct["blockers"])

    discovered = discover_registered_upgrades(runtime, force=True)["projects"][0]
    assert discovered["state"] == "inaccessible"
    assert discovered["pending"] and not discovered["admission_blocked"]
    assert any("transient manifest storage failure" in blocker for blocker in discovered["blockers"])
