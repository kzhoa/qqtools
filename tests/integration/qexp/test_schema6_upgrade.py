from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.layout import validate_root_contract
from qqtools.plugins.qexp.machine_config import init_shared_root
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json

pytestmark = pytest.mark.integration


def _legacy_root(tmp_path: Path):
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    MachineRuntime(cfg.runtime_root).add_binding(cfg.shared_root, cfg.machine_name)
    path = cfg.shared_root / "schema" / "version.json"
    schema = read_json(path)
    del schema["schema"]["required_capabilities"]
    atomic_replace(path, schema)
    return cfg


def test_normal_access_rejects_a_legacy_cpu_lane_root(tmp_path: Path) -> None:
    cfg = _legacy_root(tmp_path)

    schema = cfg.shared_root / "schema/version.json"
    before = schema.read_bytes()
    with pytest.raises(RuntimeError, match="1[.]3[.]35"):
        validate_root_contract(cfg)
    assert schema.read_bytes() == before


@pytest.mark.parametrize("capability", ["task-dependencies-v1", "group-ready-members-v1"])
def test_registration_rejects_unactivated_project_without_a_journal(tmp_path, capability):
    cfg = init_shared_root(tmp_path / "project/.qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    schema = cfg.shared_root / "schema/version.json"
    version = read_json(schema)
    version["schema"]["required_capabilities"].remove(capability)
    atomic_replace(schema, version)
    before = {path: path.read_bytes() for path in cfg.shared_root.rglob("*") if path.is_file()}
    with pytest.raises(RuntimeError, match="1[.]3[.]35"):
        MachineRuntime(tmp_path / "other-runtime").add_binding(cfg.shared_root, "peer")
    assert {path: path.read_bytes() for path in cfg.shared_root.rglob("*") if path.is_file()} == before
