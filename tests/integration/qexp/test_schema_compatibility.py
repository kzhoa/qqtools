from pathlib import Path

import pytest

from qqtools.plugins.qexp import submit
from qqtools.plugins.qexp.agent.setup import initialize_project
from qqtools.plugins.qexp.layout import load_machine_record, load_root_config, validate_root_contract
from qqtools.plugins.qexp.machine_config import init_shared_root
from qqtools.plugins.qexp.runtime.paths import shared_paths
from qqtools.plugins.qexp.runtime.store import atomic_replace, create_if_absent, read_json

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def test_old_schema_fails_before_mutation(tmp_path: Path):
    root = tmp_path / ".qexp"
    root.mkdir()
    (root / "schema").mkdir()
    atomic_replace(root / "schema" / "version.json", {"schema": {"version": "4.1"}})
    cfg = load_root_config(root, "g1", tmp_path / "rt")
    with pytest.raises(RuntimeError, match="Unsupported qexp schema"):
        validate_root_contract(cfg)
    assert not (root / "tasks").exists()


def test_init_rejects_old_schema_before_lock_mutation(tmp_path: Path):
    root = tmp_path / ".qexp"
    root.mkdir()
    (root / "schema").mkdir()
    atomic_replace(root / "schema" / "version.json", {"schema": {"version": "4.1"}})

    with pytest.raises(RuntimeError, match="Unsupported qexp schema"):
        init_shared_root(root, "g1", runtime_root=tmp_path / "rt")

    assert not (root / "locks").exists()


def test_init_writes_current_schema_layout(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    paths = shared_paths(cfg.shared_root)
    assert (cfg.shared_root / "groups-v2").is_dir()
    assert paths["submissions"].is_dir()
    assert (paths["schema"] / "version.json").read_text()
    assert "hostname" not in load_machine_record(cfg)["machine"]


def test_schema5_requires_released_bridge_before_creating_locks(tmp_path: Path):
    root = tmp_path / ".qexp"
    schema = root / "schema" / "version.json"
    atomic_replace(schema, {"schema": {"version": 5}})
    before = schema.read_bytes()

    with pytest.raises(RuntimeError, match=r"1\.3\.35"):
        init_shared_root(root, "g1", runtime_root=tmp_path / "rt")

    assert schema.read_bytes() == before
    assert not (root / "locks").exists()


def test_interrupted_group_activation_blocks_current_root_before_reinit(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    journal = cfg.shared_root / "schema" / "group-ready-members-upgrade.json"
    atomic_replace(journal, {"group_ready_members_upgrade": {"phase": "awaiting_attestations"}})
    before = journal.read_bytes()

    with pytest.raises(RuntimeError, match=r"1\.3\.35"):
        init_shared_root(cfg.shared_root, cfg.machine_name, runtime_root=cfg.runtime_root)

    assert journal.read_bytes() == before


@pytest.mark.parametrize("after_schema", [False, True])
def test_interrupted_project_init_resumes_only_its_own_empty_root(tmp_path, monkeypatch, after_schema):
    from qqtools.plugins.qexp import layout
    from qqtools.plugins.qexp.runtime.upgrade import production

    root = tmp_path / ".qexp"
    owner, name = (
        (production, "initialize_upgrade_journal_manifest") if after_schema else (layout, "ensure_shared_layout")
    )
    original = getattr(owner, name)

    def interrupt(*args):
        if not after_schema:
            original(*args)
        raise OSError("interrupted Project initialization")

    with monkeypatch.context() as fault:
        fault.setattr(owner, name, interrupt)
        with pytest.raises(OSError, match="interrupted Project initialization"):
            initialize_project(root)
    cfg = load_root_config(root, "observer")
    with pytest.raises(RuntimeError, match="initialization is incomplete"):
        validate_root_contract(cfg)
    assert initialize_project(root)["created"]
    validate_root_contract(cfg)
    assert not list((root / "machines").iterdir())
    assert initialize_project(root)["action"] == "project_already_initialized"


def test_attempts_project_directory_accepts_ordinary_json(tmp_path):
    project = tmp_path / "attempts"
    assert initialize_project(project)["created"]
    record = project / ".qexp" / "1.json"
    create_if_absent(record, {"attempt": 1})
    atomic_replace(record, {"attempt": 2})
    assert read_json(record) == {"attempt": 2}
    with pytest.raises(ValueError, match="numbered Attempt record"):
        create_if_absent(project / ".qexp" / "attempts" / "task" / "1.json", {"value": 1})


def test_submission_rejects_group_cutover_without_schema_capability(tmp_path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    paths = shared_paths(cfg.shared_root)
    path = paths["schema"] / "version.json"
    schema = read_json(path)
    schema["schema"]["required_capabilities"].remove("group-authority-v2")
    atomic_replace(path, schema)
    with pytest.raises(RuntimeError, match="Group authority"):
        submit(cfg, ["true"])
    assert not any(paths["submissions"].iterdir())
    assert not any(paths["tasks"].iterdir())
