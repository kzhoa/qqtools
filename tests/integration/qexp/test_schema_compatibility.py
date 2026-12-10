from pathlib import Path

import pytest

from qqtools.plugins.qexp import submit
from qqtools.plugins.qexp.agent.setup import initialize_project
from qqtools.plugins.qexp.layout import load_machine_record, load_root_config, validate_root_contract
from qqtools.plugins.qexp.machine_config import init_shared_root
from qqtools.plugins.qexp.models import RECORD_SCHEMA_VERSION, SCHEMA_VERSION
from qqtools.plugins.qexp.runtime.paths import shared_paths
from qqtools.plugins.qexp.runtime.store import atomic_replace, create_if_absent, read_json

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def test_old_schema_fails_before_mutation(tmp_path: Path):
    root = tmp_path / ".qexp"
    root.mkdir()
    (root / "schema").mkdir()
    atomic_replace(root / "schema" / "version.json", {"schema": {"version": "4.1"}})
    with pytest.raises(RuntimeError, match="expected schema 7"):
        load_root_config(root, "g1", tmp_path / "rt", require_initialized=True)
    assert not (root / "tasks").exists()


def test_init_writes_current_schema_layout(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    paths = shared_paths(cfg.shared_root)
    assert (cfg.shared_root / "groups-v2").is_dir()
    assert paths["submissions"].is_dir()
    assert read_json(paths["schema"] / "version.json")["schema"]["version"] == 7
    task = submit(cfg, ["true"])
    assert task.meta["schema_version"] == SCHEMA_VERSION == RECORD_SCHEMA_VERSION == 6
    assert "hostname" not in load_machine_record(cfg)["machine"]


@pytest.mark.parametrize(("version", "message"), [("4.1", "Unsupported qexp schema"), (5, r"1\.3\.35")])
def test_init_rejects_unsupported_schema_before_writing(tmp_path: Path, version, message):
    root = tmp_path / ".qexp"
    schema = root / "schema" / "version.json"
    atomic_replace(schema, {"schema": {"version": version}})
    before = schema.read_bytes()

    with pytest.raises(RuntimeError, match=message):
        init_shared_root(root, "g1", runtime_root=tmp_path / "rt")

    assert schema.read_bytes() == before
    assert not (root / "locks").exists()


@pytest.mark.parametrize("version", [5, 6, 8])
def test_project_open_rejects_wrong_version_without_writes(tmp_path, version):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    path = cfg.shared_root / "schema/version.json"
    schema = read_json(path)
    schema["schema"]["version"] = version
    atomic_replace(path, schema)

    def snapshot():
        return {p: p.read_bytes() for p in cfg.shared_root.rglob("*") if p.is_file()}

    before = snapshot()
    with pytest.raises(RuntimeError, match="expected schema 7"):
        validate_root_contract(cfg)
    assert snapshot() == before


@pytest.mark.parametrize("after_schema", [False, True])
def test_interrupted_project_init_resumes_only_its_own_empty_root(tmp_path, monkeypatch, after_schema):
    from qqtools.plugins.qexp import layout
    from qqtools.plugins.qexp.runtime.ready import group_members

    root = tmp_path / ".qexp"
    owner, name = (
        (group_members, "initialize_group_ready_members") if after_schema else (layout, "ensure_shared_layout")
    )
    original = getattr(owner, name)

    def interrupt(*args, **kwargs):
        if not after_schema:
            original(*args)
        raise OSError("interrupted Project initialization")

    with monkeypatch.context() as fault:
        fault.setattr(owner, name, interrupt)
        with pytest.raises(OSError, match="interrupted Project initialization"):
            initialize_project(root)
    cfg = load_root_config(root, "observer")
    with pytest.raises(RuntimeError, match="initialization is incomplete|expected schema 7"):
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


def test_submission_rejects_future_required_capability(tmp_path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    paths = shared_paths(cfg.shared_root)
    path = paths["schema"] / "version.json"
    schema = read_json(path)
    schema["schema"]["required_capabilities"].append("future-extension")
    atomic_replace(path, schema)
    with pytest.raises(RuntimeError, match="expected schema 7"):
        submit(cfg, ["true"])
    assert not any(paths["submissions"].iterdir())
    assert not any(paths["tasks"].iterdir())


@pytest.mark.parametrize("version", [5, 6, 8])
def test_project_commands_leave_unsupported_root_untouched(tmp_path, capsys, version):
    from qqtools.plugins.qexp.agent.context import MachineRuntime
    from qqtools.plugins.qexp.agent.setup import initialize_machine, register_projects
    from qqtools.plugins.qexp.cli.entrypoint import main

    root = tmp_path / "project"
    initialize_project(root)
    runtime = MachineRuntime(tmp_path / "runtime")
    initialize_machine(runtime, "owner")
    register_projects(runtime, [root])
    shared = root / ".qexp"
    schema = shared / "schema/version.json"
    doc = read_json(schema)
    doc["schema"]["version"] = version
    atomic_replace(schema, doc)

    def contents():
        return {p: p.read_bytes() for p in shared.rglob("*") if p.is_file()}

    before = contents()
    base = ["--machine-runtime-root", str(runtime.root)]
    for args in (
        ["--project", str(root), "run", "--no-activate", "--", "true"],
        ["--project", str(root), "project", "status"],
        ["--project", str(root), "ps"],
        ["project", "register", str(root)],
    ):
        assert main([*base, *args]) != 0
        result = capsys.readouterr()
        assert "expected schema 7" in result.out + result.err
        assert contents() == before
