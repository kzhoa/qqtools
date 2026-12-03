import json
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.layout import validate_root_contract
from qqtools.plugins.qexp.machine_config import init_shared_root
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.schema6_upgrade import attest_schema6_upgrade, resume_schema6_upgrade, start_schema6_upgrade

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

    with pytest.raises(RuntimeError, match="requires cpu-lane-v1"):
        validate_root_contract(cfg)


def test_schema6_interruption_requires_fresh_bound_attestations(tmp_path: Path) -> None:
    cfg = _legacy_root(tmp_path)
    session = start_schema6_upgrade(cfg, machine_runtime_root=cfg.runtime_root)
    attest_schema6_upgrade(
        cfg,
        activation_id=session["activation_id"],
        machine_name="gpu-1",
        machine_runtime_root=cfg.runtime_root,
    )
    journal_path = cfg.shared_root / "schema" / "schema6-upgrade.json"
    journal = read_json(journal_path)
    journal["schema6_upgrade"]["phase"] = "normalizing"
    atomic_replace(journal_path, journal)

    with pytest.raises(RuntimeError, match="collect fresh"):
        resume_schema6_upgrade(cfg, activation_id=session["activation_id"], machine_runtime_root=cfg.runtime_root)

    recovered = read_json(journal_path)["schema6_upgrade"]
    assert recovered["phase"] == "awaiting_attestations"
    assert recovered["attestations"] == {}


@pytest.mark.parametrize("capabilities", [["cpu-lane-v1"], ["task-dependencies-v1"]])
def test_schema6_rejects_partial_capability_activation(tmp_path: Path, capabilities: list[str]) -> None:
    cfg = _legacy_root(tmp_path)

    with pytest.raises(ValueError, match="requires cpu-lane-v1 and task-dependencies-v1 together"):
        start_schema6_upgrade(cfg, capabilities=capabilities, machine_runtime_root=cfg.runtime_root)


def test_schema6_cli_requires_attestation_and_resumes_original_activation(tmp_path, capsys, monkeypatch):
    cfg = _legacy_root(tmp_path)
    args = ["--project", str(cfg.shared_root), "--machine-runtime-root", str(cfg.runtime_root)]

    def invoke(action, *extra, success=True):
        code = main([*args, "admin", "migrate", "schema6", action, *extra, "--format", "json"])
        captured = capsys.readouterr()
        if success:
            assert code == 0, captured
        else:
            assert code != 0, captured
        return json.loads(captured.out)

    def refuse_recovery(*args):
        pytest.fail("read-only check attempted registry retirement recovery")

    with monkeypatch.context() as patch:
        patch.setattr(MachineRuntime, "load_registry_snapshot", refuse_recovery)
        assert invoke("check")["blockers"] == []
    assert invoke("status")["phase"] == "legacy"
    session = invoke("start")
    assert session["participants"] == ["gpu-1"]
    activation = ["--activation-id", session["activation_id"]]
    assert "missing attestations" in str(invoke("resume", *activation, success=False))
    assert invoke("status") == session
    invoke("attest", *activation, "--machine", "gpu-1", "--confirm-clients-stopped")
    assert invoke("start")["attestations"].keys() == {"gpu-1"}
    completed = invoke("resume", *activation)
    assert completed["phase"] == "completed"
    assert invoke("resume", *activation) == completed
    validate_root_contract(cfg)


# QQTOOLS-COMPAT-0027: historical bridge CLI.
def test_drained_schema5_owner_can_import_then_attest_before_agent_start(tmp_path, capsys, monkeypatch):
    shared = tmp_path / "project" / ".qexp"
    cfg = init_shared_root(shared, "gpu-1", runtime_root=tmp_path / "old-runtime")
    schema_path = shared / "schema/version.json"
    schema = read_json(schema_path)
    schema["schema"] = {"version": 5, "minimum_reader_version": 5, "name": "qexp-runtime"}
    atomic_replace(schema_path, schema)
    machine_path = shared / "machines/gpu-1/machine.json"
    machine = read_json(machine_path)
    del machine["machine"]["agent_runtime"]
    atomic_replace(machine_path, machine)
    runtime = MachineRuntime(tmp_path / "new-runtime")
    args = [
        "--machine-runtime-root",
        str(runtime.root),
        "--project",
        str(shared),
        "--runtime-root",
        str(cfg.runtime_root),
    ]

    def invoke(*command):
        code = main([*args, "admin", "migrate", *command, "--format=json"])
        captured = capsys.readouterr()
        assert code == 0, captured
        return json.loads(captured.out)

    assert invoke("schema", "--to-schema", "6", "--machine", "gpu-1")["phase"] == "committed"
    with pytest.raises(RuntimeError, match="requires cpu-lane-v1"):
        runtime.ensure_binding(shared, "gpu-1")
    for machine, local_root in (("typo", cfg.runtime_root), ("gpu-1", tmp_path / "other-runtime")):
        code = main(
            [
                *args[:-2],
                "admin",
                "migrate",
                "agent",
                "--machine",
                machine,
                "--runtime-root",
                str(local_root),
                "--format=json",
            ]
        )
        assert code != 0
        assert "does not match" in capsys.readouterr().out
        assert not runtime.load_registry_uncached()[1]
    import qqtools.plugins.qexp.agent.project_admin as project_admin

    save_state = project_admin._save_migration_state

    def interrupt_after_binding(*args, state, **kwargs):
        if state == "prepared":
            raise OSError("interrupted after publishing the binding")
        return save_state(*args, state=state, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(project_admin, "_save_migration_state", interrupt_after_binding)
        assert main([*args, "admin", "migrate", "agent", "--machine", "gpu-1", "--format=json"]) == 1
        assert "interrupted after publishing" in capsys.readouterr().out
    imported = invoke("agent", "--machine", "gpu-1")
    assert imported["migration_state"] == "active"
    assert imported["outcome"] == "waiting"
    assert invoke("schema6", "check")["blockers"] == []
    activation = ["--activation-id", invoke("schema6", "start")["activation_id"]]
    invoke("schema6", "attest", *activation, "--machine", "gpu-1", "--confirm-clients-stopped")
    assert invoke("schema6", "resume", *activation)["phase"] == "completed"
    assert main([*args, "admin", "check", "--format=json"]) == 0
    check = json.loads(capsys.readouterr().out)
    assert check["group_ready_members"]["verification"]["state"] == "legacy"


def test_schema6_attestation_requires_current_registration_generation(tmp_path):
    cfg = _legacy_root(tmp_path)
    session = start_schema6_upgrade(cfg, machine_runtime_root=cfg.runtime_root)
    kwargs = {"activation_id": session["activation_id"], "machine_runtime_root": cfg.runtime_root}
    attest_schema6_upgrade(cfg, machine_name=cfg.machine_name, **kwargs)
    path = cfg.shared_root / "machines" / cfg.machine_name / "registration.json"
    record = read_json(path)
    record["registration"]["generation"] = "replaced-generation"
    atomic_replace(path, record)
    with pytest.raises(ValueError, match="no longer owns"):
        attest_schema6_upgrade(cfg, machine_name=cfg.machine_name, **kwargs)
    with pytest.raises(ValueError, match="no longer owns"):
        resume_schema6_upgrade(cfg, **kwargs)


def test_completed_members_session_requires_live_projection_and_fresh_attestation_after_drift(tmp_path):
    from qqtools.plugins.qexp.group_ready_members_upgrade import migrate_group_ready_members
    from qqtools.plugins.qexp.runtime.ready.group_members import group_ready_members_state_path

    cfg = init_shared_root(tmp_path / "project/.qexp", "gpu1", runtime_root=tmp_path / "runtime")
    runtime = MachineRuntime(tmp_path / "machine")
    runtime.add_binding(cfg.shared_root, cfg.machine_name)
    path = cfg.shared_root / "schema/group-ready-members-upgrade.json"
    journal = {"phase": "completed", "activation_id": "historical-id", "participants": ["gpu1"], "attestations": {}}
    atomic_replace(path, {"group_ready_members_upgrade": journal})

    def run(action):
        return migrate_group_ready_members(
            cfg, action, activation_id="historical-id", machine_name="gpu1", machine_runtime_root=runtime.root
        )

    assert run("status")["phase"] == "completed"
    group_ready_members_state_path(cfg).unlink()
    assert run("check")["phase"] == "building"
    with pytest.raises(RuntimeError, match="missing attestations"):
        run("resume")
    run("attest")
    for _ in range(32):
        result = run("resume")
        if result["phase"] == "completed":
            break
    assert result["projection"]["state"] == "active" and result["activation_id"] == "historical-id"


def test_member_activation_waits_for_interrupted_cpu_session_even_when_capabilities_are_present(tmp_path):
    from qqtools.plugins.qexp.group_ready_members_upgrade import migrate_group_ready_members

    cfg = _legacy_root(tmp_path)
    session = start_schema6_upgrade(cfg, machine_runtime_root=cfg.runtime_root)
    schema_path = cfg.shared_root / "schema/version.json"
    schema = read_json(schema_path)
    schema["schema"]["required_capabilities"] = session["capabilities"]
    atomic_replace(schema_path, schema)
    session["phase"] = "normalizing"
    atomic_replace(cfg.shared_root / "schema/schema6-upgrade.json", {"schema6_upgrade": session})
    with pytest.raises(RuntimeError, match="complete the schema6"):
        migrate_group_ready_members(
            cfg, "start", machine_runtime_root=cfg.runtime_root, activation_id=None, machine_name=None
        )
