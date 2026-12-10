import json

import pytest

from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.recovery_admission import inspect_recovery_admission
from qqtools.plugins.qexp.agent.registration import MachineRegistration
from qqtools.plugins.qexp.agent.setup import initialize_machine, initialize_project, register_projects
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.commands.task import submit
from qqtools.plugins.qexp.runtime.paths import attempt_path, machine_registration_path, shared_log_path, task_path
from qqtools.plugins.qexp.runtime.project_readiness import publish_project_readiness
from qqtools.plugins.qexp.runtime.records import utc_now
from qqtools.plugins.qexp.runtime.registration_authority import RegistrationIdentity
from qqtools.plugins.qexp.runtime.registration_protocol import reservation_path
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.scheduling.offline_authority import fail_attempt
from tests.helpers.qexp.scheduling import claim_task

pytestmark = pytest.mark.integration


@pytest.fixture
def peers(tmp_path):
    root = tmp_path / "project"
    initialize_project(root)
    local, peer = (MachineRuntime(tmp_path / name) for name in ("local", "peer"))
    for runtime in (local, peer):
        initialize_machine(runtime, runtime.root.name)
        register_projects(runtime, [root])
    binding = peer.resolve_project_binding(root / ".qexp")
    cli = [
        "--machine-runtime-root",
        str(local.root),
        "admin",
        "machine",
        "retire",
        str(root),
        "--machine",
        "peer",
        "--json",
    ]
    return cli, peer, binding


def expire(binding):
    path = machine_registration_path(binding.shared_root, binding.machine_name)
    envelope = read_json(path)
    envelope["registration"]["eligibility_expires_at"] = "2000-01-01T00:00:00Z"
    atomic_replace(path, envelope)
    return path


@pytest.mark.parametrize("journal", ["none", "committed", "uncommitted", "bridge_snapshot"])
def test_preview_apply_reconnect(peers, capsys, tmp_path, journal):
    cli, peer, binding = peers
    assert main([*cli, "--plan"]) != 0
    capsys.readouterr()
    cfg = binding.root_config()
    task = submit(cfg, ["true"], working_dir=tmp_path)
    attempt = claim_task(cfg, task.task_id, [0], reservation_runtime_root=peer.root)
    assert fail_attempt(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token, "test_failure")
    log = shared_log_path(cfg.shared_root, task.task_id, attempt.attempt_id)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("peer historical output")
    history = {
        file: file.read_bytes()
        for file in (log, attempt_path(cfg.shared_root, task.task_id, 1), task_path(cfg.shared_root, task.task_id))
    }
    path = expire(binding)
    if journal != "none":
        revision, bindings = peer.load_registry()
        snapshot = read_json(path)
        if journal == "bridge_snapshot":
            saved = snapshot["registration"]
            prepared = saved.pop("recovery_prepared")
            saved.update(
                version=3,
                protocol_version=3,
                registration_protocol="qexp-registration-replacement-v1+standard-logs",
                recovery_protocol="qexp-local-responsibility-v1" if prepared else None,
            )
        peer.registration._save_registration_transaction(
            revision=revision - 1 if journal == "committed" else revision,
            bindings=[] if journal == "committed" else bindings,
            registrations=[(cfg, None if journal == "committed" else snapshot)],
            machine_records=[(cfg, None)],
        )
    assert main([*cli, "--plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["generation"] == binding.registration_generation
    assert main([*cli, "--apply", plan["plan_id"]]) == 0
    retired = read_json(path)["registration"]
    assert retired["state"] == "retired" and retired["retired_generation"] == binding.registration_generation
    assert not peer.refresh_binding_eligibility(binding)
    assert all(file.read_bytes() == content for file, content in history.items())
    assert not peer.reactivate_binding(binding)
    identity = RegistrationIdentity(
        binding.project_id, binding.registration_generation, peer.instance_id, str(peer.root)
    )
    assert (
        publish_project_readiness(
            cfg, identity, status="unknown", reason="local_check", before_write=lambda: None, confirmed_at=utc_now()
        )
        is None
    )
    admission = inspect_recovery_admission(peer, binding)
    assert admission["state"] == "retired" and admission["blockers"] == []
    register_projects(peer, [binding.shared_root])
    fresh = peer.resolve_project_binding(binding.shared_root)
    assert fresh.registration_generation != binding.registration_generation
    assert peer.refresh_binding_eligibility(fresh)
    assert not peer.refresh_binding_eligibility(binding)


def test_reservation_and_generation_invalidate_plan(peers, capsys):
    cli, _, binding = peers
    path = expire(binding)
    assert main([*cli, "--plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    claim = reservation_path(binding.root_config())
    fields = dict(
        version=1,
        transaction_id="other",
        project_id=binding.project_id,
        shared_root=str(binding.shared_root),
        runtime_id="other",
        runtime_root="/other",
        old_machine_name="old",
        old_generation="old",
        requested_machine_name="peer",
        target_generation="new",
    )
    atomic_replace(claim, {"registration_reservation": fields})
    before = path.read_bytes(), claim.read_bytes()
    assert main([*cli, "--apply", plan["plan_id"]]) != 0
    assert before == (path.read_bytes(), claim.read_bytes())
    claim.unlink()
    raw = read_json(path)
    raw["registration"]["generation"] = "replacement"
    atomic_replace(path, raw)
    assert main([*cli, "--apply", plan["plan_id"]]) != 0
    assert read_json(path) == raw


def test_active_and_missing_attempt_block_retirement(peers, tmp_path, capsys):
    cli, peer, binding = peers
    cfg = binding.root_config()
    task = submit(cfg, ["true"], working_dir=tmp_path)
    attempt = claim_task(cfg, task.task_id, [0], reservation_runtime_root=peer.root)
    expire(binding)
    assert main([*cli, "--plan"]) != 0
    assert attempt.attempt_id in json.loads(capsys.readouterr().out)["unresolved_work"]
    attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number).unlink()
    assert main([*cli, "--plan"]) != 0


def test_missing_historical_attempt_invalidates_preview(peers, tmp_path, capsys):
    from qqtools.plugins.qexp.commands.task import retry

    cli, peer, binding = peers
    cfg = binding.root_config()
    task = submit(cfg, ["true"], working_dir=tmp_path)
    for n in (1, 2):
        attempt = claim_task(cfg, task.task_id, [0], reservation_runtime_root=peer.root)
        assert attempt.attempt_number == n
        assert fail_attempt(
            cfg,
            task.task_id,
            attempt.attempt_id,
            attempt.current_fencing_token,
            "test_failure",
            reservation_runtime_root=peer.root,
        )
        if n == 1:
            retry(cfg, task.task_id)
    expire(binding)
    assert main([*cli, "--plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    attempt_path(cfg.shared_root, task.task_id, 1).unlink()
    assert main([*cli, "--apply", plan["plan_id"]]) != 0
    assert main([*cli, "--plan"]) != 0


@pytest.mark.parametrize("changed_owner_field", [None, "runtime_instance_id", "runtime_root"])
def test_interrupted_first_registration_can_recover_after_retirement(
    tmp_path, monkeypatch, capsys, changed_owner_field
):
    project = tmp_path / "project"
    other = tmp_path / "other"
    initialize_project(project)
    initialize_project(other)
    local = MachineRuntime(tmp_path / "local")
    peer = MachineRuntime(tmp_path / "peer")
    initialize_machine(local, "local")
    initialize_machine(peer, "peer")
    register_projects(local, [project])

    def crash(*args, **kwargs):
        raise RuntimeError("simulated crash before local registry commit")

    with monkeypatch.context() as patch:
        patch.setattr(MachineRegistration, "save_registry_locked", crash)
        result = register_projects(peer, [project])
        assert "simulated crash" in result["projects"][0]["reason"]
    path = machine_registration_path(project / ".qexp", "peer")
    record = read_json(path)
    record["registration"]["eligibility_expires_at"] = "2000-01-01T00:00:00Z"
    atomic_replace(path, record)
    cli = [
        "--machine-runtime-root",
        str(local.root),
        "admin",
        "machine",
        "retire",
        str(project),
        "--machine",
        "peer",
        "--json",
    ]
    assert main([*cli, "--plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert main([*cli, "--apply", plan["plan_id"]]) == 0
    assert read_json(path)["registration"]["state"] == "retired"
    if changed_owner_field is not None:
        record = read_json(path)
        record["registration"][changed_owner_field] = (
            "/another/runtime" if changed_owner_field == "runtime_root" else "another-runtime-id"
        )
        atomic_replace(path, record)
    retired_bytes = path.read_bytes()
    machine_file = path.parent / "machine.json"
    machine_bytes = machine_file.read_bytes()
    journal_bytes = peer.paths["registration_transaction"].read_bytes()
    result = register_projects(peer, [other])
    assert path.read_bytes() == retired_bytes
    assert machine_file.read_bytes() == machine_bytes
    if changed_owner_field is not None:
        assert result["projects"][0]["status"] == "conflicting"
        assert "cannot verify retired transaction identity" in result["projects"][0]["reason"]
        assert peer.paths["registration_transaction"].read_bytes() == journal_bytes
        return
    assert result["projects"][0]["status"] == "registered", result["projects"][0].get("reason")
    assert not peer.paths["registration_transaction"].exists()
