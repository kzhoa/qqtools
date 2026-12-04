from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.layout import validate_root_contract
from qqtools.plugins.qexp.runtime.attempt_logs import log_readiness
from qqtools.plugins.qexp.runtime.paths import attempt_path
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.upgrade import attempt_logs, task_dependencies_v2
from qqtools.plugins.qexp.runtime.upgrade.attempt_logs import StandardAttemptLogsMigration
from qqtools.plugins.qexp.runtime.upgrade.framework import MigrationRegistry, UpgradeCoordinator
from qqtools.plugins.qexp.scheduler import claim_task
from tests.helpers.qexp.legacy_attempt_logs import restore_pre_bridge_log_layout

pytestmark = pytest.mark.integration


def test_new_project_log_inventory_starts_ready_and_reinit_preserves_invalidation(tmp_path):
    cfg = init_shared_root(tmp_path / ".qexp", "owner", runtime_root=tmp_path / "runtime")
    proof = log_readiness(cfg.shared_root)
    assert proof["state"] == "ready"
    task = submit(cfg, ["true"])
    attempt = claim_task(cfg, task.task_id, [0])
    path = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    record = read_json(path)
    record["attempt"]["process"]["log_references"] = [str(tmp_path / "private.log")]
    atomic_replace(path, record)

    init_shared_root(cfg.shared_root, cfg.machine_name, runtime_root=cfg.runtime_root)
    assert log_readiness(cfg.shared_root)["reason"] == "inventory_generation_mismatch"


def test_log_inventory_fences_all_historical_references_and_invalidates_before_publication(tmp_path, monkeypatch):
    # QQTOOLS-COMPAT-0028: mixed source and bridge registrations.
    cfg = init_shared_root(tmp_path / ".qexp", "owner", runtime_root=tmp_path / "runtime")
    restore_pre_bridge_log_layout(cfg)
    runtime = MachineRuntime(tmp_path / "machine")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    task = submit(cfg, ["true"])
    attempt = claim_task(cfg, task.task_id, [0])
    path = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    source = tmp_path / "private.log"
    source.write_bytes(b"\xff")
    current = read_json(path)
    current["attempt"]["process"]["log_references"] = [str(source)]
    atomic_replace(path, current)
    monkeypatch.setattr(task_dependencies_v2, "__version__", "1.3.35")
    monkeypatch.setattr(attempt_logs, "__version__", "1.3.35")
    registry = MigrationRegistry([StandardAttemptLogsMigration()])
    coordinator = UpgradeCoordinator(cfg, registry=registry)
    registration_path = cfg.shared_root / "machines/owner/registration.json"
    registration = read_json(registration_path)
    registration["registration"]["client_version"] = "1.3.34"
    atomic_replace(registration_path, registration)
    from qqtools.plugins.qexp.runtime import registration_authority

    monkeypatch.setattr(registration_authority, "__version__", "1.3.35")
    assert runtime.binding_write_eligible(binding, renew=True)
    assert read_json(registration_path)["registration"]["registration_protocol"] == "qexp-registration-replacement-v1"
    assert coordinator.discover()["migrations"]
    for _ in range(8):
        waiting = coordinator.advance(force_retry=True)
        if "writer_floor" in waiting["blockers"]:
            break
    assert "writer_floor" in waiting["blockers"]
    assert log_readiness(cfg.shared_root)["state"] == "pending"
    assert runtime.binding_write_eligible(binding, renew=True)

    def advance_until(predicate):
        for _ in range(32):
            status = UpgradeCoordinator(cfg, registry=registry).advance(force_retry=True)
            if predicate(status):
                return status
        pytest.fail(str(status))

    status = advance_until(lambda s: "nonstandard_or_machine_local_log_reference" in str(s["blockers"]))
    assert status["migrations"][0]["detail"]["attempt_id"] == attempt.attempt_id
    assert not list((cfg.shared_root / "logs").rglob("*.log"))
    assert log_readiness(cfg.shared_root)["state"] == "pending"
    # Restoring a standard reference emulates completion by an authorized source owner.
    current["attempt"]["process"]["log_references"] = []
    atomic_replace(path, current)
    advance_until(lambda s: s["state"] == "completed")
    assert log_readiness(cfg.shared_root)["state"] == "ready"
    validate_root_contract(cfg)
    receipt_path = cfg.shared_root / "schema/attempt-log-readiness.json"
    previous_proof = read_json(receipt_path)
    from qqtools.plugins.qexp.scheduler import authorize_launch

    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    assert log_readiness(cfg.shared_root) == previous_proof["attempt_logs"]

    current["attempt"]["process"]["log_references"] = [str(source)]

    def mutate_after_encoding(_stat):
        current["attempt"]["process"]["log_references"] = []

    atomic_replace(path, current, before_replace=mutate_after_encoding)
    assert read_json(path)["attempt"]["process"]["log_references"] == [str(source)]
    atomic_replace(receipt_path, previous_proof)
    assert log_readiness(cfg.shared_root)["state"] == "pending"
    current["attempt"]["process"]["log_references"] = []
    atomic_replace(path, current)
    advance_until(lambda s: s["state"] == "completed")
    assert log_readiness(cfg.shared_root)["state"] == "ready"


def test_inventory_continues_when_cleanup_unlinks_a_selected_attempt(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from qqtools.plugins.qexp.runtime.cleanup_maintenance import _advance_cleanup_finalization_step
    from qqtools.plugins.qexp.runtime.registration_protocol import BRIDGE_REGISTRATION_PROTOCOL
    from qqtools.plugins.qexp.runtime.upgrade.contracts import UpgradeStorage

    cfg = init_shared_root(tmp_path / ".qexp", "owner", runtime_root=tmp_path / "runtime")
    restore_pre_bridge_log_layout(cfg)
    MachineRuntime(tmp_path / "machine").add_binding(cfg.shared_root, cfg.machine_name)
    registration = cfg.shared_root / "machines/owner/registration.json"
    document = read_json(registration)
    document["registration"]["registration_protocol"] = BRIDGE_REGISTRATION_PROTOCOL
    atomic_replace(registration, document)
    task = submit(cfg, ["true"])
    attempt = claim_task(cfg, task.task_id, [0])
    first = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    record = read_json(first)
    for number in (1, 2):
        record["attempt"].update(attempt_number=number, attempt_id=f"attempt-{number}", phase="failed")
        record["attempt"]["process"]["log_references"] = [str(tmp_path / "legacy.log")]
        atomic_replace(attempt_path(cfg.shared_root, task.task_id, number), record)

    monkeypatch.setattr(attempt_logs, "__version__", "1.3.35")
    coordinator = UpgradeCoordinator(cfg, registry=MigrationRegistry([StandardAttemptLogsMigration()]))
    read = UpgradeStorage.read_json_limited
    deleted = []

    def read_after_cleanup(self, path, *, max_bytes):
        if path.parent == first.parent and not deleted:
            with ThreadPoolExecutor(max_workers=1) as worker:
                step = worker.submit(
                    _advance_cleanup_finalization_step,
                    cfg,
                    tmp_path / "operation.json",
                    {},
                    {"task_id": task.task_id},
                    {"stage": "attempts_delete"},
                ).result()
            assert step["state"] == "in_progress"
            assert not path.exists()
            deleted.append(path)
        return read(self, path, max_bytes=max_bytes)

    monkeypatch.setattr(UpgradeStorage, "read_json_limited", read_after_cleanup)
    for _ in range(32):
        status = coordinator.advance(force_retry=True)
        assert status["state"] != "repair_required", status["migrations"][0]["error"]
        if "nonstandard_or_machine_local_log_reference" in str(status["blockers"]):
            break
    else:
        pytest.fail(str(status))

    assert len(deleted) == 1
    (survivor,) = first.parent.glob("*.json")
    record = read_json(survivor)
    assert status["migrations"][0]["detail"]["attempt_id"] == record["attempt"]["attempt_id"]
    assert log_readiness(cfg.shared_root)["state"] == "pending"
    record["attempt"]["process"]["log_references"] = []
    atomic_replace(survivor, record)
    for _ in range(16):
        if coordinator.advance(force_retry=True)["state"] == "completed":
            break
    assert log_readiness(cfg.shared_root)["state"] == "ready"


def test_owner_recovers_terminal_log_without_overwriting_conflicts(tmp_path, monkeypatch):
    import hashlib
    import json
    import os

    from qqtools.plugins.qexp.infrastructure.host import host_instance_id
    from qqtools.plugins.qexp.legacy_standard_logs import migrate_terminal_standard_log

    cfg = init_shared_root(tmp_path / ".qexp", "owner", runtime_root=tmp_path / "runtime")
    restore_pre_bridge_log_layout(cfg)
    task = submit(cfg, ["true"])
    attempt = claim_task(cfg, task.task_id, [0])
    path = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    source = cfg.runtime_root / "logs" / f"{task.task_id}-{attempt.attempt_id}.log"
    source.parent.mkdir(exist_ok=True)
    source.write_bytes(b"\xff\x00\n")
    original = read_json(path)
    original["attempt"]["phase"] = "succeeded"
    original["attempt"]["process"]["log_references"] = [str(source)]
    atomic_replace(path, original)
    project = read_json(cfg.shared_root / "project/identity.json")["project"]
    grants = tmp_path / "grants"
    monkeypatch.setenv("QEXP_LOG_PUBLICATION_ROOT", str(grants))
    destination = cfg.shared_root / "logs" / task.task_id / f"{attempt.attempt_id}.log"

    def recover():
        return migrate_terminal_standard_log(cfg, task.task_id, attempt.attempt_number)

    with pytest.raises(RuntimeError, match=attempt.attempt_id):
        recover()
    assert not destination.exists()
    grant_path = grants / project["project_id"] / f"{attempt.attempt_id}.json"
    grant_path.parent.mkdir(mode=0o700, parents=True)
    info = source.stat()
    grant = {
        "version": 1,
        "authorization": "publish_standard_stdout_stderr",
        **project,
        "task_id": task.task_id,
        "attempt_id": attempt.attempt_id,
        "machine": "owner",
        "host_id": "another-host",
        "source": str(source),
        "file_identity": [info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns],
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }
    grant_path.write_text(json.dumps(grant))
    os.chmod(grant_path, 0o600)
    with pytest.raises(RuntimeError, match="witness"):
        recover()
    assert not destination.exists()
    grant["host_id"] = host_instance_id()
    grant_path.write_text(json.dumps(grant))
    destination.parent.mkdir(exist_ok=True)
    destination.write_bytes(b"existing")
    with pytest.raises(RuntimeError, match="different bytes"):
        recover()
    assert destination.read_bytes() == b"existing" and read_json(path) == original
    destination.unlink()
    destination.symlink_to(source)
    with pytest.raises(RuntimeError):
        recover()
    destination.unlink()
    from qqtools.plugins.qexp.runtime import store

    with monkeypatch.context() as interrupted:

        def fail_before_reference(*args):
            raise OSError("interrupted before reference commit")

        interrupted.setattr(store, "cas_update", fail_before_reference)
        with pytest.raises(OSError, match="interrupted"):
            recover()
    assert destination.read_bytes() == source.read_bytes()
    assert read_json(path) == original
    assert recover()["phase"] == "completed"
    recovered = read_json(path)
    assert recovered["attempt"]["process"]["log_references"] == [str(destination)]
    assert destination.read_bytes() == b"\xff\x00\n"
    assert recover()["phase"] == "completed" and recovered == read_json(path)


def test_inventory_visits_untouched_history_while_new_attempts_arrive(tmp_path):
    from qqtools.plugins.qexp.runtime.upgrade.attempt_logs import _inventory_entry

    names = {f"historical-{index}" for index in range(100)}
    for name in names:
        (tmp_path / name).mkdir()
    position = None
    seen = set()
    for index in range(300):
        entry, position = _inventory_entry(tmp_path, "inventory", position)
        if entry is None:
            break
        seen.add(entry)
        (tmp_path / f"new-{index}").mkdir()
    assert names <= seen


def test_writer_floor_rescans_a_large_roster_and_blocks_unverified_new_slots(tmp_path, monkeypatch):
    import copy

    from qqtools.plugins.qexp.runtime.registration_protocol import BRIDGE_REGISTRATION_PROTOCOL

    cfg = init_shared_root(tmp_path / ".qexp", "owner", runtime_root=tmp_path / "runtime")
    restore_pre_bridge_log_layout(cfg)
    runtime = MachineRuntime(tmp_path / "machine")
    runtime.add_binding(cfg.shared_root, cfg.machine_name)
    machines = cfg.shared_root / "machines"
    template = read_json(machines / "owner/registration.json")
    template["registration"]["registration_protocol"] = BRIDGE_REGISTRATION_PROTOCOL

    def add_slot(name):
        document = copy.deepcopy(template)
        document["registration"]["machine_name"] = name
        atomic_replace(machines / name / "registration.json", document)

    add_slot("owner")
    for i in range(513):
        add_slot(f"peer-{i}")
    monkeypatch.setattr(attempt_logs, "__version__", "1.3.35")
    registry = MigrationRegistry([StandardAttemptLogsMigration()])
    coordinator = UpgradeCoordinator(cfg, registry=registry)
    for _ in range(64):
        result = coordinator.advance(force_retry=True)
    assert log_readiness(cfg.shared_root)["state"] == "pending"
    (machines / "returning").symlink_to(machines / "owner", target_is_directory=True)
    for _ in range(520):
        result = coordinator.advance(force_retry=True)
        if "unverified_registration" in result["blockers"]:
            break
    assert result["migrations"][0]["detail"]["machine"] == "returning"
    assert (
        "standard-attempt-logs-v1"
        not in read_json(cfg.shared_root / "schema/version.json")["schema"]["required_capabilities"]
    )
    (machines / "returning").unlink()
    add_slot("returning")
    for _ in range(525):
        if coordinator.advance(force_retry=True)["state"] == "completed":
            break
    assert log_readiness(cfg.shared_root)["state"] == "ready"
