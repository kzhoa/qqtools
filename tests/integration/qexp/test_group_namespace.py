"""Group namespace activation isolates released writers without a history copy."""

import os
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp import layout as layout_module
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.commands.group import (
    change_worker,
    create_group,
    reconcile_group_cancel_operations,
    show_group,
)
from qqtools.plugins.qexp.layout import ensure_shared_layout, validate_root_contract
from qqtools.plugins.qexp.observer import list_groups
from qqtools.plugins.qexp.runtime import group_namespace
from qqtools.plugins.qexp.runtime.group_namespace import activate_group_authority_locked, group_directory, read_group
from qqtools.plugins.qexp.runtime.locks import schema_lock
from qqtools.plugins.qexp.runtime.operation_store import active_operation_path
from qqtools.plugins.qexp.runtime.paths import group_path
from qqtools.plugins.qexp.runtime.ready import state
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


@pytest.fixture
def project(tmp_path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "runtime")
    create_group(cfg, "experiment")
    return cfg


def activate(cfg):
    with schema_lock(cfg.shared_root):
        return activate_group_authority_locked(cfg)


def test_root_validation_requires_matching_directory_pin(project):
    path = group_namespace.authority_path(project.shared_root)
    document = read_json(path)
    document["group_directory"]["directory_id"] = "0" * 32
    atomic_replace(path, document)
    before = path.read_bytes()
    with pytest.raises(RuntimeError, match="Group authority destination identity changed"):
        validate_root_contract(project)
    assert path.read_bytes() == before


def test_root_validation_still_rejects_missing_groups(project):
    (project.shared_root / "groups-v2").rename(project.shared_root / "displaced")
    with pytest.raises(RuntimeError, match="Group authority"):
        validate_root_contract(project)


@pytest.mark.parametrize("damage", ["missing_journal", "missing_directory", "different_directory", "symlink"])
def test_activated_namespace_damage_never_falls_back_to_old_truth(project, damage):
    cfg = project
    old = read_group(cfg.shared_root, "experiment")
    assert activate(cfg)
    atomic_replace(cfg.shared_root / "groups/experiment.json", old)
    if damage == "missing_journal":
        group_namespace.authority_path(cfg.shared_root).unlink()
    else:
        destination = cfg.shared_root / "groups-v2"
        destination.rename(cfg.shared_root / "displaced")
        if damage == "different_directory":
            destination.mkdir()
        elif damage == "symlink":
            destination.symlink_to(cfg.shared_root / "displaced", target_is_directory=True)
    with pytest.raises(RuntimeError, match="Group authority"):
        read_group(cfg.shared_root, "experiment")
    with pytest.raises(RuntimeError, match="Group authority"):
        activate(cfg)
    with pytest.raises(RuntimeError, match="Group authority"):
        validate_root_contract(cfg)


def test_legacy_removal_blocks_without_changing_worker_task_or_capacity(project):
    cfg = project
    task = submit(cfg, ["true"], group="experiment")
    from qqtools.plugins.qexp.runtime.operation_store import write_active_operation

    legacy = {
        "operation_type": "worker_remove",
        "operation_id": "old-removal",
        "state": "waiting_ack",
        "group_name": "experiment",
        "machine_name": "g1",
        "terminate_running": True,
    }
    group = read_group(cfg.shared_root, "experiment")
    group["worker_control"] = legacy
    atomic_replace(group_path(cfg.shared_root, "experiment"), group)
    write_active_operation(
        cfg, "group_control", legacy["operation_id"], {"meta": {"revision": 1}, "group_control": legacy}
    )
    before_task = load_task(cfg, task.task_id).to_dict()
    before_worker = group["group"]["worker_set"]["g1"]
    assert activate(cfg)
    controls = reconcile_group_cancel_operations(cfg)
    assert controls[0]["blocked_reason"] == "legacy_worker_incarnation_unknown"
    assert controls[0]["state"] == "blocked"
    assert read_group(cfg.shared_root, "experiment")["group"]["worker_set"]["g1"] == before_worker
    assert load_task(cfg, task.task_id).to_dict() == before_task
    assert not active_operation_path(cfg, "group_control", legacy["operation_id"]).exists()
    assert show_group(cfg, "experiment")["worker_control"]["state"] == "blocked"
    current = change_worker(cfg, "experiment", "g1", "remove")["worker_control"]
    assert current["operation_type"] == "worker_remove_v2"
    assert current["operation_id"] != legacy["operation_id"]


@pytest.mark.parametrize("damage", ["degraded", "missing", "absent"])
def test_current_ready_repair_keeps_enforced_writer_floor(project, damage):
    from qqtools.plugins.qexp.runtime.ready.rebuild import begin_ready_index_build

    cfg = project
    assert activate(cfg)
    path = cfg.shared_root / "indexes/ready/state.json"
    value = read_json(path)
    if damage == "missing":
        path.unlink()
    else:
        value["ready_index"]["state"] = damage
        atomic_replace(path, value)
    status = begin_ready_index_build(cfg, is_repair=True)
    assert status["writer_capability"] == "ready-v2"
    with pytest.raises(RuntimeError, match="requires writer capability"):
        state.assert_ready_writer_compatible(cfg, "ready-v1")


@pytest.mark.parametrize("command", ["create", "set", "pause"])
def test_writer_resolves_namespace_after_acquiring_schema_lock(project, monkeypatch, command):
    from contextlib import contextmanager

    from qqtools.plugins.qexp.commands import group as commands

    cfg = project
    writer_lock = commands.group_record_writer_lock
    calls = 0

    @contextmanager
    def racing_lock(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == (1 if command == "create" else 2):
            assert activate(cfg)
        with writer_lock(*args, **kwargs) as acquired:
            yield acquired

    monkeypatch.setattr(commands, "group_record_writer_lock", racing_lock)
    if command == "create":
        commands.create_group(cfg, "later")
        assert read_group(cfg.shared_root, "later")["group"]["name"] == "later"
    elif command == "set":
        commands.change_worker(cfg, "experiment", "g1", "set", role="borrow")
        assert read_group(cfg.shared_root, "experiment")["group"]["worker_set"]["g1"]["scheduling_role"] == "borrow"
    else:
        commands.group_control(cfg, "experiment", "pause")
        assert read_group(cfg.shared_root, "experiment")["group"]["dispatch_state"] == "paused"
    assert not (cfg.shared_root / "groups").exists()


def test_empty_project_dispatch_remains_idle_after_namespace_activation(project, tmp_path):
    from tests.helpers.qexp.scheduling import attached_project_io_executor, run_isolated_dispatch_until

    cfg = project
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1", agent_mode="on_demand")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    assert activate(cfg)
    with attached_project_io_executor(runtime) as io_executor:
        result = run_isolated_dispatch_until(
            runtime,
            lambda _results: (
                runtime.authority_ready_generations.get(binding.project_id) == binding.registration_generation
                and not io_executor.has_unfinished_work()
                and not runtime.last_cycle_had_demand
            ),
            available_gpus=[],
        )
    assert not runtime.last_cycle_had_demand, result


def test_namespace_identity_is_independent_of_host_device_numbers(project, monkeypatch):
    cfg = project
    assert activate(cfg)
    original = group_namespace._identity

    def another_mount(path):
        identity = original(path)
        return None if identity is None else {"device": identity["device"] + 100, "inode": identity["inode"] + 200}

    monkeypatch.setattr(group_namespace, "_identity", another_mount)
    assert activate(cfg)
    assert read_group(cfg.shared_root, "experiment")["group"]["name"] == "experiment"


@pytest.mark.parametrize("damage", ["missing", "absent"])
def test_lost_ready_floor_rejects_task_writes(project, damage):
    from qqtools.plugins.qexp.runtime.tasks import save_task

    cfg = project
    task = submit(cfg, ["true"], group="experiment")
    assert activate(cfg)
    path = cfg.shared_root / "indexes/ready/state.json"
    if damage == "missing":
        path.unlink()
    else:
        value = read_json(path)
        value["ready_index"]["state"] = "absent"
        atomic_replace(path, value)
    task.state["projection"] = "cancelled"
    with pytest.raises(RuntimeError, match="writer floor has no ready state"):
        save_task(cfg, task)
    assert load_task(cfg, task.task_id).state["projection"] == "queued"


def test_machine_status_separates_capture_from_group_activation(project, tmp_path, monkeypatch):
    from qqtools.plugins.qexp.agent.lifecycle import get_machine_agent_status

    cfg = project
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1", agent_mode="on_demand")
    runtime.add_binding(cfg.shared_root, cfg.machine_name)
    before = get_machine_agent_status(runtime)["projects"][0]
    assert before["group_authority"]["state"] == "active"
    assert activate(cfg)
    monkeypatch.setattr(
        group_namespace.DurableIO, "sync_directory", lambda *_args: pytest.fail("status attempted durability repair")
    )
    active = get_machine_agent_status(runtime)["projects"][0]
    assert active["group_authority"] == {"state": "active", "directory": "groups-v2", "diagnostic_only": True}
    group_namespace.authority_path(cfg.shared_root).write_text("broken")
    assert group_namespace.inspect_group_authority(cfg)["state"] == "unavailable"


def test_empty_ready_activation_keeps_schema_writer_floor(project):
    cfg = project
    assert activate(cfg)
    (cfg.shared_root / "indexes/ready/state.json").unlink()
    state.ensure_ready_layout(cfg)
    state._activate_empty_ready_index(cfg, "recreated")
    assert state.read_state_record(cfg)[1]["writer_capability"] == "ready-v2"
    with pytest.raises(RuntimeError, match="requires writer capability"):
        state.assert_ready_writer_compatible(cfg, "ready-v1")


def test_unknown_ready_writer_is_rejected_before_projection_repair(project, monkeypatch):
    from qqtools.plugins.qexp.runtime.ready import rebuild

    cfg = project
    assert activate(cfg)
    path = cfg.shared_root / "indexes/ready/state.json"
    value = read_json(path)
    value["ready_index"].update(state="degraded", writer_capability="ready-future")
    atomic_replace(path, value)
    monkeypatch.setattr(
        rebuild, "_reset_ready_projection_for_repair", lambda *_args: pytest.fail("unsupported writer reset projection")
    )
    with pytest.raises(RuntimeError, match="unknown writer capability"):
        rebuild.begin_ready_index_build(cfg, is_repair=True)
    assert read_json(path) == value
