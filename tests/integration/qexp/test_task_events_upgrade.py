"""QQTOOLS-COMPAT-0039: machine-wide L2 upgrade and independent runner continuity."""

import json
import os
import sys
import time
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent import task_events_upgrade
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.agent.upgrade_discovery import inspect_project_upgrade
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.runtime.locks import schema_lock, schema_writer_lock
from qqtools.plugins.qexp.runtime.observation import projection
from qqtools.plugins.qexp.runtime.paths import attempt_path, local_paths
from qqtools.plugins.qexp.runtime.project_format import (
    RANKED_QUEUE_ACTIVATING_FENCE,
    RANKED_QUEUE_CAPABILITY,
    TASK_EVENTS_CAPABILITY,
    UnsupportedFormatError,
    read_project_schema,
    schema_version_path,
    validate_project_format,
)
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task
from qqtools.plugins.qexp.runtime.upgrade.ranked_queue_activation import activate_ranked_queue
from tests.helpers.qexp.lifecycle import LifecycleBranch, LifecycleLab, wait_until

pytestmark = pytest.mark.integration


@pytest.fixture
def runtime(tmp_path):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "g1", agent_mode="daemon")
    return runtime


def _set_caps(cfg, caps):
    atomic_replace(schema_version_path(cfg), {"schema": read_project_schema(cfg) | {"required_capabilities": caps}})


def _register(runtime, root):
    cfg = init_shared_root(root / ".qexp", "g1", runtime_root=root / "local")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    return cfg, binding


def _advance(runtime):
    return main(
        [
            "--machine-runtime-root",
            str(runtime.root),
            "admin",
            "upgrade",
            "advance",
            "--enable-task-events-v2",
            "--format",
            "json",
        ]
    )


def test_all_registered_projects_and_partial_replay(runtime, tmp_path, capsys):
    first, first_binding = _register(runtime, tmp_path / "first")
    second, second_binding = _register(runtime, tmp_path / "second")
    missing, missing_binding = _register(runtime, tmp_path / "missing")
    runtime.set_enabled(second_binding.project_id, False)
    _set_caps(first, ["task-events-v1", RANKED_QUEUE_CAPABILITY])
    _set_caps(second, [RANKED_QUEUE_CAPABILITY])
    for cfg in (first, second):
        with pytest.raises(UnsupportedFormatError, match="enable-task-events-v2"), schema_writer_lock(cfg):
            pytest.fail("legacy schema admitted an ordinary writer")
    moved = missing.shared_root.rename(tmp_path / "unmounted")
    assert _advance(runtime) != 0
    result = json.loads(capsys.readouterr().out)
    assert result["outcome"] == "blocked"
    assert result["inaccessible_projects"][0]["project_id"] == missing_binding.project_id
    assert not missing.shared_root.exists()
    assert {p["project_id"] for p in result["projects"]} == {first_binding.project_id, second_binding.project_id}
    for cfg in (first, second):
        assert validate_project_format(cfg)["required_capabilities"] == ["task-events-v2", RANKED_QUEUE_CAPABILITY]
        state = projection.read_state(cfg)
        assert state["state"] == "degraded" and state["dirty"]
    moved.rename(missing.shared_root)
    assert _advance(runtime) == 0
    assert json.loads(capsys.readouterr().out)["all_roots_complete"]
    assert projection.read_state(second) == state


@pytest.mark.parametrize("source", [[], ["task-events-v1"], ["task-events-v1", RANKED_QUEUE_ACTIVATING_FENCE]])
def test_ranked_activation_cannot_bypass_cutover(runtime, tmp_path, source, capsys):
    cfg, binding = _register(runtime, tmp_path)
    _set_caps(cfg, source)
    assert "enable-task-events-v2" in inspect_project_upgrade(binding)["blockers"][0]
    with pytest.raises(UnsupportedFormatError, match="enable-task-events-v2"):
        activate_ranked_queue(cfg)
    assert read_project_schema(cfg)["required_capabilities"] == source
    assert _advance(runtime) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["all_roots_complete"] and result["outcome"] == "completed"
    assert "qexp agent start" in result["next_action"]
    row = result["projects"][0]
    expected_state = "activating" if RANKED_QUEUE_ACTIVATING_FENCE in source else "legacy"
    assert row["state"] == "upgraded"
    assert row["ranked_activation_state"] == expected_state
    assert row["pending"] and row["admission_blocked"]
    assert row["blockers"] == [f"ranked_queue_activation:{expected_state}"]
    expected = [TASK_EVENTS_CAPABILITY] + [c for c in source if c != "task-events-v1"]
    assert read_project_schema(cfg)["required_capabilities"] == expected
    replayed = task_events_upgrade.upgrade_registered_task_events(runtime)["projects"][0]
    assert replayed == {**row, "state": "already_active"}
    with pytest.raises(UnsupportedFormatError):
        validate_project_format(cfg)


def test_cutover_does_not_inventory_tasks_or_attempts(runtime, tmp_path, monkeypatch):
    cfg, _ = _register(runtime, tmp_path)
    submit(cfg, ["true"], working_dir=tmp_path)
    _set_caps(cfg, ["task-events-v1", RANKED_QUEUE_CAPABILITY])
    forbidden = {cfg.shared_root / "tasks", cfg.shared_root / "attempts", projection.observation_path(cfg)}

    def checked(scan):
        def guarded(path="."):
            if not isinstance(path, int) and Path(path) in forbidden:
                pytest.fail(f"coordinator inventoried {path}")
            return scan(path)

        return guarded

    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", checked(os.scandir))
        patch.setattr(os, "listdir", checked(os.listdir))
        assert task_events_upgrade.upgrade_registered_task_events(runtime)["all_roots_complete"]
    validate_project_format(cfg)


def test_wrong_identity_cannot_convert_a_remounted_project(runtime, tmp_path):
    cfg, binding = _register(runtime, tmp_path)
    identity = cfg.shared_root / "project" / "identity.json"
    atomic_replace(identity, {"project": {"project_id": binding.project_id, "shared_root": str(tmp_path / "other")}})
    _set_caps(cfg, [RANKED_QUEUE_CAPABILITY])
    original = projection.read_state(cfg)
    result = task_events_upgrade.upgrade_registered_task_events(runtime)
    assert "identity mismatch" in result["inaccessible_projects"][0]["error"]
    assert projection.read_state(cfg) == original
    assert read_project_schema(cfg)["required_capabilities"] == [RANKED_QUEUE_CAPABILITY]


def test_activation_failure_does_not_publish_v2(runtime, tmp_path, monkeypatch):
    cfg, _ = _register(runtime, tmp_path)
    source = ["task-events-v1", RANKED_QUEUE_CAPABILITY]
    _set_caps(cfg, source)
    original = projection.read_state(cfg)
    with runtime.scheduler_authority() as owns:
        assert owns
        with pytest.raises(RuntimeError, match="scheduler authority"):
            task_events_upgrade.upgrade_registered_task_events(runtime)
    with schema_lock(cfg.shared_root):
        assert not task_events_upgrade.upgrade_registered_task_events(runtime)["all_roots_complete"]
    assert projection.read_state(cfg) == original

    def crash(*args):
        assert projection.read_state(cfg)["dirty"]
        raise OSError("schema swap interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(task_events_upgrade, "atomic_replace", crash)
        assert not task_events_upgrade.upgrade_registered_task_events(runtime)["all_roots_complete"]
    assert read_project_schema(cfg)["required_capabilities"] == source
    assert task_events_upgrade.upgrade_registered_task_events(runtime)["all_roots_complete"]
    validate_project_format(cfg)


@pytest.mark.parametrize(
    "caps",
    [
        ["task-events-v3"],
        ["task-events-v1", TASK_EVENTS_CAPABILITY],
        [RANKED_QUEUE_CAPABILITY, RANKED_QUEUE_ACTIVATING_FENCE],
        [{}],
    ],
)
def test_unknown_or_contradictory_source_is_untouched(runtime, tmp_path, caps):
    cfg, _ = _register(runtime, tmp_path)
    _set_caps(cfg, caps)
    original = projection.read_state(cfg)
    assert not task_events_upgrade.upgrade_registered_task_events(runtime)["all_roots_complete"]
    assert read_project_schema(cfg)["required_capabilities"] == caps
    assert projection.read_state(cfg) == original


def _interrupt_first_registration(runtime, root, monkeypatch):
    cfg = init_shared_root(root / ".qexp", "g1", runtime_root=root / "local")

    def crash_before_registry_commit(*args):
        raise OSError("registration interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(runtime.registration, "save_registry_locked", crash_before_registry_commit)
        with pytest.raises(OSError, match="registration interrupted"):
            runtime.ensure_binding(cfg.shared_root, cfg.machine_name)
    assert runtime.paths["registration_transaction"].exists()
    assert cfg.shared_root not in {binding.shared_root for binding in runtime.load_registry_uncached()[1]}
    _set_caps(cfg, ["task-events-v1", RANKED_QUEUE_CAPABILITY])
    return cfg


def test_pending_registration_root_retries_without_consuming_journal(runtime, tmp_path, monkeypatch):
    cfg = _interrupt_first_registration(runtime, tmp_path / "pending", monkeypatch)
    journal = runtime.paths["registration_transaction"]
    original = journal.read_bytes()
    moved = cfg.shared_root.rename(tmp_path / "unmounted")
    result = task_events_upgrade.upgrade_registered_task_events(runtime)
    assert not result["all_roots_complete"]
    assert result["inaccessible_projects"][0]["discovery_source"] == "registration_transaction"
    assert not cfg.shared_root.exists()
    moved.rename(cfg.shared_root)
    identity = cfg.shared_root / "project" / "identity.json"
    previous = read_json(identity)
    atomic_replace(identity, {"project": {"project_id": "wrong", "shared_root": str(cfg.shared_root)}})
    result = task_events_upgrade.upgrade_registered_task_events(runtime)
    assert not result["all_roots_complete"]
    assert "identity mismatch" in result["inaccessible_projects"][0]["error"]
    assert read_project_schema(cfg)["required_capabilities"][0] == "task-events-v1"
    atomic_replace(identity, previous)
    for expected in ("upgraded", "already_active"):
        result = task_events_upgrade.upgrade_registered_task_events(runtime)
        assert result["all_roots_complete"]
        assert [item["state"] for item in result["projects"]] == [expected]
        assert journal.read_bytes() == original
        assert runtime.load_registry_uncached()[1] == []


@pytest.mark.machine_lab
@pytest.mark.parametrize("pending_registration", [False, True])
def test_runner_finishes_while_agents_stopped_and_original_attempt_reconciles(
    runtime, tmp_path, monkeypatch, pending_registration
):
    cfg, binding = _register(runtime, tmp_path)
    script = """
import time
from pathlib import Path
with Path("started").open("a") as f:
    f.write("1")
deadline = time.monotonic() + 60
while not Path("finish").exists():
    assert time.monotonic() < deadline
    time.sleep(0.05)
"""
    task = submit(cfg, [sys.executable, "-c", script], working_dir=tmp_path, requested_gpus=1)
    marker = tmp_path / "started"
    finish = tmp_path / "finish"
    lab = LifecycleLab(runtime, [0])
    lab.add_branch(LifecycleBranch("training", cfg, task, marker))
    try:
        lab.start_agent()
        lab.wait_running(timeout=30)
        attempt_id = load_task(cfg, task.task_id).attempt_control["current_attempt_id"]
        lab.stop_agent()
        _set_caps(cfg, ["task-events-v1", RANKED_QUEUE_CAPABILITY])
        if pending_registration:
            pending_cfg = _interrupt_first_registration(runtime, tmp_path / "pending", monkeypatch)
        started = time.monotonic()
        assert _advance(runtime) == 0
        if pending_registration:
            validate_project_format(pending_cfg)
            assert runtime.paths["registration_transaction"].exists()
        finish.touch()
        observation = (
            local_paths(runtime.project_paths(binding.project_id)["root"])["observations"] / f"{attempt_id}.json"
        )
        wait_until("runner exit evidence", observation.exists, timeout=10)
        assert read_json(observation)["exit_observation"]["observed_exit_code"] == 0
        lab.start_agent()
        lab.wait_terminal({"training": "succeeded"}, timeout=30)
        assert not runtime.paths["registration_transaction"].exists()
        assert [b.project_id for b in runtime.load_registry_uncached()[1]] == [binding.project_id]
        assert time.monotonic() - started < 30
        assert read_json(attempt_path(cfg.shared_root, task.task_id, 1))["attempt"]["attempt_id"] == attempt_id
        assert load_task(cfg, task.task_id).attempt_control["next_attempt_number"] == 2
        assert marker.read_text() == "1"
    finally:
        finish.touch()
        lab.close()
