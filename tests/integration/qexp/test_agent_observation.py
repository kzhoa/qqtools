import json
import os
import signal
import threading
import time
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp.agent import lifecycle, readiness
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import (
    initialize_machine,
    initialize_project,
    register_projects,
    set_project_enablement,
)
from qqtools.plugins.qexp.cli import local_handlers
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.runtime.store import atomic_replace
from tests.integration.qexp.test_machine_only_daemon import _publish_test_agent_status

pytestmark = pytest.mark.integration


def test_start_waits_for_acknowledgement_after_last_project_disabled(tmp_path, capsys):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "abc", agent_mode="daemon")
    project = tmp_path / "project"
    initialize_project(project)
    assert register_projects(runtime, [project])["projects"][0]["status"] == "registered"
    args = ["--machine-runtime-root", str(runtime.root), "agent", "start", "--timeout", "18", "--json"]
    try:
        assert main(args) == 0, capsys.readouterr()
        first = json.loads(capsys.readouterr().out)
        pid = first["pid"]
        assert lifecycle._active_machine_identity(runtime)[0] == pid
        watchdog = threading.Timer(10, os.kill, args=(pid, signal.SIGCONT))
        watchdog.start()
        try:
            with (
                runtime.agent_lifecycle_guard(),
                runtime.config_guard(),
                runtime.inventory_guard(),
                runtime.registry_guard(),
            ):
                os.kill(pid, signal.SIGSTOP)
                assert os.WIFSTOPPED(os.waitpid(pid, os.WUNTRACED)[1])
            previous = readiness._status(runtime)
            assert previous["ready"] and previous["reconciled_project_ids"]
            set_project_enablement(runtime, project, False)
            capture = readiness.capture_readiness_snapshot(runtime)
            assert not capture["project_ids"] and capture["inventory_revision"] > previous["inventory_revision"]
            status = lifecycle.get_machine_agent_status(runtime)
            assert status["project_readiness"]["state"] == "pending"
            rc = main([*args[:-2], "0.3", "--json"])
            result = json.loads(capsys.readouterr().out)
            assert readiness._status(runtime) == previous
            assert rc == 2 and not result["ready"]
            assert "agent_inventory_revision_pending" in result["reasons"]
            assert result["pid"] == pid
        finally:
            watchdog.cancel()
            os.kill(pid, signal.SIGCONT)
        end = time.monotonic() + 8
        while time.monotonic() < end:
            after = lifecycle.get_machine_agent_status(runtime)
            if after["project_readiness"]["state"] == "machine_only":
                break
            time.sleep(0.05)
        assert after["project_readiness"]["state"] == "machine_only"
        assert main(args) == 0
        retry = json.loads(capsys.readouterr().out)
        assert retry["pid"] == pid and retry["action"] == "already_running"
        assert retry["ready"] and retry["inventory_revision"] == capture["inventory_revision"]
    finally:
        lifecycle.stop_machine_agent(runtime)


def test_restart_observes_exit_of_real_replacement(tmp_path, capsys, monkeypatch):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "abc", agent_mode="daemon")
    args = ["--machine-runtime-root", str(runtime.root), "agent", "restart", "--json"]

    def intervene(runtime, **options):
        assert lifecycle.stop_machine_agent(runtime)
        return lifecycle.get_machine_agent_status(runtime, **options)

    monkeypatch.setattr(local_handlers, "get_machine_agent_status", intervene)
    try:
        rc = main(args)
        result = json.loads(capsys.readouterr().out)
        assert rc == 0 and result["action"] == result["outcome"] == "restarted"
        assert result["agent_state"] == "stopped" and result["is_running"] is False
        assert (
            result["ready"] is None and result["project_readiness"]["reason"] == "replacement_observation_unavailable"
        )
        assert result["pid"] and "agent_version" not in result
    finally:
        lifecycle.stop_machine_agent(runtime)


def test_status_cannot_attribute_ready_to_unready_replacement(tmp_path, capsys, monkeypatch):
    from qqtools.plugins.qexp.runtime.paths import local_paths

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "abc", agent_mode="daemon")
    args = ["--machine-runtime-root", str(runtime.root), "agent"]
    try:
        assert main([*args, "start", "--json"]) == 0, capsys.readouterr()
        initial = json.loads(capsys.readouterr().out)
        old = lifecycle.get_machine_agent_status(runtime)
        assert old["ready"] and old["project_readiness"]["state"] == "machine_only"
        original = lifecycle._active_machine_identity

        def intervene(runtime):
            monkeypatch.setattr(lifecycle, "_active_machine_identity", original)
            assert lifecycle.stop_machine_agent(runtime)
            path = local_paths(runtime.root)["active"] / "uncertain.json"
            atomic_replace(path, {"reservation": {"state": "active", "gpu_ids": [0]}})
            proc = lifecycle.start_machine_agent(runtime)
            actual = original(runtime)
            assert actual[0] == proc.pid and not readiness._status(runtime)["ready"]
            return actual

        monkeypatch.setattr(lifecycle, "_active_machine_identity", intervene)
        assert main([*args, "status", "--json"]) == 0, capsys.readouterr()
        mixed = json.loads(capsys.readouterr().out)
        after = lifecycle.get_machine_agent_status(runtime)
        assert initial["pid"] == old["pid"] != mixed["pid"] == after["pid"]
        assert mixed["is_running"] and not mixed["ready"] and not mixed["readiness"] and not after["ready"]
        assert mixed["project_readiness"]["state"] == "inactive" and mixed["agent_version"] is None
        assert after["project_readiness"]["state"] == "pending"
        assert mixed["acknowledged_policy_revision"] is None
        assert mixed["observed_agent_mode"] is None
        assert mixed["reconciled_project_ids"] == [] and mixed["ready_scan_stalls"] == []
    finally:
        lifecycle.stop_machine_agent(runtime)


@pytest.mark.parametrize("missing", ["inventory", "registry"])
@pytest.mark.parametrize("before_capture", [True, False])
def test_legacy_empty_publication_cannot_repair_missing_roster(tmp_path, missing, before_capture):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "abc", agent_mode="daemon")
    _publish_test_agent_status(runtime, reconciled_project_ids=[])
    status = readiness._status(runtime)
    del status["inventory_revision"]
    atomic_replace(runtime.paths["agent"] / "status.json", {"machine_agent": status})
    if before_capture:
        runtime.paths[missing].unlink()
    snapshot = readiness.capture_readiness_snapshot(runtime)
    if not before_capture:
        assert readiness.evaluate_readiness(runtime, snapshot)["ready"]
        runtime.paths[missing].unlink()
    for _ in range(2):
        assert not readiness.evaluate_readiness(runtime, snapshot)["ready"]
        assert not runtime.paths[missing].exists()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("inventory_revision", None),
        ("inventory_revision", False),
        ("inventory_revision", 0.0),
        ("inventory_revision", "0"),
        ("policy_revision_acknowledged", True),
        ("policy_revision_requested", True),
        ("ready", "yes"),
        ("pid_start_time_ticks", False),
        ("state", "stopped"),
        ("state", None),
        ("instance_id", "other"),
        ("runtime_id", "other"),
    ],
)
def test_start_rejects_malformed_first_read_with_verified_second_read(tmp_path, monkeypatch, field, value):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "abc", agent_mode="daemon")
    _publish_test_agent_status(runtime, reconciled_project_ids=[])
    snapshot = readiness.capture_readiness_snapshot(runtime)
    status = readiness._status(runtime)
    monkeypatch.setattr(readiness, "_status", lambda _: {**status, field: value})
    result = readiness.evaluate_readiness(runtime, snapshot)
    assert not result["ready"]
    assert result["pid"] == os.getpid()
    if field == "inventory_revision":
        assert "agent_inventory_revision_pending" in result["reasons"]
    if field in {"state", "instance_id", "runtime_id", "pid_start_time_ticks"}:
        assert result["observed_policy_revision"] is None


def test_refused_start_does_not_report_dead_publication_as_running(tmp_path, capsys):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "abc", agent_mode="on_demand")
    _publish_test_agent_status(runtime, reconciled_project_ids=[])
    runtime.paths["pid"].unlink()
    args = ["--machine-runtime-root", str(runtime.root), "agent", "start"]
    assert main([*args, "--json"]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["pid"] is None and result["agent_state"] == "stopped"
    assert result["observed_policy_revision"] is None
    assert main(args) == 2
    assert "has not been observed running" in capsys.readouterr().out


@pytest.mark.parametrize("fault", ["same_pid", "read_error", "exited"])
def test_restart_keeps_only_matching_process_evidence(tmp_path, monkeypatch, capsys, fault):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "abc", agent_mode="daemon")
    _publish_test_agent_status(runtime, reconciled_project_ids=["unrelated"])
    child = SimpleNamespace(
        pid=os.getpid(),
        agent_instance_id="replacement",
        previous_pid=123,
        poll=lambda: 0 if fault == "exited" else None,
    )
    monkeypatch.setattr(local_handlers, "restart_machine_agent", lambda _: child)

    def unavailable(*args, **kwargs):
        raise OSError("status unavailable")

    if fault == "read_error":
        monkeypatch.setattr(local_handlers, "get_machine_agent_status", unavailable)
    args = ["--machine-runtime-root", str(runtime.root), "agent", "restart"]
    assert main([*args, "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert (result["pid"], result["previous_pid"]) == (child.pid, 123)
    assert result["is_running"] is (fault != "exited")
    assert result["agent_state"] == ("stopped" if fault == "exited" else "active")
    assert result["ready"] is None
    assert result["project_readiness"]["reason"] == "replacement_observation_unavailable"
    assert not result.get("reconciled_project_ids") and not result.get("readiness")
    assert "agent_version" not in result and "agent_instance_id" not in result
    if fault == "exited":
        assert main(args) == 0
        assert "exited" in capsys.readouterr().out.lower()


def test_restart_does_not_merge_a_second_real_replacement(tmp_path, monkeypatch, capsys):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "abc", agent_mode="daemon")
    observed = []

    def intervene(runtime, **options):
        original = lifecycle._active_machine_identity(runtime)
        assert options["expected_instance_id"] == original[1]
        second = lifecycle.restart_machine_agent(runtime)
        observed.append((original[0], second.pid))
        return lifecycle.get_machine_agent_status(runtime, **options)

    monkeypatch.setattr(local_handlers, "get_machine_agent_status", intervene)
    try:
        assert main(["--machine-runtime-root", str(runtime.root), "agent", "restart", "--json"]) == 0
        result = json.loads(capsys.readouterr().out)
        ((first, second),) = observed
        assert result["pid"] == first != second
        assert not result["is_running"] and result["agent_state"] == "stopped"
        assert result["ready"] is None and not result.get("readiness")
        assert lifecycle._active_machine_identity(runtime)[0] == second
    finally:
        lifecycle.stop_machine_agent(runtime)


@pytest.mark.parametrize("probe", [False, True])
@pytest.mark.parametrize("publication", [None, [], {"state": "active", "ready": True}])
def test_status_withholds_partial_publication_even_if_live(tmp_path, monkeypatch, publication, probe):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "abc", agent_mode="daemon")
    _publish_test_agent_status(runtime, reconciled_project_ids=[])
    read = lifecycle.read_json

    def partial(path, *args, **kwargs):
        if path == runtime.paths["agent"] / "status.json":
            return {"machine_agent": publication}
        return read(path, *args, **kwargs)

    monkeypatch.setattr(lifecycle, "read_json", partial)
    result = lifecycle.get_machine_agent_status(runtime, probe_local_pid=probe)
    assert result["is_running"] and result["pid"] == os.getpid()
    assert not result["ready"] and result["agent_version"] is None
    assert result["project_readiness"]["state"] == "inactive"


def test_failed_scoped_start_drops_sibling_evidence_from_previous_instance(tmp_path, monkeypatch):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "abc", agent_mode="daemon")
    for name in ("selected", "sibling"):
        project = tmp_path / name
        initialize_project(project)
        assert register_projects(runtime, [project])["projects"][0]["status"] == "registered"
    _, bindings = runtime.load_registry()
    selected, sibling = bindings
    _publish_test_agent_status(runtime, reconciled_project_ids=[item.project_id for item in bindings])
    snapshot = readiness.capture_readiness_snapshot(runtime, project_ids=[selected.project_id])
    pid, _, ticks = lifecycle._active_machine_identity(runtime)
    monkeypatch.setattr(readiness, "_active_machine_identity", lambda _: (pid, "next-instance", ticks))
    observation = readiness.evaluate_readiness(runtime, snapshot)
    assert not observation["ready"] and observation["observed_policy_revision"] is None
    assert observation["projects"][0]["reason"] == "initial_reconciliation_pending"
    assert observation["affected_projects"] == [
        {"path": str(sibling.shared_root.parent), "reason": "initial_reconciliation_pending"}
    ]
