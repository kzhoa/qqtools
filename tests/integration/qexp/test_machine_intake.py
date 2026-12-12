"""End-to-end local readiness contracts, independent of shared Project access."""

from __future__ import annotations

import json
import os
import shlex
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import (
    initialize_machine,
    initialize_project,
    register_projects,
    set_project_enablement,
)
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runtime = MachineRuntime(tmp_path / "machine root")
    initialize_machine(runtime, "g1", agent_mode="daemon")
    return runtime


def run(runtime, capsys, *args, code=0):
    actual = main(["--machine-runtime-root", str(runtime.root), *args])
    text = capsys.readouterr()
    assert actual == code, text
    return text.out


def test_empty_machine_and_stale_context(runtime, monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("QEXP_SHARED_ROOT", str(tmp_path / "no-longer-mounted"))
    assert "qexp up" in run(runtime, capsys, "status")
    report = json.loads(run(runtime, capsys, "status", "--check", "--json", code=1))
    assert report["intake"] == "inactive" and report["check"]["passed"] is False
    assert json.loads(run(runtime, capsys, "doctor", "--json"))["kind"] == "machine_doctor"
    fresh = MachineRuntime(tmp_path / "new")
    assert "agent init" in run(fresh, capsys, "status")
    assert not fresh.root.exists()


@pytest.mark.parametrize("fault", ["v1", "inventory", "registry", "duplicate"])
def test_roster_failure_replay(runtime, capsys, tmp_path, fault):
    project = tmp_path / "a project"
    initialize_project(project)
    register_projects(runtime, [project])
    path = runtime.paths["registry" if fault == "registry" else "inventory"]
    value = read_json(path)
    if fault == "v1":
        value["inventory"]["version"] = 1
        atomic_replace(path, value)
    elif fault == "duplicate":
        value["inventory"]["entries"] *= 2
        atomic_replace(path, value)
    else:
        path.write_text("{secret")
    before = path.read_bytes()
    status = json.loads(run(runtime, capsys, "status", "--json", "--expect-machine", "g1"))
    assert status["requires_action"] and not status["roster_known"]
    assert status["issues"][0]["code"] == {"v1": "unsupported_version", "duplicate": "duplicate_identity"}.get(
        fault, "invalid_json"
    )
    assert "secret" not in json.dumps(status)
    assert "FAILED" in run(runtime, capsys, "status", "--check", code=1)
    _, *command = shlex.split(status["next_action"])
    assert "--expect-machine" in command and str(runtime.root) in command
    assert main(command) == 1
    out = capsys.readouterr().out
    assert str(path) in out and "ls -ld" not in out
    if fault == "v1":
        for args in [("status",), ("agent", "status"), ("project", "status", "-p", str(project))]:
            out = run(runtime, capsys, *args)
            assert "v1" in out and "v2" in out and "ls -ld" not in out
    assert path.read_bytes() == before


def test_status_never_probes_project_paths(runtime, tmp_path, monkeypatch, capsys):
    project = tmp_path / "physical project"
    initialize_project(project)
    register_projects(runtime, [project])
    alias = tmp_path / "symlink"
    alias.symlink_to(project, target_is_directory=True)
    (project / "src").mkdir()
    monkeypatch.chdir(alias / "src")
    monkeypatch.setenv("PWD", str(alias / "src"))

    def guard(fn):
        def wrapped(path, *args, **kwargs):
            if isinstance(path, (str, Path)):
                absolute = Path(os.path.abspath(path))
                assert not any(absolute.is_relative_to(p) for p in (project, alias)), (fn, path)
            return fn(path, *args, **kwargs)

        return wrapped

    with monkeypatch.context() as io_guard:
        for fn in ("stat", "lstat", "open", "listdir", "scandir", "readlink"):
            io_guard.setattr(os, fn, guard(getattr(os, fn)))
        io_guard.setattr(Path, "open", guard(Path.open))
        for selector in (None, ".", "./", "..", "./sub", str(project)):
            args = ["-p", selector] if selector else []
            report = json.loads(run(runtime, capsys, "status", "--json", "--check", *args, code=1))
            assert report["project"]["path"] == str(project)
            assert report["scope"] == ("project" if selector else "machine")
        text = run(runtime, capsys, "status", "--details")
        assert "agent start" in text and "physical project" in text
        assert main(["status", "--machine-runtime-root", str(runtime.root), "-p", str(alias)]) == 2
        assert "locally registered" in capsys.readouterr().err


def test_missing_directory_offers_disable_not_removal(runtime, tmp_path, capsys):
    root = tmp_path / "retired project"
    initialize_project(root)
    register_projects(runtime, [root])
    root.rename(tmp_path / "offline")
    result = json.loads(run(runtime, capsys, "doctor", "-p", str(root), "--json", code=1))
    assert result["kind"] == "project_doctor" and result["enabled"] is True
    action = next(i["command"] for i in result["findings"] if i["code"] == "optional_disable")
    assert shlex.split(action)[-3:] == ["project", "disable", str(root)]
    assert main(shlex.split(action)[1:]) == 0
    capsys.readouterr()
    text = run(runtime, capsys, "status")
    assert "No enabled projects" in text and "qexp up" not in text
    assert "Action required" not in text


def test_live_agent_and_broken_sibling(runtime, tmp_path, capsys, monkeypatch, checkout_subprocess_env):
    from qqtools.plugins.qexp.agent.lifecycle import start_machine_agent, stop_machine_agent
    from tests.helpers.qexp.lifecycle import wait_until

    monkeypatch.setenv("PYTHONPATH", checkout_subprocess_env["PYTHONPATH"])
    monkeypatch.setenv("QEXP_VISIBLE_GPUS", "0")
    a, b = tmp_path / "project A", tmp_path / "project B"
    for directory in (a, b):
        initialize_project(directory)
    register_projects(runtime, [a, b])
    monkeypatch.chdir(a)
    process = start_machine_agent(runtime, available_gpus=[0], loop_interval=0.1)
    try:

        def healthy():
            report = json.loads(run(runtime, capsys, "status", "--json"))
            return report["intake"] == "ready" and not report["requires_action"]

        wait_until("both Projects ready", healthy, timeout=30)
        report = json.loads(run(runtime, capsys, "status", "--check", "--json"))
        assert report["check"]["passed"] and report["project"]["path"] == str(a)
        assert report["scope"] == "machine"
        with monkeypatch.context() as patch:
            from qqtools.plugins.qexp.agent import intake

            read_recovery = intake.read_scheduler_recovery

            def blocked(*args, **kwargs):
                return {**read_recovery(*args, **kwargs), "state": "blocked"}

            patch.setattr(intake, "read_scheduler_recovery", blocked)
            report = json.loads(run(runtime, capsys, "status", "--check", "--json", code=1))
            assert report["intake"] == "ready" and report["requires_action"]
            assert not report["check"]["passed"] and "action required" in report["check"]["reason"]
            doc = json.loads(run(runtime, capsys, "doctor", "--json", code=1))
            assert doc["kind"] == "project_doctor"
            assert doc["next_action"] and "agent diagnostics repair --dry-run" in doc["next_action"]
        with monkeypatch.context() as patch:
            from qqtools.plugins.qexp.agent import scheduler_diagnostics

            orig_summary_and_faults = scheduler_diagnostics.SchedulerDiagnosticStore.summary_and_intake_faults

            def pending_summary(self):
                summary, faults = orig_summary_and_faults(self)
                return {**summary, "reason": "recovery_pending"}, faults

            patch.setattr(scheduler_diagnostics.SchedulerDiagnosticStore, "summary_and_intake_faults", pending_summary)
            report = json.loads(run(runtime, capsys, "status", "--check", "--json", code=1))
            assert report["intake"] == "unknown" and not report["requires_action"]
            assert report["recovery"] == "waiting" and not report["issues"]
            assert report["next_action"] is None
            text = run(runtime, capsys, "status")
            assert "Action required" not in text and "Waiting for fresh scheduling observations" in text
        binding = runtime.resolve_project_binding(b / ".qexp")
        receipt = runtime.project_paths(binding.project_id)["root"] / "snapshot-observation.json"
        original = read_json(receipt)
        with monkeypatch.context() as patch:
            from qqtools.plugins.qexp.agent import intake_evidence

            read = intake_evidence.read_json_limited

            def stale(path, **kwargs):
                if path == receipt:
                    return {
                        "snapshot_observation": {
                            **original["snapshot_observation"],
                            "snapshot_at": "2020-01-01T00:00:00Z",
                        }
                    }
                return read(path, **kwargs)

            patch.setattr(intake_evidence, "read_json_limited", stale)
            text = run(runtime, capsys, "status")
            assert "1 of 2 projects ready" in text and "project A · Ready to accept tasks" in text
            assert "Machine check: FAILED" in run(runtime, capsys, "status", "--check", code=1)
            assert "Project check: PASSED" in run(runtime, capsys, "status", "--check", "-p", ".")
    finally:
        stop_machine_agent(runtime)
        process.wait(timeout=10)


def test_status_path_selection_and_machine_guard(runtime, capsys):
    from qqtools.plugins.qexp.agent.intake import match_project

    root = {"path": "/work/p"}
    nested = {"path": "/work/p/sub"}
    projects = [root, nested]
    assert match_project(projects, "sub", Path("/work/p")) is nested
    assert match_project(projects, None, Path("/work/p-backup")) is None
    assert match_project(projects + [nested], None, Path("/work/p/sub")) is None
    assert match_project(projects, ".", None) is None
    assert match_project(projects, "/work/p/sub", None) is nested
    for cmd in ("status", "doctor"):
        assert main([cmd, "--machine-runtime-root", str(runtime.root), "--expect-machine", "wrong"]) == 2
        assert "--expect-machine" in capsys.readouterr().err


def test_disabled_project_with_machine_issue_uses_next_label(runtime, tmp_path, monkeypatch, capsys):
    project = tmp_path / "paused"
    initialize_project(project)
    register_projects(runtime, [project])
    set_project_enablement(runtime, project, enabled=False)
    runtime.paths["registration_transaction"].write_text("{}")
    monkeypatch.chdir(project)
    text = run(runtime, capsys, "status")
    assert "To accept tasks for this project:" not in text
    assert "Next:" in text and "doctor" in text


def test_malformed_registry_blocked_and_unavailable_cwd_guidance(runtime, tmp_path, monkeypatch, capsys):
    project = tmp_path / "proj"
    initialize_project(project)
    register_projects(runtime, [project])
    with monkeypatch.context() as patch:
        patch.setattr(os, "getcwd", lambda: (_ for _ in ()).throw(FileNotFoundError("gone")))
        assert main(["status", "--machine-runtime-root", str(runtime.root), "-p", "."]) == 2
        err = capsys.readouterr().err
        assert "absolute registered Project path" in err and "doctor -p ." not in err
    registry_path = runtime.paths["registry"]
    raw = read_json(registry_path)
    raw["registry"]["bindings"] = "bad"
    atomic_replace(registry_path, raw)
    report = json.loads(run(runtime, capsys, "status", "--json"))
    assert report["intake"] == "blocked" and report["issues"][0]["code"] == "malformed_record"
