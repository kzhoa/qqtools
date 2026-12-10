"""Selection and display of this runtime's binding through the public CLI."""

import json

import pytest

from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine, initialize_project, register_projects
from qqtools.plugins.qexp.runtime.store import atomic_replace
from tests.helpers.qexp.porcelain_journey import Journey

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def test_cwd_symlink_and_unique_basename_select_same_binding(tmp_path, monkeypatch):
    runtime = MachineRuntime()
    initialize_machine(runtime, "g2")
    project = tmp_path / "shared" / "experiment"
    initialize_project(project)
    register_projects(runtime, [project])
    alias = tmp_path / "operator path"
    alias.symlink_to(project, target_is_directory=True)
    monkeypatch.chdir(alias)
    cli = Journey("project", "admin", "ps")
    assert cli("project", "disable").code == 0
    monkeypatch.chdir(tmp_path)
    assert cli("project", "enable", str(alias)).code == 0
    result = cli("admin", "binding", "experiment", "--json")
    assert result.code == 0 and json.loads(result.out)["project_id"] == runtime.load_registry()[1][0].project_id
    for args in (("ps", "-p", str(alias)), ("project", "status", "-p", str(alias))):
        observed = cli(*args)
        assert observed.code == 0, observed
        if args[0] == "ps":
            assert any(line.startswith("Machine: g2") for line in observed.out.splitlines()), observed
        else:
            assert f"Project: {project} (bound as g2" in observed.out, observed
            assert any(line.startswith("Agent:") and "g2" in line for line in observed.out.splitlines()), observed
    missing = cli("project", "disable", "mistyped")
    assert missing.code != 0 and str(project) in missing.err


def test_disabled_binding_with_reservation_displays_draining(tmp_path, monkeypatch):
    runtime = MachineRuntime()
    initialize_machine(runtime, "g2")
    project = tmp_path / "experiment"
    initialize_project(project)
    register_projects(runtime, [project])
    monkeypatch.chdir(project)
    cli = Journey("project", "ps")
    assert cli("project", "disable").code == 0
    (binding,) = runtime.load_registry()[1]
    reservation = runtime.paths["cpu_active"] / "cpu-pending.json"
    atomic_replace(reservation, {"reservation": {"reservation_id": "cpu-pending", "project_id": binding.project_id}})
    for command in (("project", "list"), ("ps",)):
        result = cli(*command)
        assert result.code == 0 and "draining" in result.out.lower(), result
    assert reservation.exists()


def test_expired_enable_remediation_replays_without_input(tmp_path):
    import shlex

    from qqtools.plugins.qexp.runtime.store import read_json

    runtime = MachineRuntime()
    initialize_machine(runtime, "g2")
    project = tmp_path / "training"
    initialize_project(project)
    register_projects(runtime, [project])
    cli = Journey("project")
    assert cli("project", "disable", str(project)).code == 0
    path = project / ".qexp/machines/g2/registration.json"
    document = read_json(path)
    document["registration"]["eligibility_expires_at"] = "2000-01-01T00:00:00Z"
    atomic_replace(path, document)
    error = cli("project", "enable", str(project), "--json", "--no-input")
    assert error.code == 1
    payload = json.loads(error.out)["error"]
    assert payload["code"] == "registration_expired"
    _, *scope, command, action, selector, confirm = shlex.split(payload["remediation"][0]["command"])
    assert command == "project" and confirm == "--yes"
    assert cli(command, action, selector, confirm, globals=tuple(scope)).code == 0
    assert runtime.registration_status(runtime.load_registry()[1][0])["write_eligible"]


def test_project_list_marks_saved_default_context_and_ignores_corrupt_context(tmp_path, monkeypatch):
    from qqtools.plugins.qexp import saved_context

    monkeypatch.setattr(saved_context, "_CONTEXT_PATH", tmp_path / "qexp-context.json")
    runtime = MachineRuntime()
    initialize_machine(runtime, "g2")
    proj_a = tmp_path / "proj-a"
    proj_b = tmp_path / "proj-b"
    initialize_project(proj_a)
    initialize_project(proj_b)
    register_projects(runtime, [proj_a, proj_b])

    cli = Journey("project", "use")
    assert cli("use", str(proj_b)).code == 0
    listed = cli("project", "list")
    assert listed.code == 0, listed
    assert f"* {proj_b}" in listed.out
    assert "default context" in listed.out
    assert f"* {proj_a}" not in listed.out

    # Best-effort context load: malformed context file must not break `project list`.
    saved_context._CONTEXT_PATH.write_text("{corrupt", encoding="utf-8")
    listed_corrupt = cli("project", "list")
    assert listed_corrupt.code == 0, listed_corrupt
    assert "default context" not in listed_corrupt.out
