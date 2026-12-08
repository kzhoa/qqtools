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
    initialize_machine(runtime, "g3")
    project = tmp_path / "shared" / "experiment"
    initialize_project(project)
    register_projects(runtime, [project], machine_name="g2")
    alias = tmp_path / "operator path"
    alias.symlink_to(project, target_is_directory=True)
    monkeypatch.chdir(alias)
    cli = Journey("project", "status", "ps")
    assert cli("project", "disable").code == 0
    monkeypatch.chdir(tmp_path)
    assert cli("project", "enable", str(alias)).code == 0
    result = cli("project", "binding", "experiment", "--json")
    assert result.code == 0 and json.loads(result.out)["project_id"] == runtime.load_registry()[1][0].project_id
    for command in ("ps", "status"):
        observed = cli(command, "-p", str(alias))
        assert observed.code == 0, observed
        if command == "ps":
            assert any(line.startswith("Machine: g2") and "g3" in line for line in observed.out.splitlines()), observed
        else:
            assert f"Project: {project} (bound as g2" in observed.out, observed
            assert any(line.startswith("Agent:") and "g3" in line for line in observed.out.splitlines()), observed
    missing = cli("project", "disable", "mistyped")
    assert missing.code != 0 and str(project) in missing.err


def test_disabled_binding_with_reservation_displays_draining(tmp_path, monkeypatch):
    runtime = MachineRuntime()
    initialize_machine(runtime, "g3")
    project = tmp_path / "experiment"
    initialize_project(project)
    register_projects(runtime, [project], machine_name="g2")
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
