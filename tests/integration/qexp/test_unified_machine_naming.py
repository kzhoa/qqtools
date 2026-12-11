"""One MachineRuntime uses one machine name for every Project."""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent.config import AgentConfig, _write_locked, load_agent_config
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine, initialize_project, register_projects
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _cli(runtime: MachineRuntime, *args: str) -> list[str]:
    return ["--machine-runtime-root", str(runtime.root), *args]


def _json(capsys: pytest.CaptureFixture[str]) -> dict:
    return json.loads(capsys.readouterr().out)


@pytest.fixture
def enrolled(tmp_path: Path) -> tuple[MachineRuntime, Path]:
    runtime = MachineRuntime(tmp_path / "runtime")
    initialize_machine(runtime, "g2")
    project = tmp_path / "Lie former"
    initialize_project(project)
    assert register_projects(runtime, [project])["projects"][0]["status"] == "registered"
    return runtime, project


def _diverge(runtime: MachineRuntime, name: str) -> None:
    """Reproduce a qexp 1.4.0 runtime renamed after its Project bindings froze."""
    current = load_agent_config(runtime)
    _write_locked(runtime, AgentConfig(name, current.agent_mode, revision=current.revision + 1))


def test_every_surface_reports_the_registered_machine_name(enrolled, capsys, monkeypatch) -> None:
    runtime, project = enrolled
    monkeypatch.setattr("qqtools.plugins.qexp.cli.submission.ensure_local_agent_active", lambda *args, **kwargs: False)

    assert main(_cli(runtime, "run", "-p", str(project), "--no-activate", "--", "echo", "ok")) == 0
    assert "· g2" in capsys.readouterr().out
    assert main(_cli(runtime, "ps", "-p", str(project))) == 0
    assert "Machine: g2" in capsys.readouterr().out
    assert main(_cli(runtime, "agent", "status")) == 0
    assert "Agent stopped on g2" in capsys.readouterr().out
    assert main(_cli(runtime, "admin", "binding", str(project), "--format=json")) == 0
    binding = _json(capsys)
    assert binding["machine_name"] == binding["local_registry"]["machine_name"] == "g2"
    assert binding["shared_registration"]["machine_name"] == "g2"
    assert binding["convergence"]["status"] == "converged"
    assert "name_source" not in binding["local_inventory"]


def test_diverged_binding_is_blocked_with_exact_repair_commands(enrolled, capsys, monkeypatch) -> None:
    runtime, project = enrolled
    _diverge(runtime, "g3")
    monkeypatch.setattr("qqtools.plugins.qexp.cli.submission.ensure_local_agent_active", lambda *args, **kwargs: False)

    # Writes fail before a Task can land in a queue no agent claims under the displayed name.
    assert main(_cli(runtime, "run", "-p", str(project), "--no-activate", "--format=json", "--", "echo")) == 1
    error = _json(capsys)["error"]
    assert "registered as 'g2'" in error["message"] and "named 'g3'" in error["message"]
    next_action = error["next_action"]
    assert shlex.split(next_action) == ["qexp", *_cli(runtime, "admin", "binding", str(project))]
    assert main(_cli(runtime, "run", "-p", str(project), "--no-activate", "--", "echo")) == 1
    run_error = capsys.readouterr().err
    assert f"Next: {next_action}" in run_error
    assert not list((project / ".qexp" / "tasks").glob("*.json"))

    assert main(_cli(runtime, "project", "list", "--format=json")) == 0
    listed = _json(capsys)["projects"][0]
    assert listed["status"] == "name_mismatch"
    assert listed["machine_name"] == "g2"
    assert listed["name_mismatch"]["machine_name"] == "g3"

    assert main(_cli(runtime, "admin", "binding", str(project), "--format=json")) == 0
    binding = _json(capsys)
    assert binding["machine_name"] == "g3"
    assert binding["convergence"] == {
        "status": "name_mismatch",
        "write_eligible": False,
        "reasons": ["binding_machine_name_mismatch"],
    }
    commands = binding["name_mismatch"]["repair_commands"]
    assert [shlex.split(command) for command in commands] == [
        ["qexp", *_cli(runtime, "agent", "name", "--set-to", "g2")],
        ["qexp", *_cli(runtime, "project", "disable", str(project))],
        ["qexp", *_cli(runtime, "project", "drain", str(project), "--wait")],
        ["qexp", *_cli(runtime, "project", "remove", str(project))],
        ["qexp", *_cli(runtime, "project", "register", str(project))],
    ]
    assert listed["name_mismatch"]["repair_commands"] == commands
    assert binding["name_mismatch"]["repair_note"].startswith("Choose one repair option.")
    _assert_repair_options(error["message"], commands)
    _assert_repair_options(run_error, commands)

    assert main(_cli(runtime, "agent", "status", "--format=json")) == 0
    status = _json(capsys)
    assert status["projects"][0]["status"] == "name_mismatch"
    assert status["projects"][0]["name_mismatch"]["repair_commands"] == commands
    for args in (
        ("agent", "status"),
        ("ps", "-p", str(project)),
        ("admin", "binding", str(project)),
        ("project", "list"),
        ("project", "list", "--details"),
    ):
        assert main(_cli(runtime, *args)) == 0
        human = capsys.readouterr().out
        _assert_repair_options(human, commands)
        if args[:2] == ("project", "list"):
            assert "Next:" not in human
        elif args[:2] == ("agent", "status"):
            assert "Agent stopped on g3" in human

    assert main(_cli(runtime, "project", "register", str(project), "--format=json")) == 2
    registration = _json(capsys)["projects"][0]
    assert registration["status"] == "name_mismatch"
    assert registration["name_mismatch"]["repair_commands"] == commands
    assert main(_cli(runtime, "project", "register", str(project))) == 2
    human = capsys.readouterr().out
    table_end = human.index("Blocked: Project")
    assert "Binding uses a different name" in human[:table_end]
    assert "Dispatch and Project changes are blocked" not in human[:table_end]
    _assert_repair_options(human[table_end:], commands)

    assert main(_cli(runtime, "project", "enable", str(project), "--format=json")) == 1
    assert "registered as 'g2'" in _json(capsys)["error"]["message"]

    # Restoring the name the bindings use is the zero-downtime repair.
    assert main(_cli(runtime, "agent", "name", "--set-to", "g2", "--format=json")) == 0
    assert _json(capsys)["agent_name"] == "g2"
    assert main(_cli(runtime, "project", "list", "--format=json")) == 0
    assert _json(capsys)["projects"][0]["status"] == "registered"


def _assert_repair_options(text: str, commands: list[str]) -> None:
    assert text.count("Choose one repair option:") == 1
    restore, reregister = text.split("2. Keep the current name.", 1)
    assert "1. Restore the name" in restore
    assert commands[0] in restore
    assert all(command not in restore for command in commands[1:])
    assert [reregister.index(command) for command in commands[1:]] == sorted(
        reregister.index(command) for command in commands[1:]
    )


def test_reregister_repair_commands_work_in_order(enrolled, capsys) -> None:
    runtime, project = enrolled
    _diverge(runtime, "g3")
    assert main(_cli(runtime, "project", "list", "--format=json")) == 0
    _, *commands = _json(capsys)["projects"][0]["name_mismatch"]["repair_commands"]
    for command in commands:
        assert main(shlex.split(command)[1:]) == 0, command
        capsys.readouterr()
    assert main(_cli(runtime, "project", "list", "--format=json")) == 0
    item = _json(capsys)["projects"][0]
    assert (item["status"], item["machine_name"]) == ("registered", "g3")


def test_rename_is_refused_while_any_binding_uses_another_name(enrolled, tmp_path, capsys) -> None:
    runtime, first = enrolled
    second = tmp_path / "second"
    initialize_project(second)
    register_projects(runtime, [second])

    assert main(_cli(runtime, "agent", "name", "--set-to", "g9", "--format=json")) == 1
    message = _json(capsys)["error"]["message"]
    assert "registered as 'g2'" in message
    assert load_agent_config(runtime).name == "g2"
    assert main(_cli(runtime, "agent", "config", "set", "--name", "g9", "--format=json")) != 0
    capsys.readouterr()
    assert load_agent_config(runtime).name == "g2"

    commands = [shlex.split(line)[1:] for line in message.splitlines()[1:]]
    expected = [
        _cli(runtime, "project", action, str(project), *options)
        for project in (first, second)
        for action, options in (("disable", ()), ("drain", ("--wait",)), ("remove", ()))
    ]
    expected.append(_cli(runtime, "agent", "name", "--set-to", "g9"))
    expected.extend(_cli(runtime, "project", "register", str(project)) for project in (first, second))
    assert commands == expected
    for command in commands:
        assert main(command) == 0, command
        capsys.readouterr()
    assert load_agent_config(runtime).name == "g9"


def test_expired_remote_home_warns_in_preview_json_and_human_output(enrolled, tmp_path, capsys, monkeypatch) -> None:
    runtime, project = enrolled
    peer = MachineRuntime(tmp_path / "peer")
    initialize_machine(peer, "g3")
    register_projects(peer, [project])
    registration_path = project / ".qexp" / "machines" / "g3" / "registration.json"
    record = read_json(registration_path)
    record["registration"]["eligibility_expires_at"] = "2000-01-01T00:00:00Z"
    atomic_replace(registration_path, record)
    monkeypatch.setattr("qqtools.plugins.qexp.cli.submission.ensure_local_agent_active", lambda *args, **kwargs: False)
    submit = ("run", "-p", str(project), "--no-activate", "--home-machine", "g3")

    assert main(_cli(runtime, *submit, "--dry-run", "--format=json", "--", "echo", "ok")) == 0
    gaps = _json(capsys)["preview"]["evidence_gaps"]
    assert gaps == [
        "home machine 'g3' has no write-eligible Project registration (expired); "
        "no agent claims its home queue until that machine registers again"
    ]
    assert main(_cli(runtime, *submit, "--dry-run", "--", "echo", "ok")) == 0
    preview = capsys.readouterr().out
    assert "Warning: home machine 'g3'" in preview
    assert "--home-machine current before submitting" in preview
    assert "Evidence gaps:" not in preview

    assert main(_cli(runtime, *submit, "--format=json", "--", "echo", "ok")) == 0
    payload = _json(capsys)
    assert payload["schema_version"] == 1
    readiness = payload["scheduling_readiness"][0]
    assert (readiness["status"], readiness["reason"]) == ("blocked", "home_machine_ineligible")
    assert "--home-machine current" in readiness["next_action"]

    assert main(_cli(runtime, *submit, "--", "echo", "ok")) == 0
    human = capsys.readouterr().out
    assert "· g3" in human
    assert "Warning: The Task's home machine 'g3' has no write-eligible Project registration (expired)" in human
    assert re.search(r"^Next: qexp .*show ", human, re.MULTILINE)
    assert " logs " not in human
