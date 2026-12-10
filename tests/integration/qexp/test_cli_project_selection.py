from __future__ import annotations

import json
import shlex
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.cli.entrypoint import main

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _status(args: list[str], capsys) -> dict:
    assert main([*args, "--format=json"]) == 0
    return json.loads(capsys.readouterr().out)


def test_explicit_project_normalizes_directory_and_common_options_work_after_path(tmp_path: Path, capsys) -> None:
    project = tmp_path / "project"
    cfg = init_shared_root(project / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")

    result = _status(["project", "status", "--project", str(project)], capsys)

    assert result["project"]["path"] == str(project)
    assert result["project"]["selection_source"] == "explicit"
    assert cfg.shared_root == project / ".qexp"


def test_status_followups_execute_in_selected_machine_runtime(tmp_path: Path, monkeypatch, capsys) -> None:
    default = tmp_path / "machine A"
    selected = tmp_path / "machine B"
    project = tmp_path / "Project with spaces"
    monkeypatch.setenv("QEXP_MACHINE_RUNTIME_ROOT", str(default))
    for root, name in ((default, "machine-a"), (selected, "machine-b")):
        _status(["--machine-runtime-root", str(root), "agent", "init", "--machine", name], capsys)
    _status(["project", "init", str(project)], capsys)

    args = ["--machine-runtime-root", str(selected), "--project", str(project), "project", "status"]
    payload = _status(args, capsys)
    actions = payload["next_actions"]
    assert main(args) == 0
    human = capsys.readouterr().out
    assert payload["primary_action"]["command"] == actions[0]
    assert human.count(actions[0]) == 1
    assert all(command not in human for command in actions[1:])
    register = shlex.split(actions[0])
    assert register == ["qexp", "--machine-runtime-root", str(selected), "project", "register", str(project)]
    _status(register[1:], capsys)
    assert _status(args, capsys)["local_participation"]["state"] == "registered"
    assert (
        _status(["--project", str(project), "project", "status"], capsys)["local_participation"]["state"]
        == "unregistered"
    )

    diagnostics = next(shlex.split(command) for command in actions if "diagnostics" in shlex.split(command))
    assert diagnostics[-2:] == ["--project-id", payload["project"]["project_id"]]
    assert _status(diagnostics[1:], capsys)["machine_runtime_root"] == str(selected)


def test_project_selection_precedence_is_explicit_environment_cwd_then_saved(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    explicit = init_shared_root(tmp_path / "explicit" / ".qexp", "gpu-1", runtime_root=tmp_path / "r1")
    environment = init_shared_root(tmp_path / "environment" / ".qexp", "gpu-1", runtime_root=tmp_path / "r2")
    cwd = init_shared_root(tmp_path / "cwd" / ".qexp", "gpu-1", runtime_root=tmp_path / "r3")
    saved = init_shared_root(tmp_path / "saved" / ".qexp", "gpu-1", runtime_root=tmp_path / "r4")
    context_path = tmp_path / "context.json"
    monkeypatch.setattr("qqtools.plugins.qexp.saved_context._CONTEXT_PATH", context_path)
    assert main(["use", "--project", str(saved.shared_root)]) == 0
    capsys.readouterr()
    nested = cwd.project_root / "nested"
    nested.mkdir()
    monkeypatch.chdir(nested)
    monkeypatch.setenv("QEXP_SHARED_ROOT", str(environment.project_root))

    selected = _status(["--project", str(explicit.project_root), "project", "status"], capsys)
    assert selected["project"]["path"] == str(explicit.project_root)
    assert selected["project"]["selection_source"] == "explicit"
    environment_selected = _status(["project", "status"], capsys)
    assert environment_selected["project"]["path"] == str(environment.project_root)
    assert environment_selected["project"]["selection_source"] == "environment"
    monkeypatch.delenv("QEXP_SHARED_ROOT")
    cwd_selected = _status(["project", "status"], capsys)
    assert cwd_selected["project"]["path"] == str(cwd.project_root)
    assert cwd_selected["project"]["selection_source"] == "cwd"
    monkeypatch.chdir(tmp_path)
    saved_selected = _status(["project", "status"], capsys)
    assert saved_selected["project"]["path"] == str(saved.project_root)
    assert saved_selected["project"]["selection_source"] == "saved"


def test_malformed_nearest_project_does_not_fall_through_to_ancestor(tmp_path: Path, monkeypatch, capsys) -> None:
    init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    child = tmp_path / "child"
    malformed = child / ".qexp"
    malformed.mkdir(parents=True)
    monkeypatch.chdir(child)

    assert main(["project", "status", "--format=json"]) != 0
    output = capsys.readouterr()
    error = json.loads(output.out)["error"]
    assert not output.err
    assert error["code"] == "invalid_argument"
    assert str(malformed) in error["message"]
    assert "expected schema 7" in error["message"]


def test_equal_common_duplicates_normalize_and_conflicting_duplicates_fail(tmp_path: Path, capsys) -> None:
    first = init_shared_root(tmp_path / "first" / ".qexp", "gpu-1", runtime_root=tmp_path / "r1")
    second = init_shared_root(tmp_path / "second" / ".qexp", "gpu-1", runtime_root=tmp_path / "r2")

    assert (
        main(
            [
                "--project",
                str(first.project_root),
                "project",
                "status",
                "--project",
                str(first.shared_root),
                "--format=json",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        main(
            [
                "--project",
                str(first.project_root),
                "project",
                "status",
                "--project",
                str(second.project_root),
                "--format=json",
            ]
        )
        == 2
    )
    output = capsys.readouterr()
    assert "conflict" in (output.out + output.err).lower()


@pytest.mark.parametrize(
    ("section", "options"),
    [
        ("lease", ["--ttl", "90"]),
        ("progress", ["--interval", "45"]),
        ("tmux", ["--enabled"]),
        ("launch-handoff", ["--timeout", "20"]),
    ],
)
@pytest.mark.parametrize("action", ["set", "reset"])
def test_project_config_mutations_require_verified_binding(
    tmp_path: Path, capsys, section: str, options: list[str], action: str
) -> None:
    cfg = init_shared_root(tmp_path / section / ".qexp", "gpu-1", runtime_root=tmp_path / section / "runtime")
    machine_runtime = tmp_path / section / f"unbound-{action}"
    argv = [
        "--project",
        str(cfg.shared_root),
        "--machine-runtime-root",
        str(machine_runtime),
        "project",
        "config",
        action,
        section,
        "--format=json",
    ]
    if action == "set":
        argv.extend(options)

    assert main(argv) == 2
    output = capsys.readouterr()
    assert not output.err
    error = json.loads(output.out)["error"]
    assert error["code"] == "invalid_argument"
    assert "qexp project register" in error["message"]


def test_agent_config_reset_rejects_without_resolving_a_project(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)

    assert main(["project", "config", "reset", "agent", "--format=json"]) == 2

    output = capsys.readouterr()
    assert not output.err
    error = json.loads(output.out)["error"]
    assert error["code"] == "invalid_argument"
    assert "agent" in error["message"]


@pytest.mark.parametrize(
    "argv",
    [
        ["--machine-runtime-root", "/tmp/ignored", "use", "--show"],
        ["use", "--show", "--machine-runtime-root", "/tmp/ignored"],
    ],
)
def test_use_rejects_machine_runtime_scope_options(argv: list[str], capsys) -> None:
    assert main(argv) == 2
    assert "accepts only --project, --show, or --clear" in capsys.readouterr().err


@pytest.mark.parametrize("action", ["check", "repair", "clean"])
@pytest.mark.parametrize("source", ["environment", "cwd", "saved"])
def test_admin_maintenance_requires_explicit_project_even_with_fallback_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
    action: str,
    source: str,
) -> None:
    cfg = init_shared_root(tmp_path / source / ".qexp", "gpu-1", runtime_root=tmp_path / source / "runtime")
    if source == "environment":
        monkeypatch.setenv("QEXP_SHARED_ROOT", str(cfg.shared_root))
    elif source == "cwd":
        monkeypatch.chdir(cfg.project_root)
    else:
        context_path = tmp_path / "context.json"
        monkeypatch.setattr("qqtools.plugins.qexp.saved_context._CONTEXT_PATH", context_path)
        assert main(["use", "--project", str(cfg.shared_root)]) == 0
        capsys.readouterr()

    assert main(["admin", action, "--format=json"]) == 2
    output = capsys.readouterr()
    assert not output.err
    assert json.loads(output.out)["error"]["message"] == f"admin {action} requires explicit --project PATH."


@pytest.mark.parametrize("argv", [["wait", "--format=json"], ["wait", "task-1", "--timeout=bad", "--format=json"]])
def test_task_wait_json_input_errors_keep_fixed_schema(argv: list[str], capsys) -> None:
    assert main(argv) == 2

    output = capsys.readouterr()
    assert not output.err
    result = json.loads(output.out)
    assert set(result) == {
        "schema_version",
        "task_id",
        "project",
        "selected_attempt_number",
        "selected_attempt_id",
        "outcome",
        "reason",
        "task_exit_code",
        "error",
    }
    assert result["outcome"] == "invalid_input"
    assert result["error"]["code"] == "invalid_input"


@pytest.mark.parametrize(
    ("args", "is_wait"),
    [
        (["group", "show", "wait"], False),
        (["--project", "wait", "group", "show", "g"], False),
        (["show", "wait"], False),
        (["wait", "task-1"], True),
        (["--project", "proj", "wait", "task-1"], True),
    ],
)
def test_wait_parse_errors_follow_selected_command(args, is_wait, capsys):
    assert main([*args, "--unknown", "--format=json"]) == 2
    result = json.loads(capsys.readouterr().out)
    if is_wait:
        assert result["task_id"] == "task-1"
        assert result["error"]["code"] == "invalid_input"
    else:
        assert set(result) == {"error"}
        assert result["error"]["code"] == "invalid_argument"
