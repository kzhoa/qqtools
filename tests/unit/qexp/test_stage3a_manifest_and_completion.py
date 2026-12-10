"""Unit tests for Stage 3A: manifest shlex command/--only/--deps and shell completion."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine, register_projects
from qqtools.plugins.qexp.cli.completion import complete_command_line, render_completion_script
from qqtools.plugins.qexp.cli.parser import _split_run_argv
from qqtools.plugins.qexp.manifest import parse_submission_manifest


def test_manifest_accepts_shlex_string_command_and_rejects_malformed_or_empty(tmp_path: Path) -> None:
    doc = {
        "tasks": [
            {"key": "a", "command": "python -m train --lr 1e-3 --note 'hello world'"},
        ]
    }
    norm = parse_submission_manifest(tmp_path / "runs.yaml", document=doc)
    assert norm.specs[0]["command"] == ["python", "-m", "train", "--lr", "1e-3", "--note", "hello world"]

    for bad_cmd in ("", "   ", "python 'unclosed", 123):
        with pytest.raises(ValueError):
            parse_submission_manifest(tmp_path / "runs.yaml", document={"tasks": [{"command": bad_cmd}]})


def test_manifest_only_and_deps_modes(tmp_path: Path) -> None:
    doc = {
        "tasks": [
            {"key": "data_prep", "command": "echo prep"},
            {"key": "train_a", "depends_on_keys": ["data_prep"], "command": "echo train_a"},
            {"key": "train_b", "depends_on_keys": ["data_prep"], "command": "echo train_b"},
            {"key": "eval_a", "depends_on_keys": ["train_a"], "command": "echo eval_a"},
        ]
    }
    # Default fail mode rejects omitted upstream dependencies cleanly.
    with pytest.raises(ValueError, match="--deps include"):
        parse_submission_manifest(tmp_path / "runs.yaml", document=doc, only=["eval_*"])

    # include mode pulls transitive dependencies in original manifest order.
    inc = parse_submission_manifest(tmp_path / "runs.yaml", document=doc, only=["eval_*"], deps_mode="include")
    assert [spec["key"] for spec in inc.specs] == ["data_prep", "train_a", "eval_a"]
    assert inc.specs[2]["depends_on_keys"] == ["train_a"]

    # ignore mode keeps only intra-selection dependencies and strips excluded ones.
    ign = parse_submission_manifest(
        tmp_path / "runs.yaml",
        document=doc,
        only=["train_a,eval_a"],
        deps_mode="ignore",
    )
    assert [spec["key"] for spec in ign.specs] == ["train_a", "eval_a"]
    assert "depends_on_keys" not in ign.specs[0]
    assert ign.specs[1]["depends_on_keys"] == ["train_a"]

    # Non-matching glob fails cleanly.
    with pytest.raises(ValueError, match="matched --only"):
        parse_submission_manifest(tmp_path / "runs.yaml", document=doc, only=["missing_*"])

    # _split_run_argv keeps --only and --deps inside CLI prefix.
    prefix, payload = _split_run_argv(["run", "-f", "runs.yaml", "--only", "eval_*", "--deps", "include"])
    assert payload == []
    assert "--only" in prefix and "eval_*" in prefix and "--deps" in prefix and "include" in prefix


def test_completion_scripts_and_candidates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for shell in ("bash", "zsh", "fish"):
        script = render_completion_script(shell)
        assert "qexp __complete" in script

    proj_dir = tmp_path / "my-exp"
    proj_dir.mkdir()
    cfg = init_shared_root(proj_dir / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    runtime = MachineRuntime(tmp_path / "machine-rt")
    initialize_machine(runtime, "gpu-1")
    register_projects(runtime, [cfg.shared_root])
    task = submit(cfg, ["echo", "hi"], name="sweep-1", group="grp-alpha")

    monkeypatch.setenv("QEXP_MACHINE_RUNTIME_ROOT", str(runtime.root))
    monkeypatch.setenv("QEXP_SHARED_ROOT", str(cfg.shared_root))

    # Top-level commands show completion/run/show and hide __complete.
    top = complete_command_line(["qexp", ""], cword=1, shell="bash")
    assert "run" in top and "completion" in top
    assert "__complete" not in top

    # Subcommand flags.
    flags = complete_command_line(["qexp", "run", "--o"], cword=2, shell="bash")
    assert "--only" in flags

    # Choice completion.
    shells = complete_command_line(["qexp", "completion", ""], cword=2, shell="bash")
    assert set(shells) == {"bash", "zsh", "fish"}
    deps_choices = complete_command_line(["qexp", "run", "--deps", ""], cword=3, shell="bash")
    assert set(deps_choices) == {"fail", "include", "ignore"}

    # Registered project names/paths.
    projects = complete_command_line(["qexp", "-p", ""], cword=2, shell="zsh")
    assert any(item.startswith("my-exp\t") for item in projects)

    # Group names.
    groups = complete_command_line(["qexp", "group", "show", ""], cword=3, shell="bash")
    assert "grp-alpha" in groups

    # Recent Task IDs with (name · phase) descriptions + @handles.
    tasks_zsh = complete_command_line(["qexp", "show", ""], cword=2, shell="zsh")
    assert any(line.startswith("@last\t") for line in tasks_zsh)
    assert any(line.startswith(f"{task.task_id}\tsweep-1 · queued") for line in tasks_zsh)

    tasks_bash = complete_command_line(["qexp", "cancel", "@"], cword=2, shell="bash")
    assert {"@last", "@running", "@queued", "@blocked", "@all"}.issubset(set(tasks_bash))

    # In-process candidate query obeys strict latency budget and fails closed silently.
    start = time.perf_counter()
    assert complete_command_line(["qexp", "show", ""], cword=2, shell="fish", deadline_seconds=0.05)
    assert (time.perf_counter() - start) < 0.25

    # Corrupt inventory/tasks fall back silently without raising.
    (runtime.root / "inventory.json").write_text("{corrupt", encoding="utf-8")
    assert complete_command_line(["qexp", "-p", ""], cword=2, shell="bash") == []
