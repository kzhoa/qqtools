"""Integration tests for Stage 3A: manifest shlex/--only/--deps & zero-dep shell completion."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine, register_projects
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.runtime.tasks import load_task

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SRC_ROOT = _REPO_ROOT / "src"


def test_run_manifest_shlex_only_deps_and_idempotency_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    cfg = init_shared_root(proj_dir / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    runtime = MachineRuntime(tmp_path / "machine-rt")
    initialize_machine(runtime, "gpu-1")
    register_projects(runtime, [cfg.shared_root])

    manifest = proj_dir / "runs.yaml"
    manifest.write_text(
        "\n".join(
            [
                "tasks:",
                "  - key: prep",
                "    command: \"echo 'step zero'\"",
                "  - key: train",
                "    depends_on_keys: [prep]",
                '    command: "echo train"',
                "  - key: unused",
                '    command: "echo unused"',
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.chdir(proj_dir)
    base = ["--machine-runtime-root", str(runtime.root), "--project", str(proj_dir)]

    # Omitting upstream key with default --deps fail fails closed.
    assert main([*base, "run", "--no-activate", "-f", str(manifest), "--only", "train", "--json"]) == 2
    err_payload = json.loads(capsys.readouterr().out)
    assert err_payload["outcome"] == "rejected"
    assert "--deps include" in err_payload["error"]["message"]

    # --only train --deps include pulls prep and records shlex-split command.
    assert (
        main(
            [
                *base,
                "run",
                "--no-activate",
                "-f",
                str(manifest),
                "--only",
                "train",
                "--deps",
                "include",
                "--idempotency-key",
                "subset-key-1",
                "--json",
            ]
        )
        == 0
    )
    ok_payload = json.loads(capsys.readouterr().out)
    assert ok_payload["outcome"] == "committed"
    assert len(ok_payload["task_ids"]) == 2
    prep_task = load_task(cfg, ok_payload["task_ids"][0])
    assert prep_task.spec.command == ["echo", "step zero"]

    # Reusing the same idempotency key with a different --only subset triggers IdempotencyConflict.
    assert (
        main(
            [
                *base,
                "run",
                "--no-activate",
                "-f",
                str(manifest),
                "--only",
                "train",
                "--deps",
                "ignore",
                "--idempotency-key",
                "subset-key-1",
                "--json",
            ]
        )
        == 1
    )
    conflict_payload = json.loads(capsys.readouterr().out)
    assert conflict_payload["error"]["code"] == "idempotency_conflict"

    # --only in command mode and --deps without --only are rejected cleanly.
    assert main([*base, "run", "--no-activate", "--only", "train", "--json", "--", "echo", "hi"]) == 2
    assert "--only" in json.loads(capsys.readouterr().out)["error"]["message"]
    assert main([*base, "run", "--no-activate", "-f", str(manifest), "--deps", "ignore", "--json"]) == 2
    assert "--deps requires --only" in json.loads(capsys.readouterr().out)["error"]["message"]


def test_completion_cli_and_complete_subprocess_zero_heavy_imports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    cfg = init_shared_root(proj_dir / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    runtime = MachineRuntime(tmp_path / "machine-rt")
    initialize_machine(runtime, "gpu-1")
    register_projects(runtime, [cfg.shared_root])
    task = submit(cfg, ["echo", "ok"], name="comp-task", group="comp-group")

    # Root help hides __complete while showing completion.
    with pytest.raises(SystemExit) as help_exc:
        main(["--help"])
    assert help_exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "completion" in help_text
    assert "__complete" not in help_text

    # qexp completion bash|zsh|fish emit scripts; --json exits 2 (OutputMode.RAW).
    assert main(["completion", "fish"]) == 0
    assert "qexp __complete" in capsys.readouterr().out
    assert main(["completion", "bash", "--json"]) == 2
    capsys.readouterr()

    # Subprocess check: zero torch/numpy/scipy/agent/runtime imports, emits (name · phase) within budget.
    env = dict(os.environ)
    pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{_SRC_ROOT}{os.pathsep}{pythonpath}" if pythonpath else str(_SRC_ROOT)
    env["QEXP_MACHINE_RUNTIME_ROOT"] = str(runtime.root)
    env["QEXP_SHARED_ROOT"] = str(cfg.shared_root)
    env["HOME"] = str(tmp_path)
    script = (
        "import io, json, sys\n"
        "from contextlib import redirect_stdout\n"
        "from qqtools.plugins.qexp.cli.entrypoint import main\n"
        "buf = io.StringIO()\n"
        "with redirect_stdout(buf):\n"
        "    rc = main(['__complete', '--shell', 'zsh', '--cword', '2', '--', 'qexp', 'show', ''])\n"
        "heavy = [m for m in sys.modules if m.startswith(('torch', 'numpy', 'scipy', 'qqtools.plugins.qexp.agent', 'qqtools.plugins.qexp.runtime'))]\n"
        "print(json.dumps({'rc': rc, 'lines': buf.getvalue().splitlines(), 'heavy': heavy}))\n"
    )
    completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True, env=env)
    probe = json.loads(completed.stdout)
    assert probe["rc"] == 0
    assert probe["heavy"] == []
    assert any(line.startswith(f"{task.task_id}\tcomp-task · queued") for line in probe["lines"])
