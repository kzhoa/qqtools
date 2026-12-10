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
from qqtools.plugins.qexp.runner import run_attempt
from qqtools.plugins.qexp.runtime.paths import attempt_path, submission_path, task_path
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.writer_capabilities import is_task_env_writer_enabled, writer_capabilities_path
from tests.helpers.qexp.scheduling import authorize_launch, claim_task

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _cli_args(shared_root: Path, runtime: MachineRuntime, *values: str) -> list[str]:
    return [
        "--project",
        str(shared_root),
        "--machine-runtime-root",
        str(runtime.root),
        *values,
    ]


def test_writer_capability_gate_blocks_until_upgraded_via_admin_advance(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shared_root = tmp_path / "proj" / ".qexp"
    init_shared_root(shared_root, "gpu-1", runtime_root=tmp_path / "legacy")
    # Fresh project enables task_env_v1 by default.
    assert writer_capabilities_path(shared_root).is_file()
    assert is_task_env_writer_enabled(shared_root) is True

    runtime = MachineRuntime(tmp_path / "rt")
    initialize_machine(runtime, "gpu-1")
    register_projects(runtime, [shared_root.parent])

    # Simulate an un-upgraded 1.4.x project without writer-capabilities.json.
    writer_capabilities_path(shared_root).unlink()
    assert is_task_env_writer_enabled(shared_root) is False

    # Ordinary submission without explicit env still works cleanly.
    assert main(_cli_args(shared_root, runtime, "run", "--no-activate", "--quiet", "--", "echo", "plain")) == 0
    capsys.readouterr()

    # Non-empty env or non-default inherit mode is blocked with actionable remediation.
    assert main(_cli_args(shared_root, runtime, "run", "--no-activate", "-e", "FOO=bar", "--", "echo", "blocked")) == 2
    err = capsys.readouterr().err
    assert "admin upgrade advance" in err and "--enable-task-env-writers" in err

    assert main(_cli_args(shared_root, runtime, "run", "--no-activate", "--no-inherit-env", "--", "echo", "b2")) == 2
    assert "--enable-task-env-writers" in capsys.readouterr().err

    # Enable capability via CLI admin upgrade advance.
    assert (
        main(
            [
                "--machine-runtime-root",
                str(runtime.root),
                "admin",
                "upgrade",
                "advance",
                "--project",
                str(shared_root.parent),
                "--enable-task-env-writers",
                "--format=json",
            ]
        )
        == 0
    )
    upgrade_out = json.loads(capsys.readouterr().out)
    assert upgrade_out["outcome"] == "completed"
    assert is_task_env_writer_enabled(shared_root) is True

    assert (
        main(_cli_args(shared_root, runtime, "run", "--no-activate", "-e", "FOO=bar", "--quiet", "--", "echo", "ok"))
        == 0
    )
    capsys.readouterr()


def test_manifest_env_redaction_secret_warning_and_cross_shell_idempotency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    shared_root = tmp_path / "proj" / ".qexp"
    init_shared_root(shared_root, "gpu-1", runtime_root=tmp_path / "legacy-1")
    init_shared_root(shared_root, "gpu-2", runtime_root=tmp_path / "legacy-2")
    rt1 = MachineRuntime(tmp_path / "rt-1")
    initialize_machine(rt1, "gpu-1")
    register_projects(rt1, [shared_root.parent])
    rt2 = MachineRuntime(tmp_path / "rt-2")
    initialize_machine(rt2, "gpu-2")
    register_projects(rt2, [shared_root.parent])

    manifest = tmp_path / "env.yaml"
    manifest.write_text(
        """
defaults:
  env:
    KEEP: from-default
    DROP_ME: remove-me
tasks:
  - key: t1
    env:
      DROP_ME: null
      MY_API_KEY: top-secret-value-123
      PYTHONPATH: src
    command: [echo, ok]
""",
        encoding="utf-8",
    )

    # Dry run must redact values to env_keys and warn using key name only.
    assert (
        main(
            _cli_args(
                shared_root,
                rt1,
                "run",
                "--no-activate",
                "--dry-run",
                "--file",
                str(manifest),
                "--format=json",
            )
        )
        == 0
    )
    captured = capsys.readouterr()
    assert "MY_API_KEY" in captured.err
    assert "top-secret-value-123" not in captured.err
    assert "top-secret-value-123" not in captured.out
    assert "from-default" not in captured.out
    preview = json.loads(captured.out)["preview"]["tasks"][0]
    assert preview["env_keys"] == ["KEEP", "MY_API_KEY", "PYTHONPATH"]
    assert "env" not in preview

    # Cross-shell replay with different PATH / machine runtime must succeed without IdempotencyConflict.
    monkeypatch.setenv("PATH", "/shell-one/bin:/usr/bin")
    assert (
        main(
            _cli_args(
                shared_root,
                rt1,
                "run",
                "--no-activate",
                "--idempotency-key",
                "env-idem",
                "--file",
                str(manifest),
                "--format=json",
            )
        )
        == 0
    )
    first_out = json.loads(capsys.readouterr().out)
    tid = first_out["task_ids"][0]

    # TaskRecord & submission.resolved_context remain L1-clean (no env fields).
    task_doc = read_json(task_path(shared_root, tid))
    assert "env" not in task_doc["task"] and "task_env" not in task_doc["task"]
    op_doc = read_json(submission_path(shared_root, first_out["operation"]["id"]))
    assert "env" not in op_doc["submission"]["resolved_context"]
    assert "task_env" in op_doc
    assert op_doc["task_env"]["tasks"][0]["explicit_env"] == {
        "KEEP": "from-default",
        "MY_API_KEY": "top-secret-value-123",
        "PYTHONPATH": "src",
    }

    # Replay from a different shell PATH & machine succeeds idempotently.
    monkeypatch.setenv("PATH", "/shell-two/bin:/bin")
    assert (
        main(
            _cli_args(
                shared_root,
                rt2,
                "run",
                "--no-activate",
                "--idempotency-key",
                "env-idem",
                "--file",
                str(manifest),
                "--format=json",
            )
        )
        == 0
    )
    second_out = json.loads(capsys.readouterr().out)
    assert second_out["task_ids"] == [tid]

    # Replay with different CLI -e rejects as idempotency conflict.
    assert (
        main(
            _cli_args(
                shared_root,
                rt1,
                "run",
                "--no-activate",
                "--idempotency-key",
                "env-idem",
                "--file",
                str(manifest),
                "-e",
                "EXTRA=diff",
                "--format=json",
            )
        )
        == 1
    )
    conflict_out = json.loads(capsys.readouterr().out)
    assert conflict_out["error"]["code"] == "idempotency_conflict"


def test_runner_resolves_env_pythonpath_qexp_vars_and_fails_closed_exit_78_and_127(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shared_root = tmp_path / "proj" / ".qexp"
    init_shared_root(shared_root, "gpu-1", runtime_root=tmp_path / "legacy")
    runtime = MachineRuntime(tmp_path / "rt")
    initialize_machine(runtime, "gpu-1")
    register_projects(runtime, [shared_root.parent])
    cfg = runtime.verified_execution_context(shared_root).cfg

    # Keep guardian startup working in source-tree runs via runner's PYTHONPATH while child sees user PYTHONPATH=".".
    source_root = str(Path(__file__).resolve().parents[3] / "src")
    monkeypatch.setenv("PYTHONPATH", source_root)
    monkeypatch.setenv("CUSTOM_HOST_VAR", "from-host")

    env_out = tmp_path / "child-env.json"
    code = (
        "import json, os, sys; "
        f"open({str(env_out)!r}, 'w').write(json.dumps({{"
        "'PYTHONPATH': os.environ.get('PYTHONPATH'), "
        "'FOO': os.environ.get('FOO'), "
        "'BAR': os.environ.get('BAR'), "
        "'QEXP_TASK_ID': os.environ.get('QEXP_TASK_ID'), "
        "'QEXP_GROUP_NAME': os.environ.get('QEXP_GROUP_NAME'), "
        "'QEXP_ATTEMPT_NUMBER': os.environ.get('QEXP_ATTEMPT_NUMBER'), "
        "'M_PP': os.environ.get('QEXP_GUARDIAN_TARGET_PYTHONPATH')"
        "}))"
    )
    assert (
        main(
            _cli_args(
                shared_root,
                runtime,
                "run",
                "--no-activate",
                "--quiet",
                "-e",
                "PYTHONPATH=.",
                "-eFOO=from-cli",
                "--",
                "BAR=from-lead",
                "FOO=overridden-by-cli",
                sys.executable,
                "-c",
                code,
            )
        )
        == 0
    )
    tasks_dir = shared_root / "tasks"
    task_id = sorted(tasks_dir.glob("*.json"))[0].stem
    attempt = claim_task(cfg, task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task_id, attempt.attempt_id, attempt.current_fencing_token)
    launch_id = read_json(attempt_path(shared_root, task_id, attempt.attempt_number))["attempt"]["authorization"][
        "launch_id"
    ]
    assert run_attempt(cfg, task_id, attempt.attempt_id, attempt.current_fencing_token, launch_id) == 0

    observed = json.loads(env_out.read_text(encoding="utf-8"))
    assert observed == {
        "PYTHONPATH": ".",
        "FOO": "from-cli",
        "BAR": "from-lead",
        "QEXP_TASK_ID": task_id,
        "QEXP_GROUP_NAME": "",
        "QEXP_ATTEMPT_NUMBER": "1",
        "M_PP": None,
    }

    # 2. Tampered operation["task_env"] must fail closed in guardian with exit 78 (zero user code).
    untouched_marker = tmp_path / "must-not-run"
    bad_task = submit(
        cfg,
        [sys.executable, "-c", f"open({str(untouched_marker)!r}, 'w').write('ran')"],
        working_dir=tmp_path,
    )
    op_file = submission_path(shared_root, bad_task.submission_operation_id)
    op_doc = read_json(op_file)
    op_doc["task_env"]["env_digest"] = "0" * 64
    atomic_replace(op_file, op_doc)

    bad_attempt = claim_task(cfg, bad_task.task_id, [1])
    assert bad_attempt is not None
    assert authorize_launch(cfg, bad_task.task_id, bad_attempt.attempt_id, bad_attempt.current_fencing_token)
    bad_launch_id = read_json(attempt_path(shared_root, bad_task.task_id, bad_attempt.attempt_number))["attempt"][
        "authorization"
    ]["launch_id"]
    assert (
        run_attempt(cfg, bad_task.task_id, bad_attempt.attempt_id, bad_attempt.current_fencing_token, bad_launch_id)
        == 78
    )
    assert not untouched_marker.exists()

    # 3. Missing executable under resolved PATH fails fast in guardian with exit 127.
    assert (
        main(
            _cli_args(
                shared_root,
                runtime,
                "run",
                "--no-activate",
                "--quiet",
                "-e",
                f"PATH={tmp_path / 'empty-bin'}",
                "--",
                "definitely_missing_binary_xyz",
            )
        )
        == 0
    )
    missing_id = sorted(p.stem for p in tasks_dir.glob("*.json") if p.stem not in {task_id, bad_task.task_id})[0]
    miss_attempt = claim_task(cfg, missing_id, [2])
    assert miss_attempt is not None
    assert authorize_launch(cfg, missing_id, miss_attempt.attempt_id, miss_attempt.current_fencing_token)
    miss_launch_id = read_json(attempt_path(shared_root, missing_id, miss_attempt.attempt_number))["attempt"][
        "authorization"
    ]["launch_id"]
    assert (
        run_attempt(cfg, missing_id, miss_attempt.attempt_id, miss_attempt.current_fencing_token, miss_launch_id) == 127
    )

    # 4. Pre-upgrade SubmissionOperation (readable, valid operation_id, no "task_env") launches cleanly
    #    even when task_env_v1 is enabled on the Project.
    assert is_task_env_writer_enabled(shared_root) is True
    pre_marker = tmp_path / "pre-upgrade-ran.txt"
    pre_task = submit(
        cfg,
        [sys.executable, "-c", f"import os; open({str(pre_marker)!r}, 'w').write(os.environ.get('QEXP_TASK_ID', ''))"],
        working_dir=tmp_path,
    )
    pre_op_file = submission_path(shared_root, pre_task.submission_operation_id)
    pre_op_doc = read_json(pre_op_file)
    pre_op_doc.pop("task_env", None)
    atomic_replace(pre_op_file, pre_op_doc)

    pre_attempt = claim_task(cfg, pre_task.task_id, [3])
    assert pre_attempt is not None
    assert authorize_launch(cfg, pre_task.task_id, pre_attempt.attempt_id, pre_attempt.current_fencing_token)
    pre_launch_id = read_json(attempt_path(shared_root, pre_task.task_id, pre_attempt.attempt_number))["attempt"][
        "authorization"
    ]["launch_id"]
    assert (
        run_attempt(cfg, pre_task.task_id, pre_attempt.attempt_id, pre_attempt.current_fencing_token, pre_launch_id)
        == 0
    )
    assert pre_marker.read_text(encoding="utf-8") == pre_task.task_id


def test_guardian_subprocess_restores_original_pythonpath_and_faulthandler(tmp_path: Path) -> None:
    if not sys.platform.startswith("linux"):
        pytest.skip("qexp process guardian requires Linux")
    source_root = str(Path(__file__).resolve().parents[3] / "src")
    out_file = tmp_path / "child_env.json"
    child_script = (
        "import json, os; "
        f"open({str(out_file)!r}, 'w').write(json.dumps({{"
        "'PYTHONPATH': os.environ.get('PYTHONPATH'), "
        "'PYTHONFAULTHANDLER': os.environ.get('PYTHONFAULTHANDLER'), "
        "'M_PP': os.environ.get('QEXP_AGENT_ORIGINAL_PYTHONPATH'), "
        "'M_FH': os.environ.get('QEXP_AGENT_ORIGINAL_PYTHONFAULTHANDLER')"
        "}))"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{source_root}{os.pathsep}src"
    env["PYTHONFAULTHANDLER"] = "1"
    env["QEXP_AGENT_ORIGINAL_PYTHONPATH"] = "src"
    env["QEXP_AGENT_ORIGINAL_PYTHONFAULTHANDLER"] = "unset"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "qqtools.plugins.qexp.runner",
            "--guardian",
            "--parent-pid",
            str(os.getpid()),
            "--",
            sys.executable,
            "-c",
            child_script,
        ],
        env=env,
        check=True,
    )
    assert completed.returncode == 0
    observed = json.loads(out_file.read_text(encoding="utf-8"))
    assert observed == {
        "PYTHONPATH": "src",
        "PYTHONFAULTHANDLER": None,
        "M_PP": None,
        "M_FH": None,
    }
