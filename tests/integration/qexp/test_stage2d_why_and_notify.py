"""Integration tests for Stage 2D: qexp why traceback/-n and notify --on/--include-failure-tail."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine, register_projects
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.commands.summary import build_task_why
from qqtools.plugins.qexp.notification_policy import load_policy
from qqtools.plugins.qexp.notification_resolver import resolve_policy
from qqtools.plugins.qexp.runtime.paths import attempt_path, shared_paths
from qqtools.plugins.qexp.runtime.records import AttemptRecord
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def test_why_cli_extracts_last_traceback_from_32kib_tail_with_tail_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["false"], name="tb-job")
    loaded = load_task(cfg, task.task_id)
    attempt = AttemptRecord.claimed(
        loaded,
        "gpu-1",
        [0],
        "res-1",
        1,
        authority_mode="holder_bound",
        clock_evidence=None,
        attempt_id="attempt-1",
    )
    atomic_replace(attempt_path(cfg.shared_root, task.task_id, 1), attempt.to_dict())
    loaded.state["projection"] = "failed"
    loaded.state["reason"] = "nonzero_exit"
    loaded.attempt_control["current_attempt_number"] = 1
    loaded.attempt_control["current_attempt_id"] = "attempt-1"
    loaded.attempt_control["next_attempt_number"] = 2
    save_task(cfg, loaded)

    log_dir = shared_paths(cfg.shared_root)["logs"] / task.task_id
    log_dir.mkdir(parents=True, exist_ok=True)
    noise_prefix = "filler log line\n" * 3000
    assert len(noise_prefix.encode("utf-8")) > 32 * 1024
    log_content = (
        noise_prefix
        + "Traceback (most recent call last):\n"
        + '  File "stale.py", line 1\n'
        + "KeyError: 'old'\n"
        + "retrying step\n"
        + "Traceback (most recent call last):\n"
        + '  File "train.py", line 12, in <module>\n'
        + "    train()\n"
        + '  File "train.py", line 44, in train\n'
        + "    loss.backward()\n"
        + "RuntimeError: CUDA out of memory\n"
        + "shutting down worker\n"
    )
    (log_dir / "attempt-1.log").write_text(log_content, encoding="utf-8")

    result = build_task_why(cfg, MachineRuntime(tmp_path / "rt"), task.task_id, log_tail_lines=4)
    assert result["log_tail_kind"] == "traceback"
    assert len(result["log_tail"]) == 4
    assert result["log_tail"][0] == "Traceback (most recent call last):"
    assert result["log_tail"][-1] == "RuntimeError: CUDA out of memory"

    monkeypatch.chdir(tmp_path)
    initialize_machine(tmp_path / "rt", "gpu-1")
    register_projects(tmp_path / "rt", [cfg.project_root])
    assert (
        main(
            ["--machine-runtime-root", str(tmp_path / "rt"), "why", "--project", str(tmp_path), task.task_id, "-n", "4"]
        )
        == 0
    )
    human_out = capsys.readouterr().out
    assert "Last Traceback (4 lines):" in human_out
    assert "RuntimeError: CUDA out of memory" in human_out

    assert (
        main(
            [
                "--machine-runtime-root",
                str(tmp_path / "rt"),
                "why",
                "--project",
                str(tmp_path),
                task.task_id,
                "--tail",
                "4",
                "--json",
            ]
        )
        == 0
    )
    json_out = json.loads(capsys.readouterr().out)
    assert json_out["log_tail_kind"] == "traceback"
    assert json_out["log_tail"][-1] == "RuntimeError: CUDA out of memory"


def test_notify_setup_and_set_round_trip_on_and_include_failure_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    runtime_root = tmp_path / "rt"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QEXP_TEST_WEBHOOK", "https://open.feishu.cn/open-apis/bot/v2/hook/stage2d")

    assert main(["--machine-runtime-root", str(runtime_root), "agent", "init", "--machine", "gpu-1", "--json"]) == 0
    capsys.readouterr()

    assert (
        main(
            [
                "--machine-runtime-root",
                str(runtime_root),
                "notify",
                "setup",
                "--webhook-env",
                "QEXP_TEST_WEBHOOK",
                "--on",
                "failed",
                "--include-failure-tail",
                "--json",
            ]
        )
        == 0
    )
    setup_out = json.loads(capsys.readouterr().out)
    assert setup_out["effective_values"]["events"] == "failed"
    assert setup_out["effective_values"]["include_failure_tail"] is True

    assert (
        main(
            [
                "--machine-runtime-root",
                str(runtime_root),
                "notify",
                "set",
                "--on",
                "group",
                "--no-include-failure-tail",
                "--json",
            ]
        )
        == 0
    )
    set_out = json.loads(capsys.readouterr().out)
    assert set_out["effective_values"]["events"] == "group"
    assert set_out["effective_values"]["include_failure_tail"] is False
    assert load_policy(runtime_root, "global")["override"]["events"] == "group"
    assert load_policy(runtime_root, "global")["override"]["include_failure_tail"] is False

    resolved = resolve_policy(runtime_root)
    assert resolved["events"] == "group"
    assert resolved["include_failure_tail"] is False
