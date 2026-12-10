"""Integration tests for Option D zero-overhead Pull-first progress and Push precedence."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.authority import AuthoritySupervisor
from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render
from qqtools.plugins.qexp.observer import inspect_task
from qqtools.plugins.qexp.runtime import submission as submission_runtime
from qqtools.plugins.qexp.runtime.observation.dashboard import read_dashboard_summary
from qqtools.plugins.qexp.runtime.paths import attempt_path, shared_paths
from qqtools.plugins.qexp.runtime.progress_v3 import ProgressV3Projector
from qqtools.plugins.qexp.runtime.store import read_json
from tests.helpers.qexp.scheduling import authorize_launch, claim_task

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _spawn_runner(cfg, task, attempt, launch_id, env):
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "qqtools.plugins.qexp.runner",
            "--shared-root",
            str(cfg.shared_root),
            "--machine",
            cfg.machine_name,
            "--task-id",
            task.task_id,
            "--attempt-id",
            attempt.attempt_id,
            "--fencing-token",
            str(attempt.current_fencing_token),
            "--launch-id",
            launch_id,
            "--runtime-root",
            str(cfg.runtime_root),
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _wait_until(predicate, *, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("Timed out waiting for condition")


def test_default_running_task_zero_push_writes_pulls_log_progress_and_terminal_does_not_pull(tmp_path, monkeypatch):
    source_root = str(Path(__file__).resolve().parents[3] / "src")
    monkeypatch.setenv("PYTHONPATH", source_root + os.pathsep + os.environ.get("PYTHONPATH", ""))
    for key in ("RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK"):
        monkeypatch.delenv(key, raising=False)

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    MachineRuntime(tmp_path / "machine").add_binding(cfg.shared_root, cfg.machine_name)
    gate = tmp_path / "stop.gate"
    code = (
        "import os, time\n"
        "from pathlib import Path\n"
        "assert os.environ.get('QEXP_PROGRESS_DETAIL') == '0'\n"
        "print('[2026-12-10 12:00:00,000][progress.py:481][INFO] [Train] Batch 10/100 loss: 0.5000 LR: 0.001000', flush=True)\n"
        "print('[2026-12-10 12:00:10,000][progress.py:481][INFO] [Train] Batch 30/100 loss: 0.2500 LR: 0.001000', flush=True)\n"
        f"while not Path({str(gate)!r}).exists():\n"
        "    time.sleep(0.05)\n"
    )
    task = submission_runtime.submit_specs(
        cfg,
        [{"command": [sys.executable, "-c", code], "working_directory": str(tmp_path), "live_progress": False}],
    )[0]
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    launch_id = read_json(attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number))["attempt"][
        "authorization"
    ]["launch_id"]

    proc = _spawn_runner(cfg, task, attempt, launch_id, os.environ.copy())
    try:
        log_file = shared_paths(cfg.shared_root)["logs"] / task.task_id / f"{attempt.attempt_id}.log"
        _wait_until(
            lambda: log_file.exists() and "Batch 30/100" in log_file.read_text(encoding="utf-8", errors="ignore")
        )
        AuthoritySupervisor(cfg).tick()

        # Zero Push v3 files exist while active.
        assert not (cfg.shared_root / "progress-v3" / task.task_id).exists()
        assert not (cfg.shared_root / "progress-v3-contexts" / task.task_id).exists()

        # ps (read_dashboard_summary) and show --details (inspect_task) both display pulled log progress.
        dashboard = read_dashboard_summary(cfg)
        running_rows = [row for row in dashboard["active_samples"] if row["task_id"] == task.task_id]
        assert len(running_rows) == 1
        assert running_rows[0]["selected_progress"]["source"] == "log"
        assert running_rows[0]["selected_progress"]["progress"]["activity"]["current"] == 30

        view = inspect_task(cfg, task.task_id)
        assert view["progress_scoped"]["source"] == "log"
        assert view["progress_scoped"]["eta_seconds"] == pytest.approx(35.0)
        assert view["progress_scoped"]["progress"]["metrics"] == {"loss": 0.25, "lr": 0.001}

        rendered = render(
            CliOutput(
                kind=OutputKind.TASK_SHOW,
                payload=view,
                presentation={"details": True, "color": False},
            ),
            "human",
        )
        assert "Progress source: log" in rendered
        assert "ETA: 35s" in rendered
        assert "Overall: not provided" in rendered

        gate.write_text("go", encoding="utf-8")
        assert proc.wait(timeout=15) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    AuthoritySupervisor(cfg).tick()
    terminal_view = inspect_task(cfg, task.task_id)
    assert terminal_view["task"]["state"]["projection"] == "succeeded"
    # Terminal tasks without Push snapshots never pull log tails.
    assert terminal_view["progress_scoped"]["observation_state"] == "no_report"


def test_accepted_push_wins_over_log_without_merging(tmp_path, monkeypatch):
    source_root = str(Path(__file__).resolve().parents[3] / "src")
    monkeypatch.setenv("PYTHONPATH", source_root + os.pathsep + os.environ.get("PYTHONPATH", ""))
    for key in ("RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK"):
        monkeypatch.delenv(key, raising=False)

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    binding = MachineRuntime(tmp_path / "machine").add_binding(cfg.shared_root, cfg.machine_name)
    gate = tmp_path / "stop.gate"
    code = (
        "import time\n"
        "from pathlib import Path\n"
        "from qqtools.qexp import progress\n"
        "assert progress.update(stage='sdk-stage', current=7, total=10, unit='step', "
        "metrics={'sdk_metric': 1.5}, overall=progress.Counter(current=7, total=10, unit='step', label='Run'))\n"
        "print('[2026-12-10 12:00:00][INFO] [Train] Batch 1/100 loss: 9.99 LR: 0.5', flush=True)\n"
        f"while not Path({str(gate)!r}).exists():\n"
        "    time.sleep(0.05)\n"
        "progress.flush(timeout=1)\n"
    )
    task = submission_runtime.submit_specs(
        cfg,
        [{"command": [sys.executable, "-c", code], "working_directory": str(tmp_path), "live_progress": True}],
    )[0]
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    launch_id = read_json(attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number))["attempt"][
        "authorization"
    ]["launch_id"]

    proc = _spawn_runner(cfg, task, attempt, launch_id, os.environ.copy())
    projector = ProgressV3Projector(cfg, registration_generation=binding.registration_generation)
    try:
        log_file = shared_paths(cfg.shared_root)["logs"] / task.task_id / f"{attempt.attempt_id}.log"
        snapshot = cfg.shared_root / "progress-v3" / task.task_id / f"{attempt.attempt_id}.json"

        def push_projected() -> bool:
            AuthoritySupervisor(cfg).tick()
            projector.tick()
            return (
                snapshot.exists()
                and log_file.exists()
                and "Batch 1/100" in log_file.read_text(encoding="utf-8", errors="ignore")
            )

        _wait_until(push_projected)

        view = inspect_task(cfg, task.task_id)
        assert view["selected_progress_protocol_version"] == 3
        assert view["progress_scoped"]["progress"]["activity"]["stage"] == "sdk-stage"
        # Log metrics (loss/lr) must NOT be merged into Push metrics.
        assert view["progress_scoped"]["progress"]["metrics"] == {"sdk_metric": 1.5}
        assert "loss" not in view["progress_scoped"]["progress"]["metrics"]

        rendered = render(
            CliOutput(
                kind=OutputKind.TASK_SHOW,
                payload=view,
                presentation={"details": True, "color": False},
            ),
            "human",
        )
        assert "Progress source: sdk" in rendered

        gate.write_text("go", encoding="utf-8")
        assert proc.wait(timeout=15) == 0
    finally:
        projector.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
