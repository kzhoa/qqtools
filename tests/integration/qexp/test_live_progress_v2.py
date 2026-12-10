"""End-to-end v3 observation by an application with no qPipeline imports."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.authority import AuthoritySupervisor
from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render
from qqtools.plugins.qexp.commands.cleanup import clean
from qqtools.plugins.qexp.observer import inspect_task
from qqtools.plugins.qexp.runtime import submission as submission_runtime
from qqtools.plugins.qexp.runtime.paths import attempt_path
from qqtools.plugins.qexp.runtime.progress import ProgressProjector, shared_progress_path
from qqtools.plugins.qexp.runtime.progress_v2 import ProgressV2Projector
from qqtools.plugins.qexp.runtime.progress_v3 import ProgressV3Projector
from qqtools.plugins.qexp.runtime.store import read_json
from qqtools.qexp._progress_protocol import replace_advisory_snapshot
from tests.helpers.qexp.scheduling import authorize_launch, claim_task

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


@pytest.mark.parametrize("scoped", [False, True])
def test_selected_third_party_producer_projects_v3_and_details(tmp_path, monkeypatch, scoped):
    source_root = str(Path(__file__).resolve().parents[3] / "src")
    monkeypatch.setenv("PYTHONPATH", source_root + os.pathsep + os.environ.get("PYTHONPATH", ""))
    monkeypatch.setenv("QEXP_PROGRESS_V2_PATH", "/must-not-be-inherited")
    for key in ("RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK"):
        monkeypatch.delenv(key, raising=False)
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    code = (
        "from qqtools.qexp import progress\n"
        "assert progress.update(stage='custom-stage',current=3,total=None,unit='batch',"
        "message='ready',metrics={'loss':0.25,'lr':0.001})\n"
        "progress.flush(timeout=1)\n"
    )
    if scoped:
        code = code.replace(
            "metrics={'loss':0.25,'lr':0.001})",
            "metrics={'loss':0.25,'lr':0.001},overall=progress.Counter(current=8,total=10,unit='step',label='Training'))",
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
    runner = subprocess.run(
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
        check=False,
        timeout=30,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
    )
    assert runner.returncode == 0, runner.stderr
    AuthoritySupervisor(cfg).tick()

    projector = ProgressV3Projector(cfg, registration_generation="test-generation")
    projector.tick()
    projector.close()
    view = inspect_task(cfg, task.task_id)
    assert view["task"]["state"]["projection"] == "succeeded"
    assert view["selected_progress_protocol_version"] == 3
    assert view["progress_scoped"]["progress"]["activity"]["stage"] == "custom-stage"
    assert view["progress_scoped"]["progress"]["metrics"] == {"loss": 0.25, "lr": 0.001}
    if scoped:
        assert view["selected_progress_protocol_version"] == 3
        assert view["progress_scoped"]["progress"]["overall"]["current"] == 8
        assert "Overall: Training: 80%" in render(CliOutput(OutputKind.TASK_SHOW, view, {"porcelain": True}), "human")
        assert "Training: 80%" in render(CliOutput(OutputKind.TASK_SHOW, view, {"details": True}), "human")
    assert "Task ID" in render(CliOutput(OutputKind.TASK_SHOW, view, {"details": True}), "human")
    assert "Metric loss" in render(CliOutput(OutputKind.TASK_SHOW, view, {"details": True}), "human")

    path = cfg.shared_root / "progress-v3" / task.task_id / f"{attempt.attempt_id}.json"
    malformed = read_json(path)
    malformed["progress"]["metrics"]["loss"] = True
    replace_advisory_snapshot(path, malformed)
    fallback = inspect_task(cfg, task.task_id)
    assert fallback["task"]["state"]["projection"] == "succeeded"
    assert fallback["progress_scoped"]["reason"] == "invalid_snapshot"
    assert "Metric loss" not in render(CliOutput(OutputKind.TASK_SHOW, fallback, {"details": True}), "human")

    cleanup_result = clean(cfg, task_id=task.task_id, reservation_runtime_root=cfg.runtime_root)
    assert cleanup_result["operations"][task.task_id]["state"] == "completed", (
        cleanup_result["operations"][task.task_id]["blockers"],
        cleanup_result["operations"][task.task_id]["pending_machines"],
    )
    assert not shared_progress_path(cfg.shared_root, task.task_id, attempt.attempt_id).exists()
    assert not (cfg.shared_root / "progress-v2" / task.task_id).exists()

    assert not (cfg.shared_root / "progress-v3" / task.task_id).exists()
    assert not (cfg.runtime_root / "progress-v3-contexts" / f"{attempt.attempt_id}.json").exists()
    assert not (cfg.runtime_root / "progress-v3-observed" / f"{attempt.attempt_id}.json").exists()
