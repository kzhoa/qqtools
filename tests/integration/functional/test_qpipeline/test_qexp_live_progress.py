"""Cross-plugin qPipeline progress integration through a real qexp attempt."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.authority import AuthoritySupervisor
from qqtools.plugins.qexp.observer import inspect_task
from qqtools.plugins.qexp.progress_pull import pull_progress_from_attempt_log
from qqtools.plugins.qexp.runner import run_attempt
from qqtools.plugins.qexp.runtime import submission as submission_runtime
from qqtools.plugins.qexp.runtime.paths import attempt_path
from qqtools.plugins.qexp.runtime.progress_v3 import ProgressV3Projector
from qqtools.plugins.qexp.runtime.records import AttemptRecord
from qqtools.plugins.qexp.runtime.resources.cpu_lane import set_cpu_lane_capacity
from qqtools.plugins.qexp.runtime.store import read_json
from qqtools.plugins.qexp.runtime.tasks import load_task
from tests.helpers.qexp.scheduling import authorize_launch, claim_task

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _qexp_integration_prerequisites(qexp_healthy_clock, qexp_resource_scope, monkeypatch):
    """Retain qexp's process and filesystem isolation outside its test subtree."""
    del qexp_healthy_clock
    environment = qexp_resource_scope.child_environment()
    monkeypatch.delenv("TMUX", raising=False)
    monkeypatch.delenv("TMUX_PANE", raising=False)
    for name in (
        "TMPDIR",
        "TMP",
        "TEMP",
        "HOME",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "TMUX_TMPDIR",
        "QEXP_MACHINE_RUNTIME_ROOT",
    ):
        monkeypatch.setenv(name, environment[name])
    monkeypatch.setattr(
        "qqtools.plugins.qexp.agent.context.tempfile.gettempdir",
        lambda: str(qexp_resource_scope.local_temp_root),
    )


@pytest.mark.slow
def test_unchanged_qpipeline_command_reaches_task_show_progress(tmp_path, monkeypatch):
    if not sys.platform.startswith("linux"):
        pytest.skip("qexp process guardian requires Linux")
    cfg = init_shared_root(tmp_path / ".qexp", "cpu-host", runtime_root=tmp_path / "rt")
    binding = MachineRuntime(tmp_path / "machine").add_binding(cfg.shared_root, cfg.machine_name)
    set_cpu_lane_capacity(cfg.runtime_root, capacity=1)
    source_root = str(Path(__file__).resolve().parents[4] / "src")
    monkeypatch.setenv("PYTHONPATH", source_root + os.pathsep + os.environ.get("PYTHONPATH", ""))
    fixture = Path(__file__).resolve().parents[3] / "fixtures" / "qexp_progress_qpipeline.py"

    class BoundedChild:
        def __init__(self, *args, **kwargs):
            self.child = subprocess.Popen(*args, **kwargs)
            self.pid = self.child.pid

        def wait(self):
            try:
                return self.child.wait(timeout=180)
            except subprocess.TimeoutExpired:
                os.killpg(self.pid, 9)
                self.child.wait(timeout=5)
                raise

    # 1. Default submission (no --live-progress): zero Push writes, Pull parses log cleanly.
    default_task = submit(cfg, [sys.executable, str(fixture)], requested_gpus=0, requested_cpus=1)
    default_attempt = claim_task(cfg, default_task.task_id, [])
    assert authorize_launch(
        cfg, default_task.task_id, default_attempt.attempt_id, default_attempt.current_fencing_token
    )
    default_launch_id = read_json(attempt_path(cfg.shared_root, default_task.task_id, default_attempt.attempt_number))[
        "attempt"
    ]["authorization"]["launch_id"]
    assert (
        run_attempt(
            cfg,
            default_task.task_id,
            default_attempt.attempt_id,
            default_attempt.current_fencing_token,
            default_launch_id,
            popen_factory=BoundedChild,
        )
        == 0
    )
    AuthoritySupervisor(cfg).tick()
    assert not (cfg.shared_root / "progress-v3" / default_task.task_id).exists()
    pulled = pull_progress_from_attempt_log(
        cfg,
        load_task(cfg, default_task.task_id),
        AttemptRecord.from_dict(
            read_json(attempt_path(cfg.shared_root, default_task.task_id, default_attempt.attempt_number))
        ),
    )
    assert pulled is not None
    assert pulled["source"] == "log"
    assert pulled["progress"]["activity"]["stage"] == "train"

    # 2. Opted-in submission (--live-progress): emits Push v3 progress cleanly.
    task = submission_runtime.submit_specs(
        cfg,
        [
            {
                "command": [sys.executable, str(fixture)],
                "requested_gpus": 0,
                "requested_cpus": 1,
                "working_directory": str(Path.cwd()),
                "live_progress": True,
            }
        ],
    )[0]
    attempt = claim_task(cfg, task.task_id, [])
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    launch_id = read_json(attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number))["attempt"][
        "authorization"
    ]["launch_id"]

    assert (
        run_attempt(
            cfg,
            task.task_id,
            attempt.attempt_id,
            attempt.current_fencing_token,
            launch_id,
            popen_factory=BoundedChild,
        )
        == 0
    )
    AuthoritySupervisor(cfg).tick()
    projector = ProgressV3Projector(cfg, registration_generation=binding.registration_generation)
    projector.tick()
    projector.close()
    view = inspect_task(cfg, task.task_id)

    assert view["selected_progress_protocol_version"] == 3
    assert view["progress_scoped"]["observation_state"] == "available"
    activity = view["progress_scoped"]["progress"]["activity"]
    assert activity["stage"] == "train"
    assert "Epoch 1" in activity["message"]
