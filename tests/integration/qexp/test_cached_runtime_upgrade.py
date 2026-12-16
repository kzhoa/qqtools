"""Delayed imports must work with runtime modules retained across wheel replacement."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration


def _run_with_cached_modules(tmp_path: Path, script: str) -> None:
    # Use a fresh interpreter so collection order cannot preload the delayed consumers.
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True, timeout=30)


def test_delayed_submission_with_cached_placement(tmp_path: Path) -> None:
    _run_with_cached_modules(
        tmp_path,
        """
import sys
from pathlib import Path
from qqtools.plugins.qexp import TaskRecord, load_root_config
from qqtools.plugins.qexp.runtime import placement

# v1.4.7 placement has the canonical Task queries, but none of the new Worker helpers.
for name in ("fits_worker_gpu_limit", "ranked_worker_error", "dispatch_blocker"):
    vars(placement).pop(name, None)
assert "qqtools.plugins.qexp.commands.task" not in sys.modules
from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.commands.group import create_group
from qqtools.plugins.qexp.commands.summary import build_task_why
from qqtools.plugins.qexp.runtime.tasks import load_task
from qqtools.plugins.qexp.runtime.task_queue_controls import move_tasks

root = Path.cwd()
cfg = init_shared_root(root / ".qexp", "g1", runtime_root=root / "runtime")
create_group(cfg, "team", workers=["g1"])
task = submit(cfg, ["true"], group="team", requested_gpus=1, working_dir=root)
assert isinstance(task, TaskRecord)
assert move_tasks(cfg, [task.task_id], position="back")["counts"]["accepted"] == 1
assert load_task(cfg, task.task_id).ready_generation == task.ready_generation + 1
""",
    )


@pytest.mark.parametrize("cached", ["cpu_lane", "reservations"])
def test_delayed_agent_stop_with_cached_reservation_lane(tmp_path: Path, cached: str) -> None:
    _run_with_cached_modules(
        tmp_path,
        f"""
import sys
from pathlib import Path
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.lifecycle import stop_machine_agent
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.runtime.resources import {cached} as lane

runtime = MachineRuntime(Path.cwd() / "runtime")
initialize_machine(runtime, "g1")
# Model the released lane before its occupancy query existed.
vars(lane).pop("cpu_occupied_locked", None)
vars(lane).pop("gpu_occupied_locked", None)
assert "qqtools.plugins.qexp.agent.idle_job" not in sys.modules
assert stop_machine_agent(runtime) is False
""",
    )
