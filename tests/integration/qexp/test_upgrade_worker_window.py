from __future__ import annotations

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
from qqtools.plugins.qexp.agent.setup import initialize_machine

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _instrument_children(monkeypatch, tmp_path, body):
    import subprocess

    from qqtools.plugins.qexp.agent.project_io import executor as executor_module

    script = tmp_path / "instrument_worker.py"
    script.write_text(
        "from qqtools.plugins.qexp.agent.project_io import worker\n"
        "from qqtools.plugins.qexp.agent.project_io.handlers import upgrade_ops\n"
        "from qqtools.plugins.qexp.runtime.upgrade import UpgradeCoordinator\n"
        + body
        + "\nraise SystemExit(worker.main())\n"
    )
    popen = subprocess.Popen

    def start(command, **kwargs):
        if len(command) > 2 and command[1:3] == ["-m", "qqtools.plugins.qexp.agent.project_io_worker"]:
            command = [command[0], str(script), *command[3:]]
        return popen(command, **kwargs)

    monkeypatch.setattr(executor_module.subprocess, "Popen", start)


def test_controller_rotates_backlogged_projects_with_one_slot(tmp_path, monkeypatch):
    import time

    from qqtools.plugins.qexp.agent.project_io.controller import ProjectIOController

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    for name in ("a", "b"):
        cfg = init_shared_root(tmp_path / name / ".qexp", "gpu-1")
        runtime.add_binding(cfg.shared_root, cfg.machine_name)
    revision, bindings = runtime.load_registry()
    executor = ProjectIOExecutor(runtime)
    controller = ProjectIOController(runtime, executor, monotonic=lambda: time.monotonic() + 10)
    monkeypatch.setattr("qqtools.plugins.qexp.agent.project_io.executor.PROJECT_IO_CAPACITY", 1)
    monkeypatch.setattr("qqtools.plugins.qexp.agent.project_io.pool.PROJECT_IO_CAPACITY", 1)
    _instrument_children(
        monkeypatch,
        tmp_path,
        """def service(*args):
    return {'state':'runnable','pending':True,'can_run':True,'admission_blocked':False,
            'idle_blocking':True,'next_probe_at':None}
upgrade_ops._upgrade_service = service""",
    )
    admitted = []
    original_start = executor.start

    def start(request_id, **kwargs):
        result = original_start(request_id, **kwargs)
        if result is not None:
            admitted.append(result.request.project_id)
        return result

    monkeypatch.setattr(executor, "start", start)
    try:
        executor.begin_epoch()
        deadline = time.monotonic() + 15
        while len(admitted) < 6 and time.monotonic() < deadline:
            controller.advance_upgrade_work(bindings, revision)
            # Make both backlogs eligible after each completed window without waiting on wall time.
            controller._upgrade_due.clear()
            time.sleep(0.02)
        assert len(admitted) >= 6
        assert admitted[:6] == [admitted[0], admitted[1]] * 3
        assert admitted[0] != admitted[1]
    finally:
        executor.shutdown()
