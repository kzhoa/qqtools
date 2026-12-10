from pathlib import Path

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.lifecycle import MachineRuntime, dispatch_machine_cycle_locked
from qqtools.plugins.qexp.runtime.store import read_json
from qqtools.plugins.qexp.runtime.tasks import load_task
from qqtools.plugins.qexp.runtime.work_budget import RuntimeDiagnostics, activate_diagnostics
from tests.helpers.qexp.scheduling import attached_project_io_executor


def test_runtime_diagnostics_count_task_reads_and_machine_stages(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    cfg = init_shared_root(
        tmp_path / "project" / ".qexp",
        "gpu-1",
        runtime_root=tmp_path / "legacy-runtime",
    )
    task = submit(cfg, ["echo", "ok"], working_dir=work_dir)
    diagnostics = RuntimeDiagnostics()

    with activate_diagnostics(diagnostics):
        assert load_task(cfg, task.task_id).task_id == task.task_id

    assert diagnostics.snapshot()["counters"]["task_json_read.records"] == 1
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    runtime.add_binding(cfg.shared_root, cfg.machine_name)
    with attached_project_io_executor(runtime):
        dispatch_machine_cycle_locked(
            runtime,
            available_gpus=[],
            supervise=False,
            publish_snapshots=False,
        )
    value = read_json(runtime.paths["diagnostics"] / "scheduler-cycle.json")
    cycle = value["scheduler_diagnostic"]
    assert cycle["counters"]["machine.registry.load.calls"] == 1
    assert "run_dispatch_cycle.calls" not in cycle["counters"]
    assert cycle["counters"].get("task_json_read.records", 0) == 0
    assert "machine.registry.load" in cycle["timings"]
    scheduler = read_json(runtime.paths["scheduler_diagnostics_summary"])["diagnostics"]
    assert scheduler["schema_version"] == 1
    assert scheduler["coverage"] == "complete"
    assert scheduler["counters"]["machine.registry.load.calls"] == 1
