"""Regression tests for quiescence/idle_job_probe slice budget on slow shared storage."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_io.handlers import scheduler_ops
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.machine_config import init_shared_root
from qqtools.plugins.qexp.runtime.ready_v3 import traversal as ready_v3_traversal
from qqtools.plugins.qexp.runtime.work_budget import SliceBudget, probe_work_budget_policy


def _probe_request(cfg, project_id: str, kind: str) -> SimpleNamespace:
    return SimpleNamespace(
        operation_kind=kind,
        canonical_shared_root=str(cfg.shared_root),
        project_id=project_id,
        registration_generation="gen-1",
        registry_revision=1,
        executor_epoch="epoch-1",
        parameters={
            "probe_state": None,
            "machine_name": cfg.machine_name,
            "gpu_capacity": 1,
            "cpu_capacity": 1,
        },
    )


@pytest.mark.parametrize("kind", ["idle_job_probe", "scheduler_quiescence_probe"])
def test_quiescence_probe_completes_empty_routes_on_slow_shared_storage(tmp_path, monkeypatch, kind):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "project-runtime")
    now = 0

    monkeypatch.setattr(
        scheduler_ops,
        "_probe_slice_budget",
        lambda: SliceBudget(policy=probe_work_budget_policy(), clock_ns=lambda: now),
    )
    orig_charge = ready_v3_traversal._charge_operation

    def slow_charge(budget):
        nonlocal now
        # Exceeds the legacy 50ms slice deadline across lanes (80ms/op),
        # matching slow shared HDD behavior while staying within the 500ms probe budget.
        now += 80_000_000
        return orig_charge(budget)

    monkeypatch.setattr(ready_v3_traversal, "_charge_operation", slow_charge)
    request = _probe_request(cfg, "slow-hdd", kind)

    result = scheduler_ops._scheduler_quiescence_probe(request, runtime.root)
    assert result["state"] == "quiescent"
    assert result["scheduling_model"] == "ranked_queue_v1"


@pytest.mark.parametrize("kind", ["idle_job_probe", "scheduler_quiescence_probe"])
def test_quiescence_probe_still_yields_and_resumes_past_probe_deadline(tmp_path, monkeypatch, kind):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "project-runtime")
    now = 0

    monkeypatch.setattr(
        scheduler_ops,
        "_probe_slice_budget",
        lambda: SliceBudget(policy=probe_work_budget_policy(), clock_ns=lambda: now),
    )
    orig_charge = ready_v3_traversal._charge_operation
    calls = 0

    def very_slow_charge(budget):
        nonlocal now, calls
        orig_charge(budget)
        calls += 1
        if calls == 1:
            # Exceeds even the 500ms probe soft deadline on the first slice to verify bounded yielding.
            now += 600_000_000

    monkeypatch.setattr(ready_v3_traversal, "_charge_operation", very_slow_charge)
    request = _probe_request(cfg, "very-slow-hdd", kind)

    first = scheduler_ops._scheduler_quiescence_probe(request, runtime.root)
    assert first["state"] == "pending"
    assert first["scheduling_model"] == "ranked_queue_v1"
    assert first["probe_state"]["scheduling_model"] == "ranked_queue_v1"
    assert first["probe_state"]["continuation"]["lane"] in {"gpu", "cpu"}

    request.parameters["probe_state"] = first["probe_state"]
    second = scheduler_ops._scheduler_quiescence_probe(request, runtime.root)
    assert second["state"] == "quiescent"
