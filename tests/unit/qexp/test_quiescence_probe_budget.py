"""Regression tests for quiescence/idle_job_probe slice budget on slow shared storage."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.dispatch_probe import PrimaryProbeSession
from qqtools.plugins.qexp.agent.primary_probe_transport import encode_probe_session
from qqtools.plugins.qexp.agent.project_io.handlers import scheduler_ops
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.machine_config import init_shared_root
from qqtools.plugins.qexp.runtime.work_budget import SliceBudget, probe_work_budget_policy


def _probe_request(cfg, project_id: str, kind: str) -> SimpleNamespace:
    state = encode_probe_session(PrimaryProbeSession(), project_id, "gpu")
    return SimpleNamespace(
        operation_kind=kind,
        canonical_shared_root=str(cfg.shared_root),
        project_id=project_id,
        registration_generation="gen-1",
        registry_revision=1,
        executor_epoch="epoch-1",
        parameters={
            "probe_state": state,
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
    read_revision = scheduler_ops.ready_routes.ready_index_route_revision

    def slow_revision(*args, **kwargs):
        nonlocal now
        # Exceeds the legacy 50ms slice deadline across routes (80ms/op),
        # matching slow shared HDD behavior while staying within the 500ms probe budget.
        now += 80_000_000
        return read_revision(*args, **kwargs)

    monkeypatch.setattr(scheduler_ops.ready_routes, "ready_index_route_revision", slow_revision)
    request = _probe_request(cfg, "slow-hdd", kind)

    result = scheduler_ops._scheduler_quiescence_probe(request, runtime.root)
    assert result["state"] == "quiescent"
    assert "_scan_yield" not in result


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
    read_revision = scheduler_ops.ready_routes.ready_index_route_revision

    def very_slow_revision(*args, **kwargs):
        nonlocal now
        # Exceeds even the 500ms probe soft deadline to verify bounded yielding remains intact.
        now += 600_000_000
        return read_revision(*args, **kwargs)

    monkeypatch.setattr(scheduler_ops.ready_routes, "ready_index_route_revision", very_slow_revision)
    request = _probe_request(cfg, "very-slow-hdd", kind)

    first = scheduler_ops._scheduler_quiescence_probe(request, runtime.root)
    assert first["state"] == "pending"
    assert first["_scan_yield"].scope == "shared"
    assert first["probe_state"]["routes"]["home"]["is_complete"] is True

    request.parameters["probe_state"] = first["probe_state"]
    second = scheduler_ops._scheduler_quiescence_probe(request, runtime.root)
    assert second["state"] == "quiescent"
