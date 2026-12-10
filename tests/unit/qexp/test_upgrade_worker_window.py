from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp.agent.project_io import fence as fence_module
from qqtools.plugins.qexp.agent.project_io.handlers import upgrade_ops
from qqtools.plugins.qexp.runtime.upgrade import framework


def _status():
    return {
        "state": "runnable",
        "pending": True,
        "can_run": True,
        "admission_blocked": False,
        "next_probe_at": None,
        "migrations": [{"name": "migration", "phase": "backfill", "state": "runnable", "in_flight": False}],
        "invocation": {
            "slice_committed": True,
            "meaningful_progress": True,
            "contended_lock": None,
            "delta": None,
            "next_probe_at": None,
            "migration": "migration",
            "phase": "backfill",
        },
    }


def _run(monkeypatch, *, slice_seconds=0, discovery_seconds=0, transform=None):
    now = [0.0]
    calls = []

    class Coordinator:
        def __init__(self, cfg):
            pass

        def discover(self):
            now[0] += discovery_seconds
            return _status()

        def advance(self, **kwargs):
            calls.append(kwargs)
            now[0] += slice_seconds
            result = _status()
            if transform:
                transform(result)
            return result

    monkeypatch.setattr(framework, "UpgradeCoordinator", Coordinator)
    monkeypatch.setattr(upgrade_ops, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(upgrade_ops, "load_root_config", lambda *a: SimpleNamespace(shared_root="root"))
    monkeypatch.setattr(fence_module, "fenced_mutations", lambda *a: nullcontext())
    monkeypatch.setattr(upgrade_ops, "current_registry_binding", lambda *a: None)
    request = SimpleNamespace(
        canonical_shared_root="/unused",
        executor_epoch="epoch",
        runtime_id="runtime",
        parameters={"machine_name": "machine"},
    )
    fence = fence_module.MutationFence(request, Path("/unused"), {})
    result = upgrade_ops._upgrade_service(request, Path("/unused"), {}, fence)
    return calls, result


@pytest.mark.parametrize(
    ("slice_seconds", "discovery_seconds", "expected"), [(0, 0, 8), (0.75, 0, 3), (3, 0, 1), (0.6, 1.5, 1), (0, 3, 1)]
)
def test_window_call_and_elapsed_limits(monkeypatch, slice_seconds, discovery_seconds, expected):
    calls, _ = _run(monkeypatch, slice_seconds=slice_seconds, discovery_seconds=discovery_seconds)
    assert calls == [{}] + [{"continuation": ("migration", "backfill")}] * (expected - 1)


@pytest.mark.parametrize(
    "stop",
    [
        "contention",
        "peer_progress",
        "no_progress",
        "uncommitted",
        "probe",
        "retry",
        "phase",
        "migration",
        "pause",
        "waiting",
        "io_failure",
        "missing_invocation",
    ],
)
def test_window_stops_without_own_runnable_progress(monkeypatch, stop):
    def transform(status):
        invocation = status["invocation"]
        if stop in {"contention", "peer_progress"}:
            invocation.update(contended_lock="upgrade", slice_committed=False, observed_progress=True)
        elif stop == "no_progress":
            invocation["meaningful_progress"] = False
        elif stop == "uncommitted":
            invocation["slice_committed"] = False
        elif stop == "probe":
            invocation["next_probe_at"] = "2999-01-01T00:00:00Z"
        elif stop == "retry":
            status["migrations"][0]["next_retry_at"] = "2999-01-01T00:00:00Z"
        elif stop in {"phase", "migration"}:
            status["migrations"][0]["phase" if stop == "phase" else "name"] = "other"
        elif stop in {"pause", "waiting", "io_failure"}:
            status["state"] = {"pause": "paused", "waiting": "waiting", "io_failure": "repair_required"}[stop]
        else:
            status.pop("invocation")

    calls, result = _run(monkeypatch, transform=transform)
    assert calls == [{}]
    expected = _status()
    transform(expected)
    assert result["state"] == expected["state"]
    assert set(result) == {"state", "pending", "can_run", "admission_blocked", "idle_blocking", "next_probe_at"}


def test_generic_invocation_delta_can_continue(monkeypatch):
    def transform(status):
        status["invocation"].pop("meaningful_progress")
        status["invocation"]["delta"] = {"kind": "units", "before": 1, "after": 2}

    calls, _ = _run(monkeypatch, transform=transform)
    assert len(calls) == 8


@pytest.mark.parametrize("case", ["passive", "repair", "admission", "other_migration", "error", "other_blocker"])
def test_idle_during_passive_writer_wait(monkeypatch, case):
    def transform(status):
        status.update(state="waiting", migration_blocked=False)
        item = status["migrations"][0]
        item.update(phase="activation", state="waiting", blocker="writer_floor", detail={"allows_agent_exit": True})
        if case == "repair":
            status["migration_blocked"] = True
        elif case == "admission":
            status["admission_blocked"] = True
        elif case == "other_migration":
            status["migrations"].append({"name": "other", "state": "waiting"})
        elif case == "error":
            item["error"] = "failed"
        elif case == "other_blocker":
            item["blocker"] = "unverified_registration"

    _, evidence = _run(monkeypatch, transform=transform)
    assert evidence["pending"]
    assert evidence["idle_blocking"] == (case != "passive")


def test_future_passive_wait_permissions_are_independent(monkeypatch):
    def passive(status):
        status.update(state="waiting", migration_blocked=False)
        status["migrations"][0].update(
            phase="activation",
            state="waiting",
            blocker="writer_floor",
            in_flight=False,
            detail={"allows_idle_census": True},
        )

    _, evidence = _run(monkeypatch, transform=passive)
    assert evidence["idle_blocking"] and not evidence["census_blocking"]
    status = _status()
    passive(status)
    assert framework.upgrade_blocks_recovery(status)
    status["migrations"][0]["in_flight"] = True
    assert framework.upgrade_blocks_idle_census(status)
