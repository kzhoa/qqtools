"""Phase 4 integration tests for WriteThroughTurnTracker scan efficiency and invalidation."""

from __future__ import annotations

import os
import signal
import time
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent import dispatch_loop
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.dispatch_loop import dispatch_machine_cycle_locked
from qqtools.plugins.qexp.agent.project_io.controller import ProjectIOController
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
from qqtools.plugins.qexp.agent.project_io.protocol import PROJECT_IO_CAPACITY
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.executor import Executor as JobExecutor
from qqtools.plugins.qexp.runtime.locks import exclusive
from qqtools.plugins.qexp.runtime.project_activation import publish_project_activation
from qqtools.plugins.qexp.runtime.ready import repair_ready_index
from qqtools.plugins.qexp.runtime.store import read_json
from tests.helpers.qexp.lifecycle import wait_until
from tests.helpers.qexp.worker_diagnostics import describe_project_io_workers

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _register_projects(tmp_path: Path, names: tuple[str, ...], runtime: MachineRuntime):
    configs = []
    for name in names:
        cfg = init_shared_root(tmp_path / name / ".qexp", "gpu-1", runtime_root=tmp_path / f"{name}-rt")
        repair_ready_index(cfg)
        runtime.add_binding(cfg.shared_root, cfg.machine_name)
        configs.append(cfg)
    revision, bindings = runtime.load_registry_snapshot()
    by_root = {Path(binding.shared_root).resolve(): binding for binding in bindings}
    ordered_bindings = [by_root[cfg.shared_root.resolve()] for cfg in configs]
    return configs, revision, ordered_bindings


def test_healthy_dispatch_cycle_executes_at_most_two_admission_scans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    configs, _revision, _bindings = _register_projects(tmp_path, ("p0", "p1", "p2", "p3", "p4"), runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    runtime.project_io_executor = executor

    submit(configs[0], ["echo", "ok"], working_dir=tmp_path, requested_gpus=1)

    scan_calls: list[bool] = []
    record_scans_during_consume: list[int] = []
    real_snapshot = executor.admission_snapshot
    real_scan = executor._scan_records
    real_consume = executor.consume
    in_consume = [False]

    def counted_snapshot(*, replay_archives: bool):
        scan_calls.append(replay_archives)
        return real_snapshot(replay_archives=replay_archives)

    def counted_scan(*args, **kwargs):
        if in_consume[0]:
            record_scans_during_consume.append(1)
        return real_scan(*args, **kwargs)

    def wrapped_consume(request_id: str, current_request):
        in_consume[0] = True
        try:
            return real_consume(request_id, current_request)
        finally:
            in_consume[0] = False

    monkeypatch.setattr(executor, "admission_snapshot", counted_snapshot)
    monkeypatch.setattr(executor, "_scan_records", counted_scan)
    monkeypatch.setattr(executor, "consume", wrapped_consume)

    try:
        dispatch_machine_cycle_locked(runtime, available_gpus=[0], executor=JobExecutor(), supervise=False)

        assert len(scan_calls) <= 2, f"Expected <= 2 admission_snapshot calls, got {scan_calls}"
        assert scan_calls == [True, True]
        assert record_scans_during_consume == [], "consume() must not scan requests/processes directories"
    finally:
        if coordinator := getattr(runtime, "attempt_supervision_coordinator", None):
            coordinator.close()
        executor.shutdown()


def test_slot_freed_by_binding_validation_is_reused_by_scheduler_claim_same_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    configs, revision, bindings = _register_projects(tmp_path, ("p0", "p1", "p2", "p3", "p4"), runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    controller = ProjectIOController(runtime, executor)

    submit(configs[0], ["echo", "ok"], working_dir=tmp_path, requested_gpus=1)

    scan_calls: list[bool] = []
    record_scans_during_consume: list[int] = []
    real_snapshot = executor.admission_snapshot
    real_scan = executor._scan_records
    real_consume = executor.consume
    in_consume = [False]

    def counted_snapshot(*, replay_archives: bool):
        scan_calls.append(replay_archives)
        return real_snapshot(replay_archives=replay_archives)

    def counted_scan(*args, **kwargs):
        if in_consume[0]:
            record_scans_during_consume.append(1)
        return real_scan(*args, **kwargs)

    def wrapped_consume(request_id: str, current_request):
        in_consume[0] = True
        try:
            return real_consume(request_id, current_request)
        finally:
            in_consume[0] = False

    monkeypatch.setattr(executor, "admission_snapshot", counted_snapshot)
    monkeypatch.setattr(executor, "_scan_records", counted_scan)
    monkeypatch.setattr(executor, "consume", wrapped_consume)

    try:
        wait_until(
            "p0 validates",
            lambda: (
                controller.advance_binding_validation([bindings[0]], revision).get(bindings[0].project_id) is not None
            ),
            timeout=10,
            on_timeout=lambda: describe_project_io_workers(executor),
        )
        runtime.working_set.reconcile(bindings, revision=revision)
        runtime.working_set.apply_activation_registrations(
            [bindings[0]],
            {bindings[0].project_id: {"outcome": "registered", "acknowledgement": None}},
        )
        while intents := [
            intent
            for intent in runtime.working_set.select_activation_observations(limit=64)
            if intent.binding.project_id == bindings[0].project_id
        ]:
            runtime.working_set.apply_activation_observations(
                intents,
                {bindings[0].project_id: {"outcome": "observed", "checkpoint": None}},
            )
        observations: dict[str, dict] = {}
        wait_until(
            "p0 candidate observation ready",
            lambda: (
                observations.update(
                    controller.advance_scheduler_observations(
                        [bindings[0]], revision, lane="gpu", admission_role="primary"
                    )
                )
                or observations.get(bindings[0].project_id, {}).get("outcome") == "candidate"
            ),
            timeout=10,
            on_timeout=lambda: describe_project_io_workers(executor),
        )

        # Saturate all 4 executor slots with completed validate_binding requests (p1..p4).
        val_requests = [executor.prepare_validate_binding(binding, revision) for binding in bindings[1:5]]
        for req in val_requests:
            assert executor.start(req.request_id) is not None
        wait_until(
            "all four validation slots have ready results",
            lambda: all(executor.load_result(req.request_id) is not None for req in val_requests),
            timeout=10,
            on_timeout=lambda: describe_project_io_workers(executor),
        )

        scan_calls.clear()
        record_scans_during_consume.clear()
        with controller.admission_turn():
            validated = controller.advance_binding_validation(bindings, revision)
            assert {b.project_id for b in bindings[1:5]} <= set(validated)
            assert len(scan_calls) == 1
            assert record_scans_during_consume == []
            assert controller._admission._free_slots == PROJECT_IO_CAPACITY
            assert not controller._admission._blocked

            controller.advance_scheduler_claims(
                [bindings[0]],
                revision,
                lane="gpu",
                admission_role="primary",
                observations=observations,
                available_gpu_ids=[0],
                available_cpu_slots=0,
            )
            assert len(scan_calls) == 1
        assert len(scan_calls) == 2
        assert any(req.operation_kind == "scheduler_claim" for req in executor.unresolved_requests())
    finally:
        executor.shutdown()


def test_worker_crash_and_unknown_lock_contention_invalidate_tracker_immediately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _configs, revision, bindings = _register_projects(tmp_path, ("a", "b"), runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    controller = ProjectIOController(runtime, executor)

    snapshot_calls: list[bool] = []
    real_snapshot = executor.admission_snapshot

    def counted_snapshot(*, replay_archives: bool):
        snapshot_calls.append(replay_archives)
        return real_snapshot(replay_archives=replay_archives)

    monkeypatch.setattr(executor, "admission_snapshot", counted_snapshot)

    try:
        req_a = executor.prepare_validate_binding(bindings[0], revision)
        process_a = executor.start(req_a.request_id)
        assert process_a is not None

        with controller.admission_turn():
            controller.advance_binding_validation(bindings, revision)
            assert len(snapshot_calls) == 1
            assert controller._admission._free_slots == PROJECT_IO_CAPACITY - 1

            status_cached, unresolved_cached = controller._poll_admission_executor()
            assert len(snapshot_calls) == 1
            assert len(unresolved_cached) == 1
            assert status_cached["free_slot_count"] == PROJECT_IO_CAPACITY - 1

            # Simulate an asynchronous worker crash/exit mid-turn.
            os.kill(process_a.pid, signal.SIGKILL)
            wait_until(
                "killed worker exits",
                lambda: executor.has_external_turn_change(status_cached["executor_epoch"]),
                timeout=5,
            )

            # Next poll immediately detects worker EOF/exit and triggers a fresh disk scan.
            status_refreshed, unresolved_refreshed = controller._poll_admission_executor()
            assert len(snapshot_calls) == 2
            assert status_refreshed["executor_epoch"] == status_cached["executor_epoch"]
            assert len(unresolved_refreshed) == 1

            # Inject lock contention returning envelope == "unknown".
            with exclusive(executor.paths["project_io_lock"]):
                controller.turn_tracker.invalidate("injected_lock_contention")
                unknown_status, unknown_unresolved = controller._poll_admission_executor()
                assert unknown_status["envelope"] == "unknown"
                assert unknown_unresolved == ()
                assert controller._admission._free_slots == 0
                assert not controller.turn_tracker.active

            recovered_status, _ = controller._poll_admission_executor()
            assert recovered_status["envelope"] == "healthy"
            assert recovered_status["free_slot_count"] <= PROJECT_IO_CAPACITY
            assert len(snapshot_calls) == 4
    finally:
        executor.shutdown()


def test_dormant_binding_woken_mid_cycle_enters_refreshed_resident_bindings_same_cycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    configs, revision, bindings = _register_projects(tmp_path, ("awake", "dormant"), runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    runtime.project_io_executor = executor
    controller = dispatch_loop._project_io_controller(runtime)

    for binding in bindings:
        wait_until(
            f"validate {binding.project_id}",
            lambda b=binding: b.project_id in controller.advance_binding_validation(bindings, revision),
            timeout=10,
            on_timeout=lambda: describe_project_io_workers(executor),
        )

    runtime.working_set.reconcile(bindings, revision=revision)
    dormant_cfg = configs[1]
    dormant_binding = bindings[1]
    dormant_key = runtime.working_set._identity(dormant_binding)
    with runtime.working_set._lock:
        state = runtime.working_set._states[dormant_key]
        state.state = "dormant"
        runtime.working_set._resident_members.pop(dormant_key, None)
        runtime.working_set._add_dormant_locked(dormant_key)
    assert dormant_binding not in runtime.working_set.resident_bindings()

    publish_project_activation(dormant_cfg, "test_wake")

    snapshot_calls: list[bool] = []
    observed_dispatch_bindings: list[list[str]] = []
    real_snapshot = executor.admission_snapshot
    real_isolated_dispatch = dispatch_loop._dispatch_isolated_machine_cycle

    def counted_snapshot(*, replay_archives: bool):
        snapshot_calls.append(replay_archives)
        return real_snapshot(replay_archives=replay_archives)

    def capture_isolated_dispatch(rt, **kwargs):
        observed_dispatch_bindings.append([b.project_id for b in kwargs["bindings"]])
        return real_isolated_dispatch(rt, **kwargs)

    def wake_on_activation(rt, _ctrl, _rev, _reg):
        rt.working_set.activate(dormant_binding, "activation_replay")

    monkeypatch.setattr(executor, "admission_snapshot", counted_snapshot)
    monkeypatch.setattr(dispatch_loop, "_dispatch_isolated_machine_cycle", capture_isolated_dispatch)
    monkeypatch.setattr(dispatch_loop, "_advance_activation_working_set", wake_on_activation)

    try:
        dispatch_machine_cycle_locked(runtime, available_gpus=[0], executor=JobExecutor(), supervise=False)

        assert observed_dispatch_bindings
        assert dormant_binding.project_id in observed_dispatch_bindings[-1]
        assert len(snapshot_calls) <= 2, f"Expected <= 2 admission_snapshot calls, got {snapshot_calls}"
        assert read_json(dormant_cfg.shared_root / "schema" / "version.json")["schema"]["version"] >= 1
    finally:
        if coordinator := getattr(runtime, "attempt_supervision_coordinator", None):
            coordinator.close()
        executor.shutdown()
