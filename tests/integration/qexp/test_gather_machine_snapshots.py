"""Integration tests for Machine gather-v1 snapshot publication and coherence."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
from qqtools.plugins.qexp.agent.project_io.fence import MutationFence
from qqtools.plugins.qexp.agent.project_io.handlers.machine_ops import _machine_snapshot_publish
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.layout import machine_state_path
from qqtools.plugins.qexp.machine_config import init_shared_root
from qqtools.plugins.qexp.runtime import store
from qqtools.plugins.qexp.runtime.gather import GATHER_WRITER_CAPABILITY, validate_gather_target_capability
from qqtools.plugins.qexp.runtime.project_format import RANKED_QUEUE_CAPABILITY, project_id
from qqtools.plugins.qexp.runtime.records import utc_now
from qqtools.plugins.qexp.runtime.store import read_json

pytestmark = pytest.mark.integration


def _execute_request(executor: ProjectIOExecutor, request):
    assert executor.start(request.request_id) is not None
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        executor.poll()
        result = executor.consume(request.request_id, request)
        if result is not None:
            return result
        time.sleep(0.01)
    raise AssertionError("ProjectIOExecutor timed out waiting for machine_snapshot_publish.")


def test_real_project_io_snapshot_publish_advertises_gather_v1_and_transitions_coherently(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "g1")
    cfg = init_shared_root(tmp_path / "project/.qexp", "g1")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    revision, _bindings = runtime.load_registry()
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    pid_str = project_id(cfg.shared_root)
    started_at = utc_now()

    gpu_policy = {
        "mode": "auto",
        "source": "nvml",
        "revision": 1,
        "configured_gpu_ids": None,
        "discovered_gpu_ids": [0, 1, 2, 3],
        "visible_gpu_ids": [0, 1, 2, 3],
        "undiscovered_configured_gpu_ids": [],
        "reserved_gpu_ids": [],
        "unreserved_gpu_ids": [0, 1, 2, 3],
        "draining_gpu_ids": [],
        "discovery_status": "available",
        "visible_status": "available",
        "discovery_reason": None,
        "visible_reason": None,
        "warnings": [{"code": "ext_vram", "message": "gpu 3 busy"}],
        "agent_running": True,
        "external_vram": {
            "status": "available",
            "reason": None,
            "threshold_mib": 1024,
            "policy": "skip-busy",
            "idle_job_gpu_ids": [],
            "busy_gpu_ids": [3],
            "blocked_gpu_ids": [3],
            "gpus": {
                "0": {"gpu_id": 0, "external_vram_mib": 0, "busy": False, "excluded_reason": None},
                "1": {"gpu_id": 1, "external_vram_mib": 0, "busy": False, "excluded_reason": None},
                "2": {"gpu_id": 2, "external_vram_mib": 0, "busy": False, "excluded_reason": None},
                "3": {"gpu_id": 3, "external_vram_mib": 6144, "busy": True, "excluded_reason": None},
            },
        },
    }

    try:
        provisional = [
            {
                "reservation_id": "res-1",
                "project_id": pid_str,
                "group_name": "grp-1",
                "machine_name": "g1",
                "task_id": "task-1",
                "attempt_id": None,
                "gpu_ids": [0, 1],
                "state": "provisional",
                "admission": {"kind": "ranked"},
            }
        ]
        req1 = executor.prepare_machine_snapshot_publish(
            binding,
            revision,
            instance_id="agent-g1",
            pid=2222,
            visible_gpu_ids=[0, 1, 2, 3],
            reserved_gpu_ids=[0, 1],
            reservation_summaries=provisional,
            heartbeat_interval_seconds=30.0,
            started_at=started_at,
            gpu_policy=gpu_policy,
        )
        res1 = _execute_request(executor, req1)
        assert res1.status == "completed"
        assert res1.evidence["outcome"] == "published"

        agent_doc = read_json(machine_state_path(cfg, "agent.json"))["agent"]
        gpu_doc_1 = read_json(machine_state_path(cfg, "gpu.json"))["gpu"]
        summary_doc_1 = read_json(machine_state_path(cfg, "summary.json"))["summary"]
        assert agent_doc["writer_capabilities"] == [RANKED_QUEUE_CAPABILITY, GATHER_WRITER_CAPABILITY]
        assert gpu_doc_1["occupancy_signature"] == summary_doc_1["occupancy_signature"]
        assert gpu_doc_1["visible_gpus"] == [0, 1, 2, 3]
        assert gpu_doc_1["external_busy_gpus"] == [3]
        assert gpu_doc_1["external_vram_policy"] == "skip-busy"
        assert gpu_doc_1["capacity_known"] is True

        cap = validate_gather_target_capability(cfg, "g1")
        assert cap.eligible is True
        assert cap.registration_generation == binding.registration_generation

        # Provisional -> active transition with unchanged reserved_gpu_ids=[0, 1].
        active = [{**provisional[0], "state": "active", "attempt_id": "att-1"}]
        req2 = executor.prepare_machine_snapshot_publish(
            binding,
            revision,
            instance_id="agent-g1",
            pid=2222,
            visible_gpu_ids=[0, 1, 2, 3],
            reserved_gpu_ids=[0, 1],
            reservation_summaries=active,
            heartbeat_interval_seconds=30.0,
            started_at=started_at,
            gpu_policy=gpu_policy,
        )
        res2 = _execute_request(executor, req2)
        assert res2.status == "completed"
        assert res2.evidence["outcome"] == "published"

        gpu_doc_2 = read_json(machine_state_path(cfg, "gpu.json"))["gpu"]
        summary_doc_2 = read_json(machine_state_path(cfg, "summary.json"))["summary"]
        assert gpu_doc_2["occupancy_signature"] != gpu_doc_1["occupancy_signature"]
        assert gpu_doc_2["occupancy_signature"] == summary_doc_2["occupancy_signature"]

        # Stop snapshot renders machine ineligible for new Gather while preserving schema.
        req_stop = executor.prepare_machine_snapshot_publish(
            binding,
            revision,
            instance_id="agent-g1",
            pid=2222,
            visible_gpu_ids=[0, 1, 2, 3],
            reserved_gpu_ids=[],
            reservation_summaries=[],
            heartbeat_interval_seconds=30.0,
            started_at=started_at,
            gpu_policy=gpu_policy,
            stop_reason="stopped",
        )
        res_stop = _execute_request(executor, req_stop)
        assert res_stop.status == "completed"
        assert res_stop.evidence["outcome"] == "published"

        cap_stopped = validate_gather_target_capability(cfg, "g1")
        assert cap_stopped.eligible is False
        assert cap_stopped.reason == "agent_not_active"
    finally:
        executor.shutdown()


def test_interrupted_publication_between_gpu_and_summary_surfaces_signature_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "g1")
    cfg = init_shared_root(tmp_path / "project/.qexp", "g1")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    revision, _bindings = runtime.load_registry()
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    pid_str = project_id(cfg.shared_root)
    started_at = utc_now()

    gpu_policy = {
        "mode": "auto",
        "visible_status": "available",
        "discovery_status": "available",
        "visible_gpu_ids": [0, 1],
        "draining_gpu_ids": [],
        "warnings": [],
    }

    try:
        req1 = executor.prepare_machine_snapshot_publish(
            binding,
            revision,
            instance_id="agent-g1",
            pid=3333,
            visible_gpu_ids=[0, 1],
            reserved_gpu_ids=[],
            reservation_summaries=[],
            heartbeat_interval_seconds=30.0,
            started_at=started_at,
            gpu_policy=gpu_policy,
        )
        res1 = _execute_request(executor, req1)
        assert res1.status == "completed"
        sig_initial = read_json(machine_state_path(cfg, "gpu.json"))["gpu"]["occupancy_signature"]

        req2 = executor.prepare_machine_snapshot_publish(
            binding,
            revision,
            instance_id="agent-g1",
            pid=3333,
            visible_gpu_ids=[0, 1],
            reserved_gpu_ids=[0],
            reservation_summaries=[
                {
                    "reservation_id": "res-2",
                    "project_id": pid_str,
                    "group_name": "grp-2",
                    "machine_name": "g1",
                    "task_id": "task-2",
                    "attempt_id": "att-2",
                    "gpu_ids": [0],
                    "state": "active",
                }
            ],
            heartbeat_interval_seconds=30.0,
            started_at=started_at,
            gpu_policy=gpu_policy,
        )

        # Simulate crash after writing gpu.json but before writing summary.json.
        original_replace = store.atomic_replace_advisory

        def fail_on_summary(path: Path, value):
            if path.name == "summary.json":
                raise OSError("simulated crash before summary.json")
            return original_replace(path, value)

        monkeypatch.setattr(store, "atomic_replace_advisory", fail_on_summary)
        fence = MutationFence(req2, runtime.root, executor.paths)
        with pytest.raises(OSError, match="simulated crash before summary.json"):
            _machine_snapshot_publish(req2, runtime.root, {}, fence)

        gpu_interrupted = read_json(machine_state_path(cfg, "gpu.json"))["gpu"]
        summary_interrupted = read_json(machine_state_path(cfg, "summary.json"))["summary"]
        assert gpu_interrupted["occupancy_signature"] != sig_initial
        assert summary_interrupted["occupancy_signature"] == sig_initial
        assert gpu_interrupted["occupancy_signature"] != summary_interrupted["occupancy_signature"]

        # Subsequent publish converges both files to matching occupancy_signature.
        monkeypatch.setattr(store, "atomic_replace_advisory", original_replace)
        evidence = _machine_snapshot_publish(req2, runtime.root, {}, MutationFence(req2, runtime.root, executor.paths))
        assert evidence["outcome"] == "published"

        gpu_recovered = read_json(machine_state_path(cfg, "gpu.json"))["gpu"]
        summary_recovered = read_json(machine_state_path(cfg, "summary.json"))["summary"]
        assert gpu_recovered["occupancy_signature"] == summary_recovered["occupancy_signature"]
        assert validate_gather_target_capability(cfg, "g1").eligible is True
    finally:
        executor.shutdown()
