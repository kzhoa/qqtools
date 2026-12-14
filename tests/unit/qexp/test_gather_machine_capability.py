"""Unit tests for Machine gather-v1 capability, snapshot coherence, and external VRAM evidence."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import MappingProxyType

from qqtools.plugins.qexp import machine_state
from qqtools.plugins.qexp.agent.external_vram import (
    ExternalVramEvidence,
    order_free_gpus_by_external_vram,
    summarize_external_vram_evidence,
)
from qqtools.plugins.qexp.agent.machine_snapshot_publication import SnapshotInputs
from qqtools.plugins.qexp.layout import machine_state_path
from qqtools.plugins.qexp.machine_config import init_shared_root
from qqtools.plugins.qexp.runtime.gather import GATHER_WRITER_CAPABILITY, validate_gather_target_capability
from qqtools.plugins.qexp.runtime.paths import machine_registration_path
from qqtools.plugins.qexp.runtime.project_format import (
    RANKED_QUEUE_CAPABILITY,
    TASK_EVENTS_CAPABILITY,
    project_id,
    read_project_schema,
)
from qqtools.plugins.qexp.runtime.records import utc_now
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json


def _register_eligible_machine(cfg, *, generation: str = "gen-g1", now: datetime | None = None) -> None:
    current = now or datetime.now(timezone.utc)
    expires = (current + timedelta(minutes=10)).isoformat().replace("+00:00", "Z")
    reg = {
        "version": 1,
        "project_id": project_id(cfg.shared_root),
        "shared_root": str(cfg.shared_root),
        "machine_name": cfg.machine_name,
        "generation": generation,
        "runtime_instance_id": f"rt-{cfg.machine_name}",
        "runtime_root": str(cfg.runtime_root),
        "state": "eligible",
        "eligibility_expires_at": expires,
        "recovery_prepared": True,
    }
    atomic_replace(machine_registration_path(cfg.shared_root, cfg.machine_name), {"registration": reg})


def test_machine_snapshot_advertises_gather_v1_and_passes_capability_gate(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    now = datetime(2026, 12, 14, 7, 0, 0, tzinfo=timezone.utc)
    now_iso = now.isoformat().replace("+00:00", "Z")
    _register_eligible_machine(cfg, generation="gen-g1", now=now)

    machine_state.publish_machine_snapshots(
        cfg,
        instance_id="agent-g1",
        pid=4321,
        agent_mode="daemon",
        observed_state="idle",
        active_attempt_ids=[],
        visible_gpu_ids=[0, 1, 2, 3],
        reserved_gpu_ids=[],
        heartbeat_interval_seconds=30.0,
        started_at=now_iso,
        idle_since_at=now_iso,
        gpu_policy={
            "mode": "auto",
            "visible_status": "available",
            "discovery_status": "available",
            "visible_gpu_ids": [0, 1, 2, 3],
            "draining_gpu_ids": [],
        },
        observed_at=now_iso,
    )
    # publish_machine_snapshots does not take registration_generation directly; set via locked helper
    # to mirror the shared machine_ops handler path.
    machine_state._write_machine_snapshots_locked(
        cfg,
        instance_id="agent-g1",
        pid=4321,
        agent_mode="daemon",
        observed_state="idle",
        active_attempt_ids=[],
        visible_gpu_ids=[0, 1, 2, 3],
        reserved_gpu_ids=[],
        heartbeat_interval_seconds=30.0,
        started_at=now_iso,
        idle_since_at=now_iso,
        gpu_policy={
            "mode": "auto",
            "visible_status": "available",
            "discovery_status": "available",
            "visible_gpu_ids": [0, 1, 2, 3],
            "draining_gpu_ids": [],
        },
        observed_at=now_iso,
        registration_generation="gen-g1",
    )

    agent = read_json(machine_state_path(cfg, "agent.json"))["agent"]
    assert agent["writer_capability"] == RANKED_QUEUE_CAPABILITY
    assert agent["writer_capabilities"] == [RANKED_QUEUE_CAPABILITY, GATHER_WRITER_CAPABILITY]

    schema = read_project_schema(cfg)
    assert schema["required_capabilities"] == [TASK_EVENTS_CAPABILITY, RANKED_QUEUE_CAPABILITY]

    result = validate_gather_target_capability(cfg, "g1", now_utc=now)
    assert result.eligible is True
    assert result.reason is None
    assert result.registration_generation == "gen-g1"


def test_external_vram_evidence_distinguishes_policies_and_unavailable_telemetry() -> None:
    gpus_payload = {
        "0": {"gpu_id": 0, "external_vram_mib": 100, "busy": False, "excluded_reason": None},
        "1": {"gpu_id": 1, "external_vram_mib": 8000, "busy": True, "excluded_reason": None},
        "2": {"gpu_id": 2, "external_vram_mib": 0, "busy": False, "excluded_reason": None},
    }

    skip_busy = {
        "status": "available",
        "reason": None,
        "policy": "skip-busy",
        "gpus": gpus_payload,
    }
    ev_skip = summarize_external_vram_evidence(skip_busy, free_gpu_ids=[0, 1, 2])
    assert isinstance(ev_skip, ExternalVramEvidence)
    assert ev_skip.disposition == "skip_busy_active"
    assert ev_skip.telemetry_available is True
    assert ev_skip.busy_gpu_ids == (1,)
    assert ev_skip.excluded_busy_gpu_ids == (1,)
    assert ev_skip.preferred_clean_gpu_ids == (0, 2)
    assert order_free_gpus_by_external_vram([0, 1, 2], skip_busy) == ([0, 2], [1])

    prefer_clean = {
        "status": "available",
        "reason": None,
        "policy": "prefer-clean",
        "gpus": gpus_payload,
    }
    ev_prefer = summarize_external_vram_evidence(prefer_clean, free_gpu_ids=[0, 1, 2])
    assert ev_prefer.disposition == "prefer_clean"
    assert ev_prefer.telemetry_available is True
    assert ev_prefer.busy_gpu_ids == (1,)
    assert ev_prefer.excluded_busy_gpu_ids == ()
    assert ev_prefer.preferred_clean_gpu_ids == (0, 2, 1)
    assert order_free_gpus_by_external_vram([0, 1, 2], prefer_clean) == ([0, 2, 1], [])

    ignore_obs = {
        "status": "available",
        "reason": None,
        "policy": "ignore",
        "gpus": gpus_payload,
    }
    ev_ignore = summarize_external_vram_evidence(ignore_obs, free_gpu_ids=[0, 1, 2])
    assert ev_ignore.disposition == "ignore"
    assert ev_ignore.busy_gpu_ids == ()
    assert ev_ignore.excluded_busy_gpu_ids == ()
    assert ev_ignore.preferred_clean_gpu_ids == (0, 1, 2)
    assert order_free_gpus_by_external_vram([0, 1, 2], ignore_obs) == ([0, 1, 2], [])

    unavailable_obs = {
        "status": "unavailable",
        "reason": "nvml_unavailable",
        "policy": "skip-busy",
        "gpus": {
            "0": {"gpu_id": 0, "external_vram_mib": None, "busy": False, "excluded_reason": None},
        },
    }
    ev_unavail = summarize_external_vram_evidence(unavailable_obs, free_gpu_ids=[0, 1, 2])
    assert ev_unavail.disposition == "telemetry_unavailable"
    assert ev_unavail.telemetry_available is False
    assert ev_unavail.reason == "nvml_unavailable"
    assert ev_unavail.busy_gpu_ids == ()
    assert ev_unavail.excluded_busy_gpu_ids == ()
    assert ev_unavail.preferred_clean_gpu_ids == (0, 1, 2)
    assert order_free_gpus_by_external_vram([0, 1, 2], unavailable_obs) == ([0, 1, 2], [])

    ev_missing = summarize_external_vram_evidence(None, free_gpu_ids=[0, 1])
    assert ev_missing.disposition == "observation_missing"
    assert ev_missing.telemetry_available is False
    assert ev_missing.excluded_busy_gpu_ids == ()


def test_gpu_and_summary_occupancy_signature_coherent_across_provisional_to_active_transition(
    tmp_path: Path,
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    t1 = "2026-12-14T07:00:00Z"
    t2 = "2026-12-14T07:00:05Z"
    ext_vram = {
        "status": "available",
        "reason": None,
        "policy": "skip-busy",
        "idle_job_gpu_ids": [],
        "busy_gpu_ids": [3],
        "blocked_gpu_ids": [3],
        "gpus": {
            "0": {"gpu_id": 0, "external_vram_mib": 0, "busy": False, "excluded_reason": None},
            "1": {"gpu_id": 1, "external_vram_mib": 0, "busy": False, "excluded_reason": None},
            "2": {"gpu_id": 2, "external_vram_mib": 0, "busy": False, "excluded_reason": None},
            "3": {"gpu_id": 3, "external_vram_mib": 9000, "busy": True, "excluded_reason": None},
        },
    }
    # Frozen nested MappingProxyType policy input must serialize cleanly.
    policy = MappingProxyType(
        {
            "mode": "auto",
            "visible_status": "available",
            "discovery_status": "available",
            "visible_gpu_ids": (0, 1, 2, 3),
            "draining_gpu_ids": (),
            "external_vram": MappingProxyType(ext_vram),
        }
    )

    provisional_res = [
        {
            "reservation_id": "res-1",
            "project_id": "proj-a",
            "group_name": "grp-a",
            "machine_name": "g1",
            "task_id": "task-1",
            "attempt_id": None,
            "gpu_ids": [0, 1],
            "state": "provisional",
            "admission": {"kind": "ranked"},
        }
    ]
    machine_state.publish_machine_snapshots(
        cfg,
        instance_id="agent-1",
        pid=100,
        agent_mode="daemon",
        observed_state="active",
        active_attempt_ids=[],
        visible_gpu_ids=[0, 1, 2, 3],
        reserved_gpu_ids=[0, 1],
        heartbeat_interval_seconds=30.0,
        started_at=t1,
        idle_since_at=None,
        reservation_summaries=provisional_res,
        gpu_policy=policy,
        observed_at=t1,
    )
    gpu_1 = read_json(machine_state_path(cfg, "gpu.json"))["gpu"]
    summary_1 = read_json(machine_state_path(cfg, "summary.json"))["summary"]
    sig_1 = gpu_1["occupancy_signature"]
    assert sig_1 == summary_1["occupancy_signature"]
    assert gpu_1["visible_gpus"] == [0, 1, 2, 3]
    assert gpu_1["draining_gpus"] == []
    assert gpu_1["external_busy_gpus"] == [3]
    assert gpu_1["external_vram_policy"] == "skip-busy"
    assert gpu_1["capacity_known"] is True
    assert summary_1["visible_gpus"] == [0, 1, 2, 3]
    assert summary_1["external_busy_gpus"] == [3]
    assert summary_1["capacity_known"] is True

    # Transition provisional -> active with identical reserved GPU IDs [0, 1].
    active_res = [{**provisional_res[0], "state": "active", "attempt_id": "att-1"}]
    machine_state.publish_machine_snapshots(
        cfg,
        instance_id="agent-1",
        pid=100,
        agent_mode="daemon",
        observed_state="active",
        active_attempt_ids=["att-1"],
        visible_gpu_ids=[0, 1, 2, 3],
        reserved_gpu_ids=[0, 1],
        heartbeat_interval_seconds=30.0,
        started_at=t1,
        idle_since_at=None,
        reservation_summaries=active_res,
        gpu_policy=policy,
        observed_at=t2,
    )
    gpu_2 = read_json(machine_state_path(cfg, "gpu.json"))["gpu"]
    summary_2 = read_json(machine_state_path(cfg, "summary.json"))["summary"]
    sig_2 = gpu_2["occupancy_signature"]
    assert sig_2 != sig_1
    assert sig_2 == summary_2["occupancy_signature"]
    assert gpu_2["observed_at"] == t2
    assert summary_2["observed_at"] == t2

    # Unrelated agent heartbeat/instance update preserves occupancy_signature and skips gpu/summary rewrites.
    t3 = "2026-12-14T07:01:30Z"
    machine_state.publish_machine_snapshots(
        cfg,
        instance_id="agent-2",
        pid=200,
        agent_mode="daemon",
        observed_state="active",
        active_attempt_ids=["att-1"],
        visible_gpu_ids=[0, 1, 2, 3],
        reserved_gpu_ids=[0, 1],
        heartbeat_interval_seconds=30.0,
        started_at=t1,
        idle_since_at=None,
        reservation_summaries=active_res,
        gpu_policy=policy,
        observed_at=t3,
    )
    gpu_3 = read_json(machine_state_path(cfg, "gpu.json"))["gpu"]
    summary_3 = read_json(machine_state_path(cfg, "summary.json"))["summary"]
    assert gpu_3["occupancy_signature"] == sig_2
    assert summary_3["occupancy_signature"] == sig_2
    assert gpu_3["observed_at"] == t2
    assert summary_3["observed_at"] == t2


def test_snapshot_inputs_scopes_reservations_by_project_and_matches_occupancy_signature() -> None:
    started = utc_now()
    ext_vram = {
        "status": "available",
        "reason": None,
        "policy": "skip-busy",
        "idle_job_gpu_ids": [],
        "busy_gpu_ids": [3],
        "blocked_gpu_ids": [3],
        "gpus": {"3": {"gpu_id": 3, "external_vram_mib": 4096, "busy": True, "excluded_reason": None}},
    }
    inputs = SnapshotInputs.from_observation(
        instance_id="agent-1",
        pid=101,
        visible_gpu_ids=[0, 1, 2, 3],
        reservations=[
            {
                "reservation_id": "res-a",
                "project_id": "proj-a",
                "group_name": "grp-a",
                "machine_name": "g1",
                "task_id": "task-secret-a",
                "attempt_id": "att-secret-a",
                "gpu_ids": [0],
                "state": "active",
            },
            {
                "reservation_id": "res-b",
                "project_id": "proj-b",
                "group_name": "grp-b",
                "machine_name": "g1",
                "task_id": "task-secret-b",
                "attempt_id": "att-secret-b",
                "gpu_ids": [1],
                "state": "provisional",
            },
        ],
        heartbeat_interval_seconds=30.0,
        started_at=started,
        gpu_policy={
            "mode": "auto",
            "visible_status": "available",
            "discovery_status": "available",
            "visible_gpu_ids": [0, 1, 2, 3],
            "draining_gpu_ids": [],
            "external_vram": ext_vram,
        },
    )
    params_a = inputs.parameters_for("proj-a")
    assert params_a["reserved_gpu_ids"] == [0, 1]
    assert [r["task_id"] for r in params_a["reservation_summaries"]] == ["task-secret-a"]
    assert inputs.occupancy_signature_for("proj-a") != inputs.occupancy_signature_for("proj-b")
