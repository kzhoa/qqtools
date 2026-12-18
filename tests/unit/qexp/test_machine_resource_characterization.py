"""C0 baseline semantic characterization tests for machine resource observation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent.external_vram import order_free_gpus_by_external_vram, summarize_external_vram_evidence
from qqtools.plugins.qexp.machine_state import _structural_gpu_visibility, publish_machine_snapshots
from qqtools.plugins.qexp.runtime.paths import shared_paths
from qqtools.plugins.qexp.runtime.project_format import project_id as compute_project_id
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.task_queue_controls import _read_machine_gather_capacity
from qqtools.plugins.qexp.scheduling.project_io_transitions import _evaluate_active_gather_competitor_barrier
from tests.unit.qexp.test_gather_claim_fencing import _setup_project


def _iso(dt: datetime) -> str:
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def test_c0_external_vram_representations_and_precedence() -> None:
    """Lock all baseline external-VRAM evidence representations before relocation."""
    # 1. Standard gpus map with per-entry gpu_id and busy flags under skip-busy.
    obs_standard = {
        "policy": "skip-busy",
        "status": "available",
        "gpus": {
            "0": {"gpu_id": 0, "busy": True, "external_vram_mib": 4096},
            "1": {"gpu_id": 1, "busy": False, "external_vram_mib": 0},
        },
    }
    ev_std = summarize_external_vram_evidence(obs_standard, free_gpu_ids=[0, 1])
    assert ev_std.disposition == "skip_busy_active"
    assert ev_std.excluded_busy_gpu_ids == (0,)
    assert ev_std.preferred_clean_gpu_ids == (1,)
    assert order_free_gpus_by_external_vram([0, 1], obs_standard) == ([1], [0])

    # 2. Omitted policy: order_free_gpus_by_external_vram defaults to 'prefer-clean',
    #    whereas summarize_external_vram_evidence returns 'observation_missing'.
    obs_no_policy = {
        "status": "available",
        "gpus": {
            "0": {"gpu_id": 0, "busy": True},
            "1": {"gpu_id": 1, "busy": False},
        },
    }
    assert order_free_gpus_by_external_vram([0, 1], obs_no_policy) == ([1, 0], [])
    ev_no_pol = summarize_external_vram_evidence(obs_no_policy, free_gpu_ids=[0, 1])
    assert ev_no_pol.disposition == "observation_missing"
    assert ev_no_pol.preferred_clean_gpu_ids == (0, 1)

    # 3. Ignore policy suppresses busy exclusion even when busy entries exist.
    obs_ignore = {**obs_standard, "policy": "ignore"}
    assert summarize_external_vram_evidence(obs_ignore, free_gpu_ids=[0, 1]).disposition == "ignore"
    assert order_free_gpus_by_external_vram([0, 1], obs_ignore) == ([0, 1], [])

    # 4. Unavailable telemetry suppresses busy exclusion and reports telemetry_unavailable.
    obs_unavail = {**obs_standard, "status": "unavailable", "reason": "nvml_unavailable"}
    ev_unavail = summarize_external_vram_evidence(obs_unavail, free_gpu_ids=[0, 1])
    assert ev_unavail.disposition == "telemetry_unavailable"
    assert ev_unavail.excluded_busy_gpu_ids == ()
    assert order_free_gpus_by_external_vram([0, 1], obs_unavail) == ([0, 1], [])

    # 5. blocked_gpu_ids / busy_gpu_ids list representation (test_gather_why.py:179-186 shape).
    obs_list_only = {
        "policy": "skip-busy",
        "status": "available",
        "threshold_mib": 1024,
        "blocked_gpu_ids": [0, 1],
        "busy_gpu_ids": [0, 1],
        "gpus": {"0": {"external_vram_mib": 2048}, "1": {"external_vram_mib": 3072}},
    }
    assert summarize_external_vram_evidence(obs_list_only).excluded_busy_gpu_ids == (0, 1)

    # 6. Explicit empty blocked_gpu_ids=[] takes precedence over non-empty busy_gpu_ids.
    obs_empty_blocked = {
        "policy": "skip-busy",
        "status": "available",
        "blocked_gpu_ids": [],
        "busy_gpu_ids": [2],
        "gpus": {},
    }
    assert summarize_external_vram_evidence(obs_empty_blocked).excluded_busy_gpu_ids == ()


def test_c0_gather_arming_accepts_legacy_fresh_external_vram_status(tmp_path: Path) -> None:
    """Lock runtime/task_queue_controls.py:834 legacy status='fresh' compatibility."""
    cfgs, _rt, _project_id, reg_gens = _setup_project(tmp_path, machines=("g1",))
    cfg = cfgs["g1"]
    now = datetime.now(timezone.utc)
    state_dir = shared_paths(cfg.shared_root)["machines"] / "g1" / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        state_dir / "agent.json",
        {
            "agent": {
                "machine_name": "g1",
                "registration_generation": reg_gens["g1"],
                "heartbeat_at": _iso(now),
                "heartbeat_interval_seconds": 10.0,
                "observed_state": "idle",
                "gpu_policy": {
                    "visible_status": "available",
                    "visible_gpu_ids": [0, 1],
                    "draining_gpu_ids": [],
                    "external_vram": {
                        "policy": "skip-busy",
                        "status": "fresh",
                        "blocked_gpu_ids": [0],
                    },
                },
            }
        },
    )
    c_structural, c_ext = _read_machine_gather_capacity(cfg.shared_root.resolve(), "g1")
    assert (c_structural, c_ext) == (2, 1)


@pytest.mark.parametrize("summary_fault", ["missing", "stale", "signature_mismatch"])
def test_c0_strict_gather_claim_barrier_fails_closed_at_zero_reservations(tmp_path: Path, summary_fault: str) -> None:
    """Fresh gpu.json with 0 reservations + missing/stale/mismatched summary.json must return gather_unresolved."""
    from qqtools.plugins.qexp import submit

    cfgs, _rt, project_id, _reg_gens = _setup_project(tmp_path, machines=("g1",))
    cfg = cfgs["g1"]
    now = datetime.now(timezone.utc)

    t_gather = submit(cfg, ["echo", "gather"], requested_gpus=4, placement={"mode": "machines", "machines": ["g1"]})
    t_comp = submit(cfg, ["echo", "comp"], requested_gpus=1, placement={"mode": "machines", "machines": ["g1"]})

    publish_machine_snapshots(
        cfg,
        instance_id="inst-g1",
        pid=12345,
        agent_mode="daemon",
        observed_state="idle",
        active_attempt_ids=[],
        visible_gpu_ids=[0, 1, 2, 3],
        reserved_gpu_ids=[],
        reservation_summaries=[],
        heartbeat_interval_seconds=10.0,
        started_at=_iso(now - timedelta(minutes=5)),
        idle_since_at=_iso(now - timedelta(minutes=1)),
        observed_at=_iso(now),
        gpu_policy={"visible_status": "available", "discovery_status": "available", "draining_gpu_ids": []},
    )
    summary_path = shared_paths(cfg.shared_root)["machines"] / "g1" / "state" / "summary.json"
    if summary_fault == "missing":
        summary_path.unlink()
    elif summary_fault == "stale":
        doc = read_json(summary_path)
        doc["summary"]["observed_at"] = _iso(now - timedelta(seconds=600))
        atomic_replace(summary_path, doc)
    elif summary_fault == "signature_mismatch":
        doc = read_json(summary_path)
        doc["summary"]["occupancy_signature"] = "0" * 64
        atomic_replace(summary_path, doc)

    reason = _evaluate_active_gather_competitor_barrier(
        cfg,
        gather_target=t_gather,
        competitor_task=t_comp,
        offer={"reservation_id": "res-comp", "gpu_ids": [0]},
        project_id=project_id,
    )
    assert reason == "gather_unresolved"


def test_c0_publisher_configured_empty_with_unavailable_discovery_stays_conservative(tmp_path: Path) -> None:
    """Characterize publisher conservatism vs live resolve_gpu_policy when discovery_status='unavailable'."""
    from qqtools.plugins.qexp.gpu_policy import GpuDiscovery, resolve_gpu_policy

    structural = _structural_gpu_visibility(
        visible=[],
        reserved=[],
        policy={"visible_status": "empty", "discovery_status": "unavailable"},
    )
    assert structural["capacity_known"] is False
    assert structural["visible_gpus"] == []

    # Contrast with live local dispatch: explicit configured=() yields visible_status='empty' even when discovery fails.
    live_view = resolve_gpu_policy(
        tmp_path,
        discovery=GpuDiscovery(None, "unavailable", "probe_failed"),
        environment_gpu_ids=(),
        environment_status="valid",
    )
    assert live_view.visible_status == "empty"
    assert live_view.visible_gpu_ids == ()
    assert live_view.discovery_status == "unavailable"
