"""Unit tests for runtime/machine_resource_observation.py and C2 queue/renderer fixes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.cli.output.queue import _can_use_approach_a, _render_gather_lines, render_queue
from qqtools.plugins.qexp.commands.queue_view import build_queue_view
from qqtools.plugins.qexp.runtime.gather import evaluate_gather_target_capability_from_evidence
from qqtools.plugins.qexp.runtime.machine_observation import read_snapshot_section
from qqtools.plugins.qexp.runtime.machine_resource_observation import (
    MachineResourceObservation,
    SnapshotSectionReader,
    observe_machine_resources,
)
from qqtools.plugins.qexp.runtime.paths import machine_registration_path, shared_paths
from qqtools.plugins.qexp.runtime.project_format import RANKED_QUEUE_CAPABILITY
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from tests.unit.qexp.test_queue_view import _publish_machine, _setup_project, _submit_one


def test_machine_resource_observation_enforces_trusted_empty_invariant_and_protocol(tmp_path: Path) -> None:
    # 1. Forbidden combination: availability != 'known' with non-empty trusted GPU tuple raises.
    with pytest.raises(ValueError, match="Trusted GPU capacity tuples"):
        MachineResourceObservation(
            machine_name="g1",
            availability="capacity_unknown",
            agent_state="idle",
            agent_freshness="fresh",
            resource_freshness="fresh",
            registration_status="eligible",
            visible_gpu_ids=(0, 1),
        )

    # 2. Default read_snapshot_section matches SnapshotSectionReader keyword-only protocol directly.
    reader: SnapshotSectionReader = read_snapshot_section
    sec, err, _ = reader(tmp_path / "missing.json", "gpu", max_bytes=1024)
    assert (sec, err) == (None, "missing")


def test_fresh_heartbeat_unknown_capacity_counts_unknown_gpus_and_renders_honestly(tmp_path: Path) -> None:
    """P3 regression + sibling renderer/header/next_actions checks."""
    cfg, runtime, cfgs = _setup_project(tmp_path, ("g1", "g2"))
    now_dt = datetime.now(timezone.utc).replace(microsecond=0)
    now_iso = now_dt.isoformat().replace("+00:00", "Z")

    # g1 (local): fresh heartbeat + fresh gpu.json, capacity_known=False with raw visible=[0,1,2,3], reserved=[0]
    _publish_machine(cfg, visible=[0, 1, 2, 3], reserved=[0], observed_at=now_iso)
    g1_gpu = shared_paths(cfg.shared_root)["machines"] / "g1" / "state" / "gpu.json"
    doc1 = read_json(g1_gpu)
    doc1["gpu"]["capacity_known"] = False
    doc1["gpu"]["visible_status"] = "pending"
    atomic_replace(g1_gpu, doc1)

    # g2 (remote): fresh heartbeat + fresh gpu.json, visible_status="pending", visible=[], reserved=[]
    _publish_machine(cfgs["g2"], visible=[], reserved=[], observed_at=now_iso)
    g2_gpu = shared_paths(cfg.shared_root)["machines"] / "g2" / "state" / "gpu.json"
    doc2 = read_json(g2_gpu)
    doc2["gpu"]["capacity_known"] = False
    doc2["gpu"]["visible_status"] = "pending"
    atomic_replace(g2_gpu, doc2)

    obs1 = observe_machine_resources(cfg, "g1", now_utc=now_dt, skew_allowance=5.0)
    assert obs1.availability == "capacity_unknown"
    assert obs1.visible_gpu_ids == ()
    assert obs1.reserved_gpu_ids == ()
    assert obs1.diagnostic_visible_gpu_ids == (0, 1, 2, 3)
    assert obs1.unknown_gpu_count == 4
    assert obs1.is_stale is False
    # Deep immutability: MappingProxyType prevents mutation.
    with pytest.raises(TypeError):
        obs1.group_gpu_usage["x"] = 1  # type: ignore[index]

    view = build_queue_view(cfg, local_machine_name="g1", local_runtime_root=runtime.root, now=now_dt)
    # P3 fix: unknown_gpus counts g1's 4 unknown slots; known aggregates are NOT inflated; stale_machine_count is 0.
    assert view["summary"]["stale_machine_count"] == 0
    assert view["summary"]["unknown_gpus"] == 4
    assert view["summary"]["visible_gpus"] == 0
    assert view["summary"]["reserved_visible_gpus"] == 0
    assert view["summary"]["draining_gpus"] == 0
    assert view["summary"]["unreserved_gpus"] == 0
    # Local machine has capacity_known=False -> doctor hint included.
    assert any("qexp doctor" in act for act in view["next_actions"])

    rendered = render_queue(view, {"terminal_width": 120, "color": False, "ascii": True})
    # All-unknown fleet header never prints misleading 0/0 GPUs reserved.
    assert "GPUs unknown" in rendered
    assert "0/0 GPUs reserved" not in rendered
    # g2 has slots=[] and capacity_known=False -> renders [ ? ], NEVER [ no GPUs ] or 0/0 reserved.
    assert "[ no GPUs ]" not in rendered
    assert "0/0 reserved" not in rendered
    assert "gpu capacity unknown" in rendered

    # Unresolved Gather carriage renders 'capacity unresolved', never '0 usable'.
    gather_lines = _render_gather_lines(
        {"gather": {"state": "unresolved", "requested_gpus": 4, "usable_unreserved_gpus": 0}},
        indent="  ",
        sep=" - ",
        group_filter=None,
        color=False,
    )
    assert "capacity unresolved" in gather_lines[0]
    assert "0 usable" not in gather_lines[0]

    # Approach A collapse rejects capacity_known=False machine.
    assert not _can_use_approach_a(
        {
            "filters": {},
            "shared_pools": [{"eligible_machines": ["g1", "g2"], "tasks": [{"task_id": "t1"}]}],
            "machines": view["machines"],
        },
        details=False,
    )


def test_budgeted_gather_hint_zero_extra_reads_and_validates_project_and_capabilities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Gather hint in build_queue_view reuses budgeted snapshots and enforces identity/capabilities."""
    import qqtools.plugins.qexp.commands.queue_view as qv_mod

    cfg, runtime, _ = _setup_project(tmp_path, ("g1",))
    now_dt = datetime.now(timezone.utc).replace(microsecond=0)
    now_iso = now_dt.isoformat().replace("+00:00", "Z")
    _publish_machine(
        cfg,
        visible=[0, 1, 2, 3],
        reserved=[0, 1],
        gpu_policy={
            "visible_status": "available",
            "discovery_status": "available",
            "visible_gpu_ids": [0, 1, 2, 3],
            "draining_gpu_ids": [],
        },
        observed_at=now_iso,
    )
    # Write eligible registration.json matching cfg so capability check can succeed.
    reg_path = machine_registration_path(cfg.shared_root, "g1")
    reg_doc = read_json(reg_path)
    reg_gen = reg_doc["registration"]["generation"]
    agent_path = shared_paths(cfg.shared_root)["machines"] / "g1" / "state" / "agent.json"
    agent_doc = read_json(agent_path)
    agent_doc["agent"]["registration_generation"] = reg_gen
    agent_doc["agent"]["observed_state"] = "active"
    atomic_replace(agent_path, agent_doc)
    gpu_path = shared_paths(cfg.shared_root)["machines"] / "g1" / "state" / "gpu.json"
    gpu_doc = read_json(gpu_path)
    gpu_doc["gpu"]["registration_generation"] = reg_gen
    atomic_replace(gpu_path, gpu_doc)

    _submit_one(cfg, name="wide", gpus=4, home_machine="g1")

    # Verify real low-level filesystem opens stay bounded via QueueObservationBudget (os.open + Path.open).
    import os

    real_os_open = os.open
    real_path_open = Path.open
    os_snapshot_opens: list[str] = []
    path_snapshot_opens: list[str] = []
    tracked_suffixes = ("agent.json", "gpu.json", "summary.json", "registration.json", "identity.json")

    def _counting_os_open(path, *args, **kwargs):
        s = os.fspath(path)
        if s.endswith(tracked_suffixes):
            os_snapshot_opens.append(s)
        return real_os_open(path, *args, **kwargs)

    def _counting_path_open(self, *args, **kwargs):
        s = str(self)
        if s.endswith(tracked_suffixes):
            path_snapshot_opens.append(s)
        return real_path_open(self, *args, **kwargs)

    monkeypatch.setattr(os, "open", _counting_os_open)
    monkeypatch.setattr(Path, "open", _counting_path_open)
    view = build_queue_view(cfg, local_machine_name="g1", local_runtime_root=runtime.root, now=now_dt)
    monkeypatch.undo()
    assert any("qexp task gather" in act for act in view["next_actions"])
    id_path = shared_paths(cfg.shared_root)["project"] / "identity.json"
    sum_path = shared_paths(cfg.shared_root)["machines"] / "g1" / "state" / "summary.json"
    assert os_snapshot_opens.count(str(agent_path)) == 1
    assert os_snapshot_opens.count(str(reg_path)) == 1
    assert os_snapshot_opens.count(str(gpu_path)) == 1
    assert os_snapshot_opens.count(str(sum_path)) == 1
    assert os_snapshot_opens.count(str(id_path)) == 1
    assert path_snapshot_opens == []
    assert view["observation_budget"]["file_reads_consumed"] >= len(os_snapshot_opens)

    # Persisted project/identity.json divergence (keeping BOTH ranked-queue-v1 and gather-v1) must reject hint
    # in exact agreement with validate_gather_target_capability.
    from qqtools.plugins.qexp.runtime.gather import validate_gather_target_capability

    orig_id_doc = read_json(id_path)
    atomic_replace(id_path, {"project": {**orig_id_doc["project"], "project_id": "diverged-project-id"}})
    view_bad_pid = build_queue_view(cfg, local_machine_name="g1", local_runtime_root=runtime.root, now=now_dt)
    cap_bad_pid = validate_gather_target_capability(cfg, "g1", now_utc=now_dt)
    assert cap_bad_pid.eligible is False
    assert not any("qexp task gather" in act for act in view_bad_pid["next_actions"])
    atomic_replace(id_path, orig_id_doc)

    # Missing gather-v1 capability must reject hint.
    agent_doc["agent"]["writer_capabilities"] = [RANKED_QUEUE_CAPABILITY]
    atomic_replace(agent_path, agent_doc)
    view_no_cap = build_queue_view(cfg, local_machine_name="g1", local_runtime_root=runtime.root, now=now_dt)
    assert not any("qexp task gather" in act for act in view_no_cap["next_actions"])


def test_c3_summary_machine_list_remote_ps_and_readiness_consistency(tmp_path: Path) -> None:
    """Verify C3 fixes: summary pending/signature, machine list '—', remote ps unavailable VRAM, readiness math."""
    from qqtools.plugins.qexp.cli.output.machine import _render_machines
    from qqtools.plugins.qexp.cli.output.porcelain import _render_project_summary
    from qqtools.plugins.qexp.commands.summary import _collect_project_external_vram, _inspect_machine_snapshot_readonly
    from qqtools.plugins.qexp.observer import list_machines
    from qqtools.plugins.qexp.task_scheduling_readiness import _observe_gpu_counts

    cfg, _runtime, cfgs = _setup_project(tmp_path, ("g1", "g2"))
    now_dt = datetime.now(timezone.utc).replace(microsecond=0)
    now_iso = now_dt.isoformat().replace("+00:00", "Z")
    old_iso = (now_dt - timedelta(minutes=10)).isoformat().replace("+00:00", "Z")

    # g1: fresh active heartbeat + steady-state older gpu.json (10 min old) with skip-busy unavailable VRAM.
    _publish_machine(
        cfg,
        visible=[0, 1],
        reserved=[0],
        gpu_policy={
            "visible_status": "available",
            "discovery_status": "available",
            "draining_gpu_ids": [],
            "external_vram": {"policy": "skip-busy", "status": "unavailable", "threshold_mib": 1024, "gpus": {}},
        },
        observed_at=now_iso,
    )
    g1_gen = read_json(machine_registration_path(cfg.shared_root, "g1"))["registration"]["generation"]
    for fn, sec in (("agent.json", "agent"), ("gpu.json", "gpu")):
        p = shared_paths(cfg.shared_root)["machines"] / "g1" / "state" / fn
        doc = read_json(p)
        doc[sec]["registration_generation"] = g1_gen
        if sec == "agent":
            doc[sec]["observed_state"] = "active"
        if sec == "gpu":
            doc[sec]["observed_at"] = old_iso
            doc[sec]["free_gpu_ids"] = [1]
        atomic_replace(p, doc)

    # Readiness must succeed on steady-state unchanged gpu.json AND return (2, 1), NOT (2, 2).
    assert _observe_gpu_counts(cfg, "g1", g1_gen) == (2, 1)

    # With GPU 0 draining (updated in both gpu.json and agent.json), visible=[0,1], draining=[0], unreserved=[1] -> (1, 1).
    for fn, sec in (("gpu.json", "gpu"), ("agent.json", "agent")):
        p = shared_paths(cfg.shared_root)["machines"] / "g1" / "state" / fn
        doc = read_json(p)
        if sec == "gpu":
            doc["gpu"]["draining_gpu_ids"] = [0]
        else:
            doc["agent"]["gpu_policy"]["draining_gpu_ids"] = [0]
        atomic_replace(p, doc)
    assert _observe_gpu_counts(cfg, "g1", g1_gen) == (1, 1)

    # g2: fresh heartbeat + visible_status='pending' (capacity unknown).
    _publish_machine(
        cfgs["g2"],
        visible=[],
        reserved=[],
        gpu_policy={"visible_status": "pending", "discovery_status": "available", "draining_gpu_ids": []},
        observed_at=now_iso,
    )
    g2_gen = read_json(machine_registration_path(cfg.shared_root, "g2"))["registration"]["generation"]
    for fn, sec in (("agent.json", "agent"), ("gpu.json", "gpu")):
        p = shared_paths(cfg.shared_root)["machines"] / "g2" / "state" / fn
        doc = read_json(p)
        doc[sec]["registration_generation"] = g2_gen
        if sec == "agent":
            doc[sec]["observed_state"] = "idle"
        atomic_replace(p, doc)

    # summary.py must now treat pending as capacity_known=False.
    snap_g2 = _inspect_machine_snapshot_readonly(cfg, "g2", now_dt=now_dt, skew_allowance=5.0)
    assert snap_g2["fresh"] is True
    assert snap_g2["capacity_known"] is False

    # machine list must render '—' (NOT '0/0 unreserved') for pending g2.
    machines = list_machines(cfg)
    g2_item = next(m for m in machines if m["machine"]["machine_name"] == "g2")
    assert g2_item["state"]["capacity_known"] is False
    rendered_machines = _render_machines({"machines": [g2_item]}, {"color": False, "terminal_width": 120})
    assert "0/0 unreserved" not in rendered_machines
    assert "—" in rendered_machines

    # Remote ps external VRAM must render 'unavailable', NEVER 'clean', for skip-busy unavailable telemetry.
    ext_items = _collect_project_external_vram(cfg)
    assert any(item["machine_name"] == "g1" and item["telemetry_available"] is False for item in ext_items)
    ps_rendered = _render_project_summary(
        {
            "project_root": str(cfg.project_root),
            "machine_external_vram": ext_items,
            "tasks": [],
            "counts": {},
            "status": "complete",
            "observed_total": 0,
        },
        machine={"machine_name": "other-host", "initialized": False},
        details=False,
        color=False,
        show_machine_header=False,
        presentation={"color": False, "terminal_width": 120},
    )
    assert "g1: unavailable" in ps_rendered
    assert "g1: clean" not in ps_rendered


def test_c4_and_c5_conflicting_policy_and_mixed_version_summary_parity(tmp_path: Path) -> None:
    """Conflicting top-level pending vs nested available fails closed across all 4 surfaces; mixed-version summary passes strict barrier."""
    from qqtools.plugins.qexp.commands.summary import _inspect_machine_snapshot_readonly
    from qqtools.plugins.qexp.observer import list_machines
    from qqtools.plugins.qexp.runtime.gather_recovery import _read_fresh_structural_gpu_capacity
    from qqtools.plugins.qexp.scheduling.project_io_transitions import _build_claim_gather_machine_view
    from qqtools.plugins.qexp.task_scheduling_readiness import _observe_gpu_counts

    cfg, runtime, _ = _setup_project(tmp_path, ("g1",))
    now_dt = datetime.now(timezone.utc).replace(microsecond=0)
    now_iso = now_dt.isoformat().replace("+00:00", "Z")
    _publish_machine(
        cfg,
        visible=[0, 1],
        reserved=[],
        gpu_policy={"visible_status": "available", "discovery_status": "available", "visible_gpu_ids": [0, 1]},
        observed_at=now_iso,
    )
    reg_gen = read_json(machine_registration_path(cfg.shared_root, "g1"))["registration"]["generation"]
    for fn, sec in (("agent.json", "agent"), ("gpu.json", "gpu")):
        p = shared_paths(cfg.shared_root)["machines"] / "g1" / "state" / fn
        doc = read_json(p)
        doc[sec]["registration_generation"] = reg_gen
        if sec == "agent":
            doc[sec]["observed_state"] = "active"
        atomic_replace(p, doc)

    # 1. Mixed-version summary reservation lacking publisher-only identity fields stays accepted by strict claim barrier.
    sum_path = shared_paths(cfg.shared_root)["machines"] / "g1" / "state" / "summary.json"
    sum_doc = read_json(sum_path)
    sum_doc["summary"]["machine_reservations"] = [{"gpu_ids": [0], "state": "active", "group_name": "grp"}]
    atomic_replace(sum_path, sum_doc)
    mv_mixed, _ = _build_claim_gather_machine_view(
        cfg,
        project_id="proj-1",
        gather_group_name="grp",
        competitor_task_id="t-comp",
        offer={"reservation_id": "r-comp", "gpu_ids": [1]},
        now=now_dt,
    )
    assert mv_mixed.capacity_known is True

    # 2. Conflicting top-level visible_status='pending' vs nested gpu_policy.visible_status='available' fails closed EVERYWHERE.
    gpu_path = shared_paths(cfg.shared_root)["machines"] / "g1" / "state" / "gpu.json"
    gpu_doc = read_json(gpu_path)
    gpu_doc["gpu"]["visible_status"] = "pending"
    gpu_doc["gpu"]["gpu_policy"] = {"visible_status": "available", "visible_gpu_ids": [0, 1]}
    atomic_replace(gpu_path, gpu_doc)

    qview = build_queue_view(cfg, local_machine_name="g1", local_runtime_root=runtime.root, now=now_dt)
    assert qview["machines"][0]["capacity_known"] is False
    assert qview["summary"]["unknown_gpus"] == 2
    assert qview["summary"]["visible_gpus"] == 0

    snap_sum = _inspect_machine_snapshot_readonly(cfg, "g1", now_dt=now_dt, skew_allowance=5.0)
    assert snap_sum["capacity_known"] is False

    machines = list_machines(cfg)
    assert machines[0]["state"]["capacity_known"] is False

    assert _observe_gpu_counts(cfg, "g1", reg_gen) is None
    assert (
        _read_fresh_structural_gpu_capacity(cfg.shared_root, "g1", now=now_dt, expected_registration_generation=reg_gen)
        is None
    )
    mv_conflict, _ = _build_claim_gather_machine_view(
        cfg,
        project_id="proj-1",
        gather_group_name=None,
        competitor_task_id="t-comp",
        offer={"reservation_id": "r-comp", "gpu_ids": [0]},
        now=now_dt,
    )
    assert mv_conflict.capacity_known is False


def test_interrupted_publication_ordering_renderer_and_gather_boundary_regressions(tmp_path: Path) -> None:
    """Regression suite for Codex implementation-review P1/P2 findings."""
    from qqtools.plugins.qexp.cli.output.machine import _render_machines
    from qqtools.plugins.qexp.cli.output.porcelain import _render_project_summary
    from qqtools.plugins.qexp.runtime.task_queue_controls import arm_task_gather
    from qqtools.plugins.qexp.scheduling.project_io_transitions import _evaluate_active_gather_competitor_barrier
    from qqtools.plugins.qexp.task_scheduling_readiness import _observe_gpu_counts

    cfg, _runtime, _ = _setup_project(tmp_path, ("g1",))
    now_dt = datetime.now(timezone.utc).replace(microsecond=0)
    now_iso = now_dt.isoformat().replace("+00:00", "Z")
    old_iso = (now_dt - timedelta(minutes=5)).isoformat().replace("+00:00", "Z")
    reg_gen = read_json(machine_registration_path(cfg.shared_root, "g1"))["registration"]["generation"]

    # 1. prefer-clean clean-first ordering in advisory observation usable_unreserved_gpu_ids.
    _publish_machine(
        cfg,
        visible=[1, 2],
        reserved=[],
        gpu_policy={
            "visible_status": "available",
            "discovery_status": "available",
            "visible_gpu_ids": [1, 2],
            "draining_gpu_ids": [],
            "external_vram": {
                "policy": "prefer-clean",
                "status": "available",
                "threshold_mib": 1024,
                "gpus": {
                    "1": {"gpu_id": 1, "busy": True, "external_vram_mib": 4096},
                    "2": {"gpu_id": 2, "busy": False, "external_vram_mib": 0},
                },
            },
        },
        observed_at=now_iso,
    )
    agent_path = shared_paths(cfg.shared_root)["machines"] / "g1" / "state" / "agent.json"
    gpu_path = shared_paths(cfg.shared_root)["machines"] / "g1" / "state" / "gpu.json"
    for p, sec in ((agent_path, "agent"), (gpu_path, "gpu")):
        doc = read_json(p)
        doc[sec]["registration_generation"] = reg_gen
        if sec == "agent":
            doc[sec]["observed_state"] = "active"
        atomic_replace(p, doc)
    obs_clean = observe_machine_resources(cfg, "g1", now_utc=now_dt, skew_allowance=5.0)
    assert obs_clean.usable_unreserved_gpu_ids == (2, 1)

    # 2. Interrupted publication: agent.json updated with reserved=[1,2] while older gpu.json still says free=[1,2].
    gpu_doc = read_json(gpu_path)
    gpu_doc["gpu"]["observed_at"] = old_iso
    gpu_doc["gpu"]["free_gpu_ids"] = [1, 2]
    gpu_doc["gpu"]["reserved_gpu_ids"] = []
    atomic_replace(gpu_path, gpu_doc)
    agent_doc = read_json(agent_path)
    agent_doc["agent"]["gpu_policy"]["reserved_gpu_ids"] = [1, 2]
    atomic_replace(agent_path, agent_doc)
    assert _observe_gpu_counts(cfg, "g1", reg_gen) is None
    obs_mid = observe_machine_resources(cfg, "g1", now_utc=now_dt, skew_allowance=5.0)
    assert obs_mid.availability == "resource_unfresh"
    assert obs_mid.stale_reason == "gpu_snapshot_policy_mismatch"
    # Recovery once gpu.json catches up:
    gpu_doc["gpu"]["reserved_gpu_ids"] = [1, 2]
    gpu_doc["gpu"]["free_gpu_ids"] = []
    atomic_replace(gpu_path, gpu_doc)
    assert _observe_gpu_counts(cfg, "g1", reg_gen) == (2, 0)
    assert observe_machine_resources(cfg, "g1", now_utc=now_dt, skew_allowance=5.0).availability == "known"

    # 3. Malformed unhashable status in gpu.json degrades cleanly without TypeError.
    gpu_doc["gpu"]["visible_status"] = []
    atomic_replace(gpu_path, gpu_doc)
    obs_bad_st = observe_machine_resources(cfg, "g1", now_utc=now_dt, skew_allowance=5.0)
    assert obs_bad_st.capacity_known is False
    assert _observe_gpu_counts(cfg, "g1", reg_gen) is None

    # 4. Authoritative telemetry_available=False rendering in machine list and ps, plus ignore with busy GPUs.
    rendered_unavail = _render_machines(
        [
            {
                "machine": {"machine_name": "g1"},
                "state": {
                    "freshness": "fresh",
                    "resource_freshness": "fresh",
                    "capacity_known": True,
                    "normalized_resources": {
                        "visible_gpu_count": 2,
                        "unreserved_gpu_count": 2,
                        "draining_gpu_ids": [],
                        "external_vram": {
                            "policy": "skip-busy",
                            "status": "available",
                            "telemetry_available": False,
                            "busy_gpu_ids": [],
                            "threshold_mib": 1024,
                        },
                    },
                },
            }
        ],
        {"color": False},
    )
    assert "unavailable · skip-busy" in rendered_unavail
    assert "clean · skip-busy" not in rendered_unavail

    rendered_ignore = _render_machines(
        [
            {
                "machine": {"machine_name": "g1"},
                "state": {
                    "freshness": "fresh",
                    "resource_freshness": "fresh",
                    "capacity_known": True,
                    "normalized_resources": {
                        "visible_gpu_count": 2,
                        "unreserved_gpu_count": 2,
                        "draining_gpu_ids": [],
                        "external_vram": {
                            "policy": "ignore",
                            "status": "available",
                            "telemetry_available": True,
                            "busy_gpu_ids": [],
                            "threshold_mib": 1024,
                        },
                    },
                },
            }
        ],
        {"color": False},
    )
    assert "ignored" in rendered_ignore
    assert "clean · ignore" not in rendered_ignore

    ps_unavail = _render_project_summary(
        {
            "project_root": str(tmp_path),
            "machine_external_vram": [
                {
                    "machine_name": "g2",
                    "policy": "skip-busy",
                    "status": "available",
                    "telemetry_available": False,
                    "threshold_mib": 1024,
                    "busy_gpu_ids": [],
                    "gpus": {},
                }
            ],
            "tasks": [],
            "counts": {},
            "status": "complete",
            "observed_total": 0,
        },
        machine={"machine_name": "g1"},
        details=False,
        color=False,
        show_machine_header=False,
        presentation={"color": False, "terminal_width": 120},
    )
    assert "g2: unavailable" in ps_unavail

    ps_ignored = _render_project_summary(
        {
            "project_root": str(tmp_path),
            "machine_external_vram": [
                {
                    "machine_name": "g2",
                    "policy": "ignore",
                    "status": "available",
                    "telemetry_available": True,
                    "threshold_mib": 1024,
                    "busy_gpu_ids": [],
                    "gpus": {},
                }
            ],
            "tasks": [],
            "counts": {},
            "status": "complete",
            "observed_total": 0,
        },
        machine={"machine_name": "g1"},
        details=False,
        color=False,
        show_machine_header=False,
        presentation={"color": False, "terminal_width": 120},
    )
    assert "g2: ignored" in ps_ignored
    assert "g2: clean" not in ps_ignored

    # 4b. Coherent unknown capacity published to BOTH agent.json and gpu.json stays capacity_unknown (not stale!).
    pending_policy = {"visible_status": "pending", "discovery_status": "available", "draining_gpu_ids": []}
    gpu_doc["gpu"]["visible_status"] = "pending"
    gpu_doc["gpu"]["gpu_policy"] = dict(pending_policy)
    atomic_replace(gpu_path, gpu_doc)
    agent_doc["agent"]["gpu_policy"] = dict(pending_policy)
    atomic_replace(agent_path, agent_doc)
    obs_coherent_pending = observe_machine_resources(cfg, "g1", now_utc=now_dt, skew_allowance=5.0)
    assert obs_coherent_pending.availability == "capacity_unknown"
    assert obs_coherent_pending.is_stale is False
    assert obs_coherent_pending.resource_freshness == "fresh"

    # 5. Gather arming (dry-run & live) respects agent-level external_vram fallback even when gpu.json exists.
    gpu_doc["gpu"]["visible_status"] = "available"
    gpu_doc["gpu"]["visible_gpus"] = [0, 1]
    gpu_doc["gpu"]["visible_gpu_ids"] = [0, 1]
    gpu_doc["gpu"]["reserved_gpu_ids"] = []
    gpu_doc["gpu"]["draining_gpu_ids"] = []
    gpu_doc["gpu"].pop("external_vram", None)
    gpu_doc["gpu"].pop("gpu_policy", None)
    atomic_replace(gpu_path, gpu_doc)
    agent_doc["agent"]["gpu_policy"] = {
        "visible_status": "available",
        "visible_gpu_ids": [0, 1],
        "draining_gpu_ids": [],
    }
    agent_doc["agent"]["external_vram"] = {"policy": "skip-busy", "status": "fresh", "blocked_gpu_ids": [0]}
    atomic_replace(agent_path, agent_doc)
    t_arm = _submit_one(cfg, name="arm2", gpus=2, home_machine="g1")
    for dry in (True, False):
        arm_res = arm_task_gather(cfg, t_arm["task_id"], "g1", dry_run=dry)
        assert arm_res["accepted"] == []
        assert arm_res["failed"][0]["reason"] == "external_vram_busy"

    # 6. Strict claim barrier fails closed on invalid reservation state or missing signature.
    from qqtools.plugins.qexp.runtime.tasks import load_task

    t_comp = _submit_one(cfg, name="comp1", gpus=1, home_machine="g1")
    t_arm_rec = load_task(cfg, t_arm["task_id"])
    t_comp_rec = load_task(cfg, t_comp["task_id"])
    sum_path = shared_paths(cfg.shared_root)["machines"] / "g1" / "state" / "summary.json"
    proj_id = read_json(shared_paths(cfg.shared_root)["project"] / "identity.json")["project"]["project_id"]
    for bad_state in ("invalid", []):
        s_doc = read_json(sum_path)
        s_doc["summary"]["observed_at"] = now_iso
        s_doc["summary"]["occupancy_signature"] = gpu_doc["gpu"].get("occupancy_signature") or "sig-ok"
        gpu_doc["gpu"]["observed_at"] = now_iso
        gpu_doc["gpu"]["occupancy_signature"] = s_doc["summary"]["occupancy_signature"]
        atomic_replace(gpu_path, gpu_doc)
        s_doc["summary"]["machine_reservations"] = [{"gpu_ids": [0], "state": bad_state, "project_id": proj_id}]
        atomic_replace(sum_path, s_doc)
        reason = _evaluate_active_gather_competitor_barrier(
            cfg,
            gather_target=t_arm_rec,
            competitor_task=t_comp_rec,
            offer={"reservation_id": "res-comp", "gpu_ids": [1]},
            project_id=proj_id,
        )
        assert reason == "gather_unresolved"

    # 7. Missing project_id on a strict claim reservation marks group_usage_known=False (never silently 0).
    from qqtools.plugins.qexp.scheduling.project_io_transitions import _build_claim_gather_machine_view

    s_doc = read_json(sum_path)
    s_doc["summary"]["machine_reservations"] = [{"gpu_ids": [0], "state": "active", "group_name": "G"}]
    atomic_replace(sum_path, s_doc)
    mv_no_pid, _ = _build_claim_gather_machine_view(
        cfg,
        project_id=proj_id,
        gather_group_name="G",
        competitor_task_id=t_comp_rec.task_id,
        offer={"reservation_id": "res-comp", "gpu_ids": [1]},
        now=now_dt,
    )
    assert mv_no_pid.capacity_known is True
    assert mv_no_pid.group_usage_known is False
