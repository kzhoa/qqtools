"""Regression tests for CLI status, agent status, and diagnostics blocker observability."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent import diagnostics as agent_diagnostics
from qqtools.plugins.qexp.agent.capabilities import assess_machine_capabilities
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.diagnostic_recovery import _pid_start_time_ticks
from qqtools.plugins.qexp.agent.diagnostics import (
    MAINTENANCE_BLOCKERS_FILENAME,
    inspect_idle_job_blocker,
    publish_project_maintenance_blockers,
    publish_project_maintenance_blockers_unavailable,
    read_machine_maintenance_blockers,
)
from qqtools.plugins.qexp.agent.idle_job import IdleJobSupervisor
from qqtools.plugins.qexp.agent.idle_job_config import set_idle_job_config
from qqtools.plugins.qexp.agent.lifecycle import get_machine_agent_status
from qqtools.plugins.qexp.agent.setup import initialize_machine, initialize_project, register_projects
from qqtools.plugins.qexp.cli.local_handlers import dispatch_local
from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render
from qqtools.plugins.qexp.cli.parser import build_parser
from qqtools.plugins.qexp.runtime.store import atomic_replace

STAMP = "2026-12-13T01:00:00Z"
_DEFAULT = object()


def _write_maintenance_descriptor(
    shared_root: Path,
    filename: str,
    *,
    project_id: str,
    bucket: str = "active",
    kind: str = "group_cancel",
    target_id: str = "grp-stuck-1",
    work_generation: str = "gen-1",
    state: str = "waiting",
    phase: str = "discovery",
    retry_count: int = 4927,
    failure: dict[str, object] | None | object = _DEFAULT,
    retirement_proof: dict[str, object] | None = None,
) -> Path:
    target_dir = shared_root / "operations" / "maintenance-v1" / bucket
    target_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "schema_version": 1,
        "identity": {
            "project_id": project_id,
            "kind": kind,
            "target_id": target_id,
            "work_generation": work_generation,
        },
        "queue_position": 1,
        "progress_revision": 2,
        "phase": phase,
        "cursor": {},
        "state": state,
        "due_at": STAMP,
        "retry_count": retry_count,
        "created_at": STAMP,
        "updated_at": STAMP,
        "meaningful_progress_at": STAMP,
        "failure": {"code": "membership_coverage_pending", "phase": phase, "type": "TransientWait"}
        if failure is _DEFAULT
        else failure,
        "retirement_proof": retirement_proof,
    }
    path = target_dir / filename
    atomic_replace(path, record)
    return path


def _seed_idle_job_status(
    runtime: MachineRuntime,
    *,
    runtime_id: str,
    state: str = "waiting",
    reason: str = "unknown_demand",
    demand_code: str | None = "maintenance_retry_pending",
    demand_reason: str | None = None,
    project_ids: list[str] | None = None,
    last_reset_check: str | None = "maintenance_retry_pending",
    last_reset_at: str | None = None,
    agent_instance_id: str = "inst-1",
    supervision_active: bool = True,
) -> None:
    set_idle_job_config(runtime, enabled=True, command="python -c pass", idle_delay_seconds=60)
    now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    base = IdleJobSupervisor(runtime)._payload(state=state, reason=reason)
    base["supervision_active"] = supervision_active
    base["runtime_id"] = runtime_id
    envelope: dict[str, object] = {"idle_job_status": base}
    if demand_code is not None and reason == "unknown_demand":
        pids = project_ids or []
        detail: dict[str, object] = {
            "code": demand_code,
            "agent_instance_id": agent_instance_id,
            "observed_at": now_iso,
            "since": now_iso,
            "project_count": len(pids),
            "projects": [
                {
                    "project_id": pid,
                    "migration": None,
                    "phase": None,
                    "state": None,
                    "last_progress_at": None,
                    "detail_command": None,
                }
                for pid in pids[:3]
            ],
        }
        if demand_reason is not None:
            detail["reason"] = demand_reason
        envelope["idle_job_demand_detail"] = detail
    if last_reset_check is not None:
        envelope["idle_job_interval_detail"] = {
            "idle_elapsed_seconds": 0.0,
            "last_reset": {
                "check": last_reset_check,
                "elapsed_seconds": 55.0,
                "reset_at": last_reset_at or now_iso,
            },
            "last_stop": None,
        }
    atomic_replace(runtime.root / "idle-job" / "status.json", envelope)


def _seed_live_agent_process(runtime: MachineRuntime, *, runtime_id: str, instance_id: str = "inst-1") -> dict:
    pid = os.getpid()
    ticks = _pid_start_time_ticks(pid)
    runtime.paths["agent"].mkdir(parents=True, exist_ok=True)
    runtime.paths["pid"].write_text(f"{pid}\n", encoding="utf-8")
    proc = {
        "state": "active",
        "instance_id": instance_id,
        "pid": pid,
        "pid_start_time_ticks": ticks,
        "runtime_id": runtime_id,
    }
    atomic_replace(runtime.paths["agent"] / "status.json", {"machine_agent": proc})
    return proc


def test_publish_and_read_maintenance_blockers_captures_retired_intervention_and_avoids_shared_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1", agent_mode="daemon")
    proj = tmp_path / "proj-a"
    initialize_project(proj)
    register_projects(runtime, [proj])
    _, bindings = runtime.load_registry()
    binding = bindings[0]

    # Normal pending item with 0 retries and no failure should not be reported as a blocker.
    _write_maintenance_descriptor(
        binding.shared_root,
        "00-healthy.json",
        project_id=binding.project_id,
        bucket="active",
        kind="group_cancel",
        target_id="grp-ok",
        state="pending",
        retry_count=0,
        failure=None,
    )
    # Active waiting item with 4927 retries.
    _write_maintenance_descriptor(
        binding.shared_root,
        "01-stuck.json",
        project_id=binding.project_id,
        bucket="active",
        kind="group_cancel",
        target_id="grp-stuck",
        state="waiting",
        retry_count=4927,
    )
    # Real retired intervention item lives under retired/, not active/.
    _write_maintenance_descriptor(
        binding.shared_root,
        "02-intervention.json",
        project_id=binding.project_id,
        bucket="retired",
        kind="worker_removal",
        target_id="wk-1",
        state="intervention",
        retry_count=5,
        failure={"code": "maintenance_progress_lost", "type": "Intervention"},
        retirement_proof={"code": "maintenance_progress_lost"},
    )
    # Completed item under retired/ must not be reported.
    _write_maintenance_descriptor(
        binding.shared_root,
        "03-completed.json",
        project_id=binding.project_id,
        bucket="retired",
        kind="group_cancel",
        target_id="grp-done",
        state="completed",
        retry_count=0,
        failure=None,
    )
    # Corrupt, oversized, and symlinked files are silently skipped during worker publish.
    active_dir = binding.shared_root / "operations" / "maintenance-v1" / "active"
    (active_dir / "04-corrupt.json").write_text("{corrupt", encoding="utf-8")
    (active_dir / "05-oversized.json").write_text('{"pad": "' + ("x" * 70_000) + '"}', encoding="utf-8")
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    (active_dir / "06-symlink.json").symlink_to(outside)

    snapshot = publish_project_maintenance_blockers(runtime.root, binding.project_id, binding.shared_root)
    assert snapshot["total"] == 2
    assert [item["target_id"] for item in snapshot["items"]] == ["wk-1", "grp-stuck"]

    # Reading machine-local blockers must perform ZERO shared-root maintenance I/O (B4).
    maint_root = binding.shared_root / "operations" / "maintenance-v1"

    def guard(fn):
        def wrapped(path, *args, **kwargs):
            if isinstance(path, (str, Path)) and Path(os.path.abspath(path)).is_relative_to(maint_root):
                raise AssertionError(f"Unexpected shared maintenance I/O: {fn.__name__}({path})")
            return fn(path, *args, **kwargs)

        return wrapped

    with monkeypatch.context() as io_guard:
        for fn in ("open", "listdir", "scandir", "lstat"):
            io_guard.setattr(os, fn, guard(getattr(os, fn)))
        result = read_machine_maintenance_blockers(runtime, bindings)
        assert result is not None
        assert result["total"] == 2
        assert result["omitted_count"] == 0
        assert [item["target_id"] for item in result["items"]] == ["wk-1", "grp-stuck"]
        assert result["items"][0]["state"] == "intervention"
        assert result["items"][1]["retry_count"] == 4927
        assert result["items"][1]["failure_type"] == "TransientWait"
        assert result["items"][1]["failure_code"] == "membership_coverage_pending"

        # Filtering by project_id, reason (before capping), and limit works cleanly.
        assert read_machine_maintenance_blockers(runtime, bindings, project_id="other-project") is None
        limited = read_machine_maintenance_blockers(runtime, bindings, limit=1)
        assert limited is not None and limited["total"] == 2 and limited["omitted_count"] == 1
        assert [item["target_id"] for item in limited["items"]] == ["wk-1"]


def test_diagnostics_active_reason_filter_applies_before_cap_and_honors_limit(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1", agent_mode="daemon")
    proj = tmp_path / "proj-many"
    initialize_project(proj)
    register_projects(runtime, [proj])
    _, bindings = runtime.load_registry()
    binding = bindings[0]

    # Create 9 high-retry items with generic code + 1 lower-retry item with rare code.
    for idx in range(9):
        _write_maintenance_descriptor(
            binding.shared_root,
            f"high-{idx:02d}.json",
            project_id=binding.project_id,
            target_id=f"grp-high-{idx}",
            retry_count=1000 + idx,
            failure={"code": "membership_coverage_pending", "type": "TransientWait"},
        )
    _write_maintenance_descriptor(
        binding.shared_root,
        "rare.json",
        project_id=binding.project_id,
        target_id="grp-rare",
        retry_count=1,
        failure={"code": "rare_reason_code", "type": "TransientWait"},
    )
    publish_project_maintenance_blockers(runtime.root, binding.project_id, binding.shared_root)

    # --reason rare_reason_code must find grp-rare even though it ranked 10th (>8 cap) (N17).
    args_reason = build_parser().parse_args(
        [
            "agent",
            "diagnostics",
            "active",
            "--machine-runtime-root",
            str(runtime.root),
            "--reason",
            "rare_reason_code",
            "--format",
            "json",
        ]
    )
    outcome_reason = dispatch_local("agent_diagnostics_active", args_reason)
    blockers = outcome_reason.output.payload["maintenance_blockers"]
    assert blockers["total"] == 1
    assert [item["target_id"] for item in blockers["items"]] == ["grp-rare"]

    # --limit 2 must cap returned maintenance_blockers items to 2 (N17).
    args_limit = build_parser().parse_args(
        [
            "agent",
            "diagnostics",
            "active",
            "--machine-runtime-root",
            str(runtime.root),
            "--limit",
            "2",
            "--format",
            "json",
        ]
    )
    outcome_limit = dispatch_local("agent_diagnostics_active", args_limit)
    limited = outcome_limit.output.payload["maintenance_blockers"]
    assert limited["total"] == 10
    assert len(limited["items"]) == 2
    assert limited["omitted_count"] == 8


def test_capabilities_and_intake_surface_demand_projects_reason_and_last_reset(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1", agent_mode="daemon")
    runtime_id = runtime.observe_instance_id()
    proc = _seed_live_agent_process(runtime, runtime_id=runtime_id)

    _seed_idle_job_status(
        runtime,
        runtime_id=runtime_id,
        state="waiting",
        reason="unknown_demand",
        demand_code="maintenance_retry_pending",
        project_ids=["proj-id-1"],
        last_reset_check="maintenance_retry_pending",
    )

    cap = assess_machine_capabilities(
        runtime, runtime_id=runtime_id, agent_state="running", process=proc, identity_available=True
    )["idle_job"]
    assert cap["status"] == "degraded"
    assert cap["detail"]["demand_code"] == "maintenance_retry_pending"
    assert cap["detail"]["demand_project_ids"] == ["proj-id-1"]
    assert cap["detail"]["demand_project_count"] == 1
    assert cap["detail"]["last_reset_check"] == "maintenance_retry_pending"
    assert "last_reset_at" in cap["detail"]

    machine_payload = {
        "machine": "gpu-1",
        "machine_runtime_root": str(runtime.root),
        "agent": "running",
        "roster_known": True,
        "projects": [
            {
                "path": "/shared/alpha-proj",
                "project_id": "proj-id-1",
                "enabled": True,
                "intake": "ready",
                "reason": "Ready",
                "recovery": "none",
                "requires_action": False,
            }
        ],
        "issues": [],
        "details": {},
        "intake": "ready",
        "reason": "Ready to accept tasks",
        "recovery": "none",
        "requires_action": False,
        "scope": "machine",
        "kind": "status",
        "check": None,
        "next_action": "qexp agent status --details",
        "capabilities": {"idle_job": cap},
    }
    assert json.loads(render(CliOutput(OutputKind.MACHINE_STATUS, machine_payload), "json")) == machine_payload
    human = render(CliOutput(OutputKind.MACHINE_STATUS, machine_payload), "human")
    assert "Waiting for pending project maintenance to retry." in human
    assert "Blocking projects: alpha-proj" in human
    assert "Last idle reset: maintenance retry pending" in human

    # Healthy idle_delay with a recent reset also surfaces what last reset the timer.
    _seed_idle_job_status(
        runtime,
        runtime_id=runtime_id,
        state="waiting",
        reason="idle_delay",
        demand_code=None,
        last_reset_check="demand_census_unknown",
    )
    cap_delay = assess_machine_capabilities(
        runtime, runtime_id=runtime_id, agent_state="running", process=proc, identity_available=True
    )["idle_job"]
    assert cap_delay["status"] == "healthy"
    assert cap_delay["code"] == "idle_delay"
    assert cap_delay["detail"]["last_reset_check"] == "demand_census_unknown"
    delay_human = render(
        CliOutput(OutputKind.MACHINE_STATUS, {**machine_payload, "capabilities": {"idle_job": cap_delay}}), "human"
    )
    assert "Idle job · Healthy (waiting for idle delay · last reset: demand census unknown)" in delay_human

    # Negative schema checks for new optional detail keys.
    base_detail = {"state": "waiting", "supervision_active": True, "failure_count": 0}
    for bad_fields in (
        {"demand_reason": ""},
        {"demand_project_ids": ["a", "b", "c", "d"]},
        {"demand_project_ids": [123]},
        {"demand_project_count": -1},
        {"last_reset_check": ""},
        {"last_reset_at": 123},
    ):
        bad_cap = {**cap, "detail": {**base_detail, **bad_fields}}
        with pytest.raises((TypeError, ValueError)):
            render(
                CliOutput(OutputKind.MACHINE_STATUS, {**machine_payload, "capabilities": {"idle_job": bad_cap}}),
                "json",
            )


def test_agent_status_and_diagnostics_active_surface_maintenance_and_idle_blockers(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1", agent_mode="daemon")
    proj = tmp_path / "proj-alpha"
    initialize_project(proj)
    register_projects(runtime, [proj])
    _, bindings = runtime.load_registry()
    binding = bindings[0]
    runtime_id = runtime.observe_instance_id()
    _seed_live_agent_process(runtime, runtime_id=runtime_id)

    _write_maintenance_descriptor(
        binding.shared_root,
        "stuck-cancel.json",
        project_id=binding.project_id,
        kind="group_cancel",
        target_id="grp-42",
        state="waiting",
        retry_count=4927,
    )
    publish_project_maintenance_blockers(runtime.root, binding.project_id, binding.shared_root)
    _seed_idle_job_status(
        runtime,
        runtime_id=runtime_id,
        state="waiting",
        reason="unknown_demand",
        demand_code="maintenance_retry_pending",
        project_ids=[binding.project_id],
        last_reset_check="maintenance_retry_pending",
    )

    # 1. qexp agent status surfaces both maintenance_blockers and last_reset even in compact mode.
    status = get_machine_agent_status(runtime)
    assert status["maintenance_blockers"]["total"] == 1
    item = status["maintenance_blockers"]["items"][0]
    assert item["kind"] == "group_cancel"
    assert item["target_id"] == "grp-42"
    assert item["retry_count"] == 4927
    assert item["failure_code"] == "membership_coverage_pending"

    payload = {"action": "status", **status}
    assert json.loads(render(CliOutput(OutputKind.AGENT_STATUS, payload), "json")) == payload
    human = render(CliOutput(OutputKind.AGENT_STATUS, payload), "human")
    flat_human = " ".join(human.split())
    assert "Maintenance blockers" in human
    assert "group_cancel" in flat_human
    assert "grp-42" in flat_human
    assert "retries=4927" in flat_human
    assert "TransientWait: membership_coverage_pending" in flat_human
    assert "Last idle reset: maintenance_retry_pending after 55.0 seconds" in flat_human

    # 2. qexp agent diagnostics active surfaces maintenance_blockers and idle_job_blocker
    #    even when scheduler diagnostics store has not been created yet (zero findings).
    scheduler_root = runtime.root / "diagnostics" / "scheduler-v1"
    assert not scheduler_root.exists()
    args = build_parser().parse_args(
        ["agent", "diagnostics", "active", "--machine-runtime-root", str(runtime.root), "--format", "json"]
    )
    outcome = dispatch_local("agent_diagnostics_active", args)
    assert outcome.exit_code == 0
    assert not scheduler_root.exists()
    diag_payload = outcome.output.payload
    assert diag_payload["maintenance_blockers"]["total"] == 1
    assert diag_payload["idle_job_blocker"]["demand_code"] == "maintenance_retry_pending"
    assert diag_payload["idle_job_blocker"]["last_reset"]["check"] == "maintenance_retry_pending"
    assert json.loads(render(outcome.output, "json")) == diag_payload

    diag_human = render(outcome.output, "human")
    assert "Active maintenance blockers (1)" in diag_human
    assert "group_cancel" in diag_human
    assert "grp-42" in diag_human
    assert "4927" in diag_human
    assert "TransientWait: membership_coverage_pending" in diag_human
    assert "Idle Job blocker" in diag_human
    assert "maintenance_retry_pending" in diag_human

    # 3. inspect_idle_job_blocker returns None when project_id does not match.
    assert (
        inspect_idle_job_blocker(
            runtime, runtime_id=runtime_id, project_id="other-proj", agent_verified=True, agent_instance_id="inst-1"
        )
        is None
    )


def test_idle_job_blocker_gates_stale_resets_and_unverified_agents(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1", agent_mode="daemon")
    runtime_id = runtime.observe_instance_id()
    stale_iso = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat().replace("+00:00", "Z")

    # Stale historical reset while in idle_delay must NOT be surfaced as an active blocker (N19).
    _seed_idle_job_status(
        runtime,
        runtime_id=runtime_id,
        state="waiting",
        reason="idle_delay",
        demand_code=None,
        last_reset_check="demand_census_unknown",
        last_reset_at=stale_iso,
    )
    assert (
        inspect_idle_job_blocker(runtime, runtime_id=runtime_id, agent_verified=True, agent_instance_id="inst-1")
        is None
    )

    # Recent reset with verified live agent IS surfaced.
    _seed_idle_job_status(
        runtime,
        runtime_id=runtime_id,
        state="waiting",
        reason="idle_delay",
        demand_code=None,
        last_reset_check="demand_census_unknown",
    )
    recent = inspect_idle_job_blocker(runtime, runtime_id=runtime_id, agent_verified=True, agent_instance_id="inst-1")
    assert recent is not None
    assert recent["last_reset"]["check"] == "demand_census_unknown"

    # Without verified live agent and without active supervision, waiting+reset is not reported as active.
    _seed_idle_job_status(
        runtime,
        runtime_id=runtime_id,
        state="waiting",
        reason="idle_delay",
        demand_code=None,
        last_reset_check="demand_census_unknown",
        supervision_active=False,
    )
    assert inspect_idle_job_blocker(runtime, runtime_id=runtime_id, agent_verified=False) is None


def test_agent_status_idle_delay_shows_last_reset_and_empty_project_demand_reason() -> None:
    payload = {
        "action": "status",
        "agent_state": "active",
        "registry_revision": 0,
        "upgrade": {"projects": []},
        "machine_runtime_root": "/srv/machine",
        "pid": 123,
        "is_running": True,
        "projects": [],
        "idle_job": {
            "state": "waiting",
            "reason": "idle_delay",
            "demand_detail": None,
            "interval_detail": {
                "idle_elapsed_seconds": 12.0,
                "last_reset": {
                    "check": "demand_census_unknown",
                    "elapsed_seconds": 48.5,
                    "reset_at": STAMP,
                },
                "last_stop": None,
            },
        },
    }
    human = render(CliOutput(OutputKind.AGENT_STATUS, payload), "human")
    flat_human = " ".join(human.split())
    assert "Training is idle. Waiting for the configured start delay." in human
    assert f"Last idle reset: demand_census_unknown after 48.5 seconds at {STAMP}" in flat_human

    # Demand reason without project list is still rendered.
    payload_unknown = {
        **payload,
        "idle_job": {
            "state": "waiting",
            "reason": "unknown_demand",
            "demand_detail": {
                "code": "demand_census_unknown",
                "reason": "ready_scan_stalled",
                "live": True,
                "elapsed_seconds": 15.0,
                "project_count": 0,
                "projects": [],
            },
            "interval_detail": None,
        },
    }
    human_unknown = render(CliOutput(OutputKind.AGENT_STATUS, payload_unknown), "human")
    assert "Reason: ready scan stalled" in human_unknown


def test_project_status_output_renders_and_validates_optional_maintenance_blockers() -> None:
    payload = {
        "project": {"path": "/shared/proj", "project_id": "proj-1"},
        "local_participation": {
            "state": "registered",
            "binding": {
                "enabled": True,
                "machine_name": "g1",
                "registration_generation": "gen-1",
                "write_eligibility": "eligible",
            },
        },
        "local_agent": {"state": "active", "machine_name": "g1", "heartbeat": {"freshness": "fresh"}},
        "task_observation": {"state": "active", "reason": None},
        "project_snapshot": {"freshness": "fresh"},
        "scheduling_readiness": {"diagnostic_coverage": {"state": "complete"}},
        "scheduler_diagnostics": {"status": "available", "coverage": "complete", "active_count": 0},
        "maintenance_blockers": {
            "total": 1,
            "omitted_count": 0,
            "items": [
                {
                    "project_id": "proj-1",
                    "kind": "group_cancel",
                    "target_id": "grp-9",
                    "state": "waiting",
                    "retry_count": 120,
                    "failure_type": "TransientWait",
                    "failure_code": "membership_coverage_pending",
                }
            ],
        },
        "next_actions": [],
        "primary_action": None,
    }
    assert json.loads(render(CliOutput(OutputKind.STATUS, payload), "json")) == payload
    human = render(CliOutput(OutputKind.STATUS, payload), "human")
    assert "Maintenance blockers" in human
    assert "group_cancel target=grp-9 (waiting, retries=120, TransientWait: membership_coverage_pending)" in human
    assert "complete (no active findings)" not in human


def test_maintenance_blockers_snapshot_freshness_truncation_and_failure_semantics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1", agent_mode="daemon")
    proj = tmp_path / "proj-b7"
    initialize_project(proj)
    register_projects(runtime, [proj])
    _, bindings = runtime.load_registry()
    binding = bindings[0]

    # 1. More than 16 matching descriptors: snapshot stores 16, reader must preserve true total=30 & omitted_count=22.
    for idx in range(30):
        _write_maintenance_descriptor(
            binding.shared_root,
            f"item-{idx:02d}.json",
            project_id=binding.project_id,
            target_id=f"grp-{idx:02d}",
            retry_count=idx + 1,
        )
    snap = publish_project_maintenance_blockers(runtime.root, binding.project_id, binding.shared_root)
    assert snap["total"] == 30
    assert snap["omitted_count"] == 14
    assert snap["truncated"] is True
    assert snap["coverage"] == "partial"

    blockers = read_machine_maintenance_blockers(runtime, bindings, limit=8)
    assert blockers is not None
    assert blockers["total"] == 30
    assert len(blockers["items"]) == 8
    assert blockers["omitted_count"] == 22
    assert blockers["truncated"] is True
    assert blockers["coverage"] == "partial"
    assert blockers["freshness"] == "fresh"
    assert blockers["observed_at"] == snap["observed_at"]

    # 2. Expired snapshot: reader must mark freshness="stale" and diagnostics must NOT label it Active.
    stale_time = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat().replace("+00:00", "Z")
    snapshot_path = runtime.project_paths(binding.project_id)["root"] / MAINTENANCE_BLOCKERS_FILENAME
    stale_snap = {**snap, "observed_at": stale_time}
    atomic_replace(snapshot_path, {"maintenance_blockers": stale_snap})

    stale_blockers = read_machine_maintenance_blockers(runtime, bindings, limit=8)
    assert stale_blockers is not None
    assert stale_blockers["freshness"] == "stale"
    assert stale_blockers["observed_at"] == stale_time

    args = build_parser().parse_args(
        ["agent", "diagnostics", "active", "--machine-runtime-root", str(runtime.root), "--format", "json"]
    )
    outcome = dispatch_local("agent_diagnostics_active", args)
    diag_human = render(outcome.output, "human")
    assert "Stale maintenance blockers" in diag_human
    assert "Active maintenance blockers" not in diag_human

    # 3. Failed publication after a successful snapshot must overwrite with unavailable rather than leaving old data.
    publish_project_maintenance_blockers_unavailable(runtime.root, binding.project_id, error_type="OSError")
    unavailable = read_machine_maintenance_blockers(runtime, bindings)
    assert unavailable is not None
    assert unavailable["coverage"] == "unavailable"
    assert unavailable["items"] == []
    assert unavailable["total"] == 0
    outcome_unavail = dispatch_local("agent_diagnostics_active", args)
    assert "unavailable" in render(outcome_unavail.output, "human").lower()

    # 4. Partially readable directory (corrupt JSON alongside valid descriptor) marks coverage="partial".
    proj2 = tmp_path / "proj-partial"
    initialize_project(proj2)
    register_projects(runtime, [proj2])
    _, bindings2 = runtime.load_registry()
    binding2 = [b for b in bindings2 if b.project_id != binding.project_id][0]
    _write_maintenance_descriptor(
        binding2.shared_root,
        "good.json",
        project_id=binding2.project_id,
        target_id="grp-good",
        retry_count=5,
    )
    (binding2.shared_root / "operations" / "maintenance-v1" / "active" / "corrupt.json").write_text(
        "{not-valid-json", encoding="utf-8"
    )
    partial_snap = publish_project_maintenance_blockers(runtime.root, binding2.project_id, binding2.shared_root)
    assert partial_snap["coverage"] == "partial"
    assert partial_snap["total"] == 1

    # 5. Directory-level OSError must NOT be silently treated as empty (coverage="unavailable").
    def raise_permission(_path: Path):
        raise PermissionError("simulated shared-root failure")

    monkeypatch.setattr(agent_diagnostics, "open_directory_nofollow", raise_permission)
    err_snap = publish_project_maintenance_blockers(runtime.root, binding2.project_id, binding2.shared_root)
    assert err_snap["coverage"] == "unavailable"
    assert err_snap["items"] == []


def test_maintenance_blockers_preserves_work_generation_and_captures_real_escalation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qqtools.plugins.qexp import submit
    from qqtools.plugins.qexp.commands.group import group_control
    from qqtools.plugins.qexp.runtime import group_control_step, maintenance_full_audit, maintenance_service
    from qqtools.plugins.qexp.runtime.maintenance_outbox import read_work, update_work
    from qqtools.plugins.qexp.runtime.work_budget import InvocationLedger
    from tests.helpers.qexp_discovery import isolated_group

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1", agent_mode="daemon")
    proj = tmp_path / "proj-gen"
    initialize_project(proj)
    register_projects(runtime, [proj])
    _, bindings = runtime.load_registry()
    binding = bindings[0]

    # Older retired intervention (gen-1) must NOT overwrite a newer active generation (gen-2) with the same target_id.
    _write_maintenance_descriptor(
        binding.shared_root,
        "active-gen2.json",
        bucket="active",
        project_id=binding.project_id,
        kind="availability",
        target_id="shared-target",
        work_generation="gen-2",
        state="waiting",
        retry_count=3,
    )
    _write_maintenance_descriptor(
        binding.shared_root,
        "retired-gen1.json",
        bucket="retired",
        project_id=binding.project_id,
        kind="availability",
        target_id="shared-target",
        work_generation="gen-1",
        state="intervention",
        retry_count=10,
        failure={"code": "old_failure", "phase": "discovery", "type": "Intervention"},
        retirement_proof={"code": "old_failure"},
    )
    publish_project_maintenance_blockers(runtime.root, binding.project_id, binding.shared_root)
    blockers = read_machine_maintenance_blockers(runtime, bindings)
    assert blockers is not None
    assert blockers["total"] == 2
    by_gen = {item["work_generation"]: item for item in blockers["items"]}
    assert by_gen["gen-2"]["state"] == "waiting"
    assert by_gen["gen-1"]["state"] == "intervention"

    # Real stalled-coverage escalation -> retired intervention captured by publisher & reader (N18).
    cfg = isolated_group(tmp_path / "escalate", tail=0)
    submit(cfg, ["true"], group="experiment")
    operation_id = group_control(cfg, "experiment", "cancel")["cancellation_operation"]["operation_id"]
    key = dict(kind="group_cancel", target_id=operation_id, work_generation=operation_id)
    monkeypatch.setattr(
        maintenance_full_audit,
        "create_invocation_ledger",
        lambda limit: InvocationLedger(semantic_item_limit=limit, clock_ns=lambda: 0),
    )
    update_work(cfg, **key, due_at="2000-01-01T00:00:00+00:00", publish_activation=False)
    for _ in range(32):
        step = maintenance_service._advance_outbox(cfg, reservation_runtime_root=cfg.runtime_root, max_scan=1)
        ident = step.get("descriptor_identity", step.get("descriptor", {}).get("identity", {}))
        if ident.get("target_id") == operation_id:
            break
    current = read_work(cfg, **key)
    assert current is not None
    update_work(
        cfg,
        **key,
        state="waiting",
        due_at="2000-01-01T00:00:00+00:00",
        retry_count=group_control_step.MAX_COVERAGE_WAIT_RETRIES - 1,
        cursor={
            **current["cursor"],
            "coverage_wait_retries": group_control_step.MAX_COVERAGE_WAIT_RETRIES - 1,
        },
        failure={"code": "membership_coverage_pending", "phase": current["phase"], "type": "TransientWait"},
        publish_activation=False,
    )
    final = None
    for _ in range(32):
        step = maintenance_service._advance_outbox(cfg, reservation_runtime_root=cfg.runtime_root, max_scan=1)
        ident = step.get("descriptor_identity", step.get("descriptor", {}).get("identity", {}))
        if ident.get("target_id") == operation_id:
            final = step
            break
    assert final is not None
    assert final["maintenance_state"] == "intervention"

    escalated_binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    publish_project_maintenance_blockers(
        runtime.root,
        escalated_binding.project_id,
        cfg.shared_root,
        progress=final,
    )
    captured = read_machine_maintenance_blockers(runtime, [escalated_binding])
    assert captured is not None
    assert captured["coverage"] == "complete"
    assert captured["freshness"] == "fresh"
    matching = [item for item in captured["items"] if item["target_id"] == operation_id]
    assert len(matching) == 1
    assert matching[0]["state"] == "intervention"
    assert matching[0]["failure_code"] == "membership_coverage_stalled"
    # Also verify retired-dir rediscovery independently without passing progress=.
    publish_project_maintenance_blockers(
        runtime.root,
        escalated_binding.project_id,
        cfg.shared_root,
    )
    rediscovered = read_machine_maintenance_blockers(runtime, [escalated_binding])
    assert rediscovered is not None
    assert any(
        item["target_id"] == operation_id
        and item["state"] == "intervention"
        and item["failure_code"] == "membership_coverage_stalled"
        for item in rediscovered["items"]
    )


def test_maintenance_blockers_tolerates_legacy_snapshot_without_new_additive_fields(tmp_path: Path) -> None:
    """L1 rolling-upgrade compatibility: read older schema-v1 snapshots lacking coverage/work_generation (B10)."""
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1", agent_mode="daemon")
    proj = tmp_path / "proj-legacy"
    initialize_project(proj)
    register_projects(runtime, [proj])
    _, bindings = runtime.load_registry()
    binding = bindings[0]

    legacy_snapshot = {
        "schema_version": 1,
        "project_id": binding.project_id,
        "observed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "truncated": False,
        "total": 1,
        "omitted_count": 0,
        "items": [
            {
                "project_id": binding.project_id,
                "kind": "group_cancel",
                "target_id": "grp-legacy",
                "state": "waiting",
                "phase": "operation",
                "retry_count": 7,
                "failure_code": "membership_coverage_pending",
                "failure_type": "TransientWait",
                "due_at": STAMP,
                "updated_at": STAMP,
            }
        ],
    }
    snapshot_path = runtime.project_paths(binding.project_id)["root"] / MAINTENANCE_BLOCKERS_FILENAME
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(snapshot_path, {"maintenance_blockers": legacy_snapshot})

    result = read_machine_maintenance_blockers(runtime, bindings)
    assert result is not None
    assert result["coverage"] == "complete"
    assert result["freshness"] == "fresh"
    assert result["total"] == 1
    assert result["items"][0]["target_id"] == "grp-legacy"
    assert "work_generation" not in result["items"][0]


def test_maintenance_blockers_missing_snapshot_empty_partial_and_malformed_coverage(tmp_path: Path) -> None:
    """B7 residual: missing snapshots, stale empty snapshots, empty-partial rendering, and unhashable coverage."""
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1", agent_mode="daemon")
    proj_a = tmp_path / "proj-a"
    proj_b = tmp_path / "proj-b"
    initialize_project(proj_a)
    initialize_project(proj_b)
    register_projects(runtime, [proj_a, proj_b])
    _, bindings = runtime.load_registry()
    binding_a, binding_b = bindings[0], bindings[1]

    # 1. Project A has a fresh snapshot with 1 blocker; Project B has NO snapshot -> coverage must be "partial".
    _write_maintenance_descriptor(
        binding_a.shared_root,
        "item-a.json",
        project_id=binding_a.project_id,
        target_id="grp-a",
        retry_count=5,
    )
    publish_project_maintenance_blockers(runtime.root, binding_a.project_id, binding_a.shared_root)
    agg_missing = read_machine_maintenance_blockers(runtime, bindings)
    assert agg_missing is not None
    assert agg_missing["coverage"] == "partial"
    assert agg_missing["freshness"] == "fresh"
    assert agg_missing["total"] == 1

    # 2. Project B has a stale empty snapshot while Project A has a fresh blocker -> freshness must be "stale".
    stale_time = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat().replace("+00:00", "Z")
    snap_b_path = runtime.project_paths(binding_b.project_id)["root"] / MAINTENANCE_BLOCKERS_FILENAME
    snap_b_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        snap_b_path,
        {
            "maintenance_blockers": {
                "schema_version": 1,
                "project_id": binding_b.project_id,
                "observed_at": stale_time,
                "coverage": "complete",
                "truncated": False,
                "total": 0,
                "omitted_count": 0,
                "items": [],
            }
        },
    )
    agg_stale = read_machine_maintenance_blockers(runtime, bindings)
    assert agg_stale is not None
    assert agg_stale["freshness"] == "stale"
    assert agg_stale["coverage"] == "complete"

    # 3. Empty-partial rendering: 20 descriptors (truncated to 16) queried with non-matching --reason.
    for idx in range(20):
        _write_maintenance_descriptor(
            binding_a.shared_root,
            f"many-{idx:02d}.json",
            project_id=binding_a.project_id,
            target_id=f"grp-many-{idx:02d}",
            retry_count=idx + 1,
        )
    publish_project_maintenance_blockers(runtime.root, binding_a.project_id, binding_a.shared_root)
    empty_partial = read_machine_maintenance_blockers(runtime, [binding_a], reason="nonexistent_reason")
    assert empty_partial is not None
    assert empty_partial["items"] == []
    assert empty_partial["coverage"] == "partial"
    assert empty_partial["truncated"] is True

    args = build_parser().parse_args(
        [
            "agent",
            "diagnostics",
            "active",
            "--machine-runtime-root",
            str(runtime.root),
            "--project-id",
            binding_a.project_id,
            "--reason",
            "nonexistent_reason",
            "--format",
            "json",
        ]
    )
    outcome = dispatch_local("agent_diagnostics_active", args)
    diag_human = render(outcome.output, "human")
    assert "partial" in diag_human.lower()
    assert "omitted" in diag_human.lower()

    status_payload = {
        "action": "status",
        "agent_state": "active",
        "registry_revision": 0,
        "upgrade": {"projects": []},
        "machine_runtime_root": str(runtime.root),
        "pid": 123,
        "is_running": True,
        "projects": [],
        "maintenance_blockers": empty_partial,
    }
    status_human = render(CliOutput(OutputKind.AGENT_STATUS, status_payload), "human")
    assert "Maintenance blockers" in status_human
    assert "partial" in status_human.lower()

    # 4. Malformed unhashable coverage value (e.g., list) must not raise TypeError.
    atomic_replace(
        snap_b_path,
        {
            "maintenance_blockers": {
                "schema_version": 1,
                "project_id": binding_b.project_id,
                "observed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "coverage": ["malformed_list"],
                "truncated": False,
                "total": 0,
                "omitted_count": 0,
                "items": [],
            }
        },
    )
    malformed = read_machine_maintenance_blockers(runtime, [binding_b])
    assert malformed is not None
    assert malformed["coverage"] == "partial"


def test_retired_cleanup_blocker_tracks_exact_operation(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    path = _write_maintenance_descriptor(
        shared,
        "old.json",
        project_id="proj",
        bucket="retired",
        kind="cleanup",
        target_id="op",
        work_generation="op",
        state="intervention",
        failure={"type": "TransientWait", "code": "cleanup_acknowledgement_pending"},
        retirement_proof={"code": "cleanup_local_stage_invalid"},
    )
    record = json.loads(path.read_text())
    record["cursor"] = {"operation_key": "task"}
    atomic_replace(path, record)

    def publish():
        return publish_project_maintenance_blockers(
            tmp_path / "runtime", "proj", shared, progress={"descriptor": record}
        )

    archived = shared / "operations/cleanup/task.json"
    archived.parent.mkdir(parents=True)
    for task, op, state in [
        ("task", "other", "completed"),
        ("other", "op", "completed"),
        ("task", "op", "waiting_ack"),
    ]:
        atomic_replace(archived, {"cleanup": {"operation_id": op, "task_id": task, "state": state}})
        (item,) = publish()["items"]
        assert item["failure_code"] == "cleanup_local_stage_invalid"
        assert item["failure_type"] == "Intervention"
    atomic_replace(archived, {"cleanup": {"operation_id": "op", "task_id": "task", "state": "completed"}})
    assert publish()["items"] == []
    assert path.exists()


def test_retired_scan_reaches_intervention_past_completed_history(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    for i in range(70):
        path = _write_maintenance_descriptor(
            shared, f"{i}.json", project_id="proj", bucket="retired", state="completed"
        )
    last = list(path.parent.iterdir())[-1]
    # Keep the directory entry in place when setting up the final record.
    record = json.loads(last.read_text())
    record["state"] = "intervention"
    last.write_text(json.dumps(record))
    first = publish_project_maintenance_blockers(tmp_path / "runtime", "proj", shared)
    assert first["coverage"] == "partial"
    assert first["total"] == 0
    for _ in range(4):
        snapshot = publish_project_maintenance_blockers(tmp_path / "runtime", "proj", shared)
        if snapshot["coverage"] == "complete":
            break
    assert snapshot["coverage"] == "complete"
    assert snapshot["total"] == 1
    # A new retirement invalidates the directory offset. Known interventions
    # stay visible until the rescan reaches the end.
    _write_maintenance_descriptor(
        shared, "new.json", project_id="proj", bucket="retired", state="intervention", target_id="other"
    )
    for _ in range(4):
        snapshot = publish_project_maintenance_blockers(tmp_path / "runtime", "proj", shared)
        assert "grp-stuck-1" in {item["target_id"] for item in snapshot["items"]}
        if snapshot["coverage"] == "complete":
            break
    assert snapshot["coverage"] == "complete"
    assert snapshot["total"] == 2


@pytest.mark.parametrize("obstacle", ["damaged", "overflow", "growing"])
def test_retired_scan_keeps_advancing_despite_partial_coverage(tmp_path: Path, obstacle: str) -> None:
    shared = tmp_path / "shared"
    for i in range(70):
        path = _write_maintenance_descriptor(
            shared, f"{i}.json", project_id="proj", target_id=str(i), bucket="retired", state="completed"
        )
    files = list(path.parent.iterdir())

    def intervene(path, retries):
        record = json.loads(path.read_text())
        record.update(state="intervention", retry_count=retries)
        path.write_text(json.dumps(record))

    intervene(files[-1], 100)
    if obstacle == "damaged":
        files[0].write_text("{")
    if obstacle == "overflow":
        for path in files[:17]:
            intervene(path, 1)
    for turn in range(3):
        if obstacle == "growing":
            _write_maintenance_descriptor(
                shared, f"new{turn}.json", project_id="proj", bucket="retired", state="completed"
            )
        snapshot = publish_project_maintenance_blockers(tmp_path / "runtime", "proj", shared)
        assert snapshot["coverage"] == "partial"
    assert snapshot["items"][0]["target_id"] == files[-1].stem
    if obstacle == "damaged":
        intervene(files[1], 1)
        files[0].write_text(files[1].read_text())
    if obstacle != "overflow":
        for _ in range(3):
            snapshot = publish_project_maintenance_blockers(tmp_path / "runtime", "proj", shared)
        assert snapshot["coverage"] == "complete"
