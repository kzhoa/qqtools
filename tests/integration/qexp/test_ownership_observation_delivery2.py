"""Integration and visual regression tests for Delivery 2 ownership observation."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine, register_projects
from qqtools.plugins.qexp.cli.entrypoint import main as cli_main
from qqtools.plugins.qexp.cli.lifecycle_doctor import _inspect, _observe_roster, _repair_action
from qqtools.plugins.qexp.cli.output.lifecycle import _render_up
from qqtools.plugins.qexp.cli.output.porcelain import _render_summary, _render_task_why
from qqtools.plugins.qexp.cli.output.setup import _render_project_register
from qqtools.plugins.qexp.cli.output.task import _render_task_show
from qqtools.plugins.qexp.commands.summary import build_ps_summary, build_task_why
from qqtools.plugins.qexp.commands.task import submit
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.observer import inspect_task
from qqtools.plugins.qexp.runtime.observation import projection
from qqtools.plugins.qexp.runtime.ownership_observation import (
    inspect_machine_active_claims,
    inspect_unsupervised_running_tasks,
    observe_claim_ownership,
)
from qqtools.plugins.qexp.runtime.paths import attempt_path, machine_registration_path, shared_paths
from qqtools.plugins.qexp.runtime.records import AttemptRecord
from qqtools.plugins.qexp.runtime.resources.cpu_lane import set_cpu_lane_capacity
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from tests.helpers.qexp.scheduling import authorize_launch, claim_task

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _write_agent_snapshot(
    cfg: RootConfig,
    machine_name: str,
    *,
    registration_generation: str,
    heartbeat_at: datetime,
    active_attempt_ids: list[str],
    observed_state: str = "active",
    interval_seconds: float = 5.0,
) -> None:
    path = shared_paths(cfg.shared_root)["machines"] / machine_name / "state" / "agent.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        path,
        {
            "schema_version": 1,
            "agent": {
                "machine_name": machine_name,
                "registration_generation": registration_generation,
                "observed_state": observed_state,
                "heartbeat_at": _iso(heartbeat_at),
                "heartbeat_interval_seconds": interval_seconds,
                "active_attempt_ids": active_attempt_ids,
            },
        },
    )


def _setup_running_task(
    tmp_path: Path,
    *,
    machine_name: str = "g2",
    lane: str = "gpu",
    owner_generation: str | None = "gen-old",
    cancel_requested: bool = False,
    claimed_at: datetime | None = None,
) -> tuple[RootConfig, MachineRuntime, str, str]:
    now = datetime.now(timezone.utc)
    proj_dir = tmp_path / "proj"
    runtime_root = tmp_path / f"rt-{machine_name}"
    runtime = MachineRuntime(runtime_root)
    initialize_machine(runtime, machine_name)
    cfg = init_shared_root(proj_dir / ".qexp", machine_name, runtime_root=runtime_root)
    reg_result = register_projects(runtime, [proj_dir])
    assert reg_result["projects"][0]["status"] == "registered"

    if lane == "cpu":
        set_cpu_lane_capacity(runtime_root, capacity=2)
        task = submit(cfg, ["sleep", "60"], requested_gpus=0, requested_cpus=1)
        attempt = claim_task(cfg, task.task_id, [])
    else:
        task = submit(cfg, ["sleep", "60"], requested_gpus=1)
        attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)

    att_path = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    stored_att = AttemptRecord.from_dict(read_json(att_path))
    log = cfg.shared_root / "logs" / task.task_id / f"{attempt.attempt_id}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.touch()
    stored_att.process["log_references"] = [str(log)]
    stored_att.phase = "running"
    atomic_replace(att_path, stored_att.to_dict())

    running = load_task(cfg, task.task_id)
    claim = running.claim_control["active_claim"]
    claim["launch_state"] = "running"
    claim_ts = _iso(claimed_at or (now - timedelta(seconds=120)))
    claim["claimed_at"] = claim_ts
    claim["launch_authorized_at"] = claim_ts
    if owner_generation is None:
        claim.pop("owner_registration_generation", None)
        claim.pop("owner_runtime_instance_id", None)
    else:
        claim["owner_registration_generation"] = owner_generation
    if cancel_requested:
        running.control["cancellation_requested_at"] = _iso(now - timedelta(seconds=60))
        running.control["terminate_running"] = True
    save_task(cfg, running)
    return cfg, runtime, task.task_id, attempt.attempt_id


def test_ownership_observation_detects_149_superseded_and_legacy_148_across_surfaces(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """§7.1 #1: Both 1.4.9 (generation mismatch) and legacy 1.4.8 (missing active_attempt_ids) are detected on ps/why/show/doctor/cancel."""
    now = datetime.now(timezone.utc)
    # 1.4.9 claim with superseded registration generation + cancel pending
    cfg, runtime, tid_149, att_149 = _setup_running_task(
        tmp_path / "case149", machine_name="g2", lane="gpu", owner_generation="gen-prior-rebuilt", cancel_requested=True
    )
    reg_doc = read_json(machine_registration_path(cfg.shared_root, "g2"))
    cur_gen = reg_doc["registration"]["generation"]
    assert cur_gen != "gen-prior-rebuilt"
    _write_agent_snapshot(cfg, "g2", registration_generation=cur_gen, heartbeat_at=now, active_attempt_ids=[])

    # ps summary + plain-text & ANSI visual cue
    ps_payload = build_ps_summary(runtime, cfg=cfg)
    row = ps_payload["projects"][0]["tasks"][0]
    assert row["ownership_observation"]["status"] == "superseded_registration"
    assert row["ownership_observation"]["cancellation_requested"] is True

    plain_ps = _render_summary(ps_payload, {"color": False, "ascii": False, "project_root": str(cfg.project_root)})
    ansi_ps = _render_summary(ps_payload, {"color": True, "ascii": False, "project_root": str(cfg.project_root)})
    expected_cue = f"  ↳ unsupervised on g2 (cancel pending) — run qexp cancel {tid_149} --supersede-attempt {att_149}"
    assert expected_cue in plain_ps
    assert "\x1b[" in ansi_ps
    assert expected_cue in _ANSI_RE.sub("", ansi_ps)

    # why + show (plain-text & ANSI)
    why_payload = build_task_why(cfg, runtime, tid_149)
    assert f"qexp cancel {tid_149} --supersede-attempt {att_149}" in why_payload["next_actions"][0]
    plain_why = _render_task_why(why_payload, {"color": False, "project_root": str(cfg.project_root)})
    ansi_why = _render_task_why(why_payload, {"color": True, "project_root": str(cfg.project_root)})
    assert "Ownership: unsupervised on g2 (cancel pending)" in plain_why
    assert f"qexp cancel {tid_149} --supersede-attempt {att_149}" in plain_why
    assert "Ownership: unsupervised on g2 (cancel pending)" in _ANSI_RE.sub("", ansi_why)

    show_payload = inspect_task(cfg, tid_149, machine_runtime=runtime)
    assert show_payload["ownership_observation"]["status"] == "superseded_registration"
    plain_show = _render_task_show(show_payload, {"color": False, "project_root": str(cfg.project_root)})
    ansi_show = _render_task_show(show_payload, {"color": True, "project_root": str(cfg.project_root)})
    assert "unsupervised on g2 (cancel pending)" in plain_show
    assert f"qexp cancel {tid_149} --supersede-attempt {att_149}" in plain_show
    assert "unsupervised on g2 (cancel pending)" in _ANSI_RE.sub("", ansi_show)

    # ordinary cancel surfaces copyable Next: hint without destroying Attempt
    code = cli_main(
        ["--machine-runtime-root", str(runtime.root), "cancel", tid_149, "-p", str(cfg.project_root), "--yes"]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert f"cancel {tid_149} --supersede-attempt {att_149}" in out

    # Legacy 1.4.8 claim (owner_registration_generation=None) caught by Rule 3
    cfg_leg, _, tid_leg, att_leg = _setup_running_task(
        tmp_path / "case148",
        machine_name="g2",
        lane="gpu",
        owner_generation=None,
        claimed_at=now - timedelta(seconds=120),
    )
    leg_gen = read_json(machine_registration_path(cfg_leg.shared_root, "g2"))["registration"]["generation"]
    _write_agent_snapshot(cfg_leg, "g2", registration_generation=leg_gen, heartbeat_at=now, active_attempt_ids=[])
    leg_task = load_task(cfg_leg, tid_leg)
    obs_leg = observe_claim_ownership(cfg_leg, leg_task.claim_control["active_claim"], now_utc=now)
    assert obs_leg is not None
    assert obs_leg.status == "unsupervised_on_live_machine"
    assert obs_leg.attempt_id == att_leg


def test_normal_gpu_exit_convergence_no_false_positive(tmp_path: Path) -> None:
    """§7.1 #2: 1.4.9 claim with matching eligible generation is NEVER flagged when active_attempt_ids already released."""
    now = datetime.now(timezone.utc)
    cfg, runtime, tid, _att = _setup_running_task(
        tmp_path, machine_name="g2", lane="gpu", owner_generation="placeholder", claimed_at=now - timedelta(seconds=120)
    )
    cur_gen = read_json(machine_registration_path(cfg.shared_root, "g2"))["registration"]["generation"]
    task = load_task(cfg, tid)
    task.claim_control["active_claim"]["owner_registration_generation"] = cur_gen
    save_task(cfg, task)
    # Local GPU reservation already released during normal exit convergence before shared publish
    _write_agent_snapshot(
        cfg, "g2", registration_generation=cur_gen, heartbeat_at=now, active_attempt_ids=[], observed_state="idle"
    )

    obs = observe_claim_ownership(cfg, task.claim_control["active_claim"], now_utc=now)
    assert obs is not None and obs.status == "active" and not obs.is_unsupervised

    ps_payload = build_ps_summary(runtime, cfg=cfg)
    assert "ownership_observation" not in ps_payload["projects"][0]["tasks"][0]
    unsupervised, verified = inspect_unsupervised_running_tasks(cfg, now_utc=now)
    assert verified is True
    assert unsupervised == []


def test_cpu_lane_detection_and_healthy_non_false_positive(tmp_path: Path) -> None:
    """§7.1 #3: Both legacy and 1.4.9 CPU-lane ghost claims are detected; healthy CPU-lane claims are not flagged."""
    now = datetime.now(timezone.utc)
    # Legacy CPU-lane ghost (Rule 3 applies to CPU lane too!)
    cfg, _, tid, att = _setup_running_task(
        tmp_path / "cpu-legacy",
        machine_name="g2",
        lane="cpu",
        owner_generation=None,
        claimed_at=now - timedelta(seconds=120),
    )
    cur_gen = read_json(machine_registration_path(cfg.shared_root, "g2"))["registration"]["generation"]
    _write_agent_snapshot(cfg, "g2", registration_generation=cur_gen, heartbeat_at=now, active_attempt_ids=[])
    claim = load_task(cfg, tid).claim_control["active_claim"]
    assert observe_claim_ownership(cfg, claim, now_utc=now).status == "unsupervised_on_live_machine"

    # Healthy legacy CPU-lane task (attempt_id present in active_attempt_ids) is NOT flagged
    _write_agent_snapshot(cfg, "g2", registration_generation=cur_gen, heartbeat_at=now, active_attempt_ids=[att])
    assert observe_claim_ownership(cfg, claim, now_utc=now).status == "active"

    # 1.4.9 CPU-lane superseded generation IS flagged
    claim_149 = dict(claim, owner_registration_generation="gen-stale-cpu")
    assert observe_claim_ownership(cfg, claim_149, now_utc=now).status == "superseded_registration"


def test_doctor_fix_peer_independence_and_clean_prose(tmp_path: Path) -> None:
    """§7.1 #6: Peer g2's unsupervised running Task NEVER blocks g1's doctor --fix registration renewal, and disposition is human prose."""
    now = datetime.now(timezone.utc)
    cfg_g2, _rt_g2, tid, att = _setup_running_task(
        tmp_path, machine_name="g2", lane="gpu", owner_generation="gen-dead-g2"
    )
    g2_gen = read_json(machine_registration_path(cfg_g2.shared_root, "g2"))["registration"]["generation"]
    _write_agent_snapshot(cfg_g2, "g2", registration_generation=g2_gen, heartbeat_at=now, active_attempt_ids=[])

    # Enroll healthy peer g1 in the same Project, then expire g1's registration
    rt_g1 = MachineRuntime(tmp_path / "rt-g1")
    initialize_machine(rt_g1, "g1")
    assert register_projects(rt_g1, [cfg_g2.project_root])["projects"][0]["status"] == "registered"
    g1_reg_path = machine_registration_path(cfg_g2.shared_root, "g1")
    g1_reg = read_json(g1_reg_path)
    g1_reg["registration"]["eligibility_expires_at"] = _iso(now - timedelta(minutes=10))
    atomic_replace(g1_reg_path, g1_reg)

    roster, _ = _observe_roster(rt_g1)
    assert roster is not None
    entry = next(e for e in roster.entries if e.shared_root == cfg_g2.shared_root)
    report, plan, binding = _inspect(rt_g1, cfg_g2.shared_root, entry, roster)
    findings = report["findings"]
    by_code = {f["code"]: f for f in findings}
    assert "registration_expired" in by_code
    assert "unsupervised_running_attempt" in by_code
    u = by_code["unsupervised_running_attempt"]
    assert u["task_id"] == tid
    assert u["attempt_id"] == att
    assert u["machine_name"] == "g2"
    assert "operator_action" not in u["disposition"]
    assert "Verify the process on g2 is stopped" in u["disposition"]
    assert f"cancel {tid} --supersede-attempt {att}" in (u["command"] or "")
    # Deterministic finding fields across repeated calls (lifecycle_doctor.py:517)
    report2, _, _ = _inspect(rt_g1, cfg_g2.shared_root, entry, roster)
    assert report2["findings"] == findings
    # Peer unsupervised finding does NOT block g1's local doctor --fix renewal!
    assert _repair_action(findings, plan, binding, roster) == "Renew and activate"


def test_adopt_existing_surfaces_active_claims_and_bounded_fail_closed(tmp_path: Path) -> None:
    """Adoption notices surface affected active claims on register/up; degraded index fails closed."""
    now = datetime.now(timezone.utc)
    cfg, _rt_old, tid, att = _setup_running_task(tmp_path, machine_name="g2", lane="gpu", owner_generation="gen-old")
    # Expire old g2 registration so a rebuilt runtime can adopt name g2
    g2_reg_path = machine_registration_path(cfg.shared_root, "g2")
    g2_reg = read_json(g2_reg_path)
    g2_reg["registration"]["eligibility_expires_at"] = _iso(now - timedelta(minutes=5))
    atomic_replace(g2_reg_path, g2_reg)

    rt_new = MachineRuntime(tmp_path / "rt-g2-rebuilt")
    initialize_machine(rt_new, "g2")
    reg_payload = register_projects(rt_new, [cfg.project_root], adopt_existing=True)
    proj_entry = reg_payload["projects"][0]
    assert proj_entry["status"] == "registered"
    assert proj_entry["adopted_active_claims_verified"] is True
    assert [c["task_id"] for c in proj_entry["adopted_active_claims"]] == [tid]

    rendered_reg = _render_project_register(reg_payload, {"color": False, "ascii": False})
    assert f"↳ 1 active claim(s) from prior g2 registration ({tid}) are now unsupervised" in rendered_reg
    assert f"--supersede-attempt {att}" in rendered_reg

    rendered_up = _render_up(
        {
            "action": "up",
            "status": "ready",
            "project_id": "proj-1",
            "project": str(cfg.project_root),
            "machine_name": "g2",
            "agent_started": False,
            "steps": [],
            "reason": None,
            "projects": [],
            "affected_projects": [],
            "adopted_active_claims": proj_entry["adopted_active_claims"],
            "adopted_active_claims_verified": True,
            "next_action": f"qexp ps -p {cfg.project_root}",
        },
        {"color": False, "ascii": False},
    )
    assert f"↳ 1 active claim(s) from prior g2 registration ({tid}) are now unsupervised" in rendered_up

    # Bounded discovery fails closed when observation index is dirty/absent
    state_path = projection.observation_path(cfg) / "state.json"
    state_doc = json.loads(state_path.read_text(encoding="utf-8"))
    state_doc["dirty"] = True
    atomic_replace(state_path, state_doc)
    items, verified = inspect_unsupervised_running_tasks(cfg)
    assert (items, verified) == ([], False)
    claims, claims_verified = inspect_machine_active_claims(cfg, "g2")
    assert (claims, claims_verified) == ([], False)

    # Neon P2 #3: doctor surfaces deterministic diagnostics_incomplete when observation index is dirty
    roster, _ = _observe_roster(rt_new)
    assert roster is not None
    entry = next(e for e in roster.entries if e.shared_root == cfg.shared_root)
    report, _plan, _binding = _inspect(rt_new, cfg.shared_root, entry, roster)
    diag = [f for f in report["findings"] if f["code"] == "diagnostics_incomplete"]
    assert len(diag) == 1
    assert "could not be fully verified" in diag[0]["message"]


def test_malformed_active_attempt_ids_fails_closed_and_cancel_succeeds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Codex P1 #4: malformed agent.json active_attempt_ids fails closed as unverified and never crashes ordinary cancel."""
    now = datetime.now(timezone.utc)
    cfg, runtime, tid, _att = _setup_running_task(
        tmp_path, machine_name="g2", lane="gpu", owner_generation=None, claimed_at=now - timedelta(seconds=120)
    )
    cur_gen = read_json(machine_registration_path(cfg.shared_root, "g2"))["registration"]["generation"]
    _write_agent_snapshot(
        cfg,
        "g2",
        registration_generation=cur_gen,
        heartbeat_at=now,
        active_attempt_ids=[{}],  # type: ignore[list-item]
    )
    claim = load_task(cfg, tid).claim_control["active_claim"]
    obs = observe_claim_ownership(cfg, claim, now_utc=now)
    assert obs is not None and obs.status == "unverified"

    code = cli_main(
        ["--machine-runtime-root", str(runtime.root), "cancel", tid, "-p", str(cfg.project_root), "--yes", "--json"]
    )
    out = capsys.readouterr().out
    assert code == 0
    payload = json.loads(out)
    assert payload["accepted"][0]["task_id"] == tid
    assert payload["accepted"][0]["reason"] == "cancellation_requested"


def test_same_owner_adopt_existing_does_not_flag_healthy_running_task(tmp_path: Path) -> None:
    """Neon P1 #1: same-owner register_projects(..., adopt_existing=True) never flags its own healthy running Task."""
    now = datetime.now(timezone.utc)
    cfg, runtime, tid, _att = _setup_running_task(tmp_path, machine_name="g2", lane="gpu", owner_generation="tmp")
    cur_gen = read_json(machine_registration_path(cfg.shared_root, "g2"))["registration"]["generation"]
    task = load_task(cfg, tid)
    task.claim_control["active_claim"]["owner_registration_generation"] = cur_gen
    save_task(cfg, task)
    _write_agent_snapshot(cfg, "g2", registration_generation=cur_gen, heartbeat_at=now, active_attempt_ids=[])

    reg_payload = register_projects(runtime, [cfg.project_root], adopt_existing=True)
    proj_entry = reg_payload["projects"][0]
    assert proj_entry["status"] == "registered"
    assert "adopted_active_claims" not in proj_entry
    assert "adopted_active_claims_verified" not in proj_entry


def test_fresh_agent_with_expired_registration_is_consistently_non_fresh(tmp_path: Path) -> None:
    """Codex P1 #2: fresh agent.json + expired registration.json is non-fresh across all 4 machine-liveness readers."""
    from qqtools.plugins.qexp.commands.queue_view import build_queue_view
    from qqtools.plugins.qexp.commands.summary import _inspect_machine_snapshot_readonly
    from qqtools.plugins.qexp.observer import list_machines
    from qqtools.plugins.qexp.runtime.machine_observation import observe_machine_liveness

    now = datetime.now(timezone.utc)
    cfg, runtime, _tid, _att = _setup_running_task(tmp_path, machine_name="g2", lane="gpu")
    reg_path = machine_registration_path(cfg.shared_root, "g2")
    reg_doc = read_json(reg_path)
    cur_gen = reg_doc["registration"]["generation"]
    reg_doc["registration"]["eligibility_expires_at"] = _iso(now - timedelta(minutes=5))
    atomic_replace(reg_path, reg_doc)
    _write_agent_snapshot(cfg, "g2", registration_generation=cur_gen, heartbeat_at=now, active_attempt_ids=[])

    obs = observe_machine_liveness(cfg, "g2", now_utc=now)
    assert obs.fresh is False
    assert obs.registration_status == "expired"
    assert obs.freshness_status == "stale"

    summary_snap = _inspect_machine_snapshot_readonly(cfg, "g2", now_dt=now, skew_allowance=30.0)
    assert summary_snap["fresh"] is False
    assert summary_snap["stale_reason"] == "registration_lease_expired"

    qview = build_queue_view(cfg, local_machine_name="g2", local_runtime_root=runtime.root, now=now)
    g2_q = next(m for m in qview["machines"] if m["machine_name"] == "g2")
    assert g2_q["freshness"] == "stale"

    machines = list_machines(cfg)
    g2_obs = next(m for m in machines if m["machine"]["machine_name"] == "g2")
    assert g2_obs["state"]["freshness"] == "stale"


@pytest.mark.parametrize(
    ("mutator", "is_agent_case"),
    [
        (lambda reg: reg.update(state={}), False),
        (lambda reg: reg.update(shared_root="/bad\x00root"), False),
        (lambda reg: reg.update(machine_name="other-machine"), False),
        (lambda reg: reg.update(generation=""), False),
        (lambda reg: reg.pop("generation", None), False),
        (lambda agent: agent.update(observed_state={}), True),
    ],
)
def test_malformed_registration_and_agent_state_fail_closed_without_crashing(
    tmp_path: Path, mutator: Any, is_agent_case: bool
) -> None:
    """Codex R2 P1 #2: malformed registration/agent records never crash unified readers or emit false unsupervised."""
    from qqtools.plugins.qexp.commands.queue_view import build_queue_view
    from qqtools.plugins.qexp.commands.summary import _inspect_machine_snapshot_readonly
    from qqtools.plugins.qexp.observer import list_machines
    from qqtools.plugins.qexp.runtime.machine_observation import observe_machine_liveness

    now = datetime.now(timezone.utc)
    cfg, runtime, tid, _att = _setup_running_task(
        tmp_path, machine_name="g2", lane="gpu", owner_generation=None, claimed_at=now - timedelta(seconds=120)
    )
    reg_path = machine_registration_path(cfg.shared_root, "g2")
    reg_doc = read_json(reg_path)
    cur_gen = reg_doc["registration"]["generation"]
    _write_agent_snapshot(cfg, "g2", registration_generation=cur_gen, heartbeat_at=now, active_attempt_ids=[])

    if is_agent_case:
        agent_path = shared_paths(cfg.shared_root)["machines"] / "g2" / "state" / "agent.json"
        agent_doc = read_json(agent_path)
        mutator(agent_doc["agent"])
        atomic_replace(agent_path, agent_doc)
    else:
        mutator(reg_doc["registration"])
        atomic_replace(reg_path, reg_doc)

    obs = observe_machine_liveness(cfg, "g2", now_utc=now)
    assert obs.fresh is False

    summary_snap = _inspect_machine_snapshot_readonly(cfg, "g2", now_dt=now, skew_allowance=30.0)
    assert summary_snap["fresh"] is False

    qview = build_queue_view(cfg, local_machine_name="g2", local_runtime_root=runtime.root, now=now)
    g2_q = next(m for m in qview["machines"] if m["machine_name"] == "g2")
    assert g2_q["freshness"] != "fresh"

    machines = list_machines(cfg)
    g2_obs = next(m for m in machines if m["machine"]["machine_name"] == "g2")
    assert g2_obs["state"]["freshness"] != "fresh"

    claim = load_task(cfg, tid).claim_control["active_claim"]
    own = observe_claim_ownership(cfg, claim, now_utc=now)
    assert own is not None
    assert own.status != "unsupervised_on_live_machine"
    if not is_agent_case:
        assert own.status == "unverified"


def test_doctor_repair_ignores_independent_peer_finding_drift_but_aborts_on_repair_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex R2 P2 #3: _repair() succeeds when peer unsupervised finding disappears, but aborts if repair finding changes."""
    import argparse

    from qqtools.plugins.qexp.cli import lifecycle_doctor

    now = datetime.now(timezone.utc)
    cfg_g2, _rt_g2, tid, _att = _setup_running_task(
        tmp_path, machine_name="g2", lane="gpu", owner_generation="gen-dead-g2"
    )
    g2_gen = read_json(machine_registration_path(cfg_g2.shared_root, "g2"))["registration"]["generation"]
    _write_agent_snapshot(cfg_g2, "g2", registration_generation=g2_gen, heartbeat_at=now, active_attempt_ids=[])

    rt_g1 = MachineRuntime(tmp_path / "rt-g1")
    initialize_machine(rt_g1, "g1")
    assert register_projects(rt_g1, [cfg_g2.project_root])["projects"][0]["status"] == "registered"
    g1_reg_path = machine_registration_path(cfg_g2.shared_root, "g1")
    g1_reg = read_json(g1_reg_path)
    g1_reg["registration"]["eligibility_expires_at"] = _iso(now - timedelta(minutes=10))
    atomic_replace(g1_reg_path, g1_reg)

    roster, _ = _observe_roster(rt_g1)
    assert roster is not None
    entry = next(e for e in roster.entries if e.shared_root == cfg_g2.shared_root)
    report, plan, binding = _inspect(rt_g1, cfg_g2.shared_root, entry, roster)
    assert any(f["code"] == "unsupervised_running_attempt" for f in report["findings"])
    assert any(f["code"] == "registration_expired" for f in report["findings"])

    args = argparse.Namespace(
        project=str(cfg_g2.project_root), path=None, yes=False, expect_machine=None, no_input=False
    )
    monkeypatch.setattr(lifecycle_doctor, "_is_interactive_repair", lambda _a: True)
    monkeypatch.setattr(lifecycle_doctor, "apply_up_plan", lambda _p, allow_agent_start=False: {"status": "ready"})

    # Positive case: peer unsupervised_running_attempt disappears during confirmation -> repair still applies!
    def _clear_peer_and_confirm(_prompt: str, default_yes: bool = False) -> bool:
        t = load_task(cfg_g2, tid)
        t.claim_control["active_claim"]["owner_registration_generation"] = g2_gen
        save_task(cfg_g2, t)
        return True

    monkeypatch.setattr(lifecycle_doctor, "ask_yes_no", _clear_peer_and_confirm)
    report_ok = dict(report, findings=list(report["findings"]))
    lifecycle_doctor._repair(args, rt_g1, report_ok, plan, binding, roster)
    assert report_ok["repair"]["status"] == "applied"

    # Negative case: repair-relevant finding (registration_expired) disappears during confirmation -> repair aborts!
    report2, plan2, binding2 = _inspect(rt_g1, cfg_g2.shared_root, entry, roster)

    def _renew_reg_and_confirm(_prompt: str, default_yes: bool = False) -> bool:
        doc = read_json(g1_reg_path)
        doc["registration"]["eligibility_expires_at"] = _iso(now + timedelta(hours=1))
        atomic_replace(g1_reg_path, doc)
        return True

    monkeypatch.setattr(lifecycle_doctor, "ask_yes_no", _renew_reg_and_confirm)
    lifecycle_doctor._repair(args, rt_g1, report2, plan2, binding2, roster)
    assert report2["repair"]["status"] == "failed"
    assert "Project findings changed during confirmation" in report2["repair"]["reason"]


def test_partial_ownership_scans_report_unverified_and_up_adopt_existing_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex R2 P2 #4: truncated/corrupt scans return partial items with verified=False; up --adopt-existing excludes new gen."""
    from qqtools.plugins.qexp.agent import lifecycle as agent_lifecycle
    from qqtools.plugins.qexp.agent import readiness as agent_readiness
    from qqtools.plugins.qexp.cli.lifecycle_porcelain import apply_up_plan, inspect_up_plan
    from qqtools.plugins.qexp.runtime.paths import task_path

    now = datetime.now(timezone.utc)
    cfg, _rt, tid1, _att1 = _setup_running_task(tmp_path, machine_name="g2", lane="gpu", owner_generation="gen-old-1")
    # Add a second running task on g2
    t2 = submit(cfg, ["sleep", "60"], requested_gpus=1)
    att2 = claim_task(cfg, t2.task_id, [1])
    assert att2 is not None
    assert authorize_launch(cfg, t2.task_id, att2.attempt_id, att2.current_fencing_token)
    t2_rec = load_task(cfg, t2.task_id)
    t2_rec.claim_control["active_claim"]["launch_state"] = "running"
    t2_rec.claim_control["active_claim"]["owner_registration_generation"] = "gen-old-1"
    save_task(cfg, t2_rec)

    # 1. Truncated scan (limit=1 with 2 running tasks) returns partial results AND verified=False.
    partial_items, verified = inspect_unsupervised_running_tasks(cfg, limit=1, now_utc=now)
    assert len(partial_items) == 1
    assert verified is False
    partial_claims, claims_verified = inspect_machine_active_claims(cfg, "g2", limit=1)
    assert len(partial_claims) == 1
    assert claims_verified is False

    # 2. Corrupt candidate Task JSON still returns valid sibling AND sets verified=False + doctor diagnostics_incomplete.
    task_path(cfg.shared_root, t2.task_id).write_text("{corrupt", encoding="utf-8")
    sibling_items, sibling_verified = inspect_unsupervised_running_tasks(cfg, limit=256, now_utc=now)
    assert [i["task_id"] for i in sibling_items] == [tid1]
    assert sibling_verified is False

    # 3. End-to-end apply_up_plan(..., adopt_existing=True) excludes new-generation claim and renders adoption warning.
    g2_reg_path = machine_registration_path(cfg.shared_root, "g2")
    g2_reg = read_json(g2_reg_path)
    g2_reg["registration"]["eligibility_expires_at"] = _iso(now - timedelta(minutes=5))
    atomic_replace(g2_reg_path, g2_reg)

    rt_new = MachineRuntime(tmp_path / "rt-g2-new")
    initialize_machine(rt_new, "g2")
    plan = inspect_up_plan(rt_new, cfg.project_root, cwd=cfg.project_root)
    assert plan.foreign_generation is not None

    monkeypatch.setattr(
        agent_readiness, "capture_readiness_snapshot", lambda _rt, project_ids=None: {"inventory_converged": True}
    )
    monkeypatch.setattr(agent_lifecycle, "ensure_machine_agent_started", lambda *_a, **_kw: (None, {}))

    def _fake_wait_ready(_rt, snapshot):
        # Simulate a new-generation task claimed concurrently before wait_for_readiness returns!
        new_gen = snapshot["expected_binding"]["registration_generation"]
        t3 = submit(cfg, ["sleep", "60"], requested_gpus=1)
        att3 = claim_task(cfg, t3.task_id, [2])
        assert att3 is not None
        assert authorize_launch(cfg, t3.task_id, att3.attempt_id, att3.current_fencing_token)
        t3_rec = load_task(cfg, t3.task_id)
        t3_rec.claim_control["active_claim"]["launch_state"] = "running"
        t3_rec.claim_control["active_claim"]["owner_registration_generation"] = new_gen
        save_task(cfg, t3_rec)
        return {"ready": True, "projects": [], "affected_projects": []}

    monkeypatch.setattr(agent_readiness, "wait_for_readiness", _fake_wait_ready)
    up_result = apply_up_plan(plan, adopt_existing=True)
    assert up_result["status"] == "ready"
    # Only prior-generation tid1 is reported (new-generation t3 is excluded!), and verified=False due to corrupt t2!
    assert [c["task_id"] for c in up_result["adopted_active_claims"]] == [tid1]
    assert up_result["adopted_active_claims_verified"] is False
    rendered = _render_up(up_result, {"color": False, "ascii": False})
    assert f"↳ 1 active claim(s) from prior g2 registration ({tid1}) are now unsupervised" in rendered
    assert "could not be fully verified" in rendered


def test_machine_observation_extreme_overflow_values_return_none() -> None:
    """Codex R3 non-blocking P2: extreme timestamps and intervals return None instead of raising OverflowError."""
    from qqtools.plugins.qexp.runtime.machine_observation import parse_heartbeat_interval, parse_utc_timestamp

    assert parse_utc_timestamp("0001-01-01T00:00:00+01:00") is None
    assert parse_heartbeat_interval(10**350) is None


def test_queue_view_corrupt_revision_page_and_partial_gpu_evidence(tmp_path: Path) -> None:
    """Codex R3 P2 #3 & #4: corrupt revision-tagged bucket page never falls back to legacy; malformed draining preserves visible/reserved slots."""
    from qqtools.plugins.qexp.commands.queue_view import (
        QueueObservationBudget,
        _read_bucket_page_budgeted,
        build_queue_view,
    )
    from qqtools.plugins.qexp.runtime.ready_v3 import MatchedBucket, ready_v3_bucket_page_path

    now = datetime.now(timezone.utc)
    cfg, runtime, _tid, _att = _setup_running_task(tmp_path, machine_name="g2", lane="gpu")
    reg_gen = read_json(machine_registration_path(cfg.shared_root, "g2"))["registration"]["generation"]
    _write_agent_snapshot(cfg, "g2", registration_generation=reg_gen, heartbeat_at=now, active_attempt_ids=[])

    # P2 #4: valid visible=[0, 1], reserved=[0], malformed draining=[{}] -> retains visible/reserved & renders 2 unknown slots.
    gpu_path = shared_paths(cfg.shared_root)["machines"] / "g2" / "state" / "gpu.json"
    atomic_replace(
        gpu_path,
        {
            "schema_version": 1,
            "gpu": {
                "machine_name": "g2",
                "registration_generation": reg_gen,
                "observed_at": _iso(now),
                "visible_gpu_ids": [0, 1],
                "reserved_gpu_ids": [0],
                "draining_gpu_ids": [{}],
            },
        },
    )
    qview = build_queue_view(cfg, local_machine_name="g2", local_runtime_root=runtime.root, now=now)
    g2 = next(m for m in qview["machines"] if m["machine_name"] == "g2")
    assert g2["capacity_known"] is False
    assert g2["visible_gpu_ids"] == [0, 1]
    assert g2["reserved_gpu_ids"] == [0]
    assert [(s["gpu_id"], s["state"]) for s in g2["gpu_slots"]] == [(0, "unknown"), (1, "unknown")]

    # P2 #3: corrupt revision-tagged bucket page must NOT fall back to valid legacy un-revisioned page.
    bucket = MatchedBucket(
        owner_key="standalone",
        bucket_name="gpu_1",
        bucket_key="standalone/gpu_1",
        eligibility_key="any",
        lane="gpu",
        width=1,
        revision=3,
        page_count=1,
        entry_count=1,
        group_name=None,
        page_bounds=((1, "t1", 1, "t1", 1),),
    )
    rev_path = ready_v3_bucket_page_path(cfg.shared_root, "standalone", "gpu_1", 0, revision=3)
    legacy_path = ready_v3_bucket_page_path(cfg.shared_root, "standalone", "gpu_1", 0)
    rev_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_doc = {
        "page": {
            "bucket_key": "standalone/gpu_1",
            "page_index": 0,
            "revision": 3,
            "entries": [{"queue_rank": 1, "task_id": "t1", "ready_gen": 1}],
        }
    }
    atomic_replace(legacy_path, legacy_doc)
    rev_path.write_text("{corrupt", encoding="utf-8")

    assert _read_bucket_page_budgeted(cfg.shared_root, bucket, 0, QueueObservationBudget()) is None

    # Absent revision-tagged page still falls back cleanly to legacy page.
    rev_path.unlink()
    entries = _read_bucket_page_budgeted(cfg.shared_root, bucket, 0, QueueObservationBudget())
    assert entries is not None and len(entries) == 1 and entries[0].task_id == "t1"
