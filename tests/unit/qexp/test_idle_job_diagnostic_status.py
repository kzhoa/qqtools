"""Optional Idle Job diagnostics never replace base status or process identity."""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime, timezone

import pytest

from qqtools.plugins.qexp.agent import idle_job as module
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.idle_job_config import set_idle_job_config
from qqtools.plugins.qexp.agent.idle_job_status import validate_status
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.runtime.store import atomic_replace

STAMP = "2026-11-24T10:00:05Z"
NOW = datetime(2026, 11, 24, 10, 0, 5, tzinfo=timezone.utc).timestamp()


def _detail(**changes):
    return {
        "code": "upgrade_blocks_idle",
        "agent_instance_id": "agent-a",
        "observed_at": STAMP,
        "since": "2026-11-24T10:00:00Z",
        "project_count": 1,
        "projects": [
            {
                "project_id": "project-a",
                "migration": "task-dependencies-v2",
                "phase": "backfill",
                "state": "repair_required",
                "last_progress_at": None,
                "detail_command": "qexp --machine-runtime-root /srv/machine admin upgrade status --project project-a",
            }
        ],
        **changes,
    }


def _observation(**changes):
    detail = _detail(**changes)
    return {k: v for k, v in detail.items() if k not in {"agent_instance_id", "observed_at", "since"}}


@pytest.fixture
def supervised(tmp_path):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1", agent_mode="daemon")
    set_idle_job_config(runtime, enabled=True, command="python -c pass", idle_delay_seconds=300)
    clock = [NOW]
    supervisor = module.IdleJobSupervisor(runtime, wall_clock=lambda: clock[0])
    return runtime, supervisor, clock


def _observe(supervisor, observation=None, *, instance="agent-a", demand="unknown"):
    supervisor.set_demand_observation(
        demand, observation if observation is not None else _observation(), agent_instance_id=instance
    )


def _envelope(runtime):
    return json.loads((runtime.root / "idle-job/status.json").read_text())


def test_publication_continuity_changed_blocker_known_demand_and_restart(supervised):
    runtime, supervisor, clock = supervised
    _observe(supervisor)
    supervisor._publish(state="waiting", reason="unknown_demand")
    first = _envelope(runtime)["idle_job_demand_detail"]
    assert first["observed_at"] == first["since"] == STAMP
    clock[0] += 5
    _observe(supervisor)
    supervisor._publish(state="waiting", reason="unknown_demand")
    repeated = _envelope(runtime)["idle_job_demand_detail"]
    assert repeated["since"] == first["since"]
    assert repeated["observed_at"] != first["observed_at"]
    _observe(supervisor, _observation(code="authority_unready"))
    supervisor._publish(state="waiting", reason="unknown_demand")
    changed = _envelope(runtime)["idle_job_demand_detail"]
    assert changed["since"] == changed["observed_at"]
    _observe(supervisor, demand="idle")
    supervisor._publish(state="waiting", reason="idle_delay")
    assert _envelope(runtime).get("idle_job_demand_detail") is None
    assert module.idle_job_status(runtime)["demand_detail"] is None
    clock[0] += 5
    _observe(supervisor)
    supervisor._publish(state="waiting", reason="unknown_demand")
    restarted = module.IdleJobSupervisor(runtime, wall_clock=lambda: clock[0] + 2)
    # The retained old-instance observation is not adopted as a live interval.
    from qqtools.plugins.qexp.agent.idle_job_diagnostics import display_demand_detail

    retained = module.idle_job_status(runtime)["demand_detail"]
    assert display_demand_detail(retained, agent_instance_id="agent-b", now=clock[0])["live"] is False
    _observe(restarted, instance="agent-b")
    restarted._publish(state="waiting", reason="unknown_demand")
    fresh = _envelope(runtime)["idle_job_demand_detail"]
    assert fresh["agent_instance_id"] == "agent-b"
    assert fresh["since"] == fresh["observed_at"]
    assert fresh["since"] != repeated["since"]


@pytest.mark.parametrize(
    ("age", "identity", "live"),
    [
        (0, "agent-a", True),
        (60, "agent-a", True),
        (60.001, "agent-a", False),
        (-0.001, "agent-a", False),
        (10, None, False),
        (10, "agent-b", False),
    ],
)
def test_freshness_uses_observation_not_heartbeat(age, identity, live):
    from qqtools.plugins.qexp.agent.idle_job_diagnostics import display_demand_detail

    result = display_demand_detail(_detail(), agent_instance_id=identity, now=NOW + age)
    assert result["live"] is live
    assert result["elapsed_seconds"] == (5 + age if live else None)
    assert result["observed_at"] == STAMP


def test_since_after_observation_retains_detail_but_no_duration():
    from qqtools.plugins.qexp.agent.idle_job_diagnostics import display_demand_detail

    result = display_demand_detail(_detail(since="2026-11-24T10:00:06Z"), agent_instance_id="agent-a", now=NOW + 10)
    assert result["live"] is True
    assert result["elapsed_seconds"] is None


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("agent_instance_id", None),
        ("agent_instance_id", ""),
        ("agent_instance_id", []),
        ("observed_at", None),
        ("observed_at", "invalid"),
        ("observed_at", "2026-11-24T10:00:05"),
        ("since", "invalid"),
        ("project_count", -1),
        ("projects", "invalid"),
    ],
)
def test_malformed_optional_detail_is_null_without_losing_base(supervised, key, value):
    runtime, supervisor, _ = supervised
    supervisor._publish(state="waiting", reason="unknown_demand")
    envelope = _envelope(runtime)
    envelope["idle_job_demand_detail"] = _detail(**{key: value})
    atomic_replace(runtime.root / "idle-job/status.json", envelope)
    result = module.idle_job_status(runtime)
    assert result["state"] == "waiting"
    assert result["reason"] == "unknown_demand"
    assert result["demand_detail"] is None


def test_v1_reader_accepts_enriched_file_and_new_reader_accepts_base(supervised):
    runtime, supervisor, _ = supervised
    supervisor._publish(state="waiting", reason="unknown_demand")
    assert module.idle_job_status(runtime)["demand_detail"] is None
    _observe(supervisor)
    supervisor._publish(state="waiting", reason="unknown_demand")
    envelope = _envelope(runtime)
    # This is precisely the released v1 reader contract: select and validate the member.
    assert validate_status(envelope["idle_job_status"])["reason"] == "unknown_demand"
    assert module.idle_job_status(runtime)["demand_detail"]["code"] == "upgrade_blocks_idle"


@pytest.mark.parametrize("reason", ["foreign_ownership", "agent_stop", "ownership_uncertain", "idle_delay"])
def test_supervisor_override_clears_optional_detail(supervised, reason):
    runtime, supervisor, _ = supervised
    _observe(supervisor)
    supervisor._publish(state="waiting", reason="unknown_demand")
    supervisor._publish(state="blocked" if reason != "idle_delay" else "waiting", reason=reason)
    assert _envelope(runtime).get("idle_job_demand_detail") is None
    assert module.idle_job_status(runtime)["demand_detail"] is None


def test_stopping_unknown_demand_retains_detail_and_config_override_clears(supervised):
    runtime, supervisor, _ = supervised
    _observe(supervisor)
    supervisor._publish(state="stopping", reason="unknown_demand")
    assert _envelope(runtime)["idle_job_demand_detail"]["code"] == "upgrade_blocks_idle"
    # Disabled configuration supersedes stale recorded waiting diagnostics.
    supervisor._publish(state="waiting", reason="unknown_demand")
    set_idle_job_config(runtime, enabled=False)
    result = module.idle_job_status(runtime)
    assert result["state"] == "disabled"
    assert result["demand_detail"] is None


def test_optional_failure_preserves_base_and_does_not_add_writes(supervised, monkeypatch):
    runtime, supervisor, _ = supervised
    writes = []
    original = module.atomic_replace

    def write(path, value, *args, **kwargs):
        writes.append((path, deepcopy(value)))
        return original(path, value, *args, **kwargs)

    monkeypatch.setattr(module, "atomic_replace", write)
    invalid = _observation(projects=[{"unencodable": object()}])
    _observe(supervisor, invalid)
    supervisor._publish(state="waiting", reason="unknown_demand")
    assert _envelope(runtime)["idle_job_status"]["reason"] == "unknown_demand"
    assert _envelope(runtime).get("idle_job_demand_detail") is None
    for _ in range(3):
        _observe(supervisor)
        supervisor._publish(state="waiting", reason="unknown_demand")
    assert len(writes) == 4
    before = (runtime.root / "idle-job/status.json").read_bytes()
    for _ in range(3):
        module.idle_job_status(runtime)
    assert len(writes) == 4
    assert (runtime.root / "idle-job/status.json").read_bytes() == before


def test_truncated_scope_has_no_claimed_continuity(supervised):
    runtime, supervisor, clock = supervised
    observation = _observation(
        project_count=7, projects=[{**_detail()["projects"][0], "project_id": f"project-{i}"} for i in range(3)]
    )
    for _ in range(2):
        _observe(supervisor, observation)
        supervisor._publish(state="waiting", reason="unknown_demand")
        assert _envelope(runtime)["idle_job_demand_detail"]["since"] is None
        clock[0] += 2


@pytest.mark.parametrize("identity", [None, (123, "agent-a", 42), (123, "agent-b", 42)])
def test_machine_status_uses_verified_agent_instance(supervised, monkeypatch, identity):
    from qqtools.plugins.qexp.agent import idle_job_diagnostics, lifecycle

    runtime, supervisor, _ = supervised
    _observe(supervisor)
    supervisor._publish(state="waiting", reason="unknown_demand")
    monkeypatch.setattr(lifecycle, "_active_machine_identity", lambda runtime: identity)
    original_display = idle_job_diagnostics.display_demand_detail
    monkeypatch.setattr(
        lifecycle,
        "display_demand_detail",
        lambda detail, **kwargs: original_display(detail, **{**kwargs, "now": NOW + 10}),
    )
    before = (runtime.root / "idle-job/status.json").read_bytes()
    result = lifecycle.get_machine_agent_status(runtime)
    detail = result["idle_job"]["demand_detail"]
    assert detail["live"] is (identity is not None and identity[1] == "agent-a")
    assert detail["elapsed_seconds"] == (10 if detail["live"] else None)
    assert (runtime.root / "idle-job/status.json").read_bytes() == before


@pytest.mark.parametrize("live", [False, True])
def test_human_explains_repair_and_last_observed_without_raw_nested_dump(live):
    from qqtools.plugins.qexp.agent.idle_job_diagnostics import display_demand_detail
    from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render

    detail = display_demand_detail(_detail(), agent_instance_id="agent-a" if live else None, now=NOW + 2)
    payload = {
        "action": "status",
        "agent_state": "active",
        "registry_revision": 0,
        "upgrade": {"projects": []},
        "machine_runtime_root": "/srv/machine",
        "pid": 123,
        "is_running": live,
        "projects": [],
        "idle_job": {"state": "waiting", "reason": "unknown_demand", "demand_detail": detail},
    }
    human = render(CliOutput(OutputKind.AGENT_STATUS, payload), "human")
    assert "needs repair" in human
    assert "project-a" in human
    assert _detail()["projects"][0]["detail_command"] in human
    assert ("last observed" in human.lower()) is (not live)
    assert "agent_instance_id" not in human
    assert "upgrade_blocks_idle" not in human


def test_human_idle_delay_is_distinct_from_unknown_demand():
    from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render

    payload = {
        "action": "status",
        "agent_state": "active",
        "registry_revision": 0,
        "upgrade": {"projects": []},
        "machine_runtime_root": "/srv/machine",
        "pid": 123,
        "is_running": True,
        "projects": [],
        "idle_job": {"state": "waiting", "reason": "idle_delay", "demand_detail": None},
    }
    human = render(CliOutput(OutputKind.AGENT_STATUS, payload), "human")
    assert "Training is idle. Waiting for the configured start delay." in human
    assert "needs repair" not in human


def test_oversized_optional_encoding_preserves_small_base_status(supervised):
    runtime, supervisor, _ = supervised
    projects = [
        {**_detail()["projects"][0], "project_id": f"project-{i}", "detail_command": "字" * 8000} for i in range(3)
    ]
    _observe(supervisor, _observation(project_count=3, projects=projects))
    supervisor._publish(state="waiting", reason="unknown_demand")
    path = runtime.root / "idle-job/status.json"
    assert path.stat().st_size < 65536
    assert _envelope(runtime)["idle_job_status"]["reason"] == "unknown_demand"
    assert _envelope(runtime).get("idle_job_demand_detail") is None


def test_failed_unknown_tick_cannot_leak_pending_observation_into_fallback(supervised, monkeypatch):
    from qqtools.plugins.qexp.agent.idle_job_integration import _safe_tick

    runtime, supervisor, _ = supervised

    def fail(**kwargs):
        raise OSError("tick failed before publication")

    monkeypatch.setattr(supervisor, "tick", fail)
    assert _safe_tick(supervisor, "unknown", demand_detail=_observation(), agent_instance_id="agent-a") == {}
    supervisor._publish(state="waiting", reason="unknown_demand")
    assert _envelope(runtime).get("idle_job_demand_detail") is None


@pytest.mark.parametrize(("field", "value"), [("phase", "not-a-phase"), ("state", "not-a-state")])
def test_invalid_migration_semantics_cannot_produce_repair_warning(supervised, field, value):
    runtime, supervisor, _ = supervised
    supervisor._publish(state="waiting", reason="unknown_demand")
    envelope = _envelope(runtime)
    detail = _detail()
    detail["projects"][0][field] = value
    envelope["idle_job_demand_detail"] = detail
    atomic_replace(runtime.root / "idle-job/status.json", envelope)
    result = module.idle_job_status(runtime)
    assert result["reason"] == "unknown_demand"
    assert result["demand_detail"] is None


@pytest.mark.parametrize(
    "corruption",
    [
        {"idle_elapsed_seconds": True},
        {"idle_elapsed_seconds": -1},
        {"last_reset": {"check": ["invalid"], "elapsed_seconds": 59, "reset_at": STAMP}},
        {"last_reset": {"check": "busy", "elapsed_seconds": -1, "reset_at": STAMP}},
        {"last_reset": {"check": "busy", "elapsed_seconds": 59, "reset_at": "yesterday"}},
    ],
)
def test_invalid_interval_detail_preserves_current_check(supervised, corruption):
    runtime, supervisor, _ = supervised
    _observe(supervisor)
    supervisor._publish(state="waiting", reason="unknown_demand")
    envelope = _envelope(runtime)
    envelope["idle_job_interval_detail"] = {
        "idle_elapsed_seconds": 0,
        "last_reset": None,
        "last_stop": None,
        **corruption,
    }
    atomic_replace(runtime.root / "idle-job/status.json", envelope)
    result = module.idle_job_status(runtime)
    assert result["reason"] == "unknown_demand"
    assert result["demand_detail"]["code"] == "upgrade_blocks_idle"
    assert result["interval_detail"] is None


def test_observe_idle_job_status_liveness_and_preserved_ownership(supervised, monkeypatch):
    from qqtools.plugins.qexp.agent.idle_job_process import current_boot_id
    from qqtools.plugins.qexp.agent.idle_job_status import observe_idle_job_status
    from qqtools.plugins.qexp.runtime.resources.idle_job import write_idle_job_ownership

    runtime, supervisor, _ = supervised
    supervisor._publish(state="running", reason="running")
    crashed = observe_idle_job_status(runtime, agent_verified=False)
    assert crashed["state"] == "blocked"
    assert crashed["reason"] == "agent_unavailable"
    assert crashed["supervision_active"] is False

    write_idle_job_ownership(
        runtime.root,
        {
            "version": 2,
            "runtime_id": runtime.observe_instance_id(),
            "boot_id": current_boot_id(),
            "instance_id": "a" * 32,
            "phase": "stopping",
            "config_revision": 1,
            "gpu_ids": [0],
            "parent_pid": 123,
            "parent_start_ticks": 1,
            "created_at": STAMP,
        },
    )
    supervisor._publish(state="stopping", reason="training_demand")
    stopping_crashed = observe_idle_job_status(runtime, agent_verified=False)
    assert stopping_crashed["state"] == "stopping"
    assert stopping_crashed["reason"] == "agent_unavailable"
    assert stopping_crashed["supervision_active"] is False

    write_idle_job_ownership(
        runtime.root,
        {
            "version": 2,
            "runtime_id": "foreign-runtime-id",
            "boot_id": "11111111-1111-4111-8111-111111111111",
            "instance_id": "a" * 32,
            "phase": "running",
            "config_revision": 1,
            "gpu_ids": [0],
            "parent_pid": 123,
            "parent_start_ticks": 1,
            "created_at": STAMP,
        },
    )
    foreign = observe_idle_job_status(runtime, agent_verified=False)
    assert foreign["state"] == "blocked"
    assert foreign["reason"] == "foreign_ownership"


@pytest.mark.parametrize(
    ("observed", "kwargs", "expected_status", "expected_code", "expected_action", "may_block"),
    [
        (
            {"state": "disabled", "reason": "disabled", "supervision_active": False},
            {"agent_state": "stopped", "agent_verified": False, "ownership_uncertain": False},
            "disabled",
            "disabled",
            False,
            False,
        ),
        (
            {"state": "disabled", "reason": "disabled", "supervision_active": False},
            {"agent_state": "stopped", "agent_verified": False, "ownership_uncertain": True},
            "blocked",
            "ownership_unverified",
            True,
            True,
        ),
        (
            {"state": "running", "reason": "running", "supervision_active": True},
            {"agent_state": "running", "agent_verified": True, "ownership_uncertain": True},
            "healthy",
            "running",
            False,
            False,
        ),
        (
            {"state": "stopping", "reason": "training_demand", "supervision_active": True},
            {"agent_state": "running", "agent_verified": True, "ownership_uncertain": True},
            "healthy",
            "stopping",
            False,
            False,
        ),
        (
            {"state": "waiting", "reason": "idle_delay", "supervision_active": True},
            {"agent_state": "running", "agent_verified": True, "ownership_uncertain": False},
            "healthy",
            "idle_delay",
            False,
            False,
        ),
        (
            {"state": "waiting", "reason": "preparing", "supervision_active": True},
            {"agent_state": "running", "agent_verified": True, "ownership_uncertain": True},
            "healthy",
            "preparing",
            False,
            False,
        ),
        (
            {"state": "waiting", "reason": "partition_scan_pending", "supervision_active": True},
            {"agent_state": "running", "agent_verified": True, "ownership_uncertain": False, "status_fresh": True},
            "healthy",
            "partition_scan_pending",
            False,
            False,
        ),
        (
            {"state": "waiting", "reason": "partition_scan_pending", "supervision_active": True},
            {"agent_state": "running", "agent_verified": True, "ownership_uncertain": False},
            "unknown",
            "partition_scan_pending",
            False,
            False,
        ),
        (
            {"state": "waiting", "reason": "busy", "supervision_active": True},
            {"agent_state": "running", "agent_verified": True, "ownership_uncertain": False},
            "healthy",
            "busy",
            False,
            False,
        ),
        (
            {"state": "waiting", "reason": "unknown_demand", "supervision_active": True},
            {"agent_state": "running", "agent_verified": True, "ownership_uncertain": False},
            "degraded",
            "unknown_demand",
            False,
            False,
        ),
        (
            {"state": "stopping", "reason": "unknown_demand", "supervision_active": True},
            {"agent_state": "running", "agent_verified": True, "ownership_uncertain": True},
            "degraded",
            "unknown_demand",
            False,
            False,
        ),
        (
            {
                "state": "backoff",
                "reason": "launch_failed",
                "supervision_active": True,
                "failure_count": 3,
                "last_exit_reason": "nonzero_exit",
            },
            {"agent_state": "running", "agent_verified": True, "ownership_uncertain": False},
            "degraded",
            "backoff",
            False,
            False,
        ),
        (
            {"state": "waiting", "reason": "awaiting_supervision", "supervision_active": False},
            {"agent_state": "running", "agent_verified": True, "ownership_uncertain": False},
            "unknown",
            "awaiting_supervision",
            False,
            False,
        ),
        (
            {"state": "waiting", "reason": "idle_delay", "supervision_active": False},
            {"agent_state": "stopped", "agent_verified": False, "ownership_uncertain": False},
            "unknown",
            "agent_stopped",
            False,
            False,
        ),
        (
            {"state": "waiting", "reason": "idle_delay", "supervision_active": False},
            {"agent_state": "unknown", "agent_verified": False, "ownership_uncertain": False},
            "unknown",
            "agent_unverified",
            False,
            False,
        ),
        (
            {"state": "stopping", "reason": "agent_unavailable", "supervision_active": False},
            {"agent_state": "stopped", "agent_verified": False, "ownership_uncertain": True},
            "blocked",
            "agent_unavailable",
            True,
            True,
        ),
        (
            {"state": "blocked", "reason": "cleanup_uncertain", "supervision_active": True},
            {"agent_state": "running", "agent_verified": True, "ownership_uncertain": True},
            "blocked",
            "cleanup_uncertain",
            True,
            True,
        ),
    ],
)
def test_classify_idle_job_capability_matrix(
    observed, kwargs, expected_status, expected_code, expected_action, may_block
):
    from qqtools.plugins.qexp.agent.capabilities import classify_idle_job_capability

    result = classify_idle_job_capability(observed, **kwargs)
    assert result["status"] == expected_status
    assert result["code"] == expected_code
    assert result["requires_action"] is expected_action
    assert (result["detail"].get("training_admission_impact") == "may_block") is may_block
    if expected_code == "backoff":
        assert result["detail"]["failure_count"] == 3
        assert result["detail"]["last_exit_reason"] == "nonzero_exit"


def test_observation_safety_hardening(tmp_path, monkeypatch):
    import os

    from qqtools.plugins.qexp.agent.capabilities import assess_machine_capabilities
    from qqtools.plugins.qexp.agent.idle_job_config import load_idle_job_config
    from qqtools.plugins.qexp.agent.setup import initialize_machine

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1", agent_mode="daemon")
    idle_dir = runtime.root / "idle-job"
    idle_dir.mkdir(parents=True, exist_ok=True)

    # 1. NaN / Infinity in optional detail drops detail without invalidating base status.
    base = module.IdleJobSupervisor(runtime)._payload(state="waiting", reason="unknown_demand")
    raw_status = (
        '{"idle_job_status": '
        + json.dumps(base)
        + ', "idle_job_demand_detail": {"code": "authority_unready", "agent_instance_id": "a", '
        '"observed_at": "2026-11-24T10:00:05Z", "since": null, "project_count": NaN, "projects": []}, '
        '"idle_job_interval_detail": {"idle_elapsed_seconds": Infinity, "last_reset": null, "last_stop": null}}'
    )
    (idle_dir / "status.json").write_text(raw_status, encoding="utf-8")
    set_idle_job_config(runtime, enabled=True, command="python -c pass")
    parsed = module.idle_job_status(runtime)
    assert parsed["state"] == "waiting" and parsed["reason"] == "unknown_demand"
    assert parsed["demand_detail"] is None and parsed["interval_detail"] is None

    # 2. NaN in config -> blocked config_or_state_unavailable without crash.
    (idle_dir / "config.json").write_text(
        '{"idle_job": {"version": 1, "enabled": true, "command": "python -c pass", '
        '"gpu_ids": [-1], "idle_delay_seconds": NaN, "stop_timeout_seconds": 10, '
        '"working_directory": null, "revision": 1}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_idle_job_config(runtime)
    cap = assess_machine_capabilities(
        runtime, runtime_id=runtime.observe_instance_id(), agent_state="stopped", process=None, identity_available=True
    )["idle_job"]
    assert cap["status"] == "blocked" and cap["code"] == "config_or_state_unavailable"

    # 3. Oversized JSON & valid deeply nested JSON.
    (idle_dir / "config.json").write_text(('{"a":' * 2000) + "1" + ("}" * 2000), encoding="utf-8")
    cap_nested = assess_machine_capabilities(
        runtime, runtime_id=runtime.observe_instance_id(), agent_state="stopped", process=None, identity_available=True
    )["idle_job"]
    assert cap_nested["status"] == "blocked"

    (idle_dir / "config.json").write_text('{"pad": "' + ("x" * 70_000) + '"}', encoding="utf-8")
    cap_oversized = assess_machine_capabilities(
        runtime, runtime_id=runtime.observe_instance_id(), agent_state="stopped", process=None, identity_available=True
    )["idle_job"]
    assert cap_oversized["status"] == "blocked"

    # 4. Symlink and FIFO rejection (non-blocking).
    outside = tmp_path / "outside.json"
    outside.write_text('{"idle_job": {"version": 1}}', encoding="utf-8")
    (idle_dir / "config.json").unlink()
    (idle_dir / "config.json").symlink_to(outside)
    cap_symlink = assess_machine_capabilities(
        runtime, runtime_id=runtime.observe_instance_id(), agent_state="stopped", process=None, identity_available=True
    )["idle_job"]
    assert cap_symlink["status"] == "blocked"

    (idle_dir / "config.json").unlink()
    os.mkfifo(idle_dir / "config.json")
    cap_fifo = assess_machine_capabilities(
        runtime, runtime_id=runtime.observe_instance_id(), agent_state="stopped", process=None, identity_available=True
    )["idle_job"]
    assert cap_fifo["status"] == "blocked"

    # 5. Permission error, symlinked idle-job/identity, and dir_fd replacement protection.
    (idle_dir / "config.json").unlink()
    set_idle_job_config(runtime, enabled=True, command="python -c pass")

    def deny_open(*_args, **_kwargs):
        raise PermissionError("denied")

    with monkeypatch.context() as perm_patch:
        perm_patch.setattr(os, "open", deny_open)
        cap_perm = assess_machine_capabilities(
            runtime,
            runtime_id=runtime.observe_instance_id(),
            agent_state="stopped",
            process=None,
            identity_available=True,
        )["idle_job"]
        assert cap_perm["status"] == "blocked"

    # Symlinked identity.json must never be followed by runtime_id_without_initializing.
    from qqtools.plugins.qexp.agent import idle_job_status as status_mod
    from qqtools.plugins.qexp.infrastructure import filesystem as fs_mod

    ident_backup = (runtime.root / "identity.json").read_bytes()
    (runtime.root / "identity.json").unlink()
    (runtime.root / "identity.json").symlink_to(outside)
    assert status_mod.runtime_id_without_initializing(runtime, runtime.root) == "machine-runtime"
    (runtime.root / "identity.json").unlink()
    (runtime.root / "identity.json").write_bytes(ident_backup)

    # Deterministic directory-replacement race: even if idle-job/ is swapped for a symlink
    # after open_directory_nofollow(), dir_fd-anchored reads still target the verified directory.
    from qqtools.plugins.qexp.runtime import store as store_mod

    outside_dir = tmp_path / "outside-dir"
    outside_dir.mkdir()
    (outside_dir / "config.json").write_text('{"idle_job": {"version": 999}}', encoding="utf-8")
    real_read_at = store_mod.read_regular_bytes_limited_at
    swapped = False

    def swap_dir_on_read(dir_fd, name, **kwargs):
        nonlocal swapped
        if name == "config.json" and not swapped:
            swapped = True
            moved = tmp_path / "moved-idle-job"
            idle_dir.rename(moved)
            idle_dir.symlink_to(outside_dir)
        return real_read_at(dir_fd, name, **kwargs)

    with monkeypatch.context() as race_patch:
        race_patch.setattr(store_mod, "read_regular_bytes_limited_at", swap_dir_on_read)
        loaded = load_idle_job_config(runtime)
        assert loaded.enabled is True
    assert idle_dir.is_symlink()
    idle_dir.unlink()
    (tmp_path / "moved-idle-job").rename(idle_dir)

    # Direct symlinked idle-job/ directory must be rejected.
    moved = tmp_path / "moved-idle-job-2"
    idle_dir.rename(moved)
    idle_dir.symlink_to(outside_dir)
    with pytest.raises(OSError):
        load_idle_job_config(runtime)
    cap_dir_sym = assess_machine_capabilities(
        runtime,
        runtime_id=runtime.observe_instance_id(),
        agent_state="stopped",
        process=None,
        identity_available=True,
    )["idle_job"]
    assert cap_dir_sym["status"] == "blocked"
    assert cap_dir_sym["detail"]["training_admission_impact"] == "may_block"
    idle_dir.unlink()
    moved.rename(idle_dir)

    # Concurrent atomic replacement on status.json succeeds cleanly.
    orig_read_at = status_mod.read_regular_json_limited_at

    def replace_mid_read(dir_fd, name, **kwargs):
        if name == "status.json":
            atomic_replace(idle_dir / "status.json", {"idle_job_status": base})
        return orig_read_at(dir_fd, name, **kwargs)

    with monkeypatch.context() as race_patch:
        race_patch.setattr(status_mod, "read_regular_json_limited_at", replace_mid_read)
        res = status_mod.idle_job_status(runtime)
        assert res["state"] == "waiting" and res["reason"] == "unknown_demand"


def test_contradictory_and_stale_supervision_never_false_healthy(tmp_path, monkeypatch):
    import os

    from qqtools.plugins.qexp.agent.capabilities import assess_machine_capabilities
    from qqtools.plugins.qexp.agent.diagnostic_recovery import _pid_start_time_ticks
    from qqtools.plugins.qexp.agent.idle_job_process import current_boot_id
    from qqtools.plugins.qexp.agent.setup import initialize_machine
    from qqtools.plugins.qexp.runtime.resources.idle_job import idle_job_guard, write_idle_job_ownership

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "g1", agent_mode="daemon")
    runtime_id = runtime.observe_instance_id()
    set_idle_job_config(runtime, enabled=True, command="python -c pass")
    runtime.paths["agent"].mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    ticks = _pid_start_time_ticks(pid)
    runtime.paths["pid"].write_text(f"{pid}\n", encoding="utf-8")
    proc = {"instance_id": "inst-1", "pid": pid, "pid_start_time_ticks": ticks}

    def status_payload(**changes):
        return {
            "idle_job_status": {
                **module.IdleJobSupervisor(runtime)._payload(state="waiting", reason="busy"),
                "supervision_active": True,
                "runtime_id": runtime_id,
                **changes,
            }
        }

    # 1. Stale partition_scan_pending (older than pid mtime) -> unknown, never healthy
    atomic_replace(runtime.root / "idle-job" / "status.json", status_payload(reason="partition_scan_pending"))
    pid_mtime = runtime.paths["pid"].lstat().st_mtime
    os.utime(runtime.paths["pid"], (pid_mtime - 10, pid_mtime - 10))
    os.utime(runtime.root / "idle-job" / "status.json", (pid_mtime - 15, pid_mtime - 15))
    cap_stale_scan = assess_machine_capabilities(
        runtime, runtime_id=runtime_id, agent_state="running", process=proc, identity_available=True
    )["idle_job"]
    assert cap_stale_scan["status"] == "unknown"

    # Fresh partition_scan_pending -> healthy
    os.utime(runtime.root / "idle-job" / "status.json", (pid_mtime - 2, pid_mtime - 2))
    cap_fresh_scan = assess_machine_capabilities(
        runtime, runtime_id=runtime_id, agent_state="running", process=proc, identity_available=True
    )["idle_job"]
    assert cap_fresh_scan["status"] == "healthy" and cap_fresh_scan["code"] == "partition_scan_pending"

    # 2. Foreign status runtime_id with enabled config and verified agent -> blocked
    atomic_replace(runtime.root / "idle-job" / "status.json", status_payload(runtime_id="foreign-runtime"))
    cap_foreign_status = assess_machine_capabilities(
        runtime, runtime_id=runtime_id, agent_state="running", process=proc, identity_available=True
    )["idle_job"]
    assert cap_foreign_status["status"] == "blocked" and cap_foreign_status["code"] == "foreign_status"

    # 3. Retained running ownership + malformed status -> blocked + may_block (never healthy)
    with idle_job_guard(runtime.root):
        write_idle_job_ownership(
            runtime.root,
            {
                "version": 2,
                "runtime_id": runtime_id,
                "boot_id": current_boot_id(),
                "instance_id": "c" * 32,
                "phase": "running",
                "config_revision": 1,
                "gpu_ids": [0],
                "parent_pid": pid,
                "parent_start_ticks": ticks,
                "created_at": STAMP,
            },
        )
    (runtime.root / "idle-job" / "status.json").write_text("{corrupt", encoding="utf-8")
    cap_owner_malformed = assess_machine_capabilities(
        runtime, runtime_id=runtime_id, agent_state="running", process=proc, identity_available=True
    )["idle_job"]
    assert cap_owner_malformed["status"] == "blocked" and cap_owner_malformed["code"] == "malformed_status"
    assert cap_owner_malformed["detail"]["training_admission_impact"] == "may_block"

    # 4. Retained running ownership + disabled config -> unknown (never healthy) + may_block
    atomic_replace(runtime.root / "idle-job" / "status.json", status_payload(state="running", reason="running"))
    set_idle_job_config(runtime, enabled=False)
    cap_disabled_owner = assess_machine_capabilities(
        runtime, runtime_id=runtime_id, agent_state="running", process=proc, identity_available=True
    )["idle_job"]
    assert cap_disabled_owner["status"] == "unknown" and cap_disabled_owner["code"] == "disabled_with_active_owner"
    assert cap_disabled_owner["detail"]["training_admission_impact"] == "may_block"

    # 5. Retained running ownership + invalid config -> blocked + may_block
    (runtime.root / "idle-job" / "config.json").write_text("{bad-config", encoding="utf-8")
    cap_invalid_cfg_owner = assess_machine_capabilities(
        runtime, runtime_id=runtime_id, agent_state="running", process=proc, identity_available=True
    )["idle_job"]
    assert cap_invalid_cfg_owner["status"] == "blocked"
    assert cap_invalid_cfg_owner["code"] == "config_or_state_unavailable"
    assert cap_invalid_cfg_owner["detail"]["training_admission_impact"] == "may_block"


def test_capability_output_contract_validation_and_non_duplicate_rendering():
    from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render

    valid_cap = {
        "status": "degraded",
        "code": "unknown_demand",
        "reason": "Idle job cannot confirm whether training is idle.",
        "requires_action": False,
        "next_action": "qexp agent status --details",
        "detail": {
            "state": "waiting",
            "supervision_active": True,
            "failure_count": 0,
            "demand_code": "upgrade_blocks_idle",
            "demand_live": True,
        },
    }
    machine_payload = {
        "machine": "g1",
        "machine_runtime_root": "/srv/machine",
        "agent": "running",
        "roster_known": True,
        "projects": [],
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
        "capabilities": {"idle_job": valid_cap},
    }
    rendered_status = render(CliOutput(OutputKind.MACHINE_STATUS, machine_payload), "human")
    assert rendered_status.count("A project upgrade blocks the idle check.") == 1

    project_doctor_payload = {
        "action": "doctor",
        "status": "blocked",
        "kind": "project_doctor",
        "scope": "project",
        "project": "/srv/proj",
        "machine_runtime_root": "/srv/machine",
        "registration_state": "registered",
        "enabled_project_count": 1,
        "agent_state": "stopped",
        "drain": None,
        "schema_version": 7,
        "findings": [
            {
                "code": "agent_unavailable",
                "message": "Agent unavailable.",
                "disposition": "Inspect agent status.",
                "command": "qexp agent status --details",
            }
        ],
        "affected_projects": [],
        "remediation": [{"summary": "Inspect agent status.", "command": "qexp agent status --details"}],
        "maintenance": False,
        "repair": {"status": "not_requested"},
        "next_action": "qexp agent status --details",
        "capabilities": {
            "idle_job": {
                **valid_cap,
                "status": "blocked",
                "code": "agent_unavailable",
                "requires_action": True,
                "detail": {"state": "blocked", "supervision_active": False, "failure_count": 0},
            }
        },
    }
    rendered_doc = render(CliOutput(OutputKind.PROJECT_DOCTOR, project_doctor_payload), "human")
    assert rendered_doc.count("Next: qexp agent status --details") == 1

    # Negative schema checks across MACHINE_STATUS, MACHINE_DOCTOR, PROJECT_DOCTOR
    bad_details = [
        {"state": "waiting", "supervision_active": True, "failure_count": 0, "process": {"pid": 1}},
        {"state": "waiting", "supervision_active": True, "failure_count": -1},
        {"state": "", "supervision_active": True, "failure_count": 0},
        {"state": "waiting", "supervision_active": "yes", "failure_count": 0},
        {"state": "waiting", "supervision_active": True, "failure_count": 0, "demand_live": "yes"},
    ]
    for bad in bad_details:
        bad_cap = {**valid_cap, "detail": bad}
        with pytest.raises((TypeError, ValueError)):
            render(
                CliOutput(OutputKind.MACHINE_STATUS, {**machine_payload, "capabilities": {"idle_job": bad_cap}}), "json"
            )
        md_payload = {
            **{k: v for k, v in machine_payload.items() if k not in {"check", "project"}},
            "kind": "machine_doctor",
            "status": "healthy",
            "repair": {"status": "not_requested"},
            "capabilities": {"idle_job": bad_cap},
        }
        with pytest.raises((TypeError, ValueError)):
            render(CliOutput(OutputKind.MACHINE_DOCTOR, md_payload), "json")
        with pytest.raises((TypeError, ValueError)):
            render(
                CliOutput(OutputKind.PROJECT_DOCTOR, {**project_doctor_payload, "capabilities": {"idle_job": bad_cap}}),
                "json",
            )


def test_bounded_host_and_boot_id_reads(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.agent import idle_job_process
    from qqtools.plugins.qexp.infrastructure import host

    oversized_id = tmp_path / "machine-id"
    oversized_id.write_text("x" * 300, encoding="utf-8")
    real_path = host.Path
    monkeypatch.setattr(host, "Path", lambda p: oversized_id if "machine-id" in str(p) else real_path(p))
    with pytest.raises(RuntimeError):
        host.host_instance_id()

    oversized_boot = tmp_path / "boot_id"
    oversized_boot.write_text("x" * 300, encoding="ascii")
    monkeypatch.setattr(idle_job_process, "_BOOT_ID_PATH", oversized_boot)
    with pytest.raises(RuntimeError, match="size limit"):
        idle_job_process.current_boot_id()
