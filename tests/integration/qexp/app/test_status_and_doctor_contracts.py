"""Integration tests for ``qexp status`` and ``qexp doctor`` N09/D07 contracts + ``ps`` watch cutoff."""

from __future__ import annotations

import io
import json
import os
import secrets
import shutil
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp.agent.telemetry import (
    INSTANCE_FILENAME,
    TELEMETRY_FILENAME,
    TELEMETRY_MAX_BYTES,
    build_instance_payload,
)
from qqtools.plugins.qexp.app.cli.dispatch import CliRuntimeContext, dispatch_cli
from qqtools.plugins.qexp.app.commands.models import UsageError
from qqtools.plugins.qexp.app.commands.setup_lifecycle import init_project, register_project
from qqtools.plugins.qexp.app.queries.models import CoverageEnvelope, CoverageState, PsSummaryView
from qqtools.plugins.qexp.kernel import (
    BootId,
    InstanceId,
    MachineName,
    PrincipalCapabilities,
    PrincipalKind,
    ProofVerdict,
    Revision,
    VerifiedActor,
)
from qqtools.plugins.qexp.machine import (
    AgentConfig,
    AgentLifecycleStore,
    CapacityLedger,
    LifecycleOwner,
    MachineConfigStore,
    MachineIdentity,
    MachinePaths,
    ProjectBinding,
    ProjectRegistry,
)
from qqtools.plugins.qexp.project import ProjectLayout, ProjectStore, RegisterMachineRequest, initialize_shared_root
from qqtools.plugins.qexp.storage import DurableStore, LockHierarchy, atomic_replace_json, ensure_directory, os_env
from qqtools.plugins.qexp.storage.locks import ensure_lock_file

_NOW_UTC = "2026-12-24T12:00:00Z"


@pytest.fixture(autouse=True)
def _allow_volatile(monkeypatch: pytest.MonkeyPatch) -> None:
    orig_resolve = MachinePaths.resolve.__func__

    def _patched_resolve(
        cls: type[MachinePaths],
        raw_root: Any = None,
        *,
        env: Any = None,
        allow_volatile_for_test: bool = False,
        mountinfo_text: str | None = None,
    ) -> MachinePaths:
        return orig_resolve(
            cls,
            raw_root,
            env=env,
            allow_volatile_for_test=True,
            mountinfo_text=mountinfo_text,
        )

    monkeypatch.setattr(MachinePaths, "resolve", classmethod(_patched_resolve))


def _run_cli(
    argv: list[str],
    *,
    runtime_root: Path,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    base_env = {"HOME": str(runtime_root.parent), "QEXP_MACHINE_RUNTIME_ROOT": str(runtime_root)}
    if env:
        base_env.update(env)
    rc = dispatch_cli(
        argv,
        stdin=io.StringIO(""),
        stdout=stdout,
        stderr=stderr,
        cwd=cwd or runtime_root.parent,
        env=base_env,
    )
    return rc, stdout.getvalue(), stderr.getvalue()


def _setup_healthy_runtime(tmp_path: Path, *, machine: str = "gpu-1") -> MachinePaths:
    rt = tmp_path / "rt"
    paths = MachinePaths.resolve(rt, allow_volatile_for_test=True)
    ensure_directory(paths.root, mode=0o755)
    ensure_directory(paths.locks_dir, mode=0o755)
    ensure_directory(paths.responsibilities_dir, mode=0o755)
    ensure_directory(paths.diagnostics_dir, mode=0o755)

    ident = MachineIdentity(paths).load_or_initialize(now_iso=_NOW_UTC)
    my_pid = os.getpid()
    proc = os_env.observe_process_identity(my_pid)
    assert proc.stat is not None
    boot_id = os_env.read_boot_id()
    instance_id = InstanceId(secrets.token_hex(16))

    lc_store = AgentLifecycleStore(paths)
    lc_store.initialize_fresh(runtime_id=ident.runtime_id, registry_revision=Revision(0), now_iso=_NOW_UTC)
    lc_store.enter_starting(
        runtime_id=ident.runtime_id,
        owner=LifecycleOwner(instance_id, BootId(boot_id), my_pid, proc.stat.start_time_ticks),
        registry_revision=Revision(0),
        now_iso=_NOW_UTC,
    )
    lc_store.locked_update(lambda rec: replace(rec, state="ACTIVE", updated_at=_NOW_UTC))

    cfg_store = MachineConfigStore(paths)
    cfg_store.save_config(
        AgentConfig(2, Revision(1), MachineName(machine), "daemon", 5.0, _NOW_UTC),
        blocking=True,
    )

    ledger = CapacityLedger(paths, runtime_id=ident.runtime_id, runtime_generation=1)
    ledger.initialize_preemptible_lease_slot(
        runtime_generation=1,
        capabilities=PrincipalCapabilities.MUTATE_CAPACITY,
        blocking=True,
    )
    for lp in (
        paths.scheduler_lock,
        paths.config_lock,
        paths.registry_lock,
        paths.local_admission_lock,
        paths.agent_lifecycle_lock,
    ):
        ensure_lock_file(lp, mode=0o644)

    inst_payload = build_instance_payload(
        runtime_id=ident.runtime_id.value,
        instance_id=instance_id.value,
        sample_seq=5,
        startup_sequence=1,
        agent_version="2.0.0",
        boot_id=boot_id,
        pid=my_pid,
        start_ticks=proc.stat.start_time_ticks,
        started_at=_NOW_UTC,
        phase="active",
        admitted=True,
        configured_agent_mode="daemon",
        observed_agent_mode="daemon",
        policy_revision_requested=1,
        policy_revision_acknowledged=1,
        registry_revision=1,
        ready=True,
        waiting_for_first_registration=False,
        persisted_at=_NOW_UTC,
    )
    atomic_replace_json(paths.diagnostics_dir / INSTANCE_FILENAME, inst_payload, max_bytes=32_768)

    health_payload: dict[str, Any] = {
        "state": "healthy",
        "interval_seconds": 5.0,
        "effective_stale_after_seconds": 15.0,
        "process": {
            "boot_id": boot_id,
            "pid": my_pid,
            "start_ticks": proc.stat.start_time_ticks,
            "clock_domain": "CLOCK_MONOTONIC",
        },
        "heartbeat": {"state": "healthy"},
        "authority": {"state": "healthy"},
        "reactor": {"state": "healthy", "last_completed_mono": time.monotonic()},
        "gpu_probe": {"status": "available", "per_gpu_external_mib": {"0": 0}},
    }
    faults_payload: dict[str, Any] = {
        "coverage": "complete",
        "overflow_count": 0,
        "history_evicted_count": 0,
        "roster_cursor": None,
        "active": [],
        "history_ring": [],
    }
    atomic_replace_json(
        paths.diagnostics_telemetry_file,
        {
            "schema_version": 1,
            "kind": "agent_telemetry",
            "runtime_id": inst_payload["runtime_id"],
            "instance_id": inst_payload["instance_id"],
            "sample_seq": 5,
            "persisted_at": _NOW_UTC,
            "health": health_payload,
            "faults": faults_payload,
        },
        max_bytes=TELEMETRY_MAX_BYTES,
    )
    return paths


def _init_project(tmp_path: Path, paths: MachinePaths, *, name: str = "proj-a", enabled: bool = True) -> Path:
    proj_dir = tmp_path / name
    proj_dir.mkdir(parents=True, exist_ok=True)
    cfg = MachineConfigStore(paths).load_readonly()
    assert cfg is not None
    res = init_project(proj_dir, machine_name=cfg.machine_name.value)
    register_project(
        paths.root,
        res.shared_root,
        enabled=enabled,
        machine_name=cfg.machine_name.value,
        allow_volatile_for_test=True,
    )
    return proj_dir


def test_status_zero_enabled_projects_inactive_and_check_fails(tmp_path: Path) -> None:
    paths = _setup_healthy_runtime(tmp_path)

    rc, out, err = _run_cli(["status", "--json"], runtime_root=paths.root)
    assert rc == 0, (out, err)
    payload = json.loads(out)
    assert payload["kind"] == "status"
    assert payload["scope"] == "machine"
    assert payload["check"] is None
    assert payload["roster_known"] is True
    assert payload["intake"] == "inactive"
    assert payload["requires_action"] is False
    assert payload["recovery"]["state"] == "none"
    assert payload["recovery"]["required"] is False
    assert payload["projects"]["total"] == 0
    assert payload["projects"]["enabled"] == 0
    assert payload["projects"]["disabled"] == 0
    assert payload["capabilities"]["idle_job"]["state"] == "disabled"

    rc_det, out_det, _ = _run_cli(["status", "--json", "--details"], runtime_root=paths.root)
    assert rc_det == 0
    assert json.loads(out_det) == payload

    rc_chk, out_chk, _ = _run_cli(["status", "--check", "--json"], runtime_root=paths.root)
    assert rc_chk == 1
    chk_payload = json.loads(out_chk)
    assert chk_payload["check"] == {"passed": False, "reason": "no_enabled_projects", "scope": "machine"}


def test_status_unreadable_registry_unknown_roster(tmp_path: Path) -> None:
    paths = _setup_healthy_runtime(tmp_path)
    paths.projects_registry_file.write_text("{corrupt-json", encoding="utf-8")

    rc, out, err = _run_cli(["status", "--json"], runtime_root=paths.root)
    assert rc == 0, (out, err)
    payload = json.loads(out)
    assert payload["roster_known"] is False
    assert payload["intake"] == "unknown"
    assert payload["requires_action"] is True
    assert payload["recovery"]["required"] is True
    assert payload["projects"]["total"] is None
    assert payload["projects"]["enabled"] is None
    assert any(i["code"] == "registry_unreadable" for i in payload["issues"])

    rc_chk, out_chk, _ = _run_cli(["status", "--check", "--json"], runtime_root=paths.root)
    assert rc_chk == 1
    assert json.loads(out_chk)["check"] == {"passed": False, "reason": "registry_unreadable", "scope": "machine"}


def test_status_enabled_project_ready_and_strictly_local_only(tmp_path: Path) -> None:
    paths = _setup_healthy_runtime(tmp_path)
    proj_dir = _init_project(tmp_path, paths, name="proj-local", enabled=True)
    # Remove the shared directory completely to prove status NEVER touches shared root!
    shutil.rmtree(proj_dir)

    rc, out, err = _run_cli(["status", "--check", "--json"], runtime_root=paths.root)
    assert rc == 0, err
    payload = json.loads(out)
    assert payload["roster_known"] is True
    assert payload["intake"] == "ready"
    assert payload["requires_action"] is False
    assert payload["projects"]["enabled"] == 1
    assert payload["check"] == {"passed": True, "reason": "ready", "scope": "machine"}

    rc_p, out_p, err_p = _run_cli(
        ["-p", str(proj_dir), "status", "--check", "--json"],
        runtime_root=paths.root,
    )
    assert rc_p == 0, err_p
    p_payload = json.loads(out_p)
    assert p_payload["scope"] == "project"
    assert p_payload["project"]["intake"] == "ready"
    assert p_payload["check"] == {"passed": True, "reason": "ready", "scope": "project"}


def test_status_disabled_project_inactive_check_fails(tmp_path: Path) -> None:
    paths = _setup_healthy_runtime(tmp_path)
    proj_dir = _init_project(tmp_path, paths, name="proj-off", enabled=False)

    rc, out, err = _run_cli(["-p", str(proj_dir), "status", "--check", "--json"], runtime_root=paths.root)
    assert rc == 1, err
    payload = json.loads(out)
    assert payload["scope"] == "project"
    assert payload["project"]["enabled"] is False
    assert payload["project"]["intake"] == "inactive"
    assert payload["check"] == {"passed": False, "reason": "project_disabled", "scope": "project"}


def test_unhealthy_idle_job_does_not_affect_intake_check_or_doctor(tmp_path: Path) -> None:
    paths = _setup_healthy_runtime(tmp_path)
    _init_project(tmp_path, paths, name="proj-idle", enabled=True)
    # Write a corrupt idle-job config to force idle_job capability to blocked/unknown.
    ensure_directory(paths.idle_job_config_file.parent, mode=0o755)
    paths.idle_job_config_file.write_text("{not-valid-json", encoding="utf-8")

    rc, out, err = _run_cli(["status", "--json"], runtime_root=paths.root)
    assert rc == 0, (out, err)
    payload = json.loads(out)
    assert payload["intake"] == "ready"
    assert payload["requires_action"] is False
    assert not any("idle" in str(i.get("code", "")).lower() for i in payload["issues"])
    assert payload["capabilities"]["idle_job"]["state"] in {"blocked", "degraded", "unknown"}
    assert payload.get("next_action") == "qexp agent config idle-job show"

    rc_chk, out_chk, _ = _run_cli(["status", "--check", "--json"], runtime_root=paths.root)
    assert rc_chk == 0
    chk_payload = json.loads(out_chk)
    assert chk_payload["check"] == {"passed": True, "reason": "ready", "scope": "machine"}
    assert "next_action" not in chk_payload

    rc_doc, out_doc, _ = _run_cli(["doctor", "--json"], runtime_root=paths.root)
    doc = json.loads(out_doc)
    assert doc["kind"] == "machine_doctor"
    assert doc["scope"] == "machine"
    assert "capabilities" in doc
    assert doc["capabilities"]["idle_job"]["state"] in {"blocked", "degraded", "unknown"}
    assert not any("idle" in str(i.get("code", "")).lower() for i in doc["issues"])
    assert not any(c["name"] == "idle_job" for c in doc["checks"])
    assert rc_doc == 0
    assert doc["healthy"] is True


def test_doctor_envelopes_and_details_invariance(tmp_path: Path) -> None:
    paths = _setup_healthy_runtime(tmp_path)

    # Machine-only with zero enabled projects -> clean maintenance exits 0.
    rc, out, err = _run_cli(["doctor", "--json"], runtime_root=paths.root)
    doc = json.loads(out)
    assert rc == 0, (out, err)
    assert doc["kind"] == "machine_doctor"
    assert doc["scope"] == "machine"
    assert doc["repair"] is None
    assert doc["status"] in {"healthy", "warning"}
    assert doc["roster_known"] is True
    assert doc["intake"] == "inactive"
    assert "capabilities" in doc

    rc_det, out_det, _ = _run_cli(["doctor", "--json", "--details"], runtime_root=paths.root)
    assert rc_det == rc
    assert json.loads(out_det) == doc

    # Explicit disabled project -> optional_actions uses exact registered absolute path.
    proj_dir = _init_project(tmp_path, paths, name="proj-doc", enabled=False)
    rc_p, out_p, _ = _run_cli(["doctor", "-p", str(proj_dir), "--json"], runtime_root=paths.root)
    pdoc = json.loads(out_p)
    assert pdoc["kind"] == "project_doctor"
    assert pdoc["scope"] == "project"
    assert pdoc["repair"] is None
    assert "capabilities" in pdoc
    assert pdoc["optional_actions"]
    assert str(proj_dir / ".qexp") in pdoc["optional_actions"][0]["command"]

    rc_p_det, out_p_det, _ = _run_cli(["doctor", "-p", str(proj_dir), "--json", "--details"], runtime_root=paths.root)
    assert rc_p_det == rc_p
    assert json.loads(out_p_det) == pdoc

    # Combined scope (cwd inside recognized project).
    rc_c, out_c, _ = _run_cli(["doctor", "--json"], runtime_root=paths.root, cwd=proj_dir)
    cdoc = json.loads(out_c)
    assert cdoc["kind"] == "project_doctor"
    assert cdoc["scope"] == "project"
    assert "machine" in cdoc
    assert "capabilities" in cdoc
    assert "intake" in cdoc
    assert "optional_actions" in cdoc


def test_doctor_fix_authorization_matrix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from qqtools.plugins.qexp.app.cli import handlers_everyday as _h

    paths = _setup_healthy_runtime(tmp_path)
    proj_dir = _init_project(tmp_path, paths, name="proj-fix", enabled=True)

    # Non-TTY rejected.
    rc_nt, _, err_nt = _run_cli(["doctor", "--fix", "-y", "-p", str(proj_dir)], runtime_root=paths.root)
    assert rc_nt != 0
    assert "interactive" in err_nt.lower() or "confirmation" in err_nt.lower()

    # Machine-wide --fix with -y must NOT skip confirmation!
    seen_yes: list[bool] = []
    monkeypatch.setattr(_h, "is_interactive_tty", lambda **_kw: True)
    monkeypatch.setattr(
        _h,
        "ask_yes_no",
        lambda _prompt, *, yes=False, **_kw: seen_yes.append(bool(yes)) or False,
    )
    ctx_mach = CliRuntimeContext(
        runtime_root=paths.root,
        expected_machine=None,
        project_arg=None,
        output_format="json",
        details=False,
        quiet=False,
        yes=True,
        no_input=False,
        color=False,
        unicode=True,
        terminal_width=120,
        is_tty=True,
        stdin=io.StringIO(""),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        cwd=tmp_path,
        env={"QEXP_MACHINE_RUNTIME_ROOT": str(paths.root)},
    )
    with pytest.raises(UsageError, match="aborted"):
        _h._porcelain_doctor(SimpleNamespace(path=None, fix=True), ctx_mach)
    assert seen_yes == [False]

    # Explicit project --fix with -y skips confirmation.
    seen_yes.clear()
    ctx_proj = CliRuntimeContext(
        runtime_root=paths.root,
        expected_machine=None,
        project_arg=str(proj_dir),
        output_format="json",
        details=False,
        quiet=False,
        yes=True,
        no_input=False,
        color=False,
        unicode=True,
        terminal_width=120,
        is_tty=True,
        stdin=io.StringIO(""),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        cwd=tmp_path,
        env={"QEXP_MACHINE_RUNTIME_ROOT": str(paths.root)},
    )
    monkeypatch.setattr(_h, "ask_yes_no", lambda _prompt, *, yes=False, **_kw: seen_yes.append(bool(yes)) or True)
    monkeypatch.setattr(_h, "repair_project", lambda *_a, **_kw: {"repaired": True})
    out = _h._porcelain_doctor(SimpleNamespace(path=str(proj_dir), fix=True), ctx_proj)
    assert seen_yes == [True]
    assert out.payload["kind"] == "project_doctor"
    assert out.payload["repair"] == {"repaired": True}


def test_ps_watch_refreshes_recent_failed_cutoff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from qqtools.plugins.qexp.app.cli import handlers_everyday as _h

    paths = _setup_healthy_runtime(tmp_path)
    proj_dir = _init_project(tmp_path, paths, name="proj-ps", enabled=True)
    cutoffs: list[str | None] = []

    class _FakeWatchLoop:
        def __init__(self, sample_fn: Any, **_kw: Any) -> None:
            self._sample_fn = sample_fn

        def run(self) -> int:
            self._sample_fn()
            self._sample_fn()
            return 0

    monkeypatch.setattr(_h, "WatchLoop", _FakeWatchLoop)
    ticks = iter(["2026-12-23T12:00:00Z", "2026-12-23T12:05:00Z"])
    monkeypatch.setattr(_h, "_recent_failed_cutoff", lambda: next(ticks))

    def _fake_ps_summary(_facade: Any, *, recent_failed_since: str | None = None, **_kw: Any) -> PsSummaryView:
        cutoffs.append(recent_failed_since)
        return PsSummaryView(
            phase_counts={},
            paused_queued_count=0,
            total_tasks=0,
            coverage=CoverageEnvelope(CoverageState.VERIFIED, ProofVerdict.VERIFIED),
        )

    monkeypatch.setattr(_h, "build_ps_summary", _fake_ps_summary)
    ctx = CliRuntimeContext(
        runtime_root=paths.root,
        expected_machine=None,
        project_arg=str(proj_dir),
        output_format="human",
        details=False,
        quiet=False,
        yes=False,
        no_input=True,
        color=False,
        unicode=True,
        terminal_width=120,
        is_tty=False,
        stdin=io.StringIO(""),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        cwd=tmp_path,
        env={"QEXP_MACHINE_RUNTIME_ROOT": str(paths.root)},
    )
    rc = _h._porcelain_ps(SimpleNamespace(all=False, group=None, watch=True, interval="1s"), ctx)
    assert rc == 0
    assert cutoffs == ["2026-12-23T12:00:00Z", "2026-12-23T12:05:00Z"]


def test_assessment_precedence_starting_draining_and_unknown_roster() -> None:
    from qqtools.plugins.qexp.app.queries.agent_health import build_local_machine_assessment
    from qqtools.plugins.qexp.app.queries.models import QueueIdleSummary

    idle = QueueIdleSummary(capability_status="disabled", training_admission_impact="none")
    for lc_state in ("STARTING", "DRAINING"):
        res = build_local_machine_assessment(
            local_errors=[],
            lifecycle_state=lc_state,
            agent_running=True,
            capacity_uncertain=False,
            backpressure_active=False,
            telemetry_coverage="complete",
            summary_health="healthy",
            overflow_count=0,
            full_rescan=False,
            roster_known=False,
            bindings=(),
            idle_summary=idle,
        )
        assert res["intake"] == "unknown"
        assert res["requires_action"] is True

    starting_overflow = build_local_machine_assessment(
        local_errors=[],
        lifecycle_state="STARTING",
        agent_running=True,
        capacity_uncertain=False,
        backpressure_active=False,
        telemetry_coverage="complete",
        summary_health="healthy",
        overflow_count=1,
        full_rescan=False,
        roster_known=True,
        bindings=(),
        idle_summary=idle,
    )
    assert starting_overflow["intake"] == "starting"
    assert starting_overflow["recovery"]["required"] is True
    assert starting_overflow["requires_action"] is True


def test_status_strict_zero_shared_io_descendant_path_and_stopped_agent(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.storage import forbid_root_io_guard

    paths = _setup_healthy_runtime(tmp_path)
    proj_dir = _init_project(tmp_path, paths, name="My Project", enabled=True)
    subdir = proj_dir / "subdir"
    subdir.mkdir()
    shared_root = proj_dir / ".qexp"

    with forbid_root_io_guard((shared_root,)):
        for argv in (
            ["status", "--json"],
            ["status", "--json", "--details"],
            ["status", "--check", "--json"],
            ["-p", str(subdir), "status", "--check", "--json"],
        ):
            rc, out, err = _run_cli(
                argv,
                runtime_root=paths.root,
                env={"QEXP_SHARED_ROOT": str(shared_root)},
            )
            assert rc == 0, (argv, out, err)
            payload = json.loads(out)
            if "-p" in argv:
                assert payload["scope"] == "project"
                assert payload["project"]["intake"] == "ready"
                assert "recovery" in payload["project"]

    # Stopped agent + enabled project -> project intake must NOT claim "ready".
    AgentLifecycleStore(paths).locked_update(lambda rec: replace(rec, state="STOPPED", owner=None, updated_at=_NOW_UTC))
    rc_s, out_s, _ = _run_cli(["-p", str(proj_dir), "status", "--check", "--json"], runtime_root=paths.root)
    assert rc_s == 1
    sp = json.loads(out_s)
    assert sp["intake"] == "blocked"
    assert sp["project"]["intake"] == "blocked"
    assert sp["project"]["requires_action"] is True
    assert "recovery" in sp["project"]


def test_doctor_optional_actions_quoting_and_suppression(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from qqtools.plugins.qexp.app.cli import handlers_everyday as _h
    from qqtools.plugins.qexp.app.queries.models import ReservationsView

    paths = _setup_healthy_runtime(tmp_path)
    proj_dir = _init_project(tmp_path, paths, name="My Project", enabled=False)
    shared_root = proj_dir / ".qexp"

    # Safe removal path with spaces is shell-quoted.
    rc, out, _ = _run_cli(["doctor", "-p", str(proj_dir), "--json"], runtime_root=paths.root)
    doc = json.loads(out)
    assert rc in (0, 1)
    assert doc["optional_actions"]
    assert doc["optional_actions"][0]["kind"] == "remove_disabled_project"
    assert f"'{shared_root}'" in doc["optional_actions"][0]["command"]

    ctx = CliRuntimeContext(
        runtime_root=paths.root,
        expected_machine=None,
        project_arg=str(proj_dir),
        output_format="json",
        details=False,
        quiet=False,
        yes=False,
        no_input=True,
        color=False,
        unicode=True,
        terminal_width=120,
        is_tty=False,
        stdin=io.StringIO(""),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        cwd=tmp_path,
        env={"QEXP_MACHINE_RUNTIME_ROOT": str(paths.root)},
    )
    facade = SimpleNamespace()
    # Incomplete census / backpressure / drain / cleanup must NOT suggest unregister.
    for overrides in (
        {"census_complete": False},
        {"backpressure_active": True},
        {"drain_shared_count": 1},
        {"cleanup_count": 1},
    ):
        monkeypatch.setattr(
            _h,
            "inspect_reservations",
            lambda *_a, _ov=overrides, **_kw: ReservationsView(
                str(paths.root),
                census_complete=_ov.get("census_complete", True),
                backpressure_active=_ov.get("backpressure_active", False),
                drain_shared_count=_ov.get("drain_shared_count", 0),
                cleanup_count=_ov.get("cleanup_count", 0),
                coverage=CoverageEnvelope(CoverageState.VERIFIED, ProofVerdict.VERIFIED),
            ),
        )
        actions = _h._project_optional_actions(ctx, facade=facade, rt_root=paths.root, shared_root=shared_root)
        assert all(a["kind"] != "remove_disabled_project" for a in actions)

    # Corrupt registry -> empty optional actions WITHOUT rereading the registry.
    reread_called = False

    def _fail_reread(*_a: Any, **_kw: Any) -> Any:
        nonlocal reread_called
        reread_called = True
        raise AssertionError("Must not reread when roster_known=False")

    monkeypatch.setattr(_h, "_read_local_roster", _fail_reread)
    assert (
        _h._project_optional_actions(
            ctx, facade=facade, rt_root=paths.root, shared_root=shared_root, bindings=None, roster_known=False
        )
        == []
    )
    assert reread_called is False


def test_human_capability_visibility_matrix_and_combined_doctor_dedup() -> None:
    from qqtools.plugins.qexp.app.cli.output import RenderContext, views_health

    ctx = RenderContext(format="human", details=False, color=False, unicode=True, terminal_width=120, is_tty=False)
    cov = {"state": "verified", "verdict": "verified", "reason": None}
    base_status = {
        "kind": "status",
        "scope": "machine",
        "check": None,
        "healthy": True,
        "intake": "ready",
        "requires_action": False,
        "machine_name": "gpu-1",
        "agent_running": True,
        "held_gpu_ids": [],
        "held_cpu_slots": 0,
        "coverage": cov,
        "capabilities": {
            "idle_job": {
                "state": "degraded",
                "training_admission_impact": "none",
                "detail": "Idle worker exited",
            }
        },
    }
    mach_out = views_health.render_machine_status(
        {**base_status, "next_action": "qexp agent config idle-job show"}, ctx
    )
    assert "Idle job degraded" in mach_out
    assert mach_out.count("qexp agent config idle-job show") == 1
    mach_lines = mach_out.splitlines()
    assert next(i for i, ln in enumerate(mach_lines) if "Idle job degraded" in ln) > next(
        i for i, ln in enumerate(mach_lines) if "Agent running" in ln
    )

    running_idle_out = views_health.render_machine_status(
        {
            **base_status,
            "capabilities": {
                "idle_job": {
                    "state": "healthy",
                    "capability_status": "healthy",
                    "lease_phase": "RUNNING",
                    "resolved_gpu_ids": [7],
                }
            },
        },
        ctx,
    )
    run_lines = running_idle_out.splitlines()
    assert next(i for i, ln in enumerate(run_lines) if "Idle job running (GPU 7)" in ln) > next(
        i for i, ln in enumerate(run_lines) if "Agent running" in ln
    )

    # Compact -p scope and --check suppress non-blocking capability warnings AND promoted next_action.
    proj_quiet = views_health.render_machine_status(
        {**base_status, "scope": "project", "next_action": "qexp agent config idle-job show"}, ctx
    )
    assert "Idle job degraded" not in proj_quiet
    assert "qexp agent config idle-job show" not in proj_quiet
    chk_quiet = views_health.render_machine_status(
        {
            **base_status,
            "check": {"passed": True, "reason": "ready", "scope": "machine"},
            "next_action": "qexp agent config idle-job show",
        },
        ctx,
    )
    assert "Idle job degraded" not in chk_quiet
    assert "qexp agent config idle-job show" not in chk_quiet

    # may_block surfaces even in compact -p / --check scope.
    may_block_status = {
        **base_status,
        "scope": "project",
        "check": {"passed": True, "reason": "ready", "scope": "project"},
        "capabilities": {
            "idle_job": {
                "state": "blocked",
                "training_admission_impact": "may_block",
                "detail": "GPU held",
            }
        },
    }
    mb_out = views_health.render_machine_status(may_block_status, ctx)
    assert "Idle job blocked" in mb_out
    assert "may block training admission" in mb_out

    # Combined Doctor renders capability cue ONCE.
    combined_doc = {
        "kind": "project_doctor",
        "scope": "project",
        "healthy": True,
        "shared_root": "/tmp/proj/.qexp",
        "checks": [],
        "coverage": cov,
        "capabilities": base_status["capabilities"],
        "machine": {
            "kind": "machine_doctor",
            "scope": "machine",
            "healthy": True,
            "checks": [],
            "coverage": cov,
            "capabilities": base_status["capabilities"],
        },
    }
    doc_out = views_health.render_project_doctor(combined_doc, ctx)
    assert doc_out.count("Idle job degraded") == 1

    # Word-boundary & Tier-3 sanitization in _humanize_idle_detail.
    assert views_health._humanize_idle_detail("worker exited, GPU released") == "worker exited, GPU released"
    for internal_msg in ("binding_generation_mismatch", "idle_job: snapshot unavailable"):
        cleaned = views_health._humanize_idle_detail(internal_msg)
        assert "binding" not in cleaned.lower()
        assert "snapshot" not in cleaned.lower()


def test_ps_watch_all_refreshes_cutoff_per_tick(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from qqtools.plugins.qexp.app.cli import handlers_everyday as _h

    paths = _setup_healthy_runtime(tmp_path)
    _init_project(tmp_path, paths, name="proj-a", enabled=True)
    _init_project(tmp_path, paths, name="proj-b", enabled=True)
    cutoffs: list[str | None] = []

    class _FakeWatchLoop:
        def __init__(self, sample_fn: Any, **_kw: Any) -> None:
            self._sample_fn = sample_fn

        def run(self) -> int:
            self._sample_fn()
            self._sample_fn()
            return 0

    ticks = iter(["2026-12-23T10:00:00Z", "2026-12-23T10:05:00Z"])
    monkeypatch.setattr(_h, "WatchLoop", _FakeWatchLoop)
    monkeypatch.setattr(_h, "_recent_failed_cutoff", lambda: next(ticks))

    def _fake_ps(_facade: Any, *, recent_failed_since: str | None = None, **_kw: Any) -> PsSummaryView:
        cutoffs.append(recent_failed_since)
        return PsSummaryView(
            phase_counts={},
            paused_queued_count=0,
            total_tasks=0,
            coverage=CoverageEnvelope(CoverageState.VERIFIED, ProofVerdict.VERIFIED),
        )

    monkeypatch.setattr(_h, "build_ps_summary", _fake_ps)
    ctx = CliRuntimeContext(
        runtime_root=paths.root,
        expected_machine=None,
        project_arg=None,
        output_format="human",
        details=False,
        quiet=False,
        yes=False,
        no_input=True,
        color=False,
        unicode=True,
        terminal_width=120,
        is_tty=False,
        stdin=io.StringIO(""),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        cwd=tmp_path,
        env={"QEXP_MACHINE_RUNTIME_ROOT": str(paths.root)},
    )
    rc = _h._porcelain_ps(SimpleNamespace(all=True, group=None, watch=True, interval="1s", limit=16, cursor=None), ctx)
    assert rc == 0
    assert cutoffs == [
        "2026-12-23T10:00:00Z",
        "2026-12-23T10:00:00Z",
        "2026-12-23T10:05:00Z",
        "2026-12-23T10:05:00Z",
    ]


def test_porcelain_up_single_execute_up_with_allow_supersede(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from qqtools.plugins.qexp.app.cli import handlers_everyday as _h

    paths = _setup_healthy_runtime(tmp_path)
    proj_dir = tmp_path / "proj-up"
    proj_dir.mkdir()
    calls: list[dict[str, Any]] = []
    fake_plan = SimpleNamespace(
        init_project=False,
        register_project=True,
        steps=("register_project",),
        project=SimpleNamespace(project_id=None, project_root=proj_dir, shared_root=proj_dir / ".qexp"),
    )
    monkeypatch.setattr(_h, "plan_up", lambda *_a, **_kw: fake_plan)
    monkeypatch.setattr(_h, "ask_yes_no", lambda *_a, **_kw: calls.append({"confirm": True}) or True)

    def _fake_exec(*_a: Any, allow_supersede: bool = False, **_kw: Any) -> Any:
        calls.append({"execute_up": True, "allow_supersede": allow_supersede})
        return SimpleNamespace(outcome="ready", warnings=())

    monkeypatch.setattr(_h, "execute_up", _fake_exec)
    ctx = CliRuntimeContext(
        runtime_root=paths.root,
        expected_machine=None,
        project_arg=None,
        output_format="json",
        details=False,
        quiet=False,
        yes=False,
        no_input=False,
        color=False,
        unicode=True,
        terminal_width=120,
        is_tty=True,
        stdin=io.StringIO(""),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        cwd=tmp_path,
        env={"QEXP_MACHINE_RUNTIME_ROOT": str(paths.root)},
    )
    out = _h._porcelain_up(SimpleNamespace(adopt_existing=True, path=str(proj_dir), up_machine=None, init=False), ctx)
    assert out.exit_code == 0
    assert calls == [{"confirm": True}, {"execute_up": True, "allow_supersede": True}]
