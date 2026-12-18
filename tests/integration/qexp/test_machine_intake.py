"""End-to-end local readiness contracts, independent of shared Project access."""

from __future__ import annotations

import json
import os
import shlex
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import (
    initialize_machine,
    initialize_project,
    register_projects,
    set_project_enablement,
)
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runtime = MachineRuntime(tmp_path / "machine root")
    initialize_machine(runtime, "g1", agent_mode="daemon")
    return runtime


def run(runtime, capsys, *args, code=0):
    actual = main(["--machine-runtime-root", str(runtime.root), *args])
    text = capsys.readouterr()
    assert actual == code, text
    return text.out


def test_empty_machine_and_stale_context(runtime, monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("QEXP_SHARED_ROOT", str(tmp_path / "no-longer-mounted"))
    assert "qexp up" in run(runtime, capsys, "status")
    report = json.loads(run(runtime, capsys, "status", "--check", "--json", code=1))
    assert report["intake"] == "inactive" and report["check"]["passed"] is False
    assert json.loads(run(runtime, capsys, "doctor", "--json"))["kind"] == "machine_doctor"
    fresh = MachineRuntime(tmp_path / "new")
    assert "agent init" in run(fresh, capsys, "status")
    assert not fresh.root.exists()


@pytest.mark.parametrize("fault", ["v1", "inventory", "registry", "duplicate"])
def test_roster_failure_replay(runtime, capsys, tmp_path, fault):
    project = tmp_path / "a project"
    initialize_project(project)
    register_projects(runtime, [project])
    path = runtime.paths["registry" if fault == "registry" else "inventory"]
    value = read_json(path)
    if fault == "v1":
        value["inventory"]["version"] = 1
        atomic_replace(path, value)
    elif fault == "duplicate":
        value["inventory"]["entries"] *= 2
        atomic_replace(path, value)
    else:
        path.write_text("{secret")
    before = path.read_bytes()
    status = json.loads(run(runtime, capsys, "status", "--json", "--expect-machine", "g1"))
    assert status["requires_action"] and not status["roster_known"]
    assert status["issues"][0]["code"] == {"v1": "unsupported_version", "duplicate": "duplicate_identity"}.get(
        fault, "invalid_json"
    )
    assert "secret" not in json.dumps(status)
    assert "FAILED" in run(runtime, capsys, "status", "--check", code=1)
    _, *command = shlex.split(status["next_action"])
    assert "--expect-machine" in command and str(runtime.root) in command
    assert main(command) == 1
    out = capsys.readouterr().out
    assert str(path) in out and "ls -ld" not in out
    if fault == "v1":
        for args in [("status",), ("agent", "status"), ("project", "status", "-p", str(project))]:
            out = run(runtime, capsys, *args)
            assert "v1" in out and "v2" in out and "ls -ld" not in out
    assert path.read_bytes() == before


def test_status_never_probes_project_paths(runtime, tmp_path, monkeypatch, capsys):
    project = tmp_path / "physical project"
    initialize_project(project)
    register_projects(runtime, [project])
    alias = tmp_path / "symlink"
    alias.symlink_to(project, target_is_directory=True)
    (project / "src").mkdir()
    monkeypatch.chdir(alias / "src")
    monkeypatch.setenv("PWD", str(alias / "src"))

    def guard(fn):
        def wrapped(path, *args, **kwargs):
            if isinstance(path, (str, Path)):
                absolute = Path(os.path.abspath(path))
                assert not any(absolute.is_relative_to(p) for p in (project, alias)), (fn, path)
            return fn(path, *args, **kwargs)

        return wrapped

    with monkeypatch.context() as io_guard:
        for fn in ("stat", "lstat", "open", "listdir", "scandir", "readlink"):
            io_guard.setattr(os, fn, guard(getattr(os, fn)))
        io_guard.setattr(Path, "open", guard(Path.open))
        for selector in (None, ".", "./", "..", "./sub", str(project)):
            args = ["-p", selector] if selector else []
            report = json.loads(run(runtime, capsys, "status", "--json", "--check", *args, code=1))
            assert report["project"]["path"] == str(project)
            assert report["scope"] == ("project" if selector else "machine")
        text = run(runtime, capsys, "status", "--details")
        assert "agent start" in text and "physical project" in text
        assert main(["status", "--machine-runtime-root", str(runtime.root), "-p", str(alias)]) == 2
        assert "locally registered" in capsys.readouterr().err


def test_missing_directory_offers_disable_not_removal(runtime, tmp_path, capsys):
    root = tmp_path / "retired project"
    initialize_project(root)
    register_projects(runtime, [root])
    root.rename(tmp_path / "offline")
    result = json.loads(run(runtime, capsys, "doctor", "-p", str(root), "--json", code=1))
    assert result["kind"] == "project_doctor" and result["enabled"] is True
    action = next(i["command"] for i in result["findings"] if i["code"] == "optional_disable")
    assert shlex.split(action)[-3:] == ["project", "disable", str(root)]
    assert main(shlex.split(action)[1:]) == 0
    capsys.readouterr()
    text = run(runtime, capsys, "status")
    assert "No enabled projects" in text and "qexp up" not in text
    assert "Action required" not in text


def test_live_agent_and_broken_sibling(runtime, tmp_path, capsys, monkeypatch, checkout_subprocess_env):
    from qqtools.plugins.qexp.agent.lifecycle import start_machine_agent, stop_machine_agent
    from tests.helpers.qexp.lifecycle import wait_until

    monkeypatch.setenv("PYTHONPATH", checkout_subprocess_env["PYTHONPATH"])
    monkeypatch.setenv("QEXP_VISIBLE_GPUS", "0")
    a, b = tmp_path / "project A", tmp_path / "project B"
    for directory in (a, b):
        initialize_project(directory)
    register_projects(runtime, [a, b])
    monkeypatch.chdir(a)
    process = start_machine_agent(runtime, available_gpus=[0], loop_interval=0.1)
    try:

        def healthy():
            report = json.loads(run(runtime, capsys, "status", "--json"))
            return report["intake"] == "ready" and not report["requires_action"]

        wait_until("both Projects ready", healthy, timeout=30)
        report = json.loads(run(runtime, capsys, "status", "--check", "--json"))
        assert report["check"]["passed"] and report["project"]["path"] == str(a)
        assert report["scope"] == "machine"
        with monkeypatch.context() as patch:
            from qqtools.plugins.qexp.agent import intake

            read_recovery = intake.read_scheduler_recovery

            def blocked(*args, **kwargs):
                return {**read_recovery(*args, **kwargs), "state": "blocked"}

            patch.setattr(intake, "read_scheduler_recovery", blocked)
            report = json.loads(run(runtime, capsys, "status", "--check", "--json", code=1))
            assert report["intake"] == "ready" and report["requires_action"]
            assert not report["check"]["passed"] and "action required" in report["check"]["reason"]
            doc = json.loads(run(runtime, capsys, "doctor", "--json", code=1))
            assert doc["kind"] == "project_doctor"
            assert doc["next_action"] and "agent diagnostics repair --dry-run" in doc["next_action"]
        with monkeypatch.context() as patch:
            from qqtools.plugins.qexp.agent import scheduler_diagnostics

            orig_summary_and_faults = scheduler_diagnostics.SchedulerDiagnosticStore.summary_and_intake_faults

            def pending_summary(self):
                summary, faults = orig_summary_and_faults(self)
                return {**summary, "reason": "recovery_pending"}, faults

            patch.setattr(scheduler_diagnostics.SchedulerDiagnosticStore, "summary_and_intake_faults", pending_summary)
            report = json.loads(run(runtime, capsys, "status", "--check", "--json", code=1))
            assert report["intake"] == "unknown" and not report["requires_action"]
            assert report["recovery"] == "waiting" and not report["issues"]
            assert report["next_action"] is None
            text = run(runtime, capsys, "status")
            assert "Action required" not in text and "Waiting for fresh scheduling observations" in text
        binding = runtime.resolve_project_binding(b / ".qexp")
        receipt = runtime.project_paths(binding.project_id)["root"] / "snapshot-observation.json"
        original = read_json(receipt)
        with monkeypatch.context() as patch:
            from qqtools.plugins.qexp.agent import intake_evidence

            read = intake_evidence.read_json_limited

            def stale(path, **kwargs):
                if path == receipt:
                    return {
                        "snapshot_observation": {
                            **original["snapshot_observation"],
                            "snapshot_at": "2020-01-01T00:00:00Z",
                        }
                    }
                return read(path, **kwargs)

            patch.setattr(intake_evidence, "read_json_limited", stale)
            text = run(runtime, capsys, "status")
            assert "1 of 2 projects ready" in text and "project A · Ready to accept tasks" in text
            assert "Machine check: FAILED" in run(runtime, capsys, "status", "--check", code=1)
            assert "Project check: PASSED" in run(runtime, capsys, "status", "--check", "-p", ".")
    finally:
        stop_machine_agent(runtime)
        process.wait(timeout=10)


def test_status_path_selection_and_machine_guard(runtime, capsys):
    from qqtools.plugins.qexp.agent.intake import match_project

    root = {"path": "/work/p"}
    nested = {"path": "/work/p/sub"}
    projects = [root, nested]
    assert match_project(projects, "sub", Path("/work/p")) is nested
    assert match_project(projects, None, Path("/work/p-backup")) is None
    assert match_project(projects + [nested], None, Path("/work/p/sub")) is None
    assert match_project(projects, ".", None) is None
    assert match_project(projects, "/work/p/sub", None) is nested
    for cmd in ("status", "doctor"):
        assert main([cmd, "--machine-runtime-root", str(runtime.root), "--expect-machine", "wrong"]) == 2
        assert "--expect-machine" in capsys.readouterr().err


def test_disabled_project_with_machine_issue_uses_next_label(runtime, tmp_path, monkeypatch, capsys):
    project = tmp_path / "paused"
    initialize_project(project)
    register_projects(runtime, [project])
    set_project_enablement(runtime, project, enabled=False)
    runtime.paths["registration_transaction"].write_text("{}")
    monkeypatch.chdir(project)
    text = run(runtime, capsys, "status")
    assert "To accept tasks for this project:" not in text
    assert "Next:" in text and "doctor" in text


def test_malformed_registry_blocked_and_unavailable_cwd_guidance(runtime, tmp_path, monkeypatch, capsys):
    project = tmp_path / "proj"
    initialize_project(project)
    register_projects(runtime, [project])
    with monkeypatch.context() as patch:
        patch.setattr(os, "getcwd", lambda: (_ for _ in ()).throw(FileNotFoundError("gone")))
        assert main(["status", "--machine-runtime-root", str(runtime.root), "-p", "."]) == 2
        err = capsys.readouterr().err
        assert "absolute registered Project path" in err and "doctor -p ." not in err
    registry_path = runtime.paths["registry"]
    raw = read_json(registry_path)
    raw["registry"]["bindings"] = "bad"
    atomic_replace(registry_path, raw)
    report = json.loads(run(runtime, capsys, "status", "--json"))
    assert report["intake"] == "blocked" and report["issues"][0]["code"] == "malformed_record"


def test_capability_paths_isolation_and_cli_precedence(runtime, tmp_path, monkeypatch, capsys):
    import socket
    from datetime import datetime, timezone

    from qqtools.plugins.qexp.agent import capabilities as cap_mod
    from qqtools.plugins.qexp.agent import intake as intake_mod
    from qqtools.plugins.qexp.agent.config import load_agent_config
    from qqtools.plugins.qexp.agent.control_plane_health import HEALTH_FILENAME, HEALTH_SCHEMA_VERSION
    from qqtools.plugins.qexp.agent.diagnostic_recovery import _pid_start_time_ticks
    from qqtools.plugins.qexp.agent.idle_job_config import set_idle_job_config
    from qqtools.plugins.qexp.agent.idle_job_process import current_boot_id
    from qqtools.plugins.qexp.agent.inventory import load_inventory
    from qqtools.plugins.qexp.agent.scheduler_diagnostics import SchedulerDiagnosticStore
    from qqtools.plugins.qexp.runtime.resources.idle_job import idle_job_guard, write_idle_job_ownership

    # 1. Early-return path 1: uninitialized runtime (disabled, no files created) + lingering ownership.json
    fresh = MachineRuntime(tmp_path / "uninit-cap")
    fresh_rep = intake_mod.assess_machine(fresh)
    assert fresh_rep["capabilities"]["idle_job"]["status"] == "disabled"
    assert not fresh.root.exists()

    orphan_dir = tmp_path / "orphan-ident"
    initialize_machine(MachineRuntime(orphan_dir), "g-orphan", agent_mode="daemon")
    (orphan_dir / "identity.json").unlink()
    atomic_replace(orphan_dir / "idle-job" / "ownership.json", {"idle_job": {"bad": True}})
    orphan_rep = intake_mod.assess_machine(MachineRuntime(orphan_dir))
    assert orphan_rep["issues"][0]["code"] == "identity_unavailable"
    assert orphan_rep["capabilities"]["idle_job"]["status"] == "blocked"
    assert orphan_rep["capabilities"]["idle_job"]["detail"]["training_admission_impact"] == "may_block"

    # 2. Early-return path 2: roster failure still populates capabilities.idle_job
    proj = tmp_path / "proj"
    initialize_project(proj)
    register_projects(runtime, [proj])
    inv_bytes = runtime.paths["inventory"].read_bytes()
    runtime.paths["inventory"].write_text("{corrupt")
    roster_fail_rep = intake_mod.assess_machine(runtime)
    assert not roster_fail_rep["roster_known"]
    assert roster_fail_rep["capabilities"]["idle_job"]["status"] == "disabled"
    runtime.paths["inventory"].write_bytes(inv_bytes)

    # 3. Early-return path 3: observation_failed still populates capabilities.idle_job
    with monkeypatch.context() as patch:
        patch.setattr(intake_mod, "_projects", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
        obs_fail_rep = intake_mod.assess_machine(runtime)
        assert obs_fail_rep["issues"][0]["code"] == "observation_failed"
        assert obs_fail_rep["capabilities"]["idle_job"]["status"] == "disabled"

    # 4. Seed a ready running agent and test disabled / healthy / blocked CLI isolation & precedence
    now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    runtime_id = runtime.observe_instance_id()
    inv_rev, _ = load_inventory(runtime)
    _, bindings = runtime.load_registry()
    pid = os.getpid()
    ticks = _pid_start_time_ticks(pid)
    cfg_rev = load_agent_config(runtime).revision
    runtime.paths["agent"].mkdir(parents=True, exist_ok=True)
    runtime.paths["pid"].write_text(f"{pid}\n", encoding="utf-8")
    atomic_replace(
        runtime.paths["agent"] / "status.json",
        {
            "machine_agent": {
                "state": "active",
                "pid": pid,
                "instance_id": "inst-1",
                "pid_start_time_ticks": ticks,
                "runtime_id": runtime_id,
                "inventory_revision": inv_rev,
                "observed_agent_mode": "daemon",
                "policy_revision_requested": cfg_rev,
                "policy_revision_acknowledged": cfg_rev,
                "reconciled_project_ids": [b.project_id for b in bindings],
                "ready": True,
                "heartbeat_at": now_iso,
            }
        },
    )
    lane = {
        "state": "healthy",
        "thread_alive": True,
        "last_cycle_started_at": now_iso,
        "last_cycle_completed_at": now_iso,
        "last_success_at": now_iso,
        "last_failure_at": None,
        "consecutive_failures": 0,
        "last_failure": None,
        "cycle_sequence": 1,
        "cycle_duration_seconds": 0.01,
        "missed_deadlines": 0,
        "effective_stale_after_seconds": 60,
        "diagnostic_coverage_loss_count": 0,
        "diagnostic_coverage_degraded": False,
        "last_liveness_failure": None,
    }
    atomic_replace(
        runtime.root / HEALTH_FILENAME,
        {
            "schema_version": HEALTH_SCHEMA_VERSION,
            "instance_id": "inst-1",
            "persisted_at": now_iso,
            "state": "healthy",
            "heartbeat": lane,
            "authority": {**lane, "thread_alive": None},
            "project_snapshot_publications": {"total": 0, "omitted_count": 0, "items": []},
        },
    )
    atomic_replace(
        runtime.paths["gpu_policy_observation"],
        {
            "gpu_policy_observation": {
                "instance_id": "inst-1",
                "pid": pid,
                "revision": 1,
                "fingerprint": "fp-1",
                "discovery": {"gpu_ids": [0], "status": "available", "reason": None},
                "view": {"visible_gpu_ids": [0], "reserved_gpu_ids": [], "draining_gpu_ids": []},
                "observed_at": now_iso,
            }
        },
    )
    atomic_replace(
        runtime.project_paths(bindings[0].project_id)["root"] / "snapshot-observation.json",
        {
            "snapshot_observation": {
                "runtime_id": runtime_id,
                "agent_instance_id": "inst-1",
                "project_id": bindings[0].project_id,
                "registration_generation": bindings[0].registration_generation,
                "snapshot_at": now_iso,
                "heartbeat_interval_seconds": 5.0,
            }
        },
    )
    SchedulerDiagnosticStore(runtime).record_decision(
        identity={
            "producer": "primary_probe",
            "scope_type": "machine",
            "runtime_id": runtime_id,
            "reason_code": "healthy",
        },
        outcome="allowed",
    )

    # Disabled: quiet in compact human output, visible in --details & --json
    disabled_out = run(runtime, capsys, "status")
    assert "Idle job" not in disabled_out
    assert "Idle job: disabled" in run(runtime, capsys, "status", "--details")

    # Healthy: compact line in machine scope, omitted in compact project scope
    set_idle_job_config(runtime, enabled=True, command="python -c pass")
    atomic_replace(
        runtime.root / "idle-job" / "status.json",
        {
            "idle_job_status": {
                "version": 1,
                "state": "running",
                "reason": "running",
                "configured_gpu_ids": [-1],
                "resolved_gpu_ids": [0],
                "process": None,
                "started_at": now_iso,
                "last_exit_reason": None,
                "next_retry_at": None,
                "log_path": None,
                "config_revision": 1,
                "supervision_active": True,
                "runtime_id": runtime_id,
                "failure_count": 0,
            }
        },
    )
    with idle_job_guard(runtime.root):
        write_idle_job_ownership(
            runtime.root,
            {
                "version": 2,
                "runtime_id": runtime_id,
                "boot_id": current_boot_id(),
                "instance_id": "a" * 32,
                "phase": "running",
                "config_revision": 1,
                "gpu_ids": [0],
                "parent_pid": pid,
                "parent_start_ticks": ticks,
                "created_at": now_iso,
            },
        )
    healthy_out = run(runtime, capsys, "status")
    assert "Idle job · Healthy (running)" in healthy_out
    assert "Idle job" not in run(runtime, capsys, "status", "-p", str(proj))

    # Blocked (foreign_ownership) while intake is ready: --check still passes (exit 0),
    # intake/issues/requires_action stay isolated, admission impact + Next: are surfaced.
    with idle_job_guard(runtime.root):
        write_idle_job_ownership(
            runtime.root,
            {
                "version": 2,
                "runtime_id": "foreign-runtime",
                "boot_id": current_boot_id(),
                "instance_id": "b" * 32,
                "phase": "running",
                "config_revision": 1,
                "gpu_ids": [0],
                "parent_pid": pid,
                "parent_start_ticks": ticks,
                "created_at": now_iso,
            },
        )
    chk_json = json.loads(run(runtime, capsys, "status", "--check", "--json", code=0))
    assert chk_json["intake"] == "ready"
    assert chk_json["requires_action"] is False
    assert chk_json["issues"] == []
    assert chk_json["check"]["passed"] is True
    assert chk_json["capabilities"]["idle_job"]["status"] == "blocked"
    assert chk_json["capabilities"]["idle_job"]["detail"]["training_admission_impact"] == "may_block"

    blocked_human = run(runtime, capsys, "status")
    assert "Idle job · Blocked" in blocked_human
    assert "training admission may be blocked" in blocked_human
    assert "Next:" in blocked_human and "agent status --details" in blocked_human
    proj_blocked_human = run(runtime, capsys, "status", "-p", str(proj))
    assert "training admission may be blocked" in proj_blocked_human
    assert json.loads(run(runtime, capsys, "status", "--check", "-p", str(proj), "--json", code=0))["check"]["passed"]
    with monkeypatch.context() as cwd_patch:
        cwd_patch.chdir(proj)
        cwd_out = run(runtime, capsys, "status")
        assert "Idle job · Blocked" in cwd_out
        assert json.loads(run(runtime, capsys, "status", "--check", "--json", code=0))["check"]["passed"]

    # next_action precedence: intake issue takes priority over capability next_action,
    # and starting/failed --check never promote an unrelated idle_job Next: command.
    runtime.paths["registration_transaction"].write_text("{}")
    with_issue = json.loads(run(runtime, capsys, "status", "--json"))
    assert "doctor" in with_issue["next_action"]
    assert "agent status --details" in with_issue["capabilities"]["idle_job"]["next_action"]
    runtime.paths["registration_transaction"].unlink()

    from qqtools.plugins.qexp.cli import intake as cli_intake

    starting_report = {
        "intake": "starting",
        "requires_action": False,
        "scope": "machine",
        "check": None,
        "capabilities": {
            "idle_job": {"status": "degraded", "next_action": "qexp agent status --details", "detail": {}}
        },
    }
    assert cli_intake.promote_capability_next_action(starting_report, None) is None
    assert (
        cli_intake.promote_capability_next_action(
            {**starting_report, "intake": "ready", "check": {"passed": False}}, None
        )
        is None
    )

    # Injected capability-reader failure never changes intake, recovery, issues, requires_action, or exit codes
    baseline_status = json.loads(run(runtime, capsys, "status", "--check", "--json", code=0))
    baseline_md = json.loads(run(runtime, capsys, "doctor", "--json", code=0))
    baseline_pd = json.loads(run(runtime, capsys, "doctor", "-p", str(proj), "--json", code=0))
    with monkeypatch.context() as patch:
        patch.setattr(
            cap_mod, "classify_idle_job_capability", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("x"))
        )
        inj_status = json.loads(run(runtime, capsys, "status", "--check", "--json", code=0))
        assert inj_status["intake"] == baseline_status["intake"]
        assert inj_status["recovery"] == baseline_status["recovery"]
        assert inj_status["issues"] == baseline_status["issues"]
        assert inj_status["requires_action"] == baseline_status["requires_action"]
        assert inj_status["check"] == baseline_status["check"]
        inj_md = json.loads(run(runtime, capsys, "doctor", "--json", code=0))
        assert inj_md["status"] == baseline_md["status"] and inj_md["issues"] == baseline_md["issues"]
        inj_pd = json.loads(run(runtime, capsys, "doctor", "-p", str(proj), "--json", code=0))
        assert inj_pd["status"] == baseline_pd["status"] and inj_pd["findings"] == baseline_pd["findings"]

    # Explicit isolation: record prohibited calls outside exception boundaries
    prohibited_calls: list[tuple[str, object]] = []
    orig_open = os.open
    orig_path_open = Path.open
    orig_read_text = Path.read_text
    orig_mkdir = Path.mkdir

    def no_write_open(path, flags, *args, **kwargs):
        if (flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)) != 0:
            prohibited_calls.append(("os.open_write", path))
        if Path(os.path.abspath(path)).is_relative_to(proj):
            prohibited_calls.append(("os.open_project", path))
        return orig_open(path, flags, *args, **kwargs)

    def guarded_path_open(self, mode="r", *args, **kwargs):
        if any(flag in mode for flag in ("w", "a", "x", "+")):
            prohibited_calls.append(("Path.open_write", self))
        if Path(os.path.abspath(self)).is_relative_to(proj):
            prohibited_calls.append(("Path.open_project", self))
        return orig_path_open(self, mode, *args, **kwargs)

    def guarded_read_text(self, *args, **kwargs):
        if Path(os.path.abspath(self)).is_relative_to(proj):
            prohibited_calls.append(("Path.read_text_project", self))
        return orig_read_text(self, *args, **kwargs)

    def guarded_mkdir(self, *args, **kwargs):
        prohibited_calls.append(("Path.mkdir", self))
        return orig_mkdir(self, *args, **kwargs)

    def record_forbidden(label):
        def _blocked(*args, **kwargs):
            prohibited_calls.append((label, args[:2]))
            raise AssertionError(f"forbidden {label}")

        return _blocked

    with monkeypatch.context() as iso:
        from qqtools.plugins.qexp import gpu_policy
        from qqtools.plugins.qexp.runtime import locks
        from qqtools.plugins.qexp.runtime.resources import idle_job as idle_res

        iso.setattr(os, "open", no_write_open)
        iso.setattr(Path, "open", guarded_path_open)
        iso.setattr(Path, "read_text", guarded_read_text)
        iso.setattr(Path, "mkdir", guarded_mkdir)
        iso.setattr(locks, "exclusive", record_forbidden("locks.exclusive"))
        iso.setattr(locks, "shared", record_forbidden("locks.shared"))
        iso.setattr(idle_res, "idle_job_guard", record_forbidden("idle_job_guard"))
        iso.setattr(gpu_policy, "show_gpu_policy", record_forbidden("show_gpu_policy"))
        iso.setattr(gpu_policy, "discover_gpu_inventory", record_forbidden("discover_gpu_inventory"))
        iso.setattr(socket, "socket", record_forbidden("socket.socket"))
        run(runtime, capsys, "status", "--json", code=0)
        run(runtime, capsys, "doctor", "--json", code=0)
    assert prohibited_calls == []
