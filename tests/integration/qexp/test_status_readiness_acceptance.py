"""End-to-end regression suite for qexp status and doctor readiness contracts."""

from __future__ import annotations

import json
import os
import shlex
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent.config import load_agent_config
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.control_plane_health import HEALTH_FILENAME, HEALTH_SCHEMA_VERSION
from qqtools.plugins.qexp.agent.diagnostic_recovery import _pid_start_time_ticks
from qqtools.plugins.qexp.agent.inventory import load_inventory
from qqtools.plugins.qexp.agent.readiness import DEFAULT_START_TIMEOUT_SECONDS
from qqtools.plugins.qexp.agent.scheduler_diagnostics import SchedulerDiagnosticStore
from qqtools.plugins.qexp.agent.setup import (
    initialize_machine,
    initialize_project,
    register_projects,
    set_project_enablement,
)
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.cli.parser import build_parser
from qqtools.plugins.qexp.runtime.records import utc_now
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rt = MachineRuntime(tmp_path / "machine root")
    initialize_machine(rt, "g1", agent_mode="daemon")
    return rt


def _run(runtime: MachineRuntime, capsys, *args: str, code: int = 0) -> str:
    actual = main(["--machine-runtime-root", str(runtime.root), *args])
    captured = capsys.readouterr()
    assert actual == code, captured
    return captured.out


def _seed_running_agent(
    runtime: MachineRuntime,
    *,
    projects: list[Path],
    ready: bool = True,
    instance_id: str = "inst-1",
    snapshot_at: str | None = None,
    heartbeat_at: str | None = None,
    pid_age_seconds: float | None = None,
    gpu_discovery_status: str = "available",
    gpu_discovery_reason: str | None = None,
    visible_gpu_ids: list[int] | None = None,
    reserved_gpu_ids: list[int] | None = None,
) -> tuple[str, str]:
    """Write consistent local agent/heartbeat/snapshot/GPU evidence for deterministic tests."""
    now = datetime.now(timezone.utc)
    iso_now = now.isoformat().replace("+00:00", "Z")
    beat = heartbeat_at or iso_now
    snap = snapshot_at or iso_now
    runtime_id = runtime.observe_instance_id()
    inv_rev, _ = load_inventory(runtime)
    _, bindings = runtime.load_registry()
    pid = os.getpid()
    ticks = _pid_start_time_ticks(pid)
    runtime.paths["agent"].mkdir(parents=True, exist_ok=True)
    runtime.paths["pid"].write_text(f"{pid}\n", encoding="utf-8")
    if pid_age_seconds is not None:
        mtime = time.time() - pid_age_seconds
        os.utime(runtime.paths["pid"], (mtime, mtime))
    config_rev = load_agent_config(runtime).revision
    reconciled = [b.project_id for b in bindings if b.enabled]
    atomic_replace(
        runtime.paths["agent"] / "status.json",
        {
            "machine_agent": {
                "state": "active",
                "pid": pid,
                "instance_id": instance_id,
                "pid_start_time_ticks": ticks,
                "runtime_id": runtime_id,
                "inventory_revision": inv_rev,
                "observed_agent_mode": "daemon",
                "policy_revision_requested": config_rev,
                "policy_revision_acknowledged": config_rev,
                "reconciled_project_ids": reconciled,
                "ready": ready,
                "heartbeat_at": beat,
            }
        },
    )
    lane = {
        "state": "healthy",
        "thread_alive": True,
        "last_cycle_started_at": beat,
        "last_cycle_completed_at": beat,
        "last_success_at": beat,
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
            "instance_id": instance_id,
            "persisted_at": iso_now,
            "state": "healthy",
            "heartbeat": lane,
            "authority": {**lane, "thread_alive": None},
            "project_snapshot_publications": {"total": 0, "omitted_count": 0, "items": []},
        },
    )
    vis = [0, 1] if visible_gpu_ids is None else visible_gpu_ids
    res = [] if reserved_gpu_ids is None else reserved_gpu_ids
    atomic_replace(
        runtime.paths["gpu_policy_observation"],
        {
            "gpu_policy_observation": {
                "instance_id": instance_id,
                "pid": pid,
                "revision": 1,
                "fingerprint": "fp-1",
                "discovery": {
                    "gpu_ids": vis if gpu_discovery_status == "available" else None,
                    "status": gpu_discovery_status,
                    "reason": gpu_discovery_reason,
                },
                "view": {
                    "visible_gpu_ids": vis,
                    "reserved_gpu_ids": res,
                    "unreserved_gpu_ids": [g for g in vis if g not in res],
                    "warnings": [],
                },
                "observed_at": iso_now,
            }
        },
    )
    for b in bindings:
        if not b.enabled:
            continue
        pdir = runtime.project_paths(b.project_id)["root"]
        pdir.mkdir(parents=True, exist_ok=True)
        atomic_replace(
            pdir / "snapshot-observation.json",
            {
                "snapshot_observation": {
                    "runtime_id": runtime_id,
                    "agent_instance_id": instance_id,
                    "project_id": b.project_id,
                    "registration_generation": b.registration_generation,
                    "snapshot_at": snap,
                    "heartbeat_interval_seconds": 20,
                }
            },
        )
    store = SchedulerDiagnosticStore(runtime)
    store.record_decision(
        identity={
            "producer": "primary_probe",
            "scope_type": "machine",
            "runtime_id": runtime_id,
            "reason_code": "healthy",
        },
        outcome="allowed",
    )
    return runtime_id, instance_id


def test_stale_saved_selection_and_env_ignored_and_uninitialized_leaves_no_files(
    runtime, monkeypatch, capsys, tmp_path
):
    stale_saved = tmp_path / "stale-saved-project"
    stale_env = tmp_path / "stale-env-project"
    context_file = tmp_path / "qexp-context.json"
    context_file.write_text(json.dumps({"shared_root": str(stale_saved / ".qexp")}), encoding="utf-8")
    monkeypatch.setenv("QEXP_CONTEXT_FILE", str(context_file))
    monkeypatch.setenv("QEXP_SHARED_ROOT", str(stale_env / ".qexp"))

    def guard(fn):
        def wrapped(path, *args, **kwargs):
            if isinstance(path, (str, Path)):
                abs_p = Path(os.path.abspath(path))
                assert not any(abs_p.is_relative_to(p) for p in (stale_saved, stale_env)), (fn, path)
            return fn(path, *args, **kwargs)

        return wrapped

    with monkeypatch.context() as io_guard:
        for fn in ("stat", "lstat", "open", "listdir", "scandir"):
            io_guard.setattr(os, fn, guard(getattr(os, fn)))
        assert "No projects registered" in _run(runtime, capsys, "status")
        chk = json.loads(_run(runtime, capsys, "status", "--check", "--json", code=1))
        assert chk["scope"] == "machine" and chk["intake"] == "inactive"
        doc = json.loads(_run(runtime, capsys, "doctor", "--json"))
        assert doc["kind"] == "machine_doctor" and doc["scope"] == "machine"

    uninit = MachineRuntime(tmp_path / "brand-new-runtime")
    assert "agent init" in _run(uninit, capsys, "status")
    assert "agent init" in _run(uninit, capsys, "doctor", code=1)
    assert not uninit.root.exists()


def test_instrumented_zero_shared_io_all_status_modes(runtime, tmp_path, monkeypatch, capsys):
    project = tmp_path / "shared proj"
    initialize_project(project)
    register_projects(runtime, [project])
    (project / "sub" / "deep").mkdir(parents=True)
    alias = tmp_path / "proj-link"
    alias.symlink_to(project, target_is_directory=True)
    monkeypatch.chdir(alias / "sub")
    monkeypatch.setenv("PWD", str(alias / "sub"))

    def guard(fn):
        def wrapped(path, *args, **kwargs):
            if isinstance(path, (str, Path)):
                abs_p = Path(os.path.abspath(path))
                assert not any(abs_p.is_relative_to(p) for p in (project, alias)), (fn, path)
            return fn(path, *args, **kwargs)

        return wrapped

    with monkeypatch.context() as io_guard:
        for fn in ("stat", "lstat", "open", "listdir", "scandir", "readlink", "access"):
            io_guard.setattr(os, fn, guard(getattr(os, fn)))
        io_guard.setattr(Path, "open", guard(Path.open))
        for argv in (
            ("status",),
            ("status", "--details"),
            ("status", "--json"),
            ("status", "--check"),
            ("status", "--check", "--json"),
            ("status", "-p", "."),
            ("status", "-p", "./"),
            ("status", "-p", ".."),
            ("status", "-p", "./deep"),
            ("status", "-p", str(project), "--details", "--check", "--json"),
        ):
            expected_code = 1 if "--check" in argv else 0
            _run(runtime, capsys, *argv, code=expected_code)


def test_prefixes_nesting_symlinks_duplicate_names_and_ambiguous_context(runtime, tmp_path, monkeypatch, capsys):
    proj = tmp_path / "work" / "proj"
    nested = proj / "sub"
    sibling_prefix = tmp_path / "work" / "proj-backup"
    dup_a = tmp_path / "team-a" / "shared"
    dup_b = tmp_path / "team-b" / "shared"
    for p in (proj, nested, sibling_prefix, dup_a, dup_b):
        initialize_project(p)
    register_projects(runtime, [proj, nested, sibling_prefix, dup_a, dup_b])

    # Symlink into nested/deep -> physical cwd selects nested, `..` selects proj
    (nested / "deep").mkdir()
    link = tmp_path / "link-nested"
    link.symlink_to(nested, target_is_directory=True)
    monkeypatch.chdir(link / "deep")
    monkeypatch.setenv("PWD", str(link / "deep"))
    rep = json.loads(_run(runtime, capsys, "status", "--json"))
    assert rep["project"]["path"] == str(nested)
    rep_parent = json.loads(_run(runtime, capsys, "status", "-p", "../..", "--json"))
    assert rep_parent["project"]["path"] == str(proj)

    # Prefix sibling must not match proj
    monkeypatch.chdir(sibling_prefix)
    rep_sib = json.loads(_run(runtime, capsys, "status", "--json"))
    assert rep_sib["project"]["path"] == str(sibling_prefix)

    # Duplicate basenames rendered with full paths
    _seed_running_agent(runtime, projects=[proj, nested, sibling_prefix, dup_a, dup_b])
    monkeypatch.chdir(dup_a)
    human = _run(runtime, capsys, "status")
    assert str(dup_a) in human

    # Verify --check -p with ., ./, .., ./deep, and ./sub against physical-cwd matches
    monkeypatch.chdir(link / "deep")
    monkeypatch.setenv("PWD", str(link / "deep"))
    for sel, expected_path in (
        (".", str(nested)),
        ("./", str(nested)),
        ("..", str(nested)),
        ("../..", str(proj)),
    ):
        chk = json.loads(_run(runtime, capsys, "status", "--check", "-p", sel, "--json", code=0))
        assert chk["scope"] == "project" and chk["project"]["path"] == expected_path and chk["check"]["passed"] is True
    monkeypatch.chdir(proj)
    chk_sub = json.loads(_run(runtime, capsys, "status", "--check", "-p", "./sub", "--json", code=0))
    assert chk_sub["project"]["path"] == str(nested) and chk_sub["check"]["passed"] is True

    # Ambiguous optional context never blocks machine overview
    from qqtools.plugins.qexp.cli import intake as cli_intake

    orig_assess = cli_intake.assess_machine
    with monkeypatch.context() as patch:
        patch.setattr(
            cli_intake,
            "assess_machine",
            lambda rt: {**orig_assess(rt), "projects": [*orig_assess(rt)["projects"], *orig_assess(rt)["projects"]]},
        )
        monkeypatch.chdir(proj)
        amb = json.loads(_run(runtime, capsys, "status", "--json", code=0))
        assert amb["scope"] == "machine" and amb["project"] is None

    # Unmatched symlink alias -> explicit error suggesting registered path or doctor -p
    assert main(["status", "--machine-runtime-root", str(runtime.root), "-p", str(link)]) == 2
    err = capsys.readouterr().err
    assert "locally registered" in err and "doctor -p" in err

    # Unavailable cwd -> relative -p fails, absolute -p and bare overview succeed
    with monkeypatch.context() as patch:
        patch.setattr(os, "getcwd", lambda: (_ for _ in ()).throw(FileNotFoundError("unlinked")))
        assert main(["status", "--machine-runtime-root", str(runtime.root), "-p", "."]) == 2
        capsys.readouterr()
        assert json.loads(_run(runtime, capsys, "status", "-p", str(proj), "--json"))["scope"] == "project"
        assert json.loads(_run(runtime, capsys, "status", "--json"))["project"] is None


def test_explicit_bad_target_and_machine_guard_no_fallback_or_writes(runtime, tmp_path, capsys):
    inv_before = runtime.paths["inventory"].read_bytes()
    reg_before = runtime.paths["registry"].read_bytes()
    missing = str(tmp_path / "never-registered")
    for argv in (
        ["status", "-p", missing],
        ["status", "--expect-machine", "wrong"],
        ["doctor", "--expect-machine", "wrong"],
        ["doctor", "--fix", "--expect-machine", "wrong"],
    ):
        assert main(["--machine-runtime-root", str(runtime.root), *argv]) == 2
        capsys.readouterr()
    assert main(["--machine-runtime-root", str(runtime.root), "doctor", "--fix", "-p", missing]) == 1
    capsys.readouterr()
    assert runtime.paths["inventory"].read_bytes() == inv_before
    assert runtime.paths["registry"].read_bytes() == reg_before


def test_busy_gpus_startup_stale_and_ready_with_repair_exit_parity(runtime, tmp_path, monkeypatch, capsys):
    project = tmp_path / "proj"
    initialize_project(project)
    register_projects(runtime, [project])

    # 1. Busy GPUs (all visible GPUs reserved) -> READY, --check exits 0 (human & JSON)
    _seed_running_agent(runtime, projects=[project], visible_gpu_ids=[0, 1], reserved_gpu_ids=[0, 1])
    assert "PASSED" in _run(runtime, capsys, "status", "--check", code=0)
    j = json.loads(_run(runtime, capsys, "status", "--check", "--json", code=0))
    assert j["intake"] == "ready" and j["check"]["passed"] is True
    assert _run(runtime, capsys, "status", code=0)

    # 2. Startup window -> STARTING, normal exits 0, --check exits 1 (human & JSON)
    _seed_running_agent(runtime, projects=[project], ready=False, pid_age_seconds=1.0)
    # Remove snapshot so project is not already verified
    binding = runtime.load_registry()[1][0]
    (runtime.project_paths(binding.project_id)["root"] / "snapshot-observation.json").unlink()
    assert "Starting up" in _run(runtime, capsys, "status", code=0)
    assert "FAILED" in _run(runtime, capsys, "status", "--check", code=1)
    j = json.loads(_run(runtime, capsys, "status", "--check", "--json", code=1))
    assert j["intake"] == "starting" and j["recovery"] == "waiting" and j["check"]["passed"] is False

    # 3. Expired startup window -> UNKNOWN (never waits indefinitely)
    _seed_running_agent(runtime, projects=[project], ready=False, pid_age_seconds=DEFAULT_START_TIMEOUT_SECONDS + 30.0)
    (runtime.project_paths(binding.project_id)["root"] / "snapshot-observation.json").unlink()
    j = json.loads(_run(runtime, capsys, "status", "--check", "--json", code=1))
    assert j["intake"] == "unknown" and j["recovery"] == "unknown"

    # 4. Stale heartbeat -> UNKNOWN (no false green)
    _seed_running_agent(runtime, projects=[project], heartbeat_at="2020-01-01T00:00:00Z")
    j = json.loads(_run(runtime, capsys, "status", "--check", "--json", code=1))
    assert j["intake"] == "unknown" and j["check"]["passed"] is False

    # 5. Ready with mandatory repair -> normal exits 0, --check exits 1 (human & JSON)
    _seed_running_agent(runtime, projects=[project])
    runtime.paths["registration_transaction"].write_text("{}")
    try:
        assert "Action required" in _run(runtime, capsys, "status", code=0)
        assert "FAILED" in _run(runtime, capsys, "status", "--check", code=1)
        j = json.loads(_run(runtime, capsys, "status", "--check", "--json", code=1))
        assert j["intake"] == "ready" and j["requires_action"] is True and j["check"]["passed"] is False
    finally:
        runtime.paths["registration_transaction"].unlink()


def test_version_permission_malformed_duplicate_and_independent_gpu_fault(runtime, tmp_path, monkeypatch, capsys):
    project = tmp_path / "proj"
    initialize_project(project)
    register_projects(runtime, [project])
    runtime_id, instance_id = _seed_running_agent(
        runtime,
        projects=[project],
        gpu_discovery_status="unavailable",
        gpu_discovery_reason="nvml_driver_error",
    )

    # Record a direct downstream symptom of inventory v1 decode failure
    store = SchedulerDiagnosticStore(runtime)
    store.observe_finding(
        identity={
            "producer": "enablement_reconciliation",
            "reason_code": "registry_enablement_unknown",
            "scope_type": "machine",
            "runtime_id": runtime_id,
            "target_id": instance_id,
        },
        severity="fault",
        source_revision={"registry_revision": 1},
        details={"outcome": "blocked"},
    )

    # Corrupt inventory to v1 -> v1 error + independent GPU fault, while reconciliation fault is collapsed
    inv_path = runtime.paths["inventory"]
    orig_inv = read_json(inv_path)
    raw_inv = json.loads(json.dumps(orig_inv))
    raw_inv["inventory"]["version"] = 1
    atomic_replace(inv_path, raw_inv)

    report = json.loads(_run(runtime, capsys, "status", "--json"))
    codes = [i["code"] for i in report["issues"]]
    assert "unsupported_version" in codes
    assert "gpu_unavailable" in codes
    assert "machine_fault" not in codes  # enablement_reconciliation/registry_enablement_unknown collapsed!
    human_v1 = _run(runtime, capsys, "status")
    assert "v1" in human_v1 and "v2" in human_v1 and "ls -ld" not in human_v1 and "Traceback" not in human_v1

    # Unsafe GPU discovery reason is sanitized (not leaked into message)
    gpu_obs_path = runtime.paths["gpu_policy_observation"]
    gpu_obs = read_json(gpu_obs_path)
    gpu_obs["gpu_policy_observation"]["discovery"]["reason"] = "raw Traceback: /secret/token"
    atomic_replace(gpu_obs_path, gpu_obs)
    sanitized = _run(runtime, capsys, "status")
    assert "GPU discovery failed." in sanitized and "secret" not in sanitized and "Traceback" not in sanitized

    # Malformed inventory record & duplicate identity -> distinct causes, no ls -ld or raw exceptions
    bad_inv = json.loads(json.dumps(orig_inv))
    bad_inv["inventory"]["entries"] = "corrupted"
    atomic_replace(inv_path, bad_inv)
    rep_mal = json.loads(_run(runtime, capsys, "status", "--json"))
    assert any(i["code"] == "malformed_record" for i in rep_mal["issues"])
    out_mal = _run(runtime, capsys, "status")
    assert "ls -ld" not in out_mal and "Traceback" not in out_mal

    dup_inv = json.loads(json.dumps(orig_inv))
    dup_inv["inventory"]["entries"] = dup_inv["inventory"]["entries"] * 2
    atomic_replace(inv_path, dup_inv)
    rep_dup = json.loads(_run(runtime, capsys, "status", "--json"))
    assert any(i["code"] == "duplicate_identity" for i in rep_dup["issues"])
    out_dup = _run(runtime, capsys, "status")
    assert "ls -ld" not in out_dup and "Traceback" not in out_dup

    # Permission error path (simulated via read_regular_json_limited raising PermissionError)
    from qqtools.plugins.qexp.agent import roster_issue

    with monkeypatch.context() as patch:
        orig_read = roster_issue.read_regular_json_limited

        def deny_inv(path, **kwargs):
            if path == inv_path:
                raise PermissionError("denied")
            return orig_read(path, **kwargs)

        patch.setattr(roster_issue, "read_regular_json_limited", deny_inv)
        issues = roster_issue.roster_issues(runtime)
        assert any(i["code"] == "permission_denied" and "ownership" in i["guidance"] for i in issues)


def test_inactive_rosters_and_disabled_current_project(runtime, tmp_path, monkeypatch, capsys):
    # Empty
    out_empty = _run(runtime, capsys, "status")
    assert "No projects registered" in out_empty and "qexp up" in out_empty

    # All disabled (2 projects)
    p1, p2 = tmp_path / "p1", tmp_path / "p2"
    for p in (p1, p2):
        initialize_project(p)
    register_projects(runtime, [p1, p2])
    set_project_enablement(runtime, p1, enabled=False)
    set_project_enablement(runtime, p2, enabled=False)

    # Outside project
    monkeypatch.chdir(tmp_path)
    out_all = _run(runtime, capsys, "status")
    assert "No enabled projects" in out_all and "2 projects disabled" in out_all
    assert "This machine is not accepting new tasks." in out_all
    assert "Action required" not in out_all and "qexp up" not in out_all

    # Inside disabled project WITHOUT independent fault -> optional enable action
    monkeypatch.chdir(p1)
    out_cur = _run(runtime, capsys, "status")
    assert "Disabled on this machine" in out_cur
    assert "To accept tasks for this project:" in out_cur
    assert f"project enable {p1}" in out_cur or f"project enable {shlex.quote(str(p1))}" in out_cur

    # Inside disabled project WITH independent fault -> surfaces fault, uses Next:
    runtime.paths["registration_transaction"].write_text("{}")
    try:
        out_fault = _run(runtime, capsys, "status")
        assert "Action required" in out_fault
        assert "To accept tasks for this project:" not in out_fault
        assert "Next:" in out_fault
    finally:
        runtime.paths["registration_transaction"].unlink()

    # Stopped agent + all disabled + disabled Project registration mismatch -> doctor -p <path>, NOT agent start
    reg_path = runtime.paths["registry"]
    orig_reg = read_json(reg_path)
    mismatched = json.loads(json.dumps(orig_reg))
    mismatched["registry"]["bindings"][0]["machine_name"] = "other-host"
    atomic_replace(reg_path, mismatched)
    try:
        monkeypatch.chdir(tmp_path)
        rep_mm = json.loads(_run(runtime, capsys, "status", "--json"))
        assert rep_mm["intake"] == "inactive" and rep_mm["requires_action"] is True
        assert rep_mm["next_action"] is not None
        assert "doctor -p" in rep_mm["next_action"] and "agent start" not in rep_mm["next_action"]
    finally:
        atomic_replace(reg_path, orig_reg)


def test_json_contracts_and_doctor_schemas(runtime, tmp_path, monkeypatch, capsys):
    proj = tmp_path / "proj"
    initialize_project(proj)
    register_projects(runtime, [proj])
    _seed_running_agent(runtime, projects=[proj])

    # status --json & status --check --json
    s = json.loads(_run(runtime, capsys, "status", "--json"))
    assert s["kind"] == "status" and s["scope"] == "machine" and s["check"] is None
    sc = json.loads(_run(runtime, capsys, "status", "--check", "--json"))
    assert sc["kind"] == "status" and sc["check"] == {"passed": True, "reason": "Ready to accept tasks"}
    sp = json.loads(_run(runtime, capsys, "status", "-p", str(proj), "--check", "--json"))
    assert sp["kind"] == "status" and sp["scope"] == "project" and sp["check"]["passed"] is True

    # doctor --json outside Project -> machine_doctor (no fake null project/check fields)
    monkeypatch.chdir(tmp_path)
    md = json.loads(_run(runtime, capsys, "doctor", "--json"))
    assert md["kind"] == "machine_doctor" and md["scope"] == "machine"
    assert "project" not in md and "check" not in md
    assert "schema_lock" not in md and "drain" not in md

    # doctor --json inside Project, -p PATH, and legacy doctor PATH -> project_doctor
    for cwd, argv in (
        (proj, ("doctor", "--json")),
        (tmp_path, ("doctor", "-p", str(proj), "--json")),
        (tmp_path, ("doctor", str(proj), "--json")),
    ):
        monkeypatch.chdir(cwd)
        pd = json.loads(_run(runtime, capsys, *argv))
        assert pd["kind"] == "project_doctor" and pd["scope"] == "project"
        assert pd["action"] == "doctor" and pd["project"] == str(proj)
        for key in ("findings", "affected_projects", "remediation", "maintenance", "repair", "status"):
            assert key in pd


def test_replay_generated_commands_from_multiple_directories(runtime, tmp_path, monkeypatch, capsys):
    from qqtools.plugins.qexp.agent import intake as intake_mod
    from qqtools.plugins.qexp.agent.scheduler_diagnostics import SchedulerDiagnosticStore
    from qqtools.plugins.qexp.cli import lifecycle_doctor
    from tests.fixtures.qexp_fault_worlds import expire_registration

    parser = build_parser()
    home = tmp_path / "home"
    other = tmp_path / "unrelated"
    home.mkdir()
    other.mkdir()
    p_space = tmp_path / "team a" / "my project"
    p_dup = tmp_path / "team b" / "my project"
    p_missing = tmp_path / "missing root"
    p_unreg = tmp_path / "unregistered project"
    p_expired = tmp_path / "expired project"
    for p in (p_space, p_dup, p_missing, p_unreg, p_expired):
        initialize_project(p)
    register_projects(runtime, [p_space, p_dup, p_missing, p_expired])
    set_project_enablement(runtime, p_dup, enabled=False)
    p_missing.rename(tmp_path / "moved-away")
    expire_registration(p_expired, "g1")

    commands: list[tuple[str, str | None]] = []
    # 1. Stopped agent -> agent start (status) & up (doctor agent_stopped)
    monkeypatch.chdir(home)
    s1 = json.loads(_run(runtime, capsys, "status", "--expect-machine", "g1", "--json"))
    commands.append((s1["next_action"], None))
    d_stopped = json.loads(
        _run(runtime, capsys, "doctor", "-p", str(p_space), "--expect-machine", "g1", "--json", code=1)
    )
    commands.append((next(f["command"] for f in d_stopped["findings"] if f["code"] == "agent_stopped"), str(p_space)))
    # 2. Unregistered & expired projects -> qexp up with --expect-machine preserved
    d_unreg = json.loads(
        _run(runtime, capsys, "doctor", "-p", str(p_unreg), "--expect-machine", "g1", "--json", code=1)
    )
    commands.append(
        (next(f["command"] for f in d_unreg["findings"] if f["code"] == "project_not_registered"), str(p_unreg))
    )
    d_exp = json.loads(
        _run(runtime, capsys, "doctor", "-p", str(p_expired), "--expect-machine", "g1", "--json", code=1)
    )
    commands.append(
        (next(f["command"] for f in d_exp["findings"] if f["code"] == "registration_expired"), str(p_expired))
    )
    # 3. Missing root -> doctor optional_disable
    d_miss = json.loads(
        _run(runtime, capsys, "doctor", "-p", str(p_missing), "--expect-machine", "g1", "--json", code=1)
    )
    commands.append((next(f["command"] for f in d_miss["findings"] if f["code"] == "optional_disable"), str(p_missing)))
    # 4. Disabled drained project -> doctor optional_remove & status optional enable
    d_dis = json.loads(_run(runtime, capsys, "doctor", "-p", str(p_dup), "--expect-machine", "g1", "--json"))
    commands.append(
        (next(a["command"] for a in d_dis["optional_actions"] if a["code"] == "optional_remove"), str(p_dup))
    )
    monkeypatch.chdir(p_dup)
    s_dis = json.loads(_run(runtime, capsys, "status", "-p", str(p_dup), "--expect-machine", "g1", "--json"))
    commands.append((s_dis["next_action"], str(p_dup)))
    # 5. Disabled draining project -> doctor optional_drain (--wait)
    with monkeypatch.context() as patch:
        from qqtools.plugins.qexp.cli import lifecycle_down

        orig_inspect_drain = lifecycle_down.inspect_project_drain

        def draining_view(*args, **kwargs):
            return {**orig_inspect_drain(*args, **kwargs), "state": "draining", "counts": {"active_attempts": 1}}

        patch.setattr(lifecycle_down, "inspect_project_drain", draining_view)
        d_drain = json.loads(
            _run(runtime, capsys, "doctor", "-p", str(p_dup), "--expect-machine", "g1", "--json", code=1)
        )
        commands.append(
            (next(a["command"] for a in d_drain["optional_actions"] if a["code"] == "optional_drain"), str(p_dup))
        )
    # 6. Running agent diagnostics/status Next: commands (doctor -p, doctor --fix, diagnostics active, diagnostics repair --dry-run)
    _seed_running_agent(runtime, projects=[p_space, p_dup, p_missing, p_expired], snapshot_at="2020-01-01T00:00:00Z")
    monkeypatch.chdir(home)
    s_broken = json.loads(_run(runtime, capsys, "status", "--expect-machine", "g1", "--json"))
    first_broken = next(p["path"] for p in s_broken["projects"] if p["enabled"] and p["intake"] != "ready")
    commands.append((s_broken["next_action"], first_broken))
    store = SchedulerDiagnosticStore(runtime)
    store.observe_finding(
        identity={
            "scope_type": "machine",
            "producer": "gpu_probe",
            "reason_code": "gpu_fault",
            "runtime_id": runtime.instance_id,
        },
        severity="fault",
        source_revision={"registry_revision": 1},
        details={"outcome": "blocked"},
    )
    with monkeypatch.context() as patch:
        read_recovery = intake_mod.read_scheduler_recovery
        patch.setattr(
            intake_mod, "read_scheduler_recovery", lambda rt, **kw: {**read_recovery(rt, **kw), "state": "blocked"}
        )
        d_fault = json.loads(_run(runtime, capsys, "doctor", "--expect-machine", "g1", "--json", code=1))
        commands.append((d_fault["next_action"], None))
        patch.setattr(
            lifecycle_doctor,
            "repair_scheduler_diagnostics",
            lambda rt, **kw: {"state": "ready", "eligible": 1, "pending_transition": False},
        )
        d_fix = json.loads(_run(runtime, capsys, "doctor", "--expect-machine", "g1", "--json", code=1))
        commands.append((d_fix["next_action"], None))

    from qqtools.plugins.qexp.agent.inventory import find_inventory_entries

    assert len(commands) >= 11
    _, entries = load_inventory(runtime)
    sym_wd = tmp_path / "sym-proj"
    sym_wd.symlink_to(p_space, target_is_directory=True)
    for cmd, expected_target in commands:
        assert cmd is not None
        tokens = shlex.split(cmd)
        assert tokens[0] == "qexp"
        assert "--machine-runtime-root" in tokens and str(runtime.root) in tokens
        assert "--expect-machine" in tokens and "g1" in tokens
        for wd in (home, p_space, sym_wd, other):
            monkeypatch.chdir(wd)
            parsed = parser.parse_args(tokens[1:])
            assert parsed.expect_machine == "g1"
            assert parsed.machine_runtime_root == str(runtime.root)
            target_sel = (
                getattr(parsed, "selector", None) or getattr(parsed, "path", None) or getattr(parsed, "project", None)
            )
            if expected_target is not None:
                assert target_sel == expected_target
                if expected_target != str(p_unreg):
                    matched = find_inventory_entries(entries, target_sel, cwd=wd)
                    assert len(matched) == 1
                    assert str(matched[0].shared_root.parent) == expected_target


def test_missing_root_converged_disable_check_and_optional_drain_remove(
    runtime, tmp_path, monkeypatch, capsys, checkout_subprocess_env
):
    from qqtools.plugins.qexp.agent.lifecycle import start_machine_agent, stop_machine_agent
    from tests.helpers.qexp.lifecycle import wait_until

    monkeypatch.setenv("PYTHONPATH", checkout_subprocess_env["PYTHONPATH"])
    monkeypatch.setenv("QEXP_VISIBLE_GPUS", "0")
    p1, p2, retired = tmp_path / "alpha", tmp_path / "beta", tmp_path / "old experiment"
    for p in (p1, p2, retired):
        initialize_project(p)
    register_projects(runtime, [p1, p2, retired])
    process = start_machine_agent(runtime, available_gpus=[0], loop_interval=0.1)
    latest_status: dict[str, object] = {}

    def _run_status(*args: str) -> tuple[int, dict[str, object] | None]:
        rc = main(["--machine-runtime-root", str(runtime.root), *args])
        captured = capsys.readouterr()
        payload: dict[str, object] | None = None
        try:
            decoded = json.loads(captured.out)
            if isinstance(decoded, dict):
                payload = decoded
        except json.JSONDecodeError:
            payload = None
        latest_status.clear()
        latest_status.update(
            {
                "args": list(args),
                "rc": rc,
                "stdout": captured.out[-2000:],
                "stderr": captured.err[-2000:],
                "payload": payload,
            }
        )
        return rc, payload

    def _timeout_diagnostics() -> dict[str, object]:
        payload = latest_status.get("payload")
        if not isinstance(payload, dict):
            payload = {}
        details = payload.get("details") if isinstance(payload.get("details"), dict) else {}
        control_plane = details.get("control_plane") if isinstance(details.get("control_plane"), dict) else {}
        agent_status: dict[str, object] = {}
        try:
            raw_status = read_json(runtime.paths["agent"] / "status.json").get("machine_agent", {})
            if isinstance(raw_status, dict):
                agent_status = {
                    "state": raw_status.get("state"),
                    "ready": raw_status.get("ready"),
                    "inventory_revision": raw_status.get("inventory_revision"),
                    "reconciled_project_ids": raw_status.get("reconciled_project_ids"),
                }
        except (OSError, ValueError, TypeError):
            agent_status = {"error": "unavailable"}
        store_summary: dict[str, object] | None = None
        fault_identities: list[dict[str, object]] | None = None
        try:
            store_summary, raw_identities = SchedulerDiagnosticStore(runtime).summary_and_intake_faults()
            if raw_identities is not None:
                fault_identities = list(raw_identities[:16])
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            store_summary = {"error": f"{type(exc).__name__}: {exc}"}
        health_diag: dict[str, object] = {}
        try:
            raw_health = read_json(runtime.root / HEALTH_FILENAME).get("control_plane_health", {})
            if isinstance(raw_health, dict):
                health_diag = {
                    "diagnostic_coverage_degraded": raw_health.get("diagnostic_coverage_degraded"),
                    "diagnostic_coverage_losses": raw_health.get("diagnostic_coverage_losses"),
                    "project_snapshot_publications": raw_health.get("project_snapshot_publications"),
                    "heartbeat_cycle_sequence": (raw_health.get("heartbeat") or {}).get("cycle_sequence")
                    if isinstance(raw_health.get("heartbeat"), dict)
                    else None,
                }
        except (OSError, ValueError, TypeError):
            health_diag = {"error": "unavailable"}
        check = payload.get("check") if isinstance(payload.get("check"), dict) else {}
        return {
            "agent_returncode": process.poll(),
            "status_rc": latest_status.get("rc"),
            "status_stdout": latest_status.get("stdout") if not payload else None,
            "status_stderr": latest_status.get("stderr"),
            "intake": payload.get("intake"),
            "requires_action": payload.get("requires_action"),
            "issues": payload.get("issues"),
            "check_reason": check.get("reason"),
            "projects": [
                {
                    "project_id": item.get("project_id"),
                    "path": item.get("path"),
                    "enabled": item.get("enabled"),
                    "intake": item.get("intake"),
                    "reason": item.get("reason"),
                    "observation_error": item.get("observation_error"),
                    "requires_action": item.get("requires_action"),
                }
                for item in (payload.get("projects") or ())
                if isinstance(item, dict)
            ],
            "inventory_revision": details.get("inventory_revision"),
            "registry_revision": details.get("registry_revision"),
            "agent_status": agent_status,
            "scheduler_summary": details.get("scheduler"),
            "scheduler_store_summary": store_summary,
            "fault_identities": fault_identities,
            "recovery": details.get("recovery"),
            "health_diag": health_diag,
            "control_plane_lanes": {
                lane: {
                    "state": info.get("state"),
                    "thread_alive": info.get("thread_alive"),
                    "consecutive_failures": info.get("consecutive_failures"),
                    "last_failure": info.get("last_failure"),
                }
                for lane, info in control_plane.items()
                if lane in {"heartbeat", "authority"} and isinstance(info, dict)
            },
        }

    try:

        def all_ready() -> bool:
            rc, payload = _run_status("status", "--json")
            return rc == 0 and isinstance(payload, dict) and payload.get("intake") == "ready"

        wait_until(
            "all 3 projects ready",
            all_ready,
            timeout=30,
            poll_interval=0.1,
            on_timeout=_timeout_diagnostics,
        )
        # Simulate missing mount / retired directory
        parked = tmp_path / "parked-old"
        retired.rename(parked)

        # Doctor offers restoration + optional disable (never assumes deletion, never auto-disables)
        doc = json.loads(_run(runtime, capsys, "doctor", "-p", str(retired), "--json", code=1))
        assert doc["enabled"] is True
        disable_cmd = next(f["command"] for f in doc["findings"] if f["code"] == "optional_disable")
        assert shlex.split(disable_cmd)[-3:] == ["project", "disable", str(retired)]
        assert not doc["optional_actions"]

        # Confirmed converged disable via generated command
        assert main(shlex.split(disable_cmd)[1:]) == 0
        capsys.readouterr()

        # 2 healthy enabled Projects + 1 safely disabled missing Project PASSES status --check!
        def converged_pass() -> bool:
            rc, payload = _run_status("status", "--check", "--json")
            check = payload.get("check") if isinstance(payload, dict) else None
            return rc == 0 and isinstance(check, dict) and check.get("passed") is True

        wait_until(
            "2 healthy + 1 disabled missing passes check",
            converged_pass,
            timeout=20,
            poll_interval=0.1,
            on_timeout=_timeout_diagnostics,
        )
        passed = json.loads(_run(runtime, capsys, "status", "--check", "--json", code=0))
        assert passed["check"]["passed"] is True and passed["intake"] == "ready"

        # Optional removal guidance on already-disabled missing Project:
        # 1) When already drained -> offers ONLY project remove (skips redundant drain)
        doc_disabled = json.loads(_run(runtime, capsys, "doctor", "-p", str(retired), "--json", code=1))
        assert doc_disabled["enabled"] is False, doc_disabled
        assert [a["code"] for a in doc_disabled["optional_actions"]] == ["optional_remove"], (
            doc_disabled.get("findings"),
            doc_disabled.get("drain"),
            doc_disabled.get("optional_actions"),
        )
        remove_cmd = doc_disabled["optional_actions"][0]["command"]
        assert shlex.split(remove_cmd)[-3:] == ["project", "remove", str(retired)]

        # 2) When draining (active reservation) -> offers ONLY project drain --wait
        retired_binding = next(b for b in runtime.load_registry()[1] if b.shared_root == retired / ".qexp")
        res_file = runtime.paths["cpu_active"] / "res-drain-1.json"
        atomic_replace(
            res_file,
            {
                "reservation": {
                    "reservation_id": "res-drain-1",
                    "project_id": retired_binding.project_id,
                    "task_id": "t1",
                }
            },
        )
        try:
            doc_draining = json.loads(_run(runtime, capsys, "doctor", "-p", str(retired), "--json", code=1))
            assert [a["code"] for a in doc_draining["optional_actions"]] == ["optional_drain"], (
                doc_draining.get("findings"),
                doc_draining.get("drain"),
                doc_draining.get("optional_actions"),
            )
            drain_cmd = doc_draining["optional_actions"][0]["command"]
            assert shlex.split(drain_cmd)[-4:] == ["project", "drain", str(retired), "--wait"]
        finally:
            res_file.unlink()

        # 3) When blocked (pending transaction) -> refuses remove, explains blocker
        runtime.paths["registration_transaction"].write_text("{}")
        try:
            doc_blocked = json.loads(_run(runtime, capsys, "doctor", "-p", str(retired), "--json", code=1))
            assert doc_blocked["optional_actions"] == [], doc_blocked
            assert any(f["code"] == "pending_transaction" for f in doc_blocked["findings"]), doc_blocked
        finally:
            runtime.paths["registration_transaction"].unlink()

        # Restore parked dir, run generated remove_cmd -> removes local enrollment & preserves shared data
        parked.rename(retired)
        shared_identity = (retired / ".qexp" / "project" / "identity.json").read_bytes()
        assert main(shlex.split(remove_cmd)[1:]) == 0
        capsys.readouterr()
        assert (retired / ".qexp" / "project" / "identity.json").read_bytes() == shared_identity
        assert all(b.shared_root != retired / ".qexp" for b in runtime.load_registry()[1])
    finally:
        stop_machine_agent(runtime)
        process.wait(timeout=10)

    # Partial commit (inventory disabled while registry still enabled) MUST fail --check
    inv_path = runtime.paths["inventory"]
    orig_inv = read_json(inv_path)
    partial = json.loads(json.dumps(orig_inv))
    partial["inventory"]["entries"][0]["enabled"] = False
    atomic_replace(inv_path, partial)
    try:
        chk_partial = json.loads(_run(runtime, capsys, "status", "--check", "--json", code=1))
        assert not chk_partial["check"]["passed"] and not chk_partial["roster_known"]
    finally:
        atomic_replace(inv_path, orig_inv)


def test_doctor_fix_multi_repair_choice_banner_y_scope_and_non_green_recheck(runtime, tmp_path, monkeypatch, capsys):
    from tests.fixtures.qexp_fault_worlds import expire_registration
    from tests.helpers.qexp.scheduler_recovery import overdue_identity

    project = tmp_path / "proj"
    initialize_project(project)
    register_projects(runtime, [project])
    binding = runtime.load_registry()[1][0]
    set_project_enablement(runtime, binding.project_id, False)
    expire_registration(project, "g1")
    runtime_id, instance_id = _seed_running_agent(runtime, projects=[project])

    # Seed an eligible superseded scheduler diagnostic finding so machine_preview is available
    store = SchedulerDiagnosticStore(runtime)
    store.observe_finding(
        identity=overdue_identity(runtime, binding.project_id, "old-gen", 1),
        severity="fault",
        source_revision={"registry_revision": 1},
        details={"outcome": "blocked"},
    )

    monkeypatch.chdir(project)

    # 1. Non-interactive doctor --fix -> confirmation_required, writes nothing
    res = json.loads(_run(runtime, capsys, "doctor", "--fix", "--no-input", "--json", code=1))
    assert res["repair"]["status"] == "confirmation_required"

    # 2. Interactive multi-repair choice: cancel -> declined, writes nothing
    monkeypatch.setattr("qqtools.plugins.qexp.cli.lifecycle_doctor.is_interactive_session", lambda _a: True)
    monkeypatch.setattr("qqtools.plugins.qexp.cli.lifecycle_doctor.read_prompt", lambda *_a, **_kw: "")
    assert main(["--machine-runtime-root", str(runtime.root), "doctor", "--fix"]) == 1
    captured = capsys.readouterr()
    assert "Independent safe repairs available:" in captured.err
    assert "MACHINE-WIDE repair" in captured.err
    assert "Repair declined." in captured.out

    # 2b. Interactive multi-repair choice: choose 1 (project repair), then decline execution (n) -> writes nothing
    declined_writes: list[object] = []
    declined_asked: list[str] = []

    def decline_project_confirm(prompt: str, *, default_yes: bool = False) -> bool:
        declined_asked.append(prompt)
        return False

    with monkeypatch.context() as decline_patch:
        decline_patch.setattr(
            "qqtools.plugins.qexp.cli.lifecycle_doctor.apply_up_plan",
            lambda *a, **kw: declined_writes.append((a, kw)),
        )
        decline_patch.setattr("qqtools.plugins.qexp.cli.lifecycle_doctor.read_prompt", lambda *_a, **_kw: "1")
        decline_patch.setattr("qqtools.plugins.qexp.cli.lifecycle_doctor.ask_yes_no", decline_project_confirm)
        assert main(["--machine-runtime-root", str(runtime.root), "doctor", "--fix"]) == 1
        declined_cap = capsys.readouterr()
    assert declined_asked and "Repair target: Project" in declined_cap.err
    assert "Scope: project" in declined_cap.err
    assert "Repair declined." in declined_cap.out
    assert not declined_writes
    assert not runtime.load_registry()[1][0].enabled
    assert store.active_view()["total"] == 1

    # 3. Choose 2 (machine-wide repair) with -y: MUST still ask confirmation & show MACHINE-WIDE REPAIR banner!
    asked: list[str] = []
    monkeypatch.setattr("qqtools.plugins.qexp.cli.lifecycle_doctor.read_prompt", lambda *_a, **_kw: "2")

    def confirm_no(prompt: str, *, default_yes: bool = False) -> bool:
        asked.append(prompt)
        return False

    monkeypatch.setattr("qqtools.plugins.qexp.cli.lifecycle_doctor.ask_yes_no", confirm_no)
    assert main(["--machine-runtime-root", str(runtime.root), "doctor", "--fix", "-y"]) == 1
    captured = capsys.readouterr()
    assert asked and "machine-wide" in asked[0].lower()
    assert "MACHINE-WIDE REPAIR" in captured.err
    assert "Scope: machine-wide" in captured.err

    # 3b. Stale-plan / roster drift during confirmation aborts without writing
    monkeypatch.setattr("qqtools.plugins.qexp.cli.lifecycle_doctor.read_prompt", lambda *_a, **_kw: "1")
    drifted_once = []

    def confirm_and_drift(prompt: str, *, default_yes: bool = False) -> bool:
        if not drifted_once:
            drifted_once.append(True)
            extra_p = tmp_path / "drift-proj"
            initialize_project(extra_p)
            register_projects(runtime, [extra_p])
        return True

    monkeypatch.setattr("qqtools.plugins.qexp.cli.lifecycle_doctor.ask_yes_no", confirm_and_drift)
    assert main(["--machine-runtime-root", str(runtime.root), "doctor", "--fix"]) == 1
    drift_out = capsys.readouterr().out
    assert "Repair failed." in drift_out and "changed during confirmation" in drift_out

    # 3c. Choose 1 (Project repair) with independent gpu_unavailable + machine_preview:
    #     - gpu_unavailable does NOT block Project repair
    #     - after Project repair applies, gpu_unavailable persists -> exit 1 (NOT false-green repaired!)
    _seed_running_agent(
        runtime,
        projects=[project],
        gpu_discovery_status="unavailable",
        gpu_discovery_reason="nvml_driver_error",
    )
    applied_calls: list[object] = []

    def fake_apply_up_plan(plan, *, allow_agent_start):
        assert allow_agent_start is False
        applied_calls.append(plan)
        from qqtools.plugins.qexp.agent.setup import renew_local_registration

        renew_local_registration(runtime, binding.project_id)
        set_project_enablement(runtime, binding.project_id, True)
        return {"action": "up", "status": "ready"}

    monkeypatch.setattr("qqtools.plugins.qexp.cli.lifecycle_doctor.apply_up_plan", fake_apply_up_plan)
    monkeypatch.setattr("qqtools.plugins.qexp.cli.lifecycle_doctor.read_prompt", lambda *_a, **_kw: "1")
    monkeypatch.setattr("qqtools.plugins.qexp.cli.lifecycle_doctor.ask_yes_no", lambda *_a, **_kw: True)
    assert main(["--machine-runtime-root", str(runtime.root), "doctor", "--fix"]) == 1
    p1_out = capsys.readouterr().out
    assert applied_calls, "Project repair should have been applied despite gpu_unavailable"
    assert "GPU discovery failed" in p1_out and "needs attention" in p1_out

    # 3d. Explicit -p PATH with --fix -y on TTY skips confirmation AND never widens to machine-wide repair
    set_project_enablement(runtime, binding.project_id, False)
    expire_registration(project, "g1")
    _seed_running_agent(runtime, projects=[project])
    store.observe_finding(
        identity=overdue_identity(runtime, binding.project_id, "old-gen", 3),
        severity="fault",
        source_revision={"registry_revision": 1},
        details={"outcome": "blocked"},
    )
    applied_calls.clear()
    explicit_asked: list[str] = []
    monkeypatch.setattr(
        "qqtools.plugins.qexp.cli.lifecycle_doctor.ask_yes_no",
        lambda prompt, **_kw: explicit_asked.append(prompt) or False,
    )
    assert main(["--machine-runtime-root", str(runtime.root), "doctor", "--fix", "-p", str(project), "-y"]) == 1
    capsys.readouterr()
    assert not explicit_asked, "-y with explicit -p PATH on TTY must skip confirmation"
    assert len(applied_calls) == 1
    assert store.active_view()["total"] >= 1, "-p PATH must never widen to machine-wide scheduler repair"

    # 4. Confirm machine-wide repair -> archives finding, post-repair recheck is NOT green (exit 1, awaiting fresh evidence)
    active_proj = tmp_path / "active-proj"
    initialize_project(active_proj)
    register_projects(runtime, [active_proj])
    _seed_running_agent(runtime, projects=[project, active_proj])
    store.observe_finding(
        identity=overdue_identity(runtime, binding.project_id, "old-gen", 2),
        severity="fault",
        source_revision={"registry_revision": 1},
        details={"outcome": "blocked"},
    )
    monkeypatch.setattr("qqtools.plugins.qexp.cli.lifecycle_doctor.ask_yes_no", lambda *_a, **_kw: True)
    monkeypatch.chdir(tmp_path)  # machine scope
    assert main(["--machine-runtime-root", str(runtime.root), "doctor", "--fix"]) == 1
    out = capsys.readouterr().out
    assert "Repair: applied" in out
    assert "Next:" in out and "status" in out


def test_cross_view_consistency_and_remote_machine_show(runtime, tmp_path, monkeypatch, capsys):
    project = tmp_path / "proj"
    initialize_project(project)
    register_projects(runtime, [project])
    runtime_id, instance_id = _seed_running_agent(runtime, projects=[project])

    # Record a machine fault -> verify agent diagnostics active shows Severity & Outcome
    store = SchedulerDiagnosticStore(runtime)
    store.observe_finding(
        identity={
            "producer": "control_plane_health",
            "reason_code": "heartbeat_stalled",
            "scope_type": "agent_instance",
            "runtime_id": runtime_id,
            "target_id": instance_id,
        },
        severity="fault",
        source_revision={"registry_revision": 1},
        details={"outcome": "blocked"},
    )
    diag_out = _run(runtime, capsys, "agent", "diagnostics", "active")
    assert "Severity" in diag_out and "Outcome" in diag_out
    assert "fault" in diag_out and "blocked" in diag_out

    # Machine fault is inherited in Project-scoped status & doctor even with 0 Project-specific findings
    st_proj = json.loads(_run(runtime, capsys, "status", "-p", str(project), "--check", "--json", code=1))
    assert st_proj["requires_action"] is True and not st_proj["check"]["passed"]
    doc_proj = json.loads(_run(runtime, capsys, "doctor", "-p", str(project), "--json", code=1))
    assert any(f["code"] == "machine_fault" for f in doc_proj["findings"])

    # Remote machine show labels last observed project intake, age, and unavailable current machine health
    show_out = _run(runtime, capsys, "machine", "show", "g1", "-p", str(project))
    assert "Last observed project intake:" in show_out
    assert "Observation age:" in show_out
    assert "Current machine health:" in show_out
    assert "Not verified from this Project." in show_out


def test_ux_polish_and_cold_start_import_boundary(runtime, tmp_path, monkeypatch, capsys):
    import subprocess
    import sys

    from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render

    # D1: agent restart pending startup copy points to qexp status
    restart_out = render(
        CliOutput(
            OutputKind.AGENT_OPERATION,
            {
                "action": "restarted",
                "machine_runtime_root": str(runtime.root),
                "agent_state": "active",
                "pid": 22,
                "previous_pid": 11,
                "is_running": True,
                "configured_agent_mode": "daemon",
                "project_readiness": {
                    "state": "pending",
                    "fresh_count": 2,
                    "checked_count": 3,
                    "enabled_count": 3,
                    "affected_projects": [],
                    "reason": None,
                },
            },
        ),
        "human",
    )
    assert "Starting up." in restart_out
    assert "Checking project readiness: 2 of 3 ready. No action needed." in restart_out
    assert " status" in restart_out and "agent status" not in restart_out

    p_ready = tmp_path / "ready-proj"
    p_dis = tmp_path / "disabled-proj"
    for p in (p_ready, p_dis):
        initialize_project(p)
    register_projects(runtime, [p_ready, p_dis])
    set_project_enablement(runtime, p_dis, enabled=False)

    # D3: stopped agent check explicitly names "the agent is stopped"
    stopped_chk = _run(runtime, capsys, "status", "--check", code=1)
    assert "agent is stopped" in stopped_chk.lower()

    # D8: disabled current project on an otherwise healthy machine offers optional enable hint
    _seed_running_agent(runtime, projects=[p_ready, p_dis])
    monkeypatch.chdir(p_dis)
    dis_on_ready = _run(runtime, capsys, "status")
    assert "To accept tasks for this project:" in dis_on_ready
    assert f"project enable {p_dis}" in dis_on_ready or f"project enable {shlex.quote(str(p_dis))}" in dis_on_ready
    chk_dis_ready = json.loads(_run(runtime, capsys, "status", "--check", "--json", code=0))
    assert chk_dis_ready["check"]["passed"] is True and chk_dis_ready["next_action"] is None

    # D5: READY + management fault places "Action required" directly beneath headline(s) before Agent row
    runtime.paths["registration_transaction"].write_text("{}")
    try:
        monkeypatch.chdir(tmp_path)
        ready_fault = _run(runtime, capsys, "status")
        assert ready_fault.index("Action required") < ready_fault.index("\nAgent ")
    finally:
        runtime.paths["registration_transaction"].unlink()

    # D4 + D9 + D2: expired observation surfaces local age, names target (not "this target"), and doctor preserves --expect-machine
    _seed_running_agent(runtime, projects=[p_ready, p_dis], snapshot_at="2020-01-01T00:00:00Z")
    monkeypatch.chdir(tmp_path)
    exp_out = _run(runtime, capsys, "status")
    assert "expired (" in exp_out and "ago)." in exp_out
    assert "Do not rely on g1 for new work until verified." in exp_out
    assert "this target" not in exp_out
    doc_exp = json.loads(
        _run(runtime, capsys, "doctor", "-p", str(p_ready), "--expect-machine", "g1", "--json", code=1)
    )
    intake_finding = next(f for f in doc_exp["findings"] if f["code"] == "intake_unverified")
    assert "--expect-machine g1" in intake_finding["command"]

    # Arch #1: importing cli.intake must not eagerly load lifecycle_porcelain, agent.lifecycle, or agent.setup
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, qqtools.plugins.qexp.cli.intake; "
                "bad = [m for m in ("
                "'qqtools.plugins.qexp.cli.lifecycle_porcelain', "
                "'qqtools.plugins.qexp.agent.lifecycle', "
                "'qqtools.plugins.qexp.agent.setup', "
                "'qqtools.plugins.qexp.layout', "
                "'qqtools.plugins.qexp.agent.diagnostic_recovery', "
                "'qqtools.plugins.qexp.agent.readiness', "
                "'qqtools.plugins.qexp.agent.helpers', "
                "'qqtools.plugins.qexp.agent.registration') if m in sys.modules]; "
                "assert not bad, bad"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert probe.returncode == 0, probe.stdout + probe.stderr


def test_doctor_fix_yes_requires_confirmation_when_repair_starts_stopped_agent(runtime, tmp_path, monkeypatch, capsys):
    from qqtools.plugins.qexp.cli import lifecycle_doctor
    from tests.fixtures.qexp_fault_worlds import expire_registration

    proj_a, proj_b = tmp_path / "proj-a", tmp_path / "proj-b"
    for p in (proj_a, proj_b):
        initialize_project(p)
    register_projects(runtime, [proj_a, proj_b])
    expire_registration(proj_a, "g1")
    reg_path = proj_a / ".qexp/machines/g1/registration.json"
    before = reg_path.read_bytes()

    prompts: list[str] = []
    monkeypatch.setattr(lifecycle_doctor, "is_interactive_session", lambda args: not args.yes)
    monkeypatch.setattr(lifecycle_doctor, "ask_yes_no", lambda prompt, **kw: prompts.append(prompt) or False)

    code = main(["--machine-runtime-root", str(runtime.root), "doctor", "--fix", "-p", str(proj_a), "-y", "--json"])
    io = capsys.readouterr()
    result = json.loads(io.out)
    assert code == 1 and result["repair"]["status"] == "declined"
    assert len(prompts) == 1 and "machine-wide agent start" in prompts[0]
    assert "MACHINE-WIDE EFFECT" in io.err and "2 enabled projects" in io.err
    assert reg_path.read_bytes() == before
    assert not runtime.paths["pid"].exists()


def test_doctor_fix_refuses_unauthorized_agent_start_if_agent_exits_after_revalidation(
    runtime, tmp_path, monkeypatch, capsys
):
    from qqtools.plugins.qexp.agent import lifecycle as agent_lifecycle
    from qqtools.plugins.qexp.cli import lifecycle_doctor
    from tests.fixtures.qexp_fault_worlds import expire_registration

    proj = tmp_path / "proj-race"
    initialize_project(proj)
    register_projects(runtime, [proj])
    _seed_running_agent(runtime, projects=[proj])
    expire_registration(proj, "g1")

    # Simulate the agent exiting right after pre-apply revalidation and before agent_lifecycle_guard().
    orig_ensure = agent_lifecycle.ensure_machine_agent_started

    def stop_then_ensure(*args, **kwargs):
        runtime.paths["pid"].unlink(missing_ok=True)
        atomic_replace(runtime.paths["agent"] / "status.json", {"machine_agent": {"state": "stopped"}})
        return orig_ensure(*args, **kwargs)

    monkeypatch.setattr(agent_lifecycle, "ensure_machine_agent_started", stop_then_ensure)
    monkeypatch.setattr(lifecycle_doctor, "is_interactive_session", lambda args: not args.yes)

    code = main(["--machine-runtime-root", str(runtime.root), "doctor", "--fix", "-p", str(proj), "-y", "--json"])
    result = json.loads(capsys.readouterr().out)
    assert code == 1 and result["repair"]["status"] == "failed"
    cause = result["repair"].get("cause") or ""
    assert "explicit confirmation" in cause and "agent start" in cause
    assert not runtime.paths["pid"].exists()


def test_adoption_conflict_never_emits_contradictory_expect_machine_command(runtime, tmp_path, capsys):
    from tests.fixtures.qexp_fault_worlds import expire_registration

    other_rt = MachineRuntime(tmp_path / "other-machine")
    initialize_machine(other_rt, "g1", agent_mode="daemon")
    proj = tmp_path / "contested project"
    initialize_project(proj)
    register_projects(other_rt, [proj])

    parser = build_parser()
    # Active foreign registration as g1: must NOT suggest `--machine g1-2 --expect-machine g1`.
    doc_active = json.loads(
        _run(runtime, capsys, "doctor", "-p", str(proj), "--expect-machine", "g1", "--json", code=1)
    )
    conflict = next(f for f in doc_active["findings"] if f["code"] == "active_registration_conflict")
    assert conflict["command"] is None
    assert doc_active["next_action"] is None

    # Inactive foreign registration as g1: adopt command keeps matching `--machine g1 --expect-machine g1`.
    expire_registration(proj, "g1")
    doc_inactive = json.loads(
        _run(runtime, capsys, "doctor", "-p", str(proj), "--expect-machine", "g1", "--json", code=1)
    )
    adopt = next(f for f in doc_inactive["findings"] if f["code"] == "adoption_required")
    assert adopt["command"] is not None
    tokens = shlex.split(adopt["command"])
    parsed = parser.parse_args(tokens[1:])
    assert parsed.up_machine == "g1" and parsed.expect_machine == "g1" and parsed.adopt_existing is True


def test_large_status_over_64kib_witness_and_restart_guards(runtime, tmp_path, monkeypatch, capsys):
    from qqtools.plugins.qexp.agent import diagnostic_recovery
    from qqtools.plugins.qexp.agent.helpers import (
        _MAX_REPAIR_STATUS_BYTES,
        _REPAIR_IDENTITY_FILE,
        _publish_process_status,
    )
    from qqtools.plugins.qexp.agent.intake import _process

    proj = tmp_path / "proj-large"
    initialize_project(proj)
    register_projects(runtime, [proj])
    runtime_id, _ = _seed_running_agent(runtime, projects=[proj])
    inv_rev, _ = load_inventory(runtime)
    _, bindings = runtime.load_registry()
    config_rev = load_agent_config(runtime).revision
    pid = os.getpid()
    ticks = _pid_start_time_ticks(pid)
    assert ticks is not None

    # (a) status.json > 64 KiB: qexp status still reports ready, and _verified_agent uses projection + witness.
    padding = [{"project_id": f"pad-{i}", "reason": "x" * 128} for i in range(500)]
    _seed_running_agent(runtime, projects=[proj], instance_id="inst-large")
    _publish_process_status(
        runtime,
        instance_id="inst-large",
        pid=pid,
        start_ticks=ticks,
        waiting_for_first_registration=False,
        ready_scan_stalls=padding,
        runtime_id=runtime_id,
        configured_agent_mode="daemon",
        observed_agent_mode="daemon",
        policy_revision_requested=config_rev,
        policy_revision_acknowledged=config_rev,
        inventory_revision=inv_rev,
        reconciled_project_ids=[b.project_id for b in bindings if b.enabled],
        ready=True,
    )
    status_path = runtime.paths["agent"] / "status.json"
    identity_path = status_path.with_name(_REPAIR_IDENTITY_FILE)
    assert status_path.stat().st_size > _MAX_REPAIR_STATUS_BYTES
    assert identity_path.is_file()

    status_report = json.loads(_run(runtime, capsys, "status", "--json", code=0))
    assert status_report["agent"] == "running"
    assert status_report["intake"] == "ready"

    bounded_reads: list[Path] = []
    orig_bounded = diagnostic_recovery._read_bounded_json

    def spy_bounded(path: Path):
        bounded_reads.append(path)
        return orig_bounded(path)

    with monkeypatch.context() as m:
        m.setattr(diagnostic_recovery, "_read_bounded_json", spy_bounded)
        verified = diagnostic_recovery._verified_agent(runtime, runtime_id)
    assert verified == (pid, "inst-large", ticks)
    assert bounded_reads == [identity_path]

    # (b) Stale identity projection (status_witness mismatch) -> _verified_agent rejects stale projection.
    raw_large = json.loads(status_path.read_text(encoding="utf-8"))
    raw_large["machine_agent"]["ready_scan_stalls"].append({"project_id": "pad-extra", "reason": "y" * 64})
    atomic_replace(status_path, raw_large)
    assert status_path.stat().st_size > _MAX_REPAIR_STATUS_BYTES
    assert diagnostic_recovery._verified_agent(runtime, runtime_id) is None

    # (c) Agent restart (pid or pid_start_time_ticks changed) -> both _process() and _verified_agent() reject stale identity.
    _seed_running_agent(runtime, projects=[proj], instance_id="inst-restart")
    runtime.paths["pid"].write_text(f"{pid + 99999}\n", encoding="utf-8")
    assert _process(runtime, runtime_id) == ("unknown", {})
    assert diagnostic_recovery._verified_agent(runtime, runtime_id) is None

    runtime.paths["pid"].write_text(f"{pid}\n", encoding="utf-8")
    status_payload = read_json(status_path)
    status_payload["machine_agent"]["pid_start_time_ticks"] = ticks + 1
    atomic_replace(status_path, status_payload)
    assert _process(runtime, runtime_id) == ("unknown", {})
    assert diagnostic_recovery._verified_agent(runtime, runtime_id) is None


def test_f2_single_read_expired_receipt_and_doctor_roster_reuse(runtime, tmp_path, monkeypatch, capsys):
    from qqtools.plugins.qexp.agent import intake_evidence
    from qqtools.plugins.qexp.cli import lifecycle_doctor

    proj = tmp_path / "proj-f2"
    initialize_project(proj)
    register_projects(runtime, [proj])
    _seed_running_agent(
        runtime,
        projects=[proj],
        snapshot_at="2020-01-01T00:00:00Z",
        pid_age_seconds=DEFAULT_START_TIMEOUT_SECONDS + 10,
    )

    read_calls: list[Path] = []
    orig_read_limited = intake_evidence.read_json_limited

    def spy_read_limited(path: Path, **kwargs):
        read_calls.append(path)
        return orig_read_limited(path, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(intake_evidence, "read_json_limited", spy_read_limited)
        report = json.loads(_run(runtime, capsys, "status", "--json", code=0))
    assert report["projects"][0]["observation_error"] == "snapshot_observation_expired"
    assert isinstance(report["projects"][0]["observation_age_seconds"], int)
    assert len(read_calls) == 1

    # Project-scoped doctor reuses the converged roster observed by assess_machine().
    _seed_running_agent(runtime, projects=[proj])
    with monkeypatch.context() as m:
        m.setattr(
            lifecycle_doctor,
            "_observe_roster",
            lambda _rt: (_ for _ in ()).throw(AssertionError("_observe_roster should not be called")),
        )
        doc = json.loads(_run(runtime, capsys, "doctor", "-p", str(proj), "--json", code=0))
    assert doc["kind"] == "project_doctor" and doc["status"] == "healthy"


def test_dormant_transition_waits_for_initial_snapshot_receipt_across_delayed_publication(
    runtime, tmp_path, monkeypatch, capsys
):
    from qqtools.plugins.qexp.agent import dispatch_loop, machine_snapshot_publication
    from qqtools.plugins.qexp.agent.control_plane import _MachineControlPlane
    from qqtools.plugins.qexp.agent.project_io.controller import ProjectIOController
    from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
    from qqtools.plugins.qexp.agent.working_set import SERVICE_LANES

    p_alpha, p_beta, p_old = tmp_path / "alpha", tmp_path / "beta", tmp_path / "old experiment"
    for proj in (p_alpha, p_beta, p_old):
        initialize_project(proj)
    register_projects(runtime, [p_alpha, p_beta, p_old])
    started_at = utc_now()
    _seed_running_agent(runtime, projects=[p_alpha, p_beta, p_old], instance_id="inst-delayed")
    for proj_path in (p_alpha, p_beta, p_old):
        binding = next(b for b in runtime.load_registry()[1] if b.shared_root == proj_path / ".qexp")
        (runtime.project_paths(binding.project_id)["root"] / "snapshot-observation.json").unlink()

    alpha_binding = next(b for b in runtime.load_registry()[1] if b.shared_root == p_alpha / ".qexp")
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    runtime.project_io_executor = executor
    controller = ProjectIOController(runtime, executor)
    runtime.project_io_controller = controller
    plane = _MachineControlPlane(
        runtime,
        instance_id="inst-delayed",
        loop_interval=1.0,
        started_at=started_at,
        available_gpus=[0],
    )

    real_record = machine_snapshot_publication.MachineSnapshotPublication._record_snapshot_observation
    hold_alpha = True

    def gated_record(self, identity, instance_id, snapshot_at, heartbeat_interval):
        if hold_alpha and identity.project_id == alpha_binding.project_id:
            return
        return real_record(self, identity, instance_id, snapshot_at, heartbeat_interval)

    monkeypatch.setattr(
        machine_snapshot_publication.MachineSnapshotPublication,
        "_record_snapshot_observation",
        gated_record,
    )
    try:
        revision, bindings = runtime.load_registry_snapshot()
        runtime.working_set.reconcile(bindings, revision=revision)
        plane._publish_project_heartbeats()

        # Drive until validation, activation registration, and initial beta/old snapshots settle.
        deadline = time.monotonic() + 20.0
        beta_old_ids = {b.project_id for b in bindings if b.project_id != alpha_binding.project_id}
        acked = set()
        while time.monotonic() < deadline:
            dispatch_loop.dispatch_machine_cycle_locked(
                runtime, available_gpus=[0], instance_id="inst-delayed", heartbeat_interval_seconds=1.0
            )
            for b in bindings:
                state = runtime.working_set._states[runtime.working_set._identity(b)]
                if state.activation_observed and b.project_id not in acked:
                    for lane in SERVICE_LANES:
                        turn = runtime.working_set.begin_turn(b, lane)
                        runtime.working_set.acknowledge(turn, quiescent=True)
                    acked.add(b.project_id)
            if beta_old_ids.issubset(set(runtime.working_set.dormant_enabled_project_ids())):
                break
            plane._publish_project_heartbeats()
            time.sleep(0.02)

        assert beta_old_ids == set(runtime.working_set.dormant_enabled_project_ids())
        assert [b.project_id for b in runtime.working_set.resident_bindings()] == [alpha_binding.project_id]

        # Refresh heartbeats while alpha still lacks its receipt: alpha stays in intent.
        plane._publish_project_heartbeats()
        intent = runtime.machine_snapshot_intent()
        assert intent is not None
        assert [b.project_id for b in intent.bindings] == [alpha_binding.project_id]

        # Release alpha receipt persistence and advance until all 3 projects are ready & dormant.
        hold_alpha = False
        controller._heartbeat_driver.snapshots.health._last_publication.clear()
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            plane._publish_project_heartbeats()
            dispatch_loop.dispatch_machine_cycle_locked(
                runtime, available_gpus=[0], instance_id="inst-delayed", heartbeat_interval_seconds=1.0
            )
            if len(runtime.working_set.dormant_enabled_project_ids()) == 3:
                break
            time.sleep(0.02)

        dormant = runtime.working_set.dormant_enabled_project_ids()
        assert len(dormant) == 3
        assert set(dormant) == {binding.project_id for binding in bindings}
        # Manual dispatch omits the lifecycle loop's process status publication.
        # Dormant receipts are valid for this agent instance after heartbeats stop.
        status_path = runtime.paths["agent"] / "status.json"
        status = read_json(status_path)
        status["machine_agent"].update(started_at=started_at, dormant_project_ids=dormant)
        atomic_replace(status_path, status)
        report = json.loads(_run(runtime, capsys, "status", "--json", code=0))
        assert report["intake"] == "ready"
        assert all(p["intake"] == "ready" and p["observation_error"] is None for p in report["projects"])
    finally:
        executor.shutdown()
