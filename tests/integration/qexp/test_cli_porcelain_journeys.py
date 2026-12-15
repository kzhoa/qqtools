"""Operator journeys through the public qexp CLI."""

import re
import shlex
import sys
import time

import pytest

from qqtools.plugins.qexp.cli.entrypoint import main
from tests.helpers.qexp.porcelain_journey import Journey

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _failed_exit_pattern(task_id: str, exit_code: int) -> str:
    """Match a failed task row (or its indented detail line) by exit code, not transient '(read failed)' notes."""
    return rf"{re.escape(task_id)}[^\n]*(?:\n    [^\n]*)?\bexit {exit_code}\b"


def _observe(journey, command, pattern):
    deadline = time.monotonic() + 90
    while True:
        result = journey(command)
        # A publication marks the index dirty before installing the new revision.
        # History may observe that intent before it reads the candidate page.
        index_busy = result.code == 1 and result.err.splitlines()[-1] in {
            "qexp: Task observation publication is in progress.",
            "qexp: Task observation index is unavailable.",
        }
        assert result.code == 0 or index_busy, result
        if result.code == 0 and re.search(pattern, result.out, re.IGNORECASE):
            return result.out
        assert time.monotonic() < deadline, result
        time.sleep(0.05)


def test_observe_ignores_running_read_failed_progress_note():
    from qqtools.plugins.qexp.cli.output.porcelain import _render_project_summary
    from qqtools.plugins.qexp.commands.summary import _progress_note
    from tests.helpers.qexp.porcelain_journey import Result

    task_id = "wh9986v7yezm"
    machine = {
        "initialized": True,
        "machine_name": "g2",
        "agent_running": True,
        "agent_state": "running",
        "gpu_slots": [],
        "cpu_lane": {"capacity": 1, "reserved_slots": 1, "free_slots": 0},
    }
    running_raw = {
        "task_id": task_id,
        "name": "python_inline",
        "phase": "running",
        "lane": "cpu",
        "requested_cpus": 1,
        "claim_machine": "g2",
        "progress": {"status": "unavailable", "reason": "read_failed"},
        "selected_progress": {"status": "unavailable", "reason": "read_failed"},
        "selected_progress_protocol_version": None,
    }
    running_ps = _render_project_summary(
        {
            "project_id": "p1",
            "project_root": "/tmp/training project",
            "shared_root": "/tmp/training project/.qexp",
            "status": "complete",
            "counts": {"running": 1, "queued": 0, "blocked": 0, "succeeded": 0, "failed": 0, "cancelled": 0},
            "counts_exact": True,
            "observed_total": 1,
            "tasks": [{**running_raw, "note": _progress_note(running_raw)}],
        },
        machine=machine,
        details=False,
        color=False,
        show_machine_header=True,
        presentation={},
    )
    failed_raw = {
        "task_id": task_id,
        "name": "python_inline",
        "phase": "failed",
        "lane": "cpu",
        "requested_cpus": 1,
        "claim_machine": "g2",
        "exit_code": 7,
        "reason": "nonzero_exit",
    }
    failed_ps = _render_project_summary(
        {
            "project_id": "p1",
            "project_root": "/tmp/training project",
            "shared_root": "/tmp/training project/.qexp",
            "status": "complete",
            "counts": {"running": 0, "queued": 0, "blocked": 0, "succeeded": 0, "failed": 1, "cancelled": 0},
            "counts_exact": True,
            "observed_total": 1,
            "tasks": [{**failed_raw, "note": _progress_note(failed_raw)}],
        },
        machine=machine,
        details=False,
        color=False,
        show_machine_header=True,
        presentation={},
    )
    assert "unavailable (read failed)" in running_ps
    frames = iter([Result(0, running_ps, ""), Result(0, failed_ps, "")])
    observed = _observe(lambda _cmd: next(frames), "ps", _failed_exit_pattern(task_id, 7))
    assert observed == failed_ps


def test_c_retry_after_failed_attempt_loses_log(tmp_path, monkeypatch):
    project = tmp_path / "training project"
    project.mkdir()
    monkeypatch.chdir(project)
    journey = Journey("run", "ps", "why", "logs", "retry", "history")
    try:
        for args in (
            ["agent", "init", "--machine", "g2"],
            ["project", "init", "."],
            ["project", "register", "."],
            ["cpus", "1"],
        ):
            assert main(args) == 0
        script = (
            "from pathlib import Path; "
            "marker = Path('first-attempt'); first = not marker.exists(); marker.touch(); "
            "print('first run' if first else 'retry succeeded'); raise SystemExit(7 if first else 0)"
        )
        submitted = journey("run", "--cpu", "--", sys.executable, "-c", script)
        assert submitted.code == 0, submitted
        task_id = re.search(r"\b([a-z0-9]{12})\b", submitted.out).group(1)
        _observe(journey, "ps", _failed_exit_pattern(task_id, 7))
        logs = journey("logs", task_id)
        assert logs.code == 0 and "first run" in logs.out, logs
        (log,) = (project / ".qexp" / "logs" / task_id).glob("*.log")
        log.unlink()
        diagnosis = journey("why", task_id)
        assert diagnosis.code == 0, diagnosis
        assert re.search(r"exit(?: code)?[ :]+7\b", diagnosis.out, re.I), diagnosis
        assert re.search(r"log[^\n]*(missing|unavailable|not found|absent)", diagnosis.out, re.I), diagnosis
        retry = next(
            line.removeprefix("Next: ") for line in diagnosis.out.splitlines() if line.startswith("Next: qexp retry")
        )
        assert retry == f"qexp retry {task_id}"
        _, *args = shlex.split(retry)
        retried = journey(*args)
        assert retried.code == 0, retried
        _observe(journey, "history", rf"{task_id}[^\n]*succeeded")
        assert "retry succeeded" in journey("logs", task_id).out
    finally:
        main(["agent", "stop"])


@pytest.fixture
def machine():
    from qqtools.plugins.qexp.agent.context import MachineRuntime
    from qqtools.plugins.qexp.agent.lifecycle import stop_machine_agent

    runtime = MachineRuntime()
    try:
        yield runtime
    finally:
        if runtime.paths["identity"].is_file():
            stop_machine_agent(runtime)


def _up_hint(command, machine):
    words = shlex.split(command)
    assert words.pop(0) == "qexp"
    scope = ()
    if words[:1] == ["--machine-runtime-root"]:
        scope = tuple(words[:2])
        assert scope[1] == str(machine.root)
        words = words[2:]
    assert words[0] == "up"
    return scope, words[1:]


def test_b_join_existing_project_through_symlink(machine, tmp_path, monkeypatch):
    from tests.fixtures.qexp_fault_worlds import shared_project_with_alias

    project, alias = shared_project_with_alias(tmp_path)
    monkeypatch.chdir(alias)
    journey = Journey("up", "run", "ps", "logs")
    joined = journey("up", str(alias), "--machine", "g2", "--yes")
    assert joined.code == 0, joined
    (binding,) = machine.load_registry()[1]
    assert binding.shared_root == project / ".qexp" and binding.machine_name == "g2"
    # CPU capacity is provisioned by the lab, independent of the operator's commands.
    from qqtools.plugins.qexp.runtime.resources.cpu_lane import set_cpu_lane_capacity

    set_cpu_lane_capacity(machine, capacity=1)
    submitted = journey("run", "--cpu", "--", sys.executable, "-c", "print('joined through link')")
    assert submitted.code == 0, submitted
    task_id = re.search(r"\b([a-z0-9]{12})\b", submitted.out).group(1)
    _observe(journey, "ps", rf"{task_id}[^\n]*succeeded")
    logs = journey("logs", "@last")
    assert logs.code == 0 and logs.out.strip() == "joined through link", logs


@pytest.fixture
def stale_binding(machine, tmp_path, monkeypatch):
    from qqtools.plugins.qexp.agent.setup import initialize_machine, register_projects, set_project_enablement
    from tests.fixtures.qexp_fault_worlds import expire_registration, shared_project_with_alias

    initialize_machine(machine, "g2")
    project, alias = shared_project_with_alias(tmp_path)
    register_projects(machine, [project])
    (binding,) = machine.load_registry()[1]
    set_project_enablement(machine, binding.project_id, False)
    expire_registration(project, "g2")
    monkeypatch.chdir(alias)
    return binding, alias


def test_a_confirm_renews_exact_registration_and_restores_work(machine, stale_binding, tmp_path, monkeypatch):
    from qqtools.plugins.qexp.commands.task import submit
    from qqtools.plugins.qexp.runtime.resources.cpu_lane import set_cpu_lane_capacity
    from qqtools.plugins.qexp.runtime.tasks import load_task
    from tests.fixtures.qexp_fault_worlds import configure_idle_marker
    from tests.helpers.qexp.lifecycle import wait_until

    binding, alias = stale_binding
    marker = configure_idle_marker(machine, tmp_path, monkeypatch)
    set_cpu_lane_capacity(machine, capacity=1)
    from qqtools.plugins.qexp.agent.context import MachineRuntime
    from qqtools.plugins.qexp.agent.setup import initialize_machine, register_projects

    peer = MachineRuntime(tmp_path / "g3-runtime")
    initialize_machine(peer, "g3")
    register_projects(peer, [alias])
    cfg = binding.root_config()
    tasks = [
        submit(cfg, ["true"], requested_gpus=0, requested_cpus=1, placement={"mode": "machines", "machines": [name]})
        for name in ("g2", "g3")
    ]
    journey = Journey("up", "ps", "doctor")
    diagnosis = journey("doctor", str(alias))
    assert diagnosis.code == 1 and "expired" in diagnosis.out, diagnosis
    restored = journey("up", str(alias), tty=True, answers="\n")
    assert restored.code == 0, restored.out + restored.err
    (current,) = machine.load_registry()[1]
    assert current.enabled and current.registration_generation == binding.registration_generation
    dashboard = journey("ps")
    assert "Machine: g2" in dashboard.out, dashboard
    wait_until(
        "g2 task succeeds", lambda: load_task(cfg, tasks[0].task_id).state["projection"] == "succeeded", timeout=90
    )
    assert load_task(cfg, tasks[1].task_id).state["projection"] == "queued"
    wait_until("idle job runs", marker.exists, timeout=90)


@pytest.mark.parametrize("mode", ["--json", "--no-input", "redirected"])
def test_f_replay_noninteractive_repair(machine, stale_binding, mode):
    import json

    binding, alias = stale_binding
    journey = Journey("up", "doctor")
    flags = [mode] if mode != "redirected" else []
    refused = journey("up", str(alias), *flags, tty=mode != "redirected")
    assert refused.code != 0, refused
    assert not machine.load_registry()[1][0].enabled
    if mode == "--json":
        error = json.loads(refused.out)["error"]
        assert error["code"] and error["message"]
        command = error["remediation"][0]["command"]
    else:
        command = next(line[6:] for line in refused.err.splitlines() if line.startswith("Next: "))
    scope, args = _up_hint(command, machine)
    assert "--yes" in args
    assert str(alias) in args or str(binding.shared_root.parent) in args
    applied = journey("up", *args, globals=scope)
    assert applied.code == 0, applied.out + applied.err
    (current,) = machine.load_registry()[1]
    assert current.enabled and machine.registration_status(current)["write_eligible"]


@pytest.mark.parametrize("expired", [False, True])
def test_f9_confirmation_respects_foreign_write_eligibility(machine, tmp_path, expired):
    from qqtools.plugins.qexp.agent.context import MachineRuntime
    from qqtools.plugins.qexp.agent.setup import initialize_machine, register_projects
    from qqtools.plugins.qexp.runtime.store import read_json
    from tests.fixtures.qexp_fault_worlds import expire_registration, shared_project_with_alias

    project, alias = shared_project_with_alias(tmp_path)
    peer = MachineRuntime(tmp_path / "peer-runtime")
    initialize_machine(peer, "g1")
    register_projects(peer, [project])
    initialize_machine(machine, "g1")
    if expired:
        expire_registration(project, "g1")
    path = project / ".qexp" / "machines" / "g1" / "registration.json"
    before = read_json(path)["registration"]
    journey = Journey("up")
    initial = journey("up", str(alias), "--no-input")
    assert initial.code != 0 and read_json(path)["registration"] == before, initial
    if expired:
        suggestions = [line[6:] for line in initial.err.splitlines() if line.startswith("Next: ")]
        assert len(suggestions) == 2
        for line in suggestions:
            _up_hint(line, machine)
        assert any("--adopt-existing" in line for line in suggestions)
        assert any("--machine" in line and "--adopt-existing" not in line for line in suggestions)
        result = journey("up", str(alias), tty=True, answers="yes\n")
        assert result.code == 0, result.out + result.err
        assert read_json(path)["registration"]["runtime_instance_id"] == machine.instance_id
    else:
        result = journey("up", str(alias), "--adopt-existing", "--yes")
        assert result.code != 0 and read_json(path)["registration"] == before, result
        assert peer.registration_status(peer.load_registry()[1][0])["write_eligible"]


def test_d_drain_retained_terminal_responsibility_and_stop(machine, tmp_path, monkeypatch):
    from qqtools.plugins.qexp.agent.setup import initialize_machine, register_projects
    from qqtools.plugins.qexp.runtime.resources.reservations import has_reservation
    from tests.fixtures.qexp_fault_worlds import retain_terminal_attempt, shared_project_with_alias

    initialize_machine(machine, "g2")
    project, alias = shared_project_with_alias(tmp_path)
    register_projects(machine, [project])
    (binding,) = machine.load_registry()[1]
    attempt = retain_terminal_attempt(machine, binding, monkeypatch)
    assert has_reservation(machine.root, attempt.reservation_id)
    monkeypatch.chdir(alias)
    journey = Journey("down", "ps", "doctor")
    disabling = journey("down")
    assert disabling.code == 0 and "draining" in disabling.out.lower(), disabling
    assert "draining" in journey("ps").out.lower()
    drained = journey("down", "--wait", "--stop-agent")
    assert drained.code == 0, drained.out + drained.err
    assert not has_reservation(machine.root, attempt.reservation_id)
    assert not machine.binding_blockers(machine.load_registry()[1][0], read_only=True)
    assert not machine.paths["pid"].exists()
    diagnosis = journey("doctor")
    assert diagnosis.code == 0 and "maintenance" in diagnosis.out.lower(), diagnosis


def test_e_tune_resources_and_run_idle_job(machine, tmp_path, monkeypatch):
    from qqtools.plugins.qexp.agent.setup import initialize_machine, register_projects
    from tests.fixtures.qexp_fault_worlds import configure_idle_marker, shared_project_with_alias
    from tests.helpers.qexp.lifecycle import wait_until

    initialize_machine(machine, "g2")
    project, alias = shared_project_with_alias(tmp_path)
    register_projects(machine, [project])
    monkeypatch.chdir(alias)
    marker = configure_idle_marker(machine, tmp_path, monkeypatch)
    journey = Journey("cpus", "gpus", "up", "down", "ps")
    assert journey("down").code == 0
    assert journey("cpus", "2").code == 0
    assert journey("gpus", "1").code == 0
    result = journey("up", "--yes")
    assert result.code == 0, result.out + result.err
    observed = journey("ps")
    assert observed.code == 0 and "2" in observed.out and "GPU" in observed.out, observed
    assert "1" in journey("gpus").out
    assert "2" in journey("cpus").out
    wait_until("idle worker after tuning", marker.exists, timeout=90)


@pytest.mark.parametrize("sibling_enabled", [True, False])
def test_f6_broken_sibling_preserves_healthy_project_service(machine, tmp_path, monkeypatch, sibling_enabled):
    from qqtools.plugins.qexp.agent.setup import initialize_machine, initialize_project, register_projects
    from tests.fixtures.qexp_fault_worlds import configure_idle_marker, shared_project_with_alias
    from tests.helpers.qexp.lifecycle import wait_until

    initialize_machine(machine, "g2")
    healthy, alias = shared_project_with_alias(tmp_path)
    broken = tmp_path / "sibling"
    initialize_project(broken)
    register_projects(machine, [healthy, broken])
    if not sibling_enabled:
        from qqtools.plugins.qexp.agent.setup import set_project_enablement

        set_project_enablement(machine, broken, False)
    broken.rename(tmp_path / "unmounted")
    marker = configure_idle_marker(machine, tmp_path, monkeypatch)
    from qqtools.plugins.qexp import submit
    from qqtools.plugins.qexp.runtime.resources.cpu_lane import set_cpu_lane_capacity
    from qqtools.plugins.qexp.runtime.tasks import load_task

    set_cpu_lane_capacity(machine, capacity=1)
    cfg = next(b for b in machine.load_registry()[1] if b.shared_root.parent == healthy).root_config()
    task = submit(cfg, ["true"], requested_gpus=0, requested_cpus=1)
    journey = Journey("up", "doctor")
    result = journey("up", str(alias), "--yes")
    assert result.code == 0, result.out + result.err
    if sibling_enabled:
        assert str(broken) in result.out and "Idle Job" in result.out, result
    wait_until(
        "healthy task succeeds", lambda: load_task(cfg, task.task_id).state["projection"] == "succeeded", timeout=90
    )
    if sibling_enabled:
        assert not marker.exists()
    else:
        wait_until("healthy idle worker with disabled unmounted sibling", marker.exists, timeout=90)
    doctor = journey("doctor", str(alias))
    assert str(broken) in doctor.out, doctor


def test_f3_schema6_and_dirty_runtime_report_ordered_actions(machine, tmp_path, monkeypatch):
    from qqtools.plugins.qexp.agent.setup import initialize_machine, register_projects
    from qqtools.plugins.qexp.runtime.resources.reservations import active_reservations
    from qqtools.plugins.qexp.runtime.responsibility import responsibility_root
    from qqtools.plugins.qexp.runtime.responsibility_store import Ledger
    from tests.fixtures.qexp_fault_worlds import make_schema6_project, retain_terminal_attempt

    initialize_machine(machine, "g2")

    def leave_terminal_evidence(cfg):
        register_projects(machine, [cfg.project_root])
        (binding,) = machine.load_registry()[1]
        retain_terminal_attempt(machine, binding, monkeypatch)

    cfg = make_schema6_project(tmp_path, monkeypatch, before_downgrade=leave_terminal_evidence)
    (retained,) = active_reservations(machine.root)
    partition = machine.project_paths(retained["project_id"])["root"]
    ledger = Ledger(responsibility_root(partition))
    monkeypatch.chdir(cfg.project_root)
    diagnosis = Journey("doctor")("doctor")
    assert diagnosis.code == 1, diagnosis
    text = diagnosis.out.lower()
    assert "schema 6" in text and "recovery" in text and "reservation" in text, diagnosis
    hints = [line for line in text.splitlines() if line.startswith("next:")]
    assert "reservations" in hints[0] and "migrate" in hints[-1] and "--dry-run" in hints[-1]
    assert active_reservations(machine.root) == [retained] and ledger.lookup(retained["attempt_id"])


def test_f4_remote_lock_holder_has_bounded_external_guidance(tmp_path):
    import subprocess

    from tests.fixtures.qexp_fault_worlds import shared_project_with_alias

    project, alias = shared_project_with_alias(tmp_path)
    path = project / ".qexp/locks/schema.lock"
    holder = """import fcntl, json, select, sys
with open(sys.argv[1], 'w') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    json.dump({'holder': {'hostname': 'remote-g4', 'pid': 407}}, lock)
    lock.flush()
    print('locked', flush=True)
    select.select([sys.stdin], [], [], 8)
"""
    with subprocess.Popen(
        [sys.executable, "-c", holder, str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as proc:
        try:
            assert proc.stdout.readline().strip() == "locked"
            start = time.monotonic()
            result = Journey("doctor")("doctor", str(alias))
            assert time.monotonic() - start < 3
            assert result.code == 1 and all(
                word in result.out for word in (str(path), "remote-g4", "407", "holding node")
            ), result
        finally:
            proc.stdin.close()


def test_f5_aggregates_stale_maintenance_evidence(tmp_path):
    from qqtools.plugins.qexp import init_shared_root, submit
    from qqtools.plugins.qexp.commands.task import retry
    from qqtools.plugins.qexp.runtime.operation_store import write_active_operation
    from qqtools.plugins.qexp.runtime.paths import shared_paths
    from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
    from tests.fixtures.qexp_fault_worlds import shared_project_with_alias
    from tests.helpers.qexp.scheduling import authorize_launch, claim_task

    project, alias = shared_project_with_alias(tmp_path)
    root = project / ".qexp"
    paths = shared_paths(root)
    project_id = read_json(root / "project/identity.json")["project"]["project_id"]
    cfg = init_shared_root(root, "g2", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["true"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt and authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    retry(cfg, task.task_id, supersede_attempt=attempt.attempt_id)
    atomic_replace(
        paths["upgrade_journal"],
        {
            "upgrade": {
                "version": 1,
                "project_id": project_id,
                "shared_root": str(root),
                "migrations": {"resume-index": {"name": "resume-index", "state": "building", "phase": "build"}},
            }
        },
    )
    write_active_operation(
        cfg,
        "group_control",
        "remove",
        {
            "group_control": {
                "operation_id": "remove",
                "operation_type": "worker_remove",
                "state": "blocked",
                "group_name": "workers",
                "blocked_reason": "membership_uncertified",
            }
        },
    )
    report = Journey("doctor")("doctor", str(alias))
    assert report.code == 1, report
    assert all(
        word in report.out.lower() for word in ("building", "membership_uncertified", "superseded", attempt.attempt_id)
    ), report


def test_f8_clean_maintenance_after_all_projects_disabled(machine, tmp_path):
    from qqtools.plugins.qexp.agent.setup import (
        initialize_machine,
        initialize_project,
        register_projects,
        set_project_enablement,
    )

    initialize_machine(machine, "g2")
    projects = [tmp_path / name for name in ("first", "second")]
    for project in projects:
        initialize_project(project)
    register_projects(machine, projects)
    for project in projects:
        set_project_enablement(machine, project, False)
    result = Journey("doctor")("doctor", str(projects[0]))
    assert result.code == 0, result
    assert "0 Projects enabled" in result.out and "clean maintenance" in result.out and "stopped" in result.out


def test_doctor_fix_confirms_on_terminal_and_rechecks_after_repair(machine, stale_binding):
    binding, alias = stale_binding
    cli = Journey("doctor")
    record = binding.shared_root / "machines/g2/registration.json"
    before = record.read_bytes()
    for flags, tty, answers in (
        (("--json", "--yes"), True, ""),
        (("--no-input", "--yes"), True, ""),
        (("--yes",), False, ""),
        ((), True, "n\n"),
    ):
        declined = cli("doctor", str(alias), "--fix", *flags, tty=tty, answers=answers)
        assert declined.code != 0 and record.read_bytes() == before, declined
    fixed = cli("doctor", str(alias), "--fix", tty=True, answers="y\n")
    plain_out = re.sub(r"\x1b\[[0-9;]*m", "", fixed.out)
    assert fixed.code == 0 and "repair completed" in plain_out, fixed.out + fixed.err
    (current,) = machine.load_registry()[1]
    assert current.enabled and current.generation == binding.generation
    assert machine.registration_status(current)["write_eligible"]


def test_stopped_machine_rejects_orphan_reservation_in_clean_maintenance(machine, tmp_path):
    from qqtools.plugins.qexp.agent.setup import (
        initialize_machine,
        initialize_project,
        register_projects,
        set_project_enablement,
    )
    from qqtools.plugins.qexp.runtime.store import atomic_replace

    initialize_machine(machine, "g2")
    project = tmp_path / "training"
    initialize_project(project)
    register_projects(machine, [project])
    set_project_enablement(machine, project, False)
    active = machine.paths["cpu_active"] / "outside.json"
    atomic_replace(
        active, {"reservation": {"reservation_id": "outside", "project_id": "orphan", "task_id": "retained"}}
    )
    result = Journey("doctor")("doctor", str(project))
    assert result.code != 0 and "clean maintenance" not in result.out and "outside" in result.out
    assert active.exists()


def test_up_preserves_a_concurrent_disable_after_registration(machine, tmp_path, monkeypatch):
    from qqtools.plugins.qexp.agent.setup import initialize_machine, register_projects, set_project_enablement
    from qqtools.plugins.qexp.cli import lifecycle_porcelain
    from tests.fixtures.qexp_fault_worlds import shared_project_with_alias

    project, _ = shared_project_with_alias(tmp_path)
    initialize_machine(machine, "g2")

    def register_and_disable(*args, **kwargs):
        result = register_projects(*args, **kwargs)
        set_project_enablement(machine, project, False)
        return result

    monkeypatch.setattr(lifecycle_porcelain, "register_projects", register_and_disable)
    outcome = Journey("up")("up", str(project), "--yes")
    assert outcome.code == 1 and "changed" in outcome.err, outcome
    assert not machine.load_registry()[1][0].enabled and not machine.paths["pid"].exists()


def test_down_completes_machine_census_across_partition_pages(machine, tmp_path):
    from qqtools.plugins.qexp.agent.setup import initialize_machine, initialize_project, register_projects

    initialize_machine(machine, "g2")
    project = tmp_path / "training"
    initialize_project(project)
    register_projects(machine, [project])
    for index in range(64):
        (machine.paths["projects"] / f"empty-{index}").mkdir(parents=True)
    result = Journey("down")("down", str(project), "--wait", "--stop-agent")
    assert result.code == 0, result.out + result.err
    assert "stopped" in result.out.lower()


def test_doctor_fix_aborts_when_shared_findings_change_during_confirmation(machine, stale_binding, monkeypatch):
    from qqtools.plugins.qexp.cli import lifecycle_doctor
    from qqtools.plugins.qexp.runtime.paths import shared_paths
    from qqtools.plugins.qexp.runtime.store import atomic_replace

    binding, alias = stale_binding
    record = binding.shared_root / "machines/g2/registration.json"
    before = record.read_bytes()

    def confirm(*args, **kwargs):
        active = shared_paths(binding.shared_root)["group_control_active"] / "remove.json"
        atomic_replace(
            active,
            {
                "group_control": {
                    "operation_id": "remove",
                    "operation_type": "worker_remove",
                    "state": "blocked",
                    "blocked_reason": "membership_uncertified",
                    "group_name": "workers",
                }
            },
        )
        return True

    monkeypatch.setattr(lifecycle_doctor, "ask_yes_no", confirm)
    result = Journey("doctor")("doctor", str(alias), "--fix", tty=True)
    assert result.code == 1 and "changed during confirmation" in result.out, result
    assert before == record.read_bytes() and not machine.load_registry()[1][0].enabled


def test_down_replays_interrupted_terminal_ledger_handoff(machine, tmp_path, monkeypatch):
    from qqtools.plugins.qexp.agent.helpers import _binding_config
    from qqtools.plugins.qexp.agent.setup import initialize_machine, register_projects, set_project_enablement
    from qqtools.plugins.qexp.authority import AuthoritySupervisor
    from qqtools.plugins.qexp.runtime.responsibility import responsibility_root
    from qqtools.plugins.qexp.runtime.responsibility_store import Ledger, Unavailable
    from tests.fixtures.qexp_fault_worlds import retain_terminal_attempt, shared_project_with_alias

    initialize_machine(machine, "g2")
    project, _ = shared_project_with_alias(tmp_path)
    register_projects(machine, [project])
    (binding,) = machine.load_registry()[1]
    attempt = retain_terminal_attempt(machine, binding, monkeypatch)
    set_project_enablement(machine, project, False)
    cfg = _binding_config(machine, binding)
    ledger = Ledger(responsibility_root(cfg.runtime_root))
    supervisor = AuthoritySupervisor(cfg, reservation_runtime_root=machine.root)
    try:
        entry = ledger.lookup(attempt.attempt_id)
        request = supervisor._cleanup_request_for_membership(entry)
        assert request is not None

        def interrupt_after_journal(*args):
            raise OSError("interrupted handoff")

        with monkeypatch.context() as patch:
            patch.setattr(ledger, "_apply", interrupt_after_journal)
            with pytest.raises(Unavailable, match="interrupted handoff"):
                ledger.handoff(attempt.attempt_id, entry["generation"], cleanup_receipt=request.receipt)
    finally:
        supervisor.close()
    assert list(ledger.root.glob("*/pending"))
    result = Journey("down")("down", str(project), "--wait", "--stop-agent")
    assert result.code == 0, result.out + result.err
    assert not list(ledger.root.glob("*/pending")) and not ledger.has_members()


def test_up_init_previews_before_confirm_and_healthy_up_skips_redundant_prompt(machine, tmp_path):
    project = tmp_path / "fresh_up_proj"
    project.mkdir()
    journey = Journey("up", "down")

    # Preview-before-confirm: declining or omitting --yes in non-interactive mode must not create .qexp.
    denied = journey("up", str(project), "--init", "--no-input")
    assert denied.code != 0
    assert not (project / ".qexp").exists()

    declined = journey("up", str(project), "--init", tty=True, answers="n\n")
    assert declined.code != 0
    assert not (project / ".qexp").exists()

    # Confirming initializes .qexp, initializes machine if needed, registers project, and starts agent.
    created = journey("up", str(project), "--init", tty=True, answers="y\n")
    assert created.code == 0, created.out + created.err
    assert (project / ".qexp").is_dir()

    # Subsequent `qexp up` when already registered, enabled, and agent healthy skips prompt even without --yes.
    healthy_again = journey("up", str(project), "--no-input")
    assert healthy_again.code == 0, healthy_again.out + healthy_again.err
    assert "ready" in healthy_again.out

    stopped = journey("down", str(project), "--wait", "--stop-agent")
    assert stopped.code == 0, stopped.out + stopped.err


def test_doctor_yes_does_not_select_an_inferred_repair(machine, stale_binding, monkeypatch):
    binding, alias = stale_binding
    monkeypatch.chdir(alias)
    cli = Journey("doctor")
    record = binding.shared_root / "machines/g2/registration.json"
    before = record.read_bytes()
    # Inferred target requires confirmation even with -y.
    result = cli("doctor", "--fix", "-y", tty=True, answers="n\n")
    assert result.code == 1 and "Repair target:" in result.err and record.read_bytes() == before, result
    # Explicit target still requires confirmation with -y when repair would start a stopped machine agent.
    declined_start = cli("doctor", "--fix", "-p", str(alias), "-y", tty=True, answers="n\n")
    assert declined_start.code == 1 and "MACHINE-WIDE EFFECT" in declined_start.err and record.read_bytes() == before, (
        declined_start
    )
    confirmed_start = cli("doctor", "--fix", "-p", str(alias), "-y", tty=True, answers="y\n")
    assert confirmed_start.code == 0 and machine.registration_status(machine.load_registry()[1][0])["write_eligible"], (
        confirmed_start.out + confirmed_start.err
    )
