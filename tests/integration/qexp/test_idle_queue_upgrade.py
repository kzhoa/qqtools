"""QQTOOLS-COMPAT-0038: rolling recovery of read-only Idle Job requests from 70a7c1b0.

Use pytest -o pythonpath=/path/to/70a7c1b0/src for the outgoing controller.
Fresh workers and agents inherit the installed candidate via PYTHONPATH.
"""

import array
import hashlib
import json
import multiprocessing
import os
import shlex
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.idle_job import IdleJobSupervisor, idle_job_status
from qqtools.plugins.qexp.agent.idle_job_config import load_idle_job_config, set_idle_job_config
from qqtools.plugins.qexp.agent.idle_job_effects import prepare_idle_job
from qqtools.plugins.qexp.agent.idle_job_process import current_boot_id
from qqtools.plugins.qexp.agent.idle_job_status import state_path, status_path, validate_state
from qqtools.plugins.qexp.agent.project_io import executor as executor_module
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
from qqtools.plugins.qexp.agent.project_io.pool import ProjectIOWorker
from qqtools.plugins.qexp.agent.project_io.protocol import ProjectIOProcess
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.infrastructure.process import process_start_time_ticks
from qqtools.plugins.qexp.runtime.paths import attempt_path
from qqtools.plugins.qexp.runtime.records import utc_now
from qqtools.plugins.qexp.runtime.resources.idle_job import idle_job_guard, read_idle_job_ownership
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task
from tests.helpers.qexp.lifecycle import LifecycleBranch, LifecycleLab, wait_until
from tests.helpers.qexp.resources import track_and_shutdown_project_io_executors

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]

PROBE = "idle_job_probe"
GUARD = "idle_decision_guard"


@pytest.fixture(autouse=True)
def _cleanup(monkeypatch):
    yield from track_and_shutdown_project_io_executors(monkeypatch)


@pytest.fixture
def machine(tmp_path):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "test-machine", agent_mode="daemon")
    return runtime


def _old_request(executor, operation, binding=None):
    # Freeze the old controller payloads independently of its retired clients.
    revision, _ = executor.runtime.load_registry()
    parameters = {}
    if operation == PROBE:
        parameters = {
            "machine_name": binding.machine_name,
            "probe_state": {"scheduling_model": "ranked_queue_v1", "continuation": None},
            "gpu_capacity": 1,
            "cpu_capacity": 1,
        }
    else:
        binding = SimpleNamespace(
            project_id="@idle-decision", registration_generation=executor.runtime_id, shared_root=executor.root
        )
    return executor._prepare_request(binding, revision, operation, parameters, source_revisions=None)


@pytest.fixture(params=[PROBE, GUARD])
def stranded(machine, tmp_path, request):
    binding = None
    if request.param == PROBE:
        cfg = init_shared_root(tmp_path / "project" / ".qexp", "test-machine")
        binding = machine.add_binding(cfg.shared_root, cfg.machine_name)
    executor = ProjectIOExecutor(machine)
    executor.begin_epoch()
    return executor, _old_request(executor, request.param, binding)


def _assert_stale(executor, request):
    assert executor.unresolved_requests() == ()
    assert executor._find_resolution(request.request_id, request)[0] == "stale"
    assert executor.consume(request.request_id, request) is None
    wait_until("old pool exited", lambda: executor.poll()["free_slot_count"] == 4)


def test_old_controller_wire_runs_in_fresh_worker(stranded, monkeypatch):
    executor, request = stranded
    if request.operation_kind == GUARD:
        client, worker = socket.socketpair(type=socket.SOCK_SEQPACKET)
        with client, worker:
            client.settimeout(10)

            def dispatch(pool_worker, request_id, flags, *_):
                packet = json.dumps({"request_id": request_id, "flags": flags}, separators=(",", ":")).encode("ascii")
                rights = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [worker.fileno()]))]
                assert pool_worker.channel.sendmsg([packet], rights) == len(packet)

            monkeypatch.setattr(ProjectIOWorker, "dispatch", dispatch)
            assert executor.start(request.request_id)
            worker.close()
            assert client.recv(128) == b"ready"
            client.sendall(b"check")
            assert client.recv(128) == b"ok:" + hashlib.sha256(b"[]").hexdigest().encode()
    else:
        assert executor.start(request.request_id)
    deadline = time.monotonic() + 10
    while True:
        executor.poll()
        result = executor.consume(request.request_id, request)
        if result is not None:
            break
        assert time.monotonic() < deadline
        time.sleep(0.02)
    assert result.status == "completed"
    if request.operation_kind == GUARD:
        assert result.evidence == {"closed": True}
    else:
        assert result.evidence["state"] == "quiescent"


def test_restart_replays_stale_archive_after_crash_before_unlink(stranded, monkeypatch):
    executor, request = stranded
    path = executor._record_path("requests", request.request_id)
    partial = executor.paths["project_io_results"] / f".{path.name}.abcd1234"
    partial.write_bytes(b'{"project_io_result":')
    unlink = executor_module._durable_unlink

    def interrupt(target):
        if target == path:
            raise OSError("crash after stale archive")
        unlink(target)

    with monkeypatch.context() as patch:
        patch.setattr(executor_module, "_durable_unlink", interrupt)
        executor.begin_epoch()
    assert path.exists() and not partial.exists()
    assert executor._find_resolution(request.request_id, request) == ("stale", None)
    archives = list(executor.paths["project_io_resolved"].iterdir())
    assert len(archives) == 1
    executor.begin_epoch()
    _assert_stale(executor, request)
    assert list(executor.paths["project_io_resolved"].iterdir()) == archives


def test_old_epoch_tracks_unknown_and_matching_worker_until_verified_exit(stranded, monkeypatch):
    executor, request = stranded
    with subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE) as child:
        try:
            process = ProjectIOProcess(
                request, child.pid, process_start_time_ticks(child.pid), request.prepared_at, "running"
            )
            path = executor._record_path("processes", request.request_id)
            atomic_replace(path, process.to_dict())
            with monkeypatch.context() as patch:
                patch.setattr(executor_module, "inspect_process_identity", lambda *_: "unverified")
                executor.begin_epoch()
                assert executor.poll()["exit_unverified_worker_count"] == 1
                assert executor.unresolved_requests() == (request,)
            executor.poll()
            assert child.poll() is None and path.exists()
            assert executor.unresolved_requests() == (request,)
            assert executor._find_resolution(request.request_id, request) is None
        finally:
            child.stdin.close()
            child.wait(timeout=5)
    executor.poll()
    _assert_stale(executor, request)


def test_reused_pid_does_not_pin_an_old_request(stranded):
    executor, request = stranded
    pid = os.getpid()
    process = ProjectIOProcess(request, pid, process_start_time_ticks(pid) + 1, request.prepared_at, "running")
    atomic_replace(executor._record_path("processes", request.request_id), process.to_dict())
    executor.begin_epoch()
    _assert_stale(executor, request)


def test_training_survives_restart_with_stranded_idle_requests(machine, tmp_path):
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "test-machine")
    binding = machine.add_binding(cfg.shared_root, cfg.machine_name)
    marker = tmp_path / "started"
    finish = tmp_path / "finish"
    script = """
import time
from pathlib import Path
with Path("started").open("a") as stream:
    stream.write("1")
deadline = time.monotonic() + 60
while not Path("finish").exists():
    assert time.monotonic() < deadline
    time.sleep(0.05)
"""
    task = submit(cfg, [sys.executable, "-c", script], working_dir=tmp_path, requested_gpus=1)
    lab = LifecycleLab(machine, [0])
    lab.add_branch(LifecycleBranch("training", cfg, task, marker))
    try:
        lab.start_agent()
        lab.wait_running(timeout=30)
        attempt_id = load_task(cfg, task.task_id).attempt_control["current_attempt_id"]
        lab.stop_agent()
        old = ProjectIOExecutor(machine)
        old.begin_epoch()
        requests = [_old_request(old, PROBE, binding), _old_request(old, GUARD)]
        old._close_pool()
        lab.start_agent()
        lab.wait_running(timeout=30)
        finish.touch()
        lab.wait_terminal({"training": "succeeded"}, timeout=30)
        terminal = load_task(cfg, task.task_id)
        assert terminal.attempt_control["next_attempt_number"] == 2
        assert marker.read_text() == "1"
        assert attempt_id is not None
        attempt = read_json(attempt_path(cfg.shared_root, task.task_id, 1))["attempt"]
        assert attempt["attempt_id"] == attempt_id
        assert attempt["result"]["exit_code"] == 0
        lab.restart_agent()
        lab.wait_terminal({"training": "succeeded"}, timeout=30)
        assert read_json(attempt_path(cfg.shared_root, task.task_id, 1))["attempt"] == attempt
        assert marker.read_text() == "1"
        for request in requests:
            assert old._find_resolution(request.request_id, request)[0] == "stale"
    finally:
        finish.touch()
        lab.close()


def _publish_prepared_owner(root):
    runtime = MachineRuntime(root)
    config = load_idle_job_config(runtime)
    with idle_job_guard(root):
        outcome = prepare_idle_job(
            root,
            runtime.instance_id,
            config,
            (0,),
            current_boot_id(),
            observation_key="old-census",
            idle_since=0.0,
        )
        assert outcome.error is None, outcome


def test_prepared_owner_is_reconciled_without_replaying_permission_on_rollback(machine, tmp_path):
    marker = tmp_path / "command-ran"
    set_idle_job_config(
        machine,
        enabled=True,
        command=shlex.join([sys.executable, "-c", f"from pathlib import Path; Path({str(marker)!r}).touch()"]),
        idle_delay_seconds=90,
    )
    # Exit between intent/ownership publication and guardian spawn.
    controller = multiprocessing.get_context("spawn").Process(target=_publish_prepared_owner, args=(machine.root,))
    controller.start()
    try:
        controller.join(10)
        assert controller.exitcode == 0
    finally:
        if controller.is_alive():
            controller.kill()
            controller.join(5)
    owner = read_idle_job_ownership(machine.root)
    assert owner["phase"] == "prepared"
    assert owner["version"] == 2
    lab = LifecycleLab(machine, [0])
    try:
        lab.start_agent()
        wait_until("prepared ownership reconciled", lambda: read_idle_job_ownership(machine.root) is None, timeout=15)
        wait_until("fresh delay", lambda: idle_job_status(machine)["reason"] == "idle_delay", timeout=15)
        assert not marker.exists()
        lab.stop_agent()
        state = validate_state(read_json(state_path(machine.root)))
        assert state["failure_count"] == 0
        # The prior package must read the new local records without inheriting an elapsed permit.
        rollback = IdleJobSupervisor(machine)
        assert not rollback._state_corrupt
        assert rollback._state.interval.since is None
        assert read_idle_job_ownership(machine.root) is None
    finally:
        lab.close()


def test_prior_guard_diagnostic_is_readable(machine):
    set_idle_job_config(machine, enabled=True, command="true", idle_delay_seconds=90)
    observed = utc_now()
    detail = {
        "code": "demand_census_unknown",
        "reason": "lock_busy",
        "agent_instance_id": "old-agent",
        "observed_at": observed,
        "since": observed,
        "project_count": 0,
        "projects": [],
    }
    status = {
        "version": 1,
        "state": "waiting",
        "reason": "unknown_demand",
        "configured_gpu_ids": None,
        "resolved_gpu_ids": [0],
        "process": None,
        "started_at": None,
        "last_exit_reason": None,
        "next_retry_at": None,
        "log_path": None,
        "config_revision": 1,
        "supervision_active": True,
        "runtime_id": machine.instance_id,
        "failure_count": 0,
    }
    atomic_replace(status_path(machine.root), {"idle_job_status": status, "idle_job_demand_detail": detail})
    assert idle_job_status(machine)["demand_detail"] == detail
