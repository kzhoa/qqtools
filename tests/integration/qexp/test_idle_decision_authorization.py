"""Exercise Idle Job authorization with real local admission and process ownership."""

import multiprocessing
import sys
import threading
import time
from contextlib import contextmanager

import pytest

from qqtools.plugins.qexp.agent import idle_job_authorization, idle_job_effects, idle_job_integration, idle_job_process
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.idle_job import IdleJobSupervisor
from qqtools.plugins.qexp.agent.idle_job_config import set_idle_job_config
from qqtools.plugins.qexp.agent.idle_job_observation import DemandObservation
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.gpu_policy import GpuDiscovery, GpuReservationPolicy
from qqtools.plugins.qexp.runtime.resources import cpu_lane, reservations
from tests.helpers.qexp.idle_supervision import idle_view

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


@contextmanager
def held_briefly(lock, *, timeout=1.0):
    acquired = threading.Event()
    release = threading.Event()

    def hold():
        with lock:
            acquired.set()
            release.wait(timeout)

    thread = threading.Thread(target=hold)
    thread.start()
    try:
        assert acquired.wait(2)
        yield
    finally:
        release.set()
        thread.join(2)
        assert not thread.is_alive()


@pytest.fixture
def decision(tmp_path, request):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "test-machine", agent_mode="daemon")
    scenario = getattr(request, "param", None)
    project_count = {"registered": 1, "two_projects": 2, "five_projects": 5}.get(scenario, 0)
    command = f'{sys.executable} -c "import time; time.sleep(90)"'
    if project_count == 2:
        command = f"{sys.executable} -c \"from pathlib import Path; Path('command-ran').touch()\""
    set_idle_job_config(
        runtime,
        enabled=True,
        command=command.replace("command-ran", str(tmp_path / "command-ran")),
        idle_delay_seconds=60,
        stop_timeout_seconds=0.2,
    )
    now = [0.0]
    supervisor = IdleJobSupervisor(runtime, monotonic=lambda: now[0])
    executor = ProjectIOExecutor(runtime)
    runtime.project_io_executor = executor
    policy = GpuReservationPolicy(GpuDiscovery((0,), "available"), None, "unset")
    gpu_observation = (policy, idle_view(supervisor, policy))
    for number in range(project_count):
        from qqtools.plugins.qexp import init_shared_root

        project = init_shared_root(tmp_path / f"project-{number}" / ".qexp", "test-machine")
        runtime.add_binding(project.shared_root, project.machine_name)

    def tick(training="quiet"):
        return idle_job_integration.advance_machine_idle_job(
            supervisor,
            training=training,
            gpu_observation=gpu_observation,
            instance_id="test",
            enablement_converged=True,
            partition_observation="clear",
        )

    try:
        # Establish the countdown before injecting a fault. A late local read
        # must leave no credit and can only be retried on a fresh turn.
        deadline = time.monotonic() + 5
        while (status := tick())["reason"] != "idle_delay":
            assert status["reason"] == "unknown_demand", status
            assert supervisor._state.interval.since is None
            assert time.monotonic() < deadline, status
            time.sleep(0.01)
        yield runtime, executor, supervisor, now, tick
    finally:
        supervisor.shutdown()
        executor.shutdown()


def _advance_toward_launch(tick, now):
    status = tick()
    if status["reason"] == "idle_delay":
        now[0] += 60
    return status


def wait_for_running(tick, now, *, timeout):
    deadline = time.monotonic() + timeout
    while (status := _advance_toward_launch(tick, now))["state"] != "running":
        assert time.monotonic() < deadline, status
        time.sleep(0.01)


@pytest.mark.parametrize(
    ("running", "pulse"),
    [(False, False), (True, True)],
    ids=["waiting-sustained", "running-pulse"],
)
def test_handoff_after_quiet_invalidates_the_actual_decision(decision, monkeypatch, running, pulse):
    runtime, _, supervisor, now, tick = decision
    now[0] = 60
    if running:
        wait_for_running(tick, now, timeout=10)
    original = supervisor.tick

    def interleave(*args, **kwargs):
        key = ("project", "attempt")
        runtime.pending_launch_handoffs[key] = object()
        if pulse:
            del runtime.pending_launch_handoffs[key]
        return original(*args, **kwargs)

    monkeypatch.setattr(supervisor, "tick", interleave)
    status = tick()
    assert status["state"] in {"waiting", "stopping"}
    assert status["reason"] == "unknown_demand"


@pytest.mark.parametrize("running", [False, True])
def test_contended_final_machine_fence_returns_without_waiting(decision, running):
    from qqtools.plugins.qexp.runtime.resources.idle_job import idle_job_guard

    runtime, _, supervisor, now, tick = decision
    now[0] = 60
    if running:
        wait_for_running(tick, now, timeout=5)
    with held_briefly(idle_job_guard(runtime.root)):
        started = time.monotonic()
        status = tick()
        assert time.monotonic() - started < 0.15
        assert status["state"] == ("blocked" if running else "waiting")
    assert supervisor._state.interval.since is None
    if running:
        assert tick()["state"] == "stopping"
    else:
        assert tick()["reason"] == "idle_delay"


def test_decision_skips_slow_transport_reconciliation(decision, monkeypatch):
    _, executor, _, now, tick = decision
    reconciliations = []
    original = executor._reconcile_locked

    def slow_reconcile(**kwargs):
        reconciliations.append(None)
        time.sleep(0.080)
        return original(**kwargs)

    monkeypatch.setattr(executor, "_reconcile_locked", slow_reconcile)
    now[0] = 59
    started = time.monotonic()
    assert tick()["reason"] == "idle_delay"
    assert time.monotonic() - started < 0.15
    assert not reconciliations


def _submit_during_local_read(configs, ready, begin):
    from qqtools.plugins.qexp import submit

    ready.set()
    if not begin.wait(30):
        raise TimeoutError("the local read never began")

    for cfg in configs:
        submit(cfg, ["true"], requested_gpus=1, working_dir=cfg.project_root)


@pytest.fixture
def waiting_submitter(decision):
    """Time Project writes during the stalled read, excluding interpreter startup."""
    runtime = decision[0]
    configs = [binding.root_config() for binding in runtime.load_registry()[1]]
    ctx = multiprocessing.get_context("spawn")
    ready, begin = ctx.Event(), ctx.Event()
    writer = ctx.Process(target=_submit_during_local_read, args=(configs, ready, begin))
    writer.start()
    try:
        assert ready.wait(15), "submitter did not initialize"
        yield writer, begin
    finally:
        if writer.is_alive():
            writer.kill()
            writer.join(3)
        writer.close()


def test_unknown_config_read_keeps_machine_guard_available_to_training(decision, monkeypatch):
    from qqtools.plugins.qexp.runtime.resources.idle_job import idle_job_guard

    runtime, _, supervisor, _, _ = decision
    reader = supervisor._load_config
    availability = []

    def check_machine_guard():
        with idle_job_guard(runtime.root, blocking=False) as acquired:
            availability.append(acquired)
        return reader()

    monkeypatch.setattr(supervisor, "_load_config", check_machine_guard)
    assert supervisor.tick(DemandObservation("unknown"))["reason"] == "unknown_demand"
    assert availability == [True]


def test_unavailable_gpu_stop_does_not_wait_for_machine_guard(decision):
    from qqtools.plugins.qexp.runtime.resources.idle_job import idle_job_guard

    runtime, _, supervisor, _, tick = decision
    set_idle_job_config(runtime, gpu_ids=(1,))
    with held_briefly(idle_job_guard(runtime.root), timeout=0.32):
        start = time.monotonic()
        assert tick()["state"] == "blocked"
        assert time.monotonic() - start < 0.15
        assert supervisor._state.interval.since is None
    assert tick()["reason"] == "gpu_policy_unavailable"


def test_unowned_deferred_disable_does_not_override_current_unknown(decision):
    from qqtools.plugins.qexp.runtime.resources.idle_job import idle_job_guard

    runtime, _, supervisor, _, _ = decision
    set_idle_job_config(runtime, enabled=False)
    with held_briefly(idle_job_guard(runtime.root), timeout=0.32):
        assert supervisor.tick(DemandObservation("unknown"))["state"] == "blocked"
    set_idle_job_config(runtime, enabled=True)
    status = supervisor.tick(DemandObservation("unknown"))
    assert (status["state"], status["reason"]) == ("waiting", "unknown_demand")


def _submit_and_cancel_every_project(configs, runtime_root, working_dir):
    from qqtools.plugins.qexp import submit
    from qqtools.plugins.qexp.commands.task import cancel

    for cfg in configs:
        task = submit(cfg, ["true"], requested_gpus=1, working_dir=working_dir)
        cancel(cfg, task.task_id, reservation_runtime_root=runtime_root)


@pytest.mark.parametrize("decision", ["two_projects"], indirect=True)
@pytest.mark.parametrize(
    "read", ["intent", "stop", "ownership", "config", "demand", "reservation", "gpu_policy", "cpu_reservations"]
)
def test_remote_submit_completes_while_final_local_read_is_stalled(
    decision, waiting_submitter, tmp_path, monkeypatch, read
):
    from qqtools.plugins.qexp.agent import idle_job

    runtime, _, supervisor, now, tick = decision
    writer, begin = waiting_submitter
    now[0] = 60
    deadline = time.monotonic() + 10
    while supervisor._preparation is None:
        status = _advance_toward_launch(tick, now)
        assert time.monotonic() < deadline, status
    observed = threading.Event()
    writer_done = threading.Event()
    writer_result = []

    def stall():
        if observed.is_set():
            return
        observed.set()
        try:
            begin.set()
            writer.join(5)
            # Even a fast remote commit must keep this local read past its deadline.
            time.sleep(2 * idle_job.IDLE_DECISION_SECONDS)
            writer_result.append(writer.exitcode)
        finally:
            writer_done.set()

    target, name = {
        "intent": (idle_job_effects.PreparedIdleJob, "intent_matches"),
        "stop": (idle_job_effects, "read_stop_reason"),
        "ownership": (idle_job, "read_idle_job_ownership"),
        "config": (supervisor, "_load_config"),
        "demand": (idle_job, "read_idle_job_demand"),
        "reservation": (reservations, "_reservation_values"),
        "gpu_policy": (idle_job, "resolve_gpu_policy"),
        "cpu_reservations": (cpu_lane, "_snapshot_locked"),
    }[read]
    original = getattr(target, name)

    def delayed(*args, **kwargs):
        stall()
        return original(*args, **kwargs)

    if read in {"intent", "stop"}:
        monkeypatch.setattr(target, name, delayed)
    else:
        observe = supervisor._observe_local_idle_locked

        def observe_with_delay(*args, **kwargs):
            with monkeypatch.context() as inject:
                inject.setattr(target, name, delayed)
                return observe(*args, **kwargs)

        monkeypatch.setattr(supervisor, "_observe_local_idle_locked", observe_with_delay)
    while not observed.is_set():
        status = tick()
        assert time.monotonic() < deadline, status
    from qqtools.plugins.qexp.runtime.resources.idle_job import idle_job_guard

    assert not writer_done.is_set(), "tick waited for the stalled read"
    with idle_job_guard(runtime.root, blocking=False) as training:
        assert training
    assert writer_done.wait(8)
    assert writer_result == [0], "training commit waited for the local read"
    assert supervisor._state.interval.since is None
    assert not (tmp_path / "command-ran").exists()


@pytest.mark.parametrize("decision", ["two_projects"], indirect=True)
@pytest.mark.parametrize("stage", ["file_fsync", "directory_fsync"])
def test_remote_training_commits_during_ownership_persistence(decision, tmp_path, monkeypatch, stage):
    import os
    import posix

    from qqtools.plugins.qexp.runtime.resources import idle_job as admission

    monkeypatch.setattr(os, "fsync", posix.fsync)
    runtime, _, supervisor, now, tick = decision
    configs = [binding.root_config() for binding in runtime.load_registry()[1]]
    writer = multiprocessing.get_context("spawn").Process(
        target=_submit_and_cancel_every_project, args=(configs, runtime.root, tmp_path)
    )
    observed = []
    replace = admission.atomic_replace

    def publish(path, payload):
        if observed or path.name != "ownership.json":
            return replace(path, payload)

        def barrier(step):
            if step == stage:
                observed.append(path.exists())
                writer.start()
                try:
                    writer.join(8)
                    assert writer.exitcode == 0, "training writer could not finish while publication was paused"
                finally:
                    if writer.is_alive():
                        writer.kill()
                        writer.join(3)
                assert not (tmp_path / "command-ran").exists()

        return replace(path, payload, io_step_observer=barrier)

    monkeypatch.setattr(admission, "atomic_replace", publish)
    now[0] = 60
    assert tick()["reason"] == "preparing"
    assert observed == [stage == "directory_fsync"]
    assert not (tmp_path / "command-ran").exists()


def _acquire_training_lock(root):
    from qqtools.plugins.qexp.runtime.locks import schema_reader_lock

    with schema_reader_lock(root, blocking=False) as acquired:
        assert acquired


@pytest.mark.parametrize("decision", ["registered"], indirect=True)
@pytest.mark.parametrize("stage", ["spawn", "launch_status", "running_status", "failure_cleanup"])
def test_local_side_effects_release_project_exclusion(decision, monkeypatch, stage):

    runtime, _, supervisor, now, tick = decision
    root = runtime.load_registry()[1][0].shared_root
    checked = []

    def barrier():
        if checked:
            return
        writer = multiprocessing.get_context("spawn").Process(target=_acquire_training_lock, args=(root,))
        writer.start()
        try:
            writer.join(15)
            assert writer.exitcode == 0
        finally:
            if writer.is_alive():
                writer.kill()
                writer.join(3)
        checked.append(True)

    original_spawn = idle_job_effects.spawn_idle_job

    def spawn(*args, **kwargs):
        if stage == "spawn":
            barrier()
        if stage == "failure_cleanup":
            raise idle_job_process.IdleJobSpawnFailed("injected spawn failure")
        return original_spawn(*args, **kwargs)

    monkeypatch.setattr(idle_job_effects, "spawn_idle_job", spawn)
    from qqtools.plugins.qexp.agent import idle_job_reporting

    publish = idle_job_reporting.atomic_replace

    def publish_with_barrier(path, envelope, **kwargs):
        reason = envelope["idle_job_status"]["reason"]
        if (stage, reason) in {("launch_status", "preparing"), ("running_status", "running")}:
            barrier()
        return publish(path, envelope, **kwargs)

    monkeypatch.setattr(idle_job_reporting, "atomic_replace", publish_with_barrier)
    cleanup = supervisor._preparation_failed_locked

    def clean_failed(error):
        barrier()
        return cleanup(error)

    if stage == "failure_cleanup":
        monkeypatch.setattr(supervisor, "_preparation_failed_locked", clean_failed)
    now[0] = 60
    deadline = time.monotonic() + 15
    while not checked:
        status = _advance_toward_launch(tick, now)
        assert time.monotonic() < deadline, status
        time.sleep(0.01)


@pytest.mark.parametrize("decision", ["registered"], indirect=True)
def test_training_commit_to_reservation_timeline(decision, tmp_path, monkeypatch, record_property):
    from qqtools.plugins.qexp import submit
    from qqtools.plugins.qexp.runtime import submission
    from qqtools.plugins.qexp.runtime.resources.idle_job import read_idle_job_ownership
    from qqtools.plugins.qexp.runtime.resources.reservations import reserve

    runtime, _, supervisor, now, tick = decision
    now[0] = 60
    timeout = time.monotonic() + 8
    while (status := tick())["state"] != "running":
        if status["reason"] == "idle_delay":
            now[0] += 60
        assert time.monotonic() < timeout, status
        time.sleep(0.01)
    marks = {}
    write = submission._submission_atomic_writer
    request_stop = idle_job_effects.request_idle_job_stop

    def writer(path, envelope, **kwargs):
        result = write(path, envelope, **kwargs)
        if envelope.get("submission", {}).get("state") == "committed":
            marks.setdefault("commit", time.monotonic())
        return result

    def stop(directory, reason):
        marks.setdefault("observed", time.monotonic())
        request_stop(directory, reason)
        marks.setdefault("stop", time.monotonic())

    monkeypatch.setattr(submission, "_submission_atomic_writer", writer)
    monkeypatch.setattr(idle_job_effects, "request_idle_job_stop", stop)
    cfg = runtime.load_registry()[1][0].root_config()
    marks["attempt"] = time.monotonic()
    task = submit(cfg, ["true"], requested_gpus=1, working_dir=tmp_path)
    marks["due"] = time.monotonic() + 0.02
    time.sleep(0.025)
    marks["start"] = time.monotonic()
    tick("busy")
    assert "stop" in marks, "first busy decision must revoke"
    while read_idle_job_ownership(runtime.root) is not None:
        supervisor.tick(DemandObservation("busy"))
        assert time.monotonic() < timeout
        time.sleep(0.01)
    marks["cleaned"] = time.monotonic()
    assert reserve(runtime.root, task.task_id, [0])["reservation"]["task_id"] == task.task_id
    marks["reserved"] = time.monotonic()
    order = ("attempt", "commit", "due", "start", "observed", "stop", "cleaned", "reserved")
    assert [marks[k] for k in order] == sorted(marks.values())
    record_property("submission_operation", task.submission_operation_id)
    for earlier, later in zip(order, order[1:]):
        record_property(f"{earlier}_to_{later}_seconds", marks[later] - marks[earlier])


@pytest.mark.parametrize("decision", ["five_projects"], indirect=True)
@pytest.mark.parametrize("overdue", [False, True], ids=["four_occupied", "two_overdue"])
def test_training_arrival_stops_locally_without_a_project_slot(decision, tmp_path, monkeypatch, overdue):
    import signal

    from qqtools.plugins.qexp import submit
    from qqtools.plugins.qexp.agent.project_io.protocol import PROJECT_IO_OVERDUE_SECONDS
    from qqtools.plugins.qexp.runtime.resources.idle_job import read_idle_job_ownership
    from qqtools.plugins.qexp.runtime.resources.reservations import reserve

    runtime, executor, supervisor, now, tick = decision

    now[0] = 60
    wait_for_running(tick, now, timeout=8)
    executor.begin_epoch()
    end = time.monotonic() + 8
    revision, bindings = runtime.load_registry()
    owner = read_idle_job_ownership(runtime.root)
    stopped = []
    try:
        count = 2 if overdue else 4
        for binding in bindings[:count]:
            request = executor.prepare_validate_binding(binding, revision)
            executor.start(request.request_id)
            process = executor._children[request.request_id]
            process.send_signal(signal.SIGSTOP)
            stopped.append(process)
        task = submit(bindings[-1].root_config(), ["true"], requested_gpus=1, working_dir=tmp_path)
        with monkeypatch.context() as age:
            if overdue:
                future = time.time() + PROJECT_IO_OVERDUE_SECONDS + 1
                age.setattr(time, "time", lambda: future)
            status = executor.status_view()
            assert status["overdue_worker_count"] == (2 if overdue else 0)
            assert status["free_slot_count"] == 4 - count
            started = time.monotonic()
            result = tick("busy")
            assert result["state"] == "stopping", result
            assert time.monotonic() - started < 0.25
            revoked = read_idle_job_ownership(runtime.root)
            assert (revoked["instance_id"], revoked["phase"]) == (owner["instance_id"], "stopping")
            assert (runtime.root / "idle-job" / "instances" / owner["instance_id"] / "stop.json").is_file()
        while read_idle_job_ownership(runtime.root) is not None:
            supervisor.tick(DemandObservation("busy"))
            assert time.monotonic() < end
            time.sleep(0.01)
        assert reserve(runtime.root, task.task_id, [0])["reservation"]["task_id"] == task.task_id
        assert all(p.poll() is None for p in stopped)
    finally:
        for process in stopped:
            process.send_signal(signal.SIGCONT)


@pytest.mark.parametrize("source", ["config", "demand", "ownership", "gpu_reservations", "cpu_reservations"])
def test_stalled_final_machine_read_releases_training_and_ignores_late_result(decision, monkeypatch, source):
    from qqtools.plugins.qexp.agent import idle_job
    from qqtools.plugins.qexp.runtime.locks import exclusive
    from qqtools.plugins.qexp.runtime.resources.idle_job import idle_job_guard

    runtime, executor, supervisor, now, tick = decision
    now[0] = 60
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    target, name = {
        "config": (supervisor, "_load_config"),
        "demand": (idle_job, "read_idle_job_demand"),
        "ownership": (idle_job, "read_idle_job_ownership"),
        "cpu_reservations": (cpu_lane, "_snapshot_locked"),
        "gpu_reservations": (reservations, "_reservation_values"),
    }[source]
    read = getattr(target, name)
    calls = 0

    def delayed(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == (2 if source == "config" else 1):
            started.set()
            try:
                release.wait(1)
                return read(*args, **kwargs)
            finally:
                finished.set()
        return read(*args, **kwargs)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(target, name, delayed)
            before = time.monotonic()
            status = tick()
            assert started.is_set()
            assert time.monotonic() - before < 0.15
            assert status["reason"] == "unknown_demand"
            assert supervisor._state.interval.since is None
            assert not finished.is_set()
            with idle_job_guard(runtime.root, blocking=False) as training:
                assert training
            with exclusive(executor.paths["project_io_lock"], blocking=False) as available:
                assert available
            for lock in ("cpu-lane.lock", "gpu-reservations.lock"):
                with exclusive(runtime.paths["locks"] / lock, blocking=False) as available:
                    assert available, lock
    finally:
        release.set()
    assert finished.wait(2)
    end = time.monotonic() + 2
    while tick()["reason"] != "idle_delay":
        assert time.monotonic() < end
        time.sleep(0.01)


@pytest.mark.parametrize("failure", ["read_idle_job_ownership", "request_idle_job_stop"])
@pytest.mark.parametrize("deferred", [False, True])
def test_stop_survives_transient_failure_before_idle_retry(decision, monkeypatch, failure, deferred):
    from qqtools.plugins.qexp.agent import idle_job
    from qqtools.plugins.qexp.runtime.resources.idle_job import (
        idle_job_guard,
        idle_job_instance_path,
        read_idle_job_ownership,
    )

    runtime, _, supervisor, now, tick = decision
    now[0] = 60
    wait_for_running(tick, now, timeout=10)
    owner = read_idle_job_ownership(runtime.root)
    assert owner is not None
    instance = idle_job_instance_path(runtime.root, owner["instance_id"])
    if deferred:
        with idle_job_guard(runtime.root):
            assert supervisor.tick(DemandObservation("busy"))["state"] == "blocked"

    def fail(*args):
        raise OSError("transient failure")

    with monkeypatch.context() as patch:
        patch.setattr(idle_job_effects if failure == "request_idle_job_stop" else idle_job, failure, fail)
        status = tick() if deferred else supervisor.tick(DemandObservation("busy"))
        assert status["state"] == "blocked"
        assert supervisor._state.interval.since is None
        assert not (instance / "stop.json").exists()
    status = tick()
    assert (status["state"], status["reason"]) == ("stopping", "busy")
    assert idle_job_effects.read_stop_reason(instance) == "busy"
    assert supervisor._state.interval.since is None


@pytest.mark.parametrize("source", ["read_idle_job_ownership", "observe_idle_job_process"])
def test_stalled_running_ownership_read_defers_stop_without_late_mutation(decision, monkeypatch, source):
    from qqtools.plugins.qexp.agent import idle_job
    from qqtools.plugins.qexp.runtime.resources.idle_job import (
        idle_job_guard,
        idle_job_instance_path,
        read_idle_job_ownership,
    )

    runtime, _, supervisor, now, tick = decision
    now[0] = 60
    wait_for_running(tick, now, timeout=10)
    owner = read_idle_job_ownership(runtime.root)
    assert owner is not None
    instance = idle_job_instance_path(runtime.root, owner["instance_id"])
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    original = getattr(idle_job, source)

    def delayed(*args, **kwargs):
        started.set()
        try:
            assert release.wait(2)
            return original(*args, **kwargs)
        finally:
            finished.set()

    try:
        with monkeypatch.context() as patch:
            patch.setattr(idle_job, source, delayed)
            before = time.monotonic()
            assert tick()["state"] == "blocked"
            assert started.is_set()
            assert time.monotonic() - before < 0.15
            assert supervisor._state.interval.since is None
            # A second turn must not wait for the outstanding read or lose the stop.
            before = time.monotonic()
            assert tick()["state"] == "blocked"
            assert time.monotonic() - before < 0.15
            with idle_job_guard(runtime.root, blocking=False) as acquired:
                assert acquired
            assert not (instance / "stop.json").exists()
            release.set()
            assert finished.wait(2)
            assert not (instance / "stop.json").exists()
            assert supervisor._state.interval.since is None
    finally:
        release.set()
    end = time.monotonic() + 2
    while tick()["state"] != "stopping":
        assert time.monotonic() < end
        time.sleep(0.01)
    assert idle_job_effects.read_stop_reason(instance) == "unknown_demand"


@pytest.mark.parametrize("decision", ["registered"], indirect=True)
def test_no_project_access_and_single_permit_through_running_and_rejection(decision, monkeypatch):
    from qqtools.plugins.qexp.agent import idle_job
    from qqtools.plugins.qexp.runtime.resources.idle_job import read_idle_job_ownership

    runtime, _, _, now, tick = decision
    permits = []
    deliver = idle_job_authorization.send_idle_launch_permit

    def forbid(*args, **kwargs):
        pytest.fail("Idle Job tick accessed Project state")

    for name in (
        "load_registry",
        "load_registry_uncached",
        "working_set",
        "project_io_executor",
        "project_io_controller",
    ):
        monkeypatch.setattr(MachineRuntime, name, property(forbid), raising=False)

    def count_permit(endpoint, instance_id, deadline, revision):
        deliver(endpoint, instance_id, deadline, revision)
        permits.append(instance_id)

    monkeypatch.setattr(idle_job_authorization, "send_idle_launch_permit", count_permit)

    now[0] = 45.0
    status = tick()
    assert (status["state"], status["reason"]) == ("waiting", "idle_delay")
    waiting = idle_job.idle_job_status(runtime)["interval_detail"]
    assert waiting == {"idle_elapsed_seconds": 45.0, "last_reset": None, "last_stop": None}
    assert read_idle_job_ownership(runtime.root) is None
    assert not permits

    now[0] = 60.0
    status = tick()
    assert (status["state"], status["reason"]) == ("waiting", "preparing")
    prepared = read_idle_job_ownership(runtime.root)
    assert prepared["phase"] == "prepared"
    instance_id = prepared["instance_id"]
    assert not permits

    deadline = time.monotonic() + 5
    while True:
        status = tick()
        if status["state"] == "running":
            break
        assert (status["state"], status["reason"]) == ("waiting", "preparing")
        assert time.monotonic() < deadline
        time.sleep(0.01)

    now[0] = 61.0
    status = tick()
    assert (status["state"], status["reason"]) == ("running", "running")
    owner = read_idle_job_ownership(runtime.root)
    assert (owner["instance_id"], owner["phase"]) == (instance_id, "running")
    running = idle_job.idle_job_status(runtime)["interval_detail"]
    assert running == {"idle_elapsed_seconds": 61.0, "last_reset": None, "last_stop": None}
    assert permits == [instance_id]

    now[0] = 62.0
    runtime.pending_launch_handoffs[("project", "attempt")] = object()
    status = tick()
    assert (status["state"], status["reason"]) == ("stopping", "unknown_demand")
    owner = read_idle_job_ownership(runtime.root)
    assert (owner["instance_id"], owner["phase"]) == (instance_id, "stopping")
    assert permits == [instance_id]
    rejected = idle_job.idle_job_status(runtime)["interval_detail"]
    assert rejected["idle_elapsed_seconds"] == 0
    assert rejected["last_reset"]["check"] == "launch_handoff_pending"
    assert rejected["last_reset"]["elapsed_seconds"] == 62.0
    assert rejected["last_stop"]["check"] == "launch_handoff_pending"
    assert rejected["last_stop"]["instance_id"] == instance_id
    now[0] = 63.0
    assert tick()["reason"] == "unknown_demand"
    assert idle_job.idle_job_status(runtime)["interval_detail"] == rejected
    assert permits == [instance_id]


@pytest.mark.parametrize("decision", ["registered"], indirect=True)
def test_late_rejection_discards_ready_permit_and_reconciles_owner(decision, monkeypatch):
    from qqtools.plugins.qexp.agent import idle_job
    from qqtools.plugins.qexp.runtime.resources.idle_job import read_idle_job_ownership

    runtime, _, _, now, tick = decision

    authorize = idle_job_authorization.IdleAuthorization.authorize_local
    poll = idle_job.poll_idle_launch_ready
    helper_ready = False
    rejected = False

    def poll_ready(endpoint):
        nonlocal helper_ready
        helper_ready = poll(endpoint)
        return helper_ready

    def reject_after_readiness(*args, **kwargs):
        nonlocal rejected
        if helper_ready:
            rejected = True
            raise idle_job_authorization.IdleDecisionRejected("demand_census_unknown")
        return authorize(*args, **kwargs)

    def unexpected_permit(*args, **kwargs):
        pytest.fail("the rejected decision delivered a permit")

    monkeypatch.setattr(idle_job, "poll_idle_launch_ready", poll_ready)
    monkeypatch.setattr(idle_job_authorization, "send_idle_launch_permit", unexpected_permit)
    monkeypatch.setattr(idle_job_authorization.IdleAuthorization, "authorize_local", reject_after_readiness)

    now[0] = 60.0
    status = tick()
    assert (status["state"], status["reason"]) == ("waiting", "preparing")
    prepared = read_idle_job_ownership(runtime.root)
    assert prepared["phase"] == "prepared"

    deadline = time.monotonic() + 5
    while not rejected:
        status = tick()
        assert time.monotonic() < deadline, status
        if not rejected:
            assert (status["state"], status["reason"]) == ("waiting", "preparing")
            time.sleep(0.01)

    assert status["reason"] == "unknown_demand"
    owner = read_idle_job_ownership(runtime.root)
    if owner is not None:
        assert (owner["instance_id"], owner["phase"]) == (prepared["instance_id"], "stopping")
        assert status["state"] == "stopping"
    else:
        assert status["state"] == "waiting"
    detail = idle_job.idle_job_status(runtime)["interval_detail"]
    assert detail["idle_elapsed_seconds"] == 0
    assert detail["last_reset"]["check"] == "demand_census_unknown"
    assert detail["last_reset"]["elapsed_seconds"] == 60.0


@pytest.mark.parametrize("decision", ["registered"], indirect=True)
def test_remote_commit_before_go_allows_launch_but_local_training_waits_for_cleanup(decision, tmp_path, monkeypatch):
    from qqtools.plugins.qexp import submit
    from qqtools.plugins.qexp.agent import idle_job
    from qqtools.plugins.qexp.agent.idle_job_process import read_idle_job_process
    from qqtools.plugins.qexp.runtime.resources.idle_job import (
        IdleJobAdmissionBlocked,
        read_idle_job_demand,
        read_idle_job_ownership,
    )
    from qqtools.plugins.qexp.runtime.resources.reservations import reservation_snapshot, reserve

    runtime, _, _, now, tick = decision
    cfg = runtime.load_registry()[1][0].root_config()
    original = idle_job_authorization.send_idle_launch_permit
    sent = []
    tasks = []

    def commit_then_send(endpoint, instance_id, deadline, revision):
        tasks.append(submit(cfg, ["true"], requested_gpus=1, working_dir=tmp_path))
        assert read_idle_job_demand(runtime.root) == revision
        original(endpoint, instance_id, deadline, revision)
        sent.append(instance_id)

    monkeypatch.setattr(idle_job, "IDLE_DECISION_SECONDS", 5)
    monkeypatch.setattr(idle_job_authorization, "send_idle_launch_permit", commit_then_send)
    now[0] = 60
    end = time.monotonic() + 12
    while not sent:
        status = tick()
        if status["reason"] == "idle_delay":
            now[0] += 60
        assert time.monotonic() < end, status
        time.sleep(0.01)
    directory = runtime.root / "idle-job" / "instances" / sent[0]

    while not read_idle_job_process(directory).get("command_started"):
        assert time.monotonic() < end
        time.sleep(0.01)

    assert read_idle_job_ownership(runtime.root)["phase"] == "launching"
    assert tick()["state"] == "running"
    assert len(sent) == len(tasks) == 1
    task_id = tasks[0].task_id
    with pytest.raises(IdleJobAdmissionBlocked):
        reserve(runtime.root, task_id, [0])
    assert not reservation_snapshot(runtime.root).reservations
    assert (directory / "stop.json").exists()
    assert read_idle_job_ownership(runtime.root)["phase"] == "stopping"
    while read_idle_job_ownership(runtime.root) is not None:
        tick("busy")
        assert time.monotonic() < end
        time.sleep(0.01)
    assert reserve(runtime.root, task_id, [0])["reservation"]["task_id"] == task_id
    assert len(sent) == 1


def test_failed_boot_read_requires_local_stop_before_resuming(decision, monkeypatch):
    from qqtools.plugins.qexp.agent import idle_job

    _, _, supervisor, now, tick = decision
    now[0] = 60
    wait_for_running(tick, now, timeout=10)

    def unavailable():
        raise OSError("boot identity unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(idle_job, "current_boot_id", unavailable)
        assert tick()["reason"] == "boot_identity_unavailable"
    assert tick()["state"] == "stopping"
