"""Machine Idle Job lifecycle without Project or experiment identities."""

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime

import pytest

from qqtools.plugins.qexp.agent import idle_job_authorization, idle_job_effects, idle_job_process, idle_job_reporting
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.idle_job import IdleJobSupervisor, idle_job_status
from qqtools.plugins.qexp.agent.idle_job_config import set_idle_job_config
from qqtools.plugins.qexp.agent.idle_job_observation import DemandObservation
from qqtools.plugins.qexp.agent.idle_job_process import idle_job_processes_exited, observe_idle_job_process
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.gpu_policy import GpuDiscovery, GpuReservationPolicy, set_gpu_policy
from qqtools.plugins.qexp.runtime.resources.cpu_lane import reserve_cpu, set_cpu_lane_capacity
from qqtools.plugins.qexp.runtime.resources.idle_job import (
    IdleJobAdmissionBlocked,
    idle_job_guard,
    idle_job_instance_path,
    read_idle_job_ownership,
)
from qqtools.plugins.qexp.runtime.resources.reservations import reservation_snapshot, reserve
from tests.helpers.qexp.idle_supervision import supervised_tick

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]

POLICY = GpuReservationPolicy(GpuDiscovery((0, 1, 3), "available"), None, "unset")


def _runtime(tmp_path, **changes):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "test-machine", agent_mode="daemon")
    set_idle_job_config(
        runtime,
        enabled=True,
        command=f'{sys.executable} -c "import time; time.sleep(60)"',
        idle_delay_seconds=0,
        stop_timeout_seconds=0.2,
        **changes,
    )
    return runtime


def _until(supervisor, predicate, *, demand="idle", policy=POLICY, seconds=10):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        status = supervised_tick(supervisor, policy, demand=demand)
        if predicate(status):
            return status
        time.sleep(0.03)
    pytest.fail(f"Idle Job did not converge: {status}")


def test_empty_machine_launch_disable_and_no_experiment_reservations(tmp_path):
    runtime = _runtime(tmp_path)
    supervisor = IdleJobSupervisor(runtime)
    try:
        status = _until(supervisor, lambda value: value["state"] == "running")
        assert status["resolved_gpu_ids"] == [3]
        assert runtime.load_registry()[1] == []
        assert not reservation_snapshot(runtime.root).reservations
        set_idle_job_config(runtime, enabled=False)
        _until(supervisor, lambda value: value["state"] == "disabled")
        assert read_idle_job_ownership(runtime.root) is None
    finally:
        assert supervisor.shutdown()


def test_disable_takes_precedence_over_simultaneous_unknown_demand(tmp_path):
    from qqtools.plugins.qexp.runtime.store import read_json

    runtime = _runtime(tmp_path)
    supervisor = IdleJobSupervisor(runtime)
    try:
        _until(supervisor, lambda status: status["state"] == "running")
        owner = read_idle_job_ownership(runtime.root)
        directory = idle_job_instance_path(runtime.root, owner["instance_id"])
        set_idle_job_config(runtime, enabled=False)
        status = supervisor.tick(DemandObservation("unknown", "observation_failed"))
        assert status["reason"] == "disabled"
        assert read_json(directory / "stop.json")["reason"] == "disabled"
        _until(supervisor, lambda value: value["state"] == "disabled")
        assert idle_job_status(runtime)["interval_detail"]["last_stop"]["check"] == "disabled"
    finally:
        assert supervisor.shutdown()


@pytest.mark.parametrize(
    ("lane", "late_exit"), [("gpu", False), ("different_gpu", False), ("cpu", False), ("cpu", True)]
)
def test_eligible_admission_waits_for_process_cleanup(tmp_path, lane, late_exit, monkeypatch):
    runtime = _runtime(tmp_path)
    set_cpu_lane_capacity(runtime.root, capacity=1)
    supervisor = IdleJobSupervisor(runtime)

    def admit():
        if lane == "cpu":
            return reserve_cpu(runtime.root, "training", 1)
        return reserve(runtime.root, "training", [3 if lane == "gpu" else 0])

    try:
        _until(supervisor, lambda value: value["state"] == "running")
        with pytest.raises(IdleJobAdmissionBlocked):
            admit()
        assert not reservation_snapshot(runtime.root).reservations
        if late_exit:
            # Keep real group disappearance and the durable stop, delay only the receipt.
            monkeypatch.setattr(idle_job_process, "read_exit_record", lambda directory: None)
        _until(supervisor, lambda value: read_idle_job_ownership(runtime.root) is None, demand="busy")
        # The training participant issued this stop before the supervisor saw busy demand.
        stopped = idle_job_status(runtime)
        assert stopped["interval_detail"]["last_stop"] is None
        assert stopped["last_exit_reason"] == "training_demand"
        assert stopped["next_retry_at"] is None
        assert stopped["failure_count"] == 0
        assert admit()["reservation"]["task_id"] == "training"
    finally:
        assert supervisor.shutdown()


@pytest.mark.parametrize(
    ("config_changes", "cleanup_between_reads"),
    [(False, False), (True, False), (True, True)],
    ids=["stable_config", "concurrent_config_edit", "concurrent_config_edit_and_exit"],
)
def test_training_stop_invalidates_interval_even_when_dispatch_is_quiet(
    tmp_path, monkeypatch, config_changes, cleanup_between_reads
):
    from qqtools.plugins.qexp.agent import idle_job

    runtime = _runtime(tmp_path)
    set_idle_job_config(runtime, idle_delay_seconds=60)
    clock = [0]
    supervisor = IdleJobSupervisor(runtime, monotonic=lambda: clock[0])
    try:
        assert supervised_tick(supervisor, POLICY)["reason"] == "idle_delay"
        clock[0] = 60

        def _started(value):
            if (
                value["state"] == "waiting"
                and value["reason"] == "idle_delay"
                and value.get("last_exit_reason") == "launch_permit_expired"
            ):
                clock[0] += 60
                return False
            return value["state"] == "running"

        _until(supervisor, _started)
        with pytest.raises(IdleJobAdmissionBlocked):
            reserve(runtime.root, "training", [0])
        with monkeypatch.context() as patch:
            # Keep the first ownership observation in stopping until the chosen interleaving.
            def still_stopping(directory, *, owner):
                return replace(observe_idle_job_process(directory, owner=owner), presence="present")

            patch.setattr(idle_job, "observe_idle_job_process", still_stopping)
            clock[0] = 75
            with monkeypatch.context() as config_patch:
                if config_changes:
                    admit = supervisor._admit_idle

                    def admit_after_edit(*args, **kwargs):
                        set_idle_job_config(runtime, idle_delay_seconds=61)
                        if cleanup_between_reads:
                            owner = read_idle_job_ownership(runtime.root)
                            directory = idle_job_instance_path(runtime.root, owner["instance_id"])
                            deadline = time.monotonic() + 5
                            while not idle_job_processes_exited(directory):
                                assert time.monotonic() < deadline
                                time.sleep(0.01)
                            patch.setattr(idle_job, "observe_idle_job_process", observe_idle_job_process)
                        return admit(*args, **kwargs)

                    config_patch.setattr(supervisor, "_admit_idle", admit_after_edit)
                # The controlled cleanup barrier may outlast a production decision.
                status = supervised_tick(supervisor, POLICY, budget=6)
            assert status["reason"] == ("config_changed" if config_changes else "stopping")
            detail = idle_job_status(runtime)["interval_detail"]
            assert detail["idle_elapsed_seconds"] == 0
            assert detail["last_reset"]["check"] == "demand_revision_changed"
            assert detail["last_reset"]["elapsed_seconds"] == 75
            assert detail["last_stop"] is None
            clock[0] += 15
            status = supervised_tick(supervisor, POLICY)
            if cleanup_between_reads:
                assert status["reason"] == "idle_delay"
            else:
                assert status["state"] == "stopping"
            assert idle_job_status(runtime)["interval_detail"] == detail
    finally:
        assert supervisor.shutdown()


def test_gpu_policy_removal_stops_and_reselects_allowed_device(tmp_path):
    runtime = _runtime(tmp_path)
    supervisor = IdleJobSupervisor(runtime)
    try:
        _until(supervisor, lambda value: value["state"] == "running")
        old = read_idle_job_ownership(runtime.root)["instance_id"]
        set_gpu_policy(runtime, (0, 1))
        status = _until(
            supervisor,
            lambda value: value["state"] == "running" and read_idle_job_ownership(runtime.root)["instance_id"] != old,
        )
        assert status["resolved_gpu_ids"] == [1]
    finally:
        assert supervisor.shutdown()


@pytest.mark.parametrize("demand", ["busy", "unknown"])
def test_no_launch_without_proven_idle(tmp_path, demand):
    runtime = _runtime(tmp_path)
    supervisor = IdleJobSupervisor(runtime)
    try:
        for _ in range(3):
            status = supervised_tick(supervisor, POLICY, demand=demand)
            assert status["state"] != "running"
            assert read_idle_job_ownership(runtime.root) is None
    finally:
        assert supervisor.shutdown()


@pytest.mark.parametrize("lane", ["other_gpu", "cpu"])
def test_concurrent_launch_and_admission_share_exclusion(tmp_path, lane):
    runtime = _runtime(tmp_path)
    set_cpu_lane_capacity(runtime.root, capacity=1)
    supervisor = IdleJobSupervisor(runtime)
    gate = threading.Barrier(2)

    def idle_launch():
        gate.wait(timeout=5)
        return supervised_tick(supervisor, POLICY)

    def training_admission():
        gate.wait(timeout=5)
        try:
            if lane == "cpu":
                return reserve_cpu(runtime.root, "training", 1)
            return reserve(runtime.root, "training", [0])
        except IdleJobAdmissionBlocked:
            return None

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            idle_future = pool.submit(idle_launch)
            training_future = pool.submit(training_admission)
            idle_future.result(timeout=10)
            admitted = training_future.result(timeout=10)
        if admitted is not None:
            assert read_idle_job_ownership(runtime.root) is None
            for _ in range(3):
                supervised_tick(supervisor, POLICY)
                assert read_idle_job_ownership(runtime.root) is None
        else:
            assert not reservation_snapshot(runtime.root).reservations
    finally:
        assert supervisor.shutdown()


def test_command_exit_uses_backoff_and_training_supersedes_retry(tmp_path):
    runtime = _runtime(tmp_path)
    set_idle_job_config(runtime, command=f'{sys.executable} -c "raise SystemExit(7)"')
    supervisor = IdleJobSupervisor(runtime)
    try:
        status = _until(supervisor, lambda value: value["state"] == "backoff")
        assert status["next_retry_at"] is not None
        assert status["last_exit_reason"] is not None
        assert status["failure_count"] >= 1
        for _ in range(3):
            status = supervisor.tick(DemandObservation("busy"), gpu_policy=POLICY)
            assert status["state"] == "waiting"
            assert read_idle_job_ownership(runtime.root) is None
    finally:
        assert supervisor.shutdown()


@pytest.mark.parametrize("demand", ["busy", "unknown"])
@pytest.mark.parametrize("deferred", [False, True], ids=["immediate", "contended"])
def test_first_command_failure_preserves_same_key_backoff(tmp_path, demand, deferred):
    from qqtools.plugins.qexp.runtime.store import read_json

    runtime = _runtime(tmp_path)
    trigger = tmp_path / "fail"
    script = tmp_path / "fail_on_trigger.py"
    script.write_text(
        "import sys, time\n"
        "from pathlib import Path\n"
        "while not Path(sys.argv[1]).exists():\n"
        "    time.sleep(0.01)\n"
        "raise SystemExit(7)\n"
    )
    set_idle_job_config(runtime, command=f'{sys.executable} "{script}" "{trigger}"')
    wall = [100.0]
    supervisor = IdleJobSupervisor(runtime, wall_clock=lambda: wall[0])
    restarted = None
    state_path = runtime.root / "idle-job" / "state.json"
    try:
        _until(supervisor, lambda status: status["state"] == "running")
        owner = read_idle_job_ownership(runtime.root)
        directory = idle_job_instance_path(runtime.root, owner["instance_id"])
        initial = read_json(state_path)["idle_job_state"]
        key = initial["observation_key"]
        assert key is not None and initial["retry_at"] is None and initial["failure_count"] == 0

        trigger.touch()
        deadline = time.monotonic() + 5
        while not idle_job_processes_exited(directory):
            assert time.monotonic() < deadline
            time.sleep(0.01)

        if deferred:
            with idle_job_guard(runtime.root, blocking=False) as acquired:
                assert acquired
                status = supervised_tick(supervisor, POLICY, demand=demand)
                assert status["reason"] == "ownership_reconciliation_failed"
                assert supervisor._state.interval.since is None
                assert read_idle_job_ownership(runtime.root) == owner
                assert read_json(state_path)["idle_job_state"] == initial
            status = _until(supervisor, lambda value: value["state"] == "backoff")
        else:
            status = _until(supervisor, lambda _: read_idle_job_ownership(runtime.root) is None, demand=demand)
            assert status["reason"] == ("busy" if demand == "busy" else "unknown_demand")
            assert supervisor._state.interval.since is None

        assert status["next_retry_at"] == 101 and status["failure_count"] == 1
        persisted = read_json(state_path)["idle_job_state"]
        assert persisted["observation_key"] == key
        assert persisted["retry_at"] == 101 and persisted["failure_count"] == 1
        assert persisted["last_exit"]["instance_id"] == owner["instance_id"]
        assert persisted["last_exit"]["returncode"] == 7

        assert supervised_tick(supervisor, POLICY)["state"] == "backoff"
        restarted = IdleJobSupervisor(runtime, wall_clock=lambda: wall[0])
        assert supervised_tick(restarted, POLICY)["state"] == "backoff"
        assert read_idle_job_ownership(runtime.root) is None
        assert list(directory.parent.iterdir()) == [directory]

        wall[0] = 101
        assert supervised_tick(restarted, POLICY)["reason"] == "preparing"
        assert read_idle_job_ownership(runtime.root)["instance_id"] != owner["instance_id"]
    finally:
        if restarted is not None:
            assert restarted.shutdown()
        assert supervisor.shutdown()


@pytest.mark.parametrize("replaced", [False, True])
def test_terminal_receipt_write_failure_retains_owner_until_retry(tmp_path, monkeypatch, replaced):
    from qqtools.plugins.qexp.agent import idle_job
    from qqtools.plugins.qexp.runtime.store import read_json

    runtime = _runtime(tmp_path)
    set_idle_job_config(runtime, command=f'{sys.executable} -c "raise SystemExit(7)"')
    supervisor = IdleJobSupervisor(runtime, wall_clock=lambda: 100)
    state_path = runtime.root / "idle-job" / "state.json"
    write = idle_job.atomic_replace
    failed = []

    def fail_receipt(path, value, **kwargs):
        if path == state_path and value["idle_job_state"]["last_exit"] is not None:
            failed.append(value["idle_job_state"])
            if replaced:
                write(path, value, **kwargs)
            raise OSError("terminal receipt write interrupted")
        return write(path, value, **kwargs)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(idle_job, "atomic_replace", fail_receipt)
            status = _until(supervisor, lambda _: bool(failed))
        (receipt,) = failed
        assert status["reason"] == "cleanup_uncertain"
        assert status["next_retry_at"] == 101 and status["failure_count"] == 1
        assert read_idle_job_ownership(runtime.root)["instance_id"] == receipt["last_exit"]["instance_id"]
        persisted = read_json(state_path)["idle_job_state"]
        assert persisted["last_exit"] == (receipt["last_exit"] if replaced else None)

        status = _until(supervisor, lambda _: read_idle_job_ownership(runtime.root) is None, demand="busy")
        assert status["next_retry_at"] == 101 and status["failure_count"] == 1
        assert read_json(state_path)["idle_job_state"] == receipt
        restarted = IdleJobSupervisor(runtime, wall_clock=lambda: 100)
        try:
            assert supervised_tick(restarted, POLICY)["state"] == "backoff"
        finally:
            assert restarted.shutdown()
    finally:
        assert supervisor.shutdown()


def test_unknown_evidence_requires_a_fresh_idle_interval(tmp_path):
    runtime = _runtime(tmp_path)
    set_idle_job_config(runtime, idle_delay_seconds=0.3)
    supervisor = IdleJobSupervisor(runtime)
    try:
        supervised_tick(supervisor, POLICY)
        time.sleep(0.2)
        supervisor.tick(DemandObservation("unknown"), gpu_policy=POLICY)
        time.sleep(0.15)
        status = supervised_tick(supervisor, POLICY)
        assert status["state"] == "waiting"
        assert read_idle_job_ownership(runtime.root) is None
        _until(supervisor, lambda value: value["state"] == "running")
    finally:
        assert supervisor.shutdown()


def test_recreated_supervisor_adopts_only_one_instance(tmp_path):
    runtime = _runtime(tmp_path)
    first = IdleJobSupervisor(runtime)
    second = None
    try:
        _until(first, lambda value: value["state"] == "running")
        owner = read_idle_job_ownership(runtime.root)
        second = IdleJobSupervisor(runtime)
        _until(second, lambda value: value["state"] == "running")
        assert read_idle_job_ownership(runtime.root)["instance_id"] == owner["instance_id"]
        assert len(list((runtime.root / "idle-job" / "instances").iterdir())) == 1
    finally:
        if second is not None:
            assert second.shutdown()
        assert first.shutdown()


def test_adopted_instance_records_stop_even_without_an_idle_interval(tmp_path):
    from qqtools.plugins.qexp.agent.idle_job_diagnostics import build_demand_observation

    runtime = _runtime(tmp_path)
    first = IdleJobSupervisor(runtime)
    try:
        _until(first, lambda value: value["state"] == "running")
        owner = read_idle_job_ownership(runtime.root)
        adopted = IdleJobSupervisor(runtime)
        assert supervised_tick(adopted, POLICY)["state"] == "running"
        before = time.time()
        status = adopted.tick(
            DemandObservation("unknown", "authority_unready"),
            gpu_policy=POLICY,
            demand_detail=build_demand_observation("authority_unready"),
            agent_instance_id="agent-b",
        )
        assert status["state"] == "stopping"
        after = time.time()
        detail = idle_job_status(runtime)["interval_detail"]
        assert detail["last_reset"] is None
        stop = detail["last_stop"]
        assert stop["check"] == "authority_unready"
        assert stop["instance_id"] == owner["instance_id"]
        assert before <= datetime.fromisoformat(stop["stopped_at"]).timestamp() <= after
        _until(adopted, lambda value: value["state"] == "waiting", demand="unknown")
        assert idle_job_status(runtime)["interval_detail"]["last_stop"] == stop
    finally:
        assert first.shutdown()


def test_configuration_replacement_waits_for_old_group_exit(tmp_path):
    runtime = _runtime(tmp_path)
    supervisor = IdleJobSupervisor(runtime)
    try:
        _until(supervisor, lambda value: value["state"] == "running")
        old = read_idle_job_ownership(runtime.root)
        old_directory = idle_job_instance_path(runtime.root, old["instance_id"])
        config = set_idle_job_config(runtime, gpu_ids=(0, 1))
        _until(
            supervisor,
            lambda value: value["state"] == "running" and value["config_revision"] == config.revision,
        )
        assert idle_job_processes_exited(old_directory)
        assert read_idle_job_ownership(runtime.root)["instance_id"] != old["instance_id"]
    finally:
        assert supervisor.shutdown()


def test_reservation_observation_requires_fresh_idle_interval_after_release(tmp_path):
    from qqtools.plugins.qexp.runtime.resources.reservations import release

    runtime = _runtime(tmp_path)
    set_idle_job_config(runtime, idle_delay_seconds=0.3)
    supervisor = IdleJobSupervisor(runtime)
    try:
        reservation = reserve(runtime.root, "training", [0])["reservation"]
        supervised_tick(supervisor, POLICY)
        time.sleep(0.35)
        supervised_tick(supervisor, POLICY)
        release(runtime.root, reservation["reservation_id"])
        supervised_tick(supervisor, POLICY)
        assert read_idle_job_ownership(runtime.root) is None
        _until(supervisor, lambda value: value["state"] == "running")
    finally:
        assert supervisor.shutdown()


def test_preflight_failure_before_helper_creation_releases_owner_and_backs_off(tmp_path, monkeypatch):
    runtime = _runtime(tmp_path)
    supervisor = IdleJobSupervisor(runtime)
    monkeypatch.setattr(idle_job_process, "pidfd_available", lambda: False)
    try:
        status = supervised_tick(supervisor, POLICY)
        assert (status["state"], status["last_exit_reason"]) == ("backoff", "launch_failed")
        assert status["failure_count"] == 1
        assert status["next_retry_at"] is not None
        assert read_idle_job_ownership(runtime.root) is None
    finally:
        assert supervisor.shutdown()


def test_spawn_failure_retention_and_large_retry_count(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.agent import idle_job as module
    from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json

    runtime = _runtime(tmp_path)
    now = [time.time()]

    def fail_spawn(*args, **kwargs):
        raise OSError("injected spawn failure")

    monkeypatch.setattr(idle_job_process.subprocess, "Popen", fail_spawn)
    supervisor = IdleJobSupervisor(runtime, wall_clock=lambda: now[0])
    try:
        for _ in range(8):
            status = supervised_tick(supervisor, POLICY)
            assert status["state"] == "backoff"
            now[0] += 61
        instances = runtime.root / "idle-job" / "instances"
        assert len(list(instances.iterdir())) <= 5
        state_path = runtime.root / "idle-job" / "state.json"
        state = read_json(state_path)
        state["idle_job_state"]["failure_count"] = 1025
        atomic_replace(state_path, state)
        restarted = IdleJobSupervisor(runtime, wall_clock=lambda: now[0])
        status = supervised_tick(restarted, POLICY)
        assert status["state"] == "backoff"
        assert status["failure_count"] == 1026
        assert status["next_retry_at"] == now[0] + 60
        assert restarted.shutdown()
    finally:
        assert supervisor.shutdown()


@pytest.mark.parametrize("released", [False, True])
def test_crash_around_ownership_release_preserves_retry_accounting(tmp_path, monkeypatch, released):
    from qqtools.plugins.qexp.agent import idle_job as module
    from qqtools.plugins.qexp.runtime.store import read_json

    class InjectedCrash(BaseException):
        pass

    runtime = _runtime(tmp_path)
    set_idle_job_config(runtime, command=f'{sys.executable} -c "raise SystemExit(7)"')
    supervisor = IdleJobSupervisor(runtime)
    original_clear = idle_job_effects.clear_idle_job_ownership

    def crash_at_release(*args, **kwargs):
        if released:
            original_clear(*args, **kwargs)
        raise InjectedCrash

    try:
        with monkeypatch.context() as scoped:
            scoped.setattr(idle_job_effects, "clear_idle_job_ownership", crash_at_release)
            with pytest.raises(InjectedCrash):
                _until(supervisor, lambda value: value["state"] == "backoff")
        state = read_json(runtime.root / "idle-job" / "state.json")["idle_job_state"]
        assert (read_idle_job_ownership(runtime.root) is None) == released
        assert state["failure_count"] == 1
        assert state["retry_at"] > time.time()
        if released:
            assert module.idle_job_status(runtime)["state"] != "running"
        restarted = IdleJobSupervisor(runtime)
        status = supervised_tick(restarted, POLICY)
        assert status["state"] == "backoff"
        assert status["failure_count"] == 1
        assert read_idle_job_ownership(runtime.root) is None
        assert restarted.shutdown()
    finally:
        assert supervisor.shutdown()


def test_terminal_instances_from_previous_boot_are_pruned(tmp_path, monkeypatch):
    import uuid

    from qqtools.plugins.qexp.agent import idle_job as module
    from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json

    runtime = _runtime(tmp_path)
    now = [time.time()]

    def fail_spawn(*args, **kwargs):
        raise OSError("injected spawn failure")

    monkeypatch.setattr(idle_job_process.subprocess, "Popen", fail_spawn)
    supervisor = IdleJobSupervisor(runtime, wall_clock=lambda: now[0])
    try:
        for _ in range(5):
            assert supervised_tick(supervisor, POLICY)["state"] == "backoff"
            now[0] += 61
        instances = runtime.root / "idle-job" / "instances"
        previous = list(instances.iterdir())
        previous_boot = str(uuid.uuid4())
        for instance in previous:
            for filename, envelope in (("intent.json", "idle_job_intent"), ("exit.json", "idle_job_exit")):
                value = read_json(instance / filename)
                value[envelope]["boot_id"] = previous_boot
                if filename == "exit.json":
                    value[envelope]["exited_at"] = "2000-01-01T00:00:00Z"
                atomic_replace(instance / filename, value)
        for _ in range(5):
            assert supervised_tick(supervisor, POLICY)["state"] == "backoff"
            now[0] += 61
        assert len(list(instances.iterdir())) <= 5
        assert sum(path.exists() for path in previous) < len(previous)
    finally:
        assert supervisor.shutdown()


def test_bounded_partition_progress_preserves_only_established_idle_interval(tmp_path):
    runtime = _runtime(tmp_path)
    set_idle_job_config(runtime, idle_delay_seconds=60)
    clock = [0.0]
    supervisor = IdleJobSupervisor(runtime, monotonic=lambda: clock[0])
    try:
        supervised_tick(supervisor, POLICY, launch_allowed=False)
        clock[0] = 100.0
        assert supervised_tick(supervisor, POLICY)["reason"] == "idle_delay"
        clock[0] = 130.0
        assert supervised_tick(supervisor, POLICY, launch_allowed=False)["reason"] == "partition_scan_pending"
        clock[0] = 161.0
        assert supervised_tick(supervisor, POLICY, launch_allowed=False)["reason"] == "partition_scan_pending"
        assert read_idle_job_ownership(runtime.root) is None
        _until(supervisor, lambda status: status["state"] == "running")
    finally:
        # Shutdown must use a moving clock for its bounded process wait.
        supervisor._monotonic = time.monotonic
        assert supervisor.shutdown()


def test_agent_stop_reclaims_idle_ownership_without_live_agent(tmp_path):
    from qqtools.plugins.qexp.agent.lifecycle import stop_machine_agent

    runtime = _runtime(tmp_path)
    supervisor = IdleJobSupervisor(runtime)
    try:
        _until(supervisor, lambda status: status["state"] == "running")
        owner = read_idle_job_ownership(runtime.root)
        directory = idle_job_instance_path(runtime.root, owner["instance_id"])
        assert stop_machine_agent(runtime) is False
        assert idle_job_processes_exited(directory)
        assert read_idle_job_ownership(runtime.root) is None
    finally:
        assert supervisor.shutdown()


def test_reservation_pulse_is_visible_after_countdown_restarts(tmp_path):
    import os
    import subprocess

    from qqtools.plugins.qexp.agent.helpers import _pid_start_time_ticks, _publish_process_status
    from qqtools.plugins.qexp.runtime.resources.reservations import release

    runtime = _runtime(tmp_path)
    set_idle_job_config(runtime, idle_delay_seconds=60)
    clock = [0]
    supervisor = IdleJobSupervisor(runtime, monotonic=lambda: clock[0])
    assert supervised_tick(supervisor, POLICY)["reason"] == "idle_delay"
    assert idle_job_status(runtime)["interval_detail"]["last_reset"] is None
    clock[0] = 59
    reservation = reserve(runtime.root, "training", [0])["reservation"]
    release(runtime.root, reservation["reservation_id"])
    before = time.time()
    assert supervised_tick(supervisor, POLICY)["reason"] == "idle_delay"
    after = time.time()
    detail = idle_job_status(runtime)["interval_detail"]
    assert detail["idle_elapsed_seconds"] == 0
    reset = detail["last_reset"]
    assert reset["check"] == "demand_revision_changed"
    assert reset["elapsed_seconds"] == 59
    assert before <= datetime.fromisoformat(reset["reset_at"]).timestamp() <= after

    clock[0] += 1
    assert supervised_tick(supervisor, POLICY)["reason"] == "idle_delay"
    assert idle_job_status(runtime)["interval_detail"]["idle_elapsed_seconds"] == 1
    # The process driving the supervisor publishes its real identity so the CLI
    # can distinguish a live idle_delay decision from a stopped agent snapshot.
    pid = os.getpid()
    runtime.paths["pid"].write_text(str(pid), encoding="utf-8")
    _publish_process_status(
        runtime,
        instance_id="interval-test",
        pid=pid,
        start_ticks=_pid_start_time_ticks(pid),
        waiting_for_first_registration=True,
    )
    output = subprocess.run(
        [
            sys.executable,
            "-c",
            "from qqtools.plugins.qexp.cli.entrypoint import main; raise SystemExit(main())",
            "agent",
            "status",
            "--details",
            "--machine-runtime-root",
            str(runtime.root),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    ).stdout
    for value in ("idle_delay", "demand_revision_changed", "59", reset["reset_at"]):
        assert value in output


@pytest.mark.parametrize("running", [False, True], ids=["countdown", "running"])
def test_decisive_check_survives_optional_write_failure_and_recovery(tmp_path, monkeypatch, running):
    from qqtools.plugins.qexp.agent import idle_job as module
    from qqtools.plugins.qexp.agent.idle_job_diagnostics import build_demand_observation

    runtime = _runtime(tmp_path)
    set_idle_job_config(runtime, idle_delay_seconds=60)
    clock = [0]
    supervisor = IdleJobSupervisor(runtime, monotonic=lambda: clock[0])
    try:
        supervised_tick(supervisor, POLICY)
        clock[0] = 60 if running else 59
        if running:

            def reached_running(status):
                if status["reason"] == "idle_delay":
                    clock[0] += 60
                return status["state"] == "running"

            _until(supervisor, reached_running)
        write = idle_job_reporting.atomic_replace
        failed = []
        with monkeypatch.context() as patch:

            def fail_enriched(path, record, **kwargs):
                if "idle_job_interval_detail" in record:
                    failed.append(path)
                    raise OSError("optional status unavailable")
                return write(path, record, **kwargs)

            patch.setattr(idle_job_reporting, "atomic_replace", fail_enriched)
            status = supervisor.tick(
                DemandObservation("unknown", "launch_handoff_pending"),
                gpu_policy=POLICY,
                demand_detail=build_demand_observation("launch_handoff_pending"),
                agent_instance_id="agent-a",
            )
            assert status["state"] == ("stopping" if running else "waiting")
            assert status["reason"] == "unknown_demand"
            assert module.idle_job_status(runtime)["interval_detail"] is None
        assert failed == [runtime.root / "idle-job" / "status.json"]
        clock[0] += 10
        supervisor.tick(DemandObservation("unknown"), gpu_policy=POLICY)
        reset = module.idle_job_status(runtime)["interval_detail"]["last_reset"]
        assert reset["check"] == "launch_handoff_pending"
        assert reset["elapsed_seconds"] == (60 if running else 59)
        _until(supervisor, lambda status: status["reason"] == "idle_delay")
        assert module.idle_job_status(runtime)["interval_detail"]["last_reset"] == reset
        restarted = IdleJobSupervisor(runtime, monotonic=lambda: clock[0])
        assert supervised_tick(restarted, POLICY)["reason"] == "idle_delay"
        assert module.idle_job_status(runtime)["interval_detail"]["last_reset"] is None
    finally:
        assert supervisor.shutdown()


@pytest.mark.parametrize("established", [False, True])
def test_held_reservation_cannot_create_repeated_interval_resets(tmp_path, established):
    runtime = _runtime(tmp_path)
    set_idle_job_config(runtime, idle_delay_seconds=60)
    clock = [0]
    supervisor = IdleJobSupervisor(runtime, monotonic=lambda: clock[0], wall_clock=lambda: 1700000000 + clock[0])
    if established:
        assert supervised_tick(supervisor, POLICY)["reason"] == "idle_delay"
    clock[0] = 59
    reserve(runtime.root, "training", [0])
    assert supervised_tick(supervisor, POLICY)["reason"] == "gpu_reserved"
    detail = idle_job_status(runtime)["interval_detail"] or {}
    if established:
        assert detail["last_reset"]["elapsed_seconds"] == 59
        assert detail["last_reset"]["check"] == "demand_revision_changed"
    else:
        assert detail.get("last_reset") is None
    clock[0] += 2
    assert supervised_tick(supervisor, POLICY)["reason"] == "gpu_reserved"
    assert (idle_job_status(runtime)["interval_detail"] or {}) == detail


def _pause_controller_for_crash(root, stage, reached, ready, resume):
    from qqtools.plugins.qexp.agent import idle_job as idle

    runtime = MachineRuntime(root)
    clock = [0]
    supervisor = IdleJobSupervisor(runtime, monotonic=lambda: clock[0])

    def pause(*args, **kwargs):
        reached.set()
        time.sleep(30)
        raise AssertionError("crash barrier timed out")

    if stage == "prepared":
        idle.spawn_prepared_idle_job = pause
    elif stage == "intent":
        idle_job_effects.write_idle_job_ownership = pause
    elif stage == "replace":
        from qqtools.plugins.qexp.runtime.resources import idle_job as admission

        write = admission.atomic_replace

        def replace_owner(path, value):
            def barrier(step):
                if step == "directory_fsync" and path.name == "ownership.json":
                    pause()

            write(path, value, io_step_observer=barrier)

        admission.atomic_replace = replace_owner
    elif stage == "authorized":
        idle_job_authorization.send_idle_launch_permit = pause
    elif stage == "permit":
        send = idle_job_authorization.send_idle_launch_permit

        def pause_after_send(*args):
            send(*args)
            pause()

        idle_job_authorization.send_idle_launch_permit = pause_after_send
    elif stage == "go":
        send = idle_job_authorization.send_idle_launch_permit

        def wait_for_paused_guardian(*args):
            ready.set()
            assert resume.wait(5)
            send(*args)

        idle_job_authorization.send_idle_launch_permit = wait_for_paused_guardian
    while True:
        status = supervised_tick(supervisor, POLICY, budget=6 if stage == "go" else 1.0)
        if stage == "go" and ready.is_set():
            from qqtools.plugins.qexp.runtime.resources.idle_job import idle_job_guard

            # The helper sends GO under admission after writing launching.
            while True:
                with idle_job_guard(root):
                    if read_idle_job_ownership(root)["phase"] == "launching":
                        pause()
                time.sleep(0.005)
        if status["state"] == "running" and stage in {"witness", "stop"}:
            if stage == "stop":
                assert supervised_tick(supervisor, POLICY, demand="busy")["state"] == "stopping"
            pause()
        # A missed authorization deadline resets the interval. Allow a fresh
        # interval to mature so this test can still reach the crash boundary.
        if status["reason"] == "idle_delay":
            clock[0] += 90
        time.sleep(0.01)


@pytest.mark.parametrize("stage", ["intent", "replace", "prepared", "authorized", "permit", "go", "witness", "stop"])
def test_controller_crash_cannot_replay_a_launch(tmp_path, stage):
    import multiprocessing
    import os
    import signal
    from pathlib import Path

    runtime = _runtime(tmp_path)
    marker = tmp_path / "ran"
    set_idle_job_config(
        runtime,
        command=f"""{sys.executable} -c "import time; from pathlib import Path; Path('{marker}').open('a').write('x'); time.sleep(60)" """,
    )
    set_idle_job_config(runtime, idle_delay_seconds=90)
    ctx = multiprocessing.get_context("spawn")
    reached = ctx.Event()
    ready, resume = ctx.Event(), ctx.Event()
    controller = ctx.Process(target=_pause_controller_for_crash, args=(runtime.root, stage, reached, ready, resume))
    guardian_fd = None
    controller.start()
    try:
        if stage == "go":
            assert ready.wait(8)
            owner = read_idle_job_ownership(runtime.root)
            directory = idle_job_instance_path(runtime.root, owner["instance_id"])
            pid = idle_job_process.read_idle_job_process(directory)["pid"]
            guardian_fd = os.pidfd_open(pid)
            signal.pidfd_send_signal(guardian_fd, signal.SIGSTOP)
            end = time.monotonic() + 3
            while "T" not in Path(f"/proc/{pid}/status").read_text().split("State:", 1)[1].splitlines()[0]:
                assert time.monotonic() < end
                time.sleep(0.005)
            resume.set()
        assert reached.wait(8)
        if stage == "go":
            assert idle_job_process.read_idle_job_process(directory).get("command_started") is not True
        owner = read_idle_job_ownership(runtime.root)
        assert (owner is None) == (stage == "intent")
        if owner:
            assert owner["phase"] == {"go": "launching", "witness": "running", "stop": "stopping"}.get(
                stage, "prepared"
            )
        if stage not in {"witness", "stop"}:
            assert not marker.exists()
    finally:
        controller.kill()
        controller.join(5)
        if guardian_fd is not None:
            try:
                signal.pidfd_send_signal(guardian_fd, signal.SIGCONT)
            except ProcessLookupError:
                pass
            finally:
                os.close(guardian_fd)
        assert not controller.is_alive()

    recovered = IdleJobSupervisor(runtime)
    try:
        # Give recovery idle demand, with a fresh long interval so a new
        # instance cannot obscure replay of the original.
        _until(recovered, lambda _: read_idle_job_ownership(runtime.root) is None)
        starts = marker.read_text() if marker.exists() else ""
        assert starts in ({"", "x"} if stage in {"go", "witness", "stop"} else {""})
        if owner:
            assert idle_job_processes_exited(idle_job_instance_path(runtime.root, owner["instance_id"]))
        assert reserve(runtime.root, "training", [0])["reservation"]["task_id"] == "training"
    finally:
        assert recovered.shutdown()


@pytest.mark.parametrize("corrupt", ["intent", "exit"])
def test_prepared_recovery_retains_mismatched_evidence(tmp_path, monkeypatch, corrupt):
    from qqtools.plugins.qexp.agent import idle_job
    from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json

    monkeypatch.setattr(idle_job, "IDLE_DECISION_SECONDS", 5.0)
    runtime = _runtime(tmp_path)
    supervisor = IdleJobSupervisor(runtime)

    def crash(_preparation):
        raise KeyboardInterrupt()

    monkeypatch.setattr(idle_job, "spawn_prepared_idle_job", crash)
    with pytest.raises(KeyboardInterrupt):
        supervised_tick(supervisor, POLICY)
    owner = read_idle_job_ownership(runtime.root)
    directory = idle_job_instance_path(runtime.root, owner["instance_id"])
    path = directory / "intent.json"
    original = read_json(path)
    if corrupt == "intent":
        import copy

        value = copy.deepcopy(original)
        value["idle_job_intent"].update(instance_id="f" * 32, parent_pid=1, parent_start_ticks=0)
        atomic_replace(path, value)
    else:
        atomic_replace(
            directory / "exit.json",
            {
                "idle_job_exit": {
                    "version": 1,
                    "runtime_id": owner["runtime_id"],
                    "instance_id": "f" * 32,
                    "boot_id": owner["boot_id"],
                    "returncode": None,
                    "exited_at": idle_job.utc_now(),
                    "reason": "launch_failed",
                }
            },
        )
    try:
        restarted = IdleJobSupervisor(runtime)
        assert supervised_tick(restarted, POLICY)["state"] == "blocked"
        assert read_idle_job_ownership(runtime.root)["instance_id"] == owner["instance_id"]
        with pytest.raises(IdleJobAdmissionBlocked):
            reserve(runtime.root, "training", [0])
    finally:
        # No helper was started. Restore the unmodified record so the original
        # controller can seal its synchronously interrupted preparation.
        atomic_replace(path, original)
        (directory / "exit.json").unlink(missing_ok=True)
        supervisor._preparation.spawn_state = idle_job_effects.SpawnState.NOT_STARTED
        assert supervisor.shutdown()


def test_expired_absence_observation_cannot_release_ownership(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.agent import idle_job
    from qqtools.plugins.qexp.agent.idle_job_authorization import IdleDecisionRejected
    from qqtools.plugins.qexp.agent.idle_job_process import IdleJobProcessObservation
    from qqtools.plugins.qexp.runtime.resources.idle_job import idle_job_guard

    runtime = _runtime(tmp_path)
    supervisor = IdleJobSupervisor(runtime)
    monkeypatch.setattr(idle_job, "spawn_prepared_idle_job", lambda _preparation: pytest.fail("unexpected spawn"))
    with monkeypatch.context() as patch:

        def interrupt(_preparation):
            raise KeyboardInterrupt

        patch.setattr(idle_job, "spawn_prepared_idle_job", interrupt)
        with pytest.raises(KeyboardInterrupt):
            supervised_tick(supervisor, POLICY)
    owner = read_idle_job_ownership(runtime.root)
    directory = idle_job_instance_path(runtime.root, owner["instance_id"])
    restarted = IdleJobSupervisor(runtime)
    started = threading.Event()
    release = threading.Event()

    def delayed_observation(instance_dir, *, owner):
        assert instance_dir == directory
        started.set()
        assert release.wait(2)
        return IdleJobProcessObservation("absent")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(idle_job, "observe_idle_job_process", delayed_observation)
            with idle_job_guard(runtime.root), pytest.raises(IdleDecisionRejected):
                restarted._reconcile_locked(deadline=time.monotonic() + 0.1)
            assert started.is_set()
            assert read_idle_job_ownership(runtime.root) == owner
            release.set()
        end = time.monotonic() + 2
        while True:
            try:
                with idle_job_guard(runtime.root):
                    result = restarted._reconcile_locked()
                break
            except IdleDecisionRejected:
                assert time.monotonic() < end
                time.sleep(0.01)
        assert result.owner == owner == read_idle_job_ownership(runtime.root)
        assert not (directory / "exit.json").exists()
    finally:
        release.set()
        supervisor._preparation.spawn_state = idle_job_effects.SpawnState.NOT_STARTED
        assert supervisor.shutdown()


def test_instance_parent_directory_is_synced_before_prepared_owner(tmp_path, monkeypatch):
    import os

    from qqtools.plugins.qexp.agent import idle_job

    runtime = _runtime(tmp_path)
    supervisor = IdleJobSupervisor(runtime)
    instances = runtime.root / "idle-job" / "instances"
    sync = os.fsync
    write = idle_job_effects.write_idle_job_ownership
    observed = []
    owners = []

    def capture(fd):
        if instances.is_dir() and os.path.samestat(os.fstat(fd), instances.stat()):
            observed.append(True)
        return sync(fd)

    def publish(root, owner):
        if owner["phase"] == "prepared":
            assert observed
            owners.append(owner["instance_id"])
        return write(root, owner)

    monkeypatch.setattr(os, "fsync", capture)
    monkeypatch.setattr(idle_job_effects, "write_idle_job_ownership", publish)
    try:
        assert supervised_tick(supervisor, POLICY)["reason"] == "preparing"
        assert len(owners) == 1
    finally:
        assert supervisor.shutdown()


def _contending_training(root, lane, channel):
    def admit():
        return reserve(root, "competing-training", [0]) if lane == "gpu" else reserve_cpu(root, "competing-training", 1)

    with channel:
        channel.send(("attempt", time.monotonic()))
        try:
            admit()
        except IdleJobAdmissionBlocked:
            channel.send(("revoked", time.monotonic()))
        else:
            raise AssertionError("training acquired an unconfirmed owner")
        assert channel.recv() == "retry"
        with pytest.raises(IdleJobAdmissionBlocked):
            admit()
        channel.send("still_blocked")
        assert channel.recv() == "cleaned"
        assert admit()["reservation"]["task_id"] == "competing-training"
        channel.send(("reserved", time.monotonic()))


@pytest.mark.parametrize("lane", ["cpu", "gpu"])
def test_local_training_waits_for_slow_prepared_publication_and_cleanup(tmp_path, monkeypatch, lane, record_property):
    import multiprocessing

    from qqtools.plugins.qexp.runtime.resources import idle_job as admission

    runtime = _runtime(tmp_path)
    set_cpu_lane_capacity(runtime.root, capacity=1)
    supervisor = IdleJobSupervisor(runtime)
    ctx = multiprocessing.get_context("spawn")
    client, server = ctx.Pipe()
    child = ctx.Process(target=_contending_training, args=(runtime.root, lane, server))
    write = admission.atomic_replace
    timeline = {}

    def publish(path, value):
        def slow_disk(step):
            if step != "directory_fsync" or timeline or path.name != "ownership.json":
                return
            child.start()
            assert client.poll(5)
            event, timeline["attempt"] = client.recv()
            assert event == "attempt"
            assert not client.poll(0.12)
            timeline["disk_resumed"] = time.monotonic()

        return write(path, value, io_step_observer=slow_disk)

    try:
        with monkeypatch.context() as inject:
            inject.setattr(admission, "atomic_replace", publish)
            supervised_tick(supervisor, POLICY)
        assert client.poll(5)
        event, timeline["revoked"] = client.recv()
        assert event == "revoked"
        assert read_idle_job_ownership(runtime.root)["phase"] == "stopping"
        client.send("retry")
        assert client.poll(3) and client.recv() == "still_blocked"
        _until(supervisor, lambda _: read_idle_job_ownership(runtime.root) is None, demand="busy")
        timeline["cleaned"] = time.monotonic()
        client.send("cleaned")
        assert client.poll(5)
        event, timeline["reserved"] = client.recv()
        assert event == "reserved"
        child.join(3)
        assert child.exitcode == 0
        assert list(timeline.values()) == sorted(timeline.values())
        record_property("attempt_to_revoked_seconds", timeline["revoked"] - timeline["attempt"])
        record_property("revoked_to_cleaned_seconds", timeline["cleaned"] - timeline["revoked"])
    finally:
        if child.is_alive():
            child.kill()
            child.join(3)
        client.close()
        server.close()
        assert supervisor.shutdown()


@pytest.mark.parametrize("lane", ["cpu", "gpu"])
def test_training_revokes_prepared_owner_before_helper_creation(tmp_path, monkeypatch, lane):
    runtime = _runtime(tmp_path)
    set_cpu_lane_capacity(runtime.root, capacity=1)
    supervisor = IdleJobSupervisor(runtime)
    spawn = idle_job_effects.spawn_idle_job

    def admit():
        if lane == "cpu":
            return reserve_cpu(runtime.root, "training", 1)
        return reserve(runtime.root, "training", [0])

    def revoke_before_spawn(directory, **kwargs):
        with pytest.raises(IdleJobAdmissionBlocked):
            admit()
        return spawn(directory, **kwargs)

    monkeypatch.setattr(idle_job_effects, "spawn_idle_job", revoke_before_spawn)
    monkeypatch.setattr(idle_job_process.subprocess, "Popen", lambda *a, **kw: pytest.fail("spawn after revocation"))
    try:
        status = supervised_tick(supervisor, POLICY)
        assert (status["state"], status["reason"]) == ("stopping", "training_demand")
        owner = read_idle_job_ownership(runtime.root)
        assert owner["phase"] == "stopping"
        with pytest.raises(IdleJobAdmissionBlocked):
            admit()
        status = _until(supervisor, lambda _: read_idle_job_ownership(runtime.root) is None, demand="busy")
        assert status["last_exit_reason"] == "training_demand"
        assert status["failure_count"] == 0
        assert status["next_retry_at"] is None
        assert idle_job_processes_exited(idle_job_instance_path(runtime.root, owner["instance_id"]))
        assert admit()["reservation"]["task_id"] == "training"
    finally:
        assert supervisor.shutdown()


def test_ambiguous_owner_publication_retains_cleanup_until_verified(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.agent import idle_job
    from qqtools.plugins.qexp.runtime.resources import idle_job as admission

    runtime = _runtime(tmp_path)
    supervisor = IdleJobSupervisor(runtime)
    replace = admission.atomic_replace
    seen = []

    def ambiguous(path, value):
        def fail(stage):
            if stage == "directory_fsync" and path.name == "ownership.json":
                owner = read_idle_job_ownership(runtime.root)
                assert owner["phase"] == "prepared"
                seen.append(owner["instance_id"])
                raise OSError("cannot confirm directory persistence")

        return replace(path, value, io_step_observer=fail)

    try:
        with monkeypatch.context() as delayed:
            delayed.setattr(admission, "atomic_replace", ambiguous)
            delayed.setattr(
                idle_job_effects, "spawn_idle_job", lambda *a, **kw: pytest.fail("spawn after unknown write")
            )
            delayed.setattr(idle_job, "seal_unstarted_idle_job", lambda prep: False)
            assert supervised_tick(supervisor, POLICY)["reason"] == "cleanup_uncertain"
        assert seen == [read_idle_job_ownership(runtime.root)["instance_id"]]
        with pytest.raises(IdleJobAdmissionBlocked):
            reserve(runtime.root, "training", [0])
        _until(supervisor, lambda _: read_idle_job_ownership(runtime.root) is None, demand="busy")
        assert reserve(runtime.root, "training", [0])["reservation"]["task_id"] == "training"
    finally:
        assert supervisor.shutdown()


def test_expired_gpu_provisional_allows_idle_and_late_attach_revokes_it(tmp_path):
    from qqtools.plugins.qexp.runtime.paths import local_paths
    from qqtools.plugins.qexp.runtime.resources.idle_job import read_idle_job_demand
    from qqtools.plugins.qexp.runtime.resources.reservations import attach
    from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json

    runtime = _runtime(tmp_path)
    supervisor = IdleJobSupervisor(runtime)
    record = reserve(runtime.root, "training", [0])["reservation"]
    reservation_id = record["reservation_id"]
    path = local_paths(runtime.root)["provisional"] / f"{reservation_id}.json"
    value = read_json(path)
    value["reservation"]["expires_at"] = "2000-01-01T00:00:00Z"
    atomic_replace(path, value)
    try:
        _until(supervisor, lambda status: status["state"] == "running")
        assert path.exists()
        before = read_idle_job_demand(runtime.root)
        with pytest.raises(IdleJobAdmissionBlocked):
            attach(runtime.root, reservation_id, "attempt", 1)
        assert read_idle_job_demand(runtime.root) == before + 1
        assert read_idle_job_ownership(runtime.root)["phase"] == "stopping"
        assert not reservation_snapshot(runtime.root).active
        assert path.exists()
        _until(supervisor, lambda status: read_idle_job_ownership(runtime.root) is None, demand="busy")
        attach(runtime.root, reservation_id, "attempt", 1)
        assert reservation_snapshot(runtime.root).active[0]["attempt_id"] == "attempt"
    finally:
        assert supervisor.shutdown()


def test_capability_classification_reflects_lifecycle_transitions(tmp_path, monkeypatch):
    import os

    from qqtools.plugins.qexp.agent.capabilities import assess_machine_capabilities
    from qqtools.plugins.qexp.agent.config import load_agent_config
    from qqtools.plugins.qexp.agent.diagnostic_recovery import _pid_start_time_ticks
    from qqtools.plugins.qexp.agent.intake import assess_machine
    from qqtools.plugins.qexp.runtime.store import atomic_replace

    runtime = _runtime(tmp_path)
    set_idle_job_config(runtime, idle_delay_seconds=60)
    runtime_id = runtime.observe_instance_id()
    cfg_rev = load_agent_config(runtime).revision
    pid = os.getpid()
    ticks = _pid_start_time_ticks(pid)
    runtime.paths["agent"].mkdir(parents=True, exist_ok=True)
    runtime.paths["pid"].write_text(f"{pid}\n", encoding="utf-8")
    atomic_replace(
        runtime.paths["agent"] / "status.json",
        {
            "machine_agent": {
                "state": "active",
                "pid": pid,
                "instance_id": "inst-live",
                "pid_start_time_ticks": ticks,
                "runtime_id": runtime_id,
                "inventory_revision": 0,
                "observed_agent_mode": "daemon",
                "policy_revision_requested": cfg_rev,
                "policy_revision_acknowledged": cfg_rev,
                "reconciled_project_ids": [],
                "ready": True,
                "heartbeat_at": "2026-11-04T00:00:00Z",
            }
        },
    )
    supervisor = IdleJobSupervisor(runtime)
    try:
        # 1. Daemon mode with no registered Projects: intake inactive, idle_job healthy (idle_delay)
        supervised_tick(supervisor, POLICY)
        report = assess_machine(runtime)
        assert report["intake"] == "inactive"
        assert report["capabilities"]["idle_job"]["status"] == "healthy"
        assert report["capabilities"]["idle_job"]["code"] == "idle_delay"

        # 2. Training preemption (busy) -> healthy
        supervisor.tick(DemandObservation("busy"), gpu_policy=POLICY)
        cap_busy = assess_machine(runtime)["capabilities"]["idle_job"]
        assert cap_busy["status"] == "healthy" and cap_busy["code"] == "busy"

        # 3. unknown_demand during waiting -> degraded
        supervisor.tick(
            DemandObservation("unknown", "authority_unready"),
            gpu_policy=POLICY,
            demand_detail={"code": "authority_unready", "project_count": 0, "projects": []},
            agent_instance_id="inst-live",
        )
        cap_wait_unk = assess_machine(runtime)["capabilities"]["idle_job"]
        assert cap_wait_unk["status"] == "degraded" and cap_wait_unk["code"] == "unknown_demand"
        assert cap_wait_unk["requires_action"] is False

        # 4. unknown_demand during stopping -> degraded
        from qqtools.plugins.qexp.agent.idle_job_process import current_boot_id
        from qqtools.plugins.qexp.runtime.resources.idle_job import (
            clear_idle_job_ownership,
            idle_job_guard,
            write_idle_job_ownership,
        )

        with idle_job_guard(runtime.root):
            write_idle_job_ownership(
                runtime.root,
                {
                    "version": 2,
                    "runtime_id": runtime_id,
                    "boot_id": current_boot_id(),
                    "instance_id": "a" * 32,
                    "phase": "stopping",
                    "config_revision": load_agent_config(runtime).revision,
                    "gpu_ids": [0],
                    "parent_pid": pid,
                    "parent_start_ticks": ticks,
                    "created_at": "2026-11-04T00:00:00Z",
                },
            )
        try:
            supervisor._report(state="stopping", reason="unknown_demand")
            cap_stop_unk = assess_machine(runtime)["capabilities"]["idle_job"]
            assert cap_stop_unk["status"] == "degraded" and cap_stop_unk["code"] == "unknown_demand"
            assert cap_stop_unk["detail"]["state"] == "stopping"
        finally:
            with idle_job_guard(runtime.root):
                clear_idle_job_ownership(runtime.root, "a" * 32)

        # 5. Backoff -> degraded with failure_count and last_exit_reason
        supervisor._state = replace(
            supervisor._state, retry=replace(supervisor._state.retry, failures=2, at=time.time() + 30)
        )
        supervisor._last_exit = {"reason": "nonzero_exit"}
        supervisor._report(state="backoff", reason="launch_failed")
        cap_backoff = assess_machine(runtime)["capabilities"]["idle_job"]
        assert cap_backoff["status"] == "degraded" and cap_backoff["code"] == "backoff"
        assert cap_backoff["requires_action"] is False
        assert cap_backoff["detail"]["failure_count"] == 2
        assert cap_backoff["detail"]["last_exit_reason"] == "nonzero_exit"

        # 6. cleanup_uncertain, config_invalid, malformed_status with retained running & stopping owners -> blocked + may_block
        for owner_phase in ("running", "stopping"):
            with idle_job_guard(runtime.root):
                write_idle_job_ownership(
                    runtime.root,
                    {
                        "version": 2,
                        "runtime_id": runtime_id,
                        "boot_id": current_boot_id(),
                        "instance_id": "b" * 32,
                        "phase": owner_phase,
                        "config_revision": load_agent_config(runtime).revision,
                        "gpu_ids": [0],
                        "parent_pid": pid,
                        "parent_start_ticks": ticks,
                        "created_at": "2026-11-04T00:00:00Z",
                    },
                )
            try:
                for blocked_reason in ("cleanup_uncertain", "config_invalid"):
                    supervisor._report(state="blocked", reason=blocked_reason)
                    cap_blocked = assess_machine_capabilities(
                        runtime,
                        runtime_id=runtime_id,
                        agent_state="running",
                        process={"instance_id": "inst-live"},
                        identity_available=True,
                    )["idle_job"]
                    assert cap_blocked["status"] == "blocked" and cap_blocked["code"] == blocked_reason
                    assert cap_blocked["requires_action"] is True
                    assert cap_blocked["detail"]["training_admission_impact"] == "may_block"

                (runtime.root / "idle-job" / "status.json").write_text("{corrupt", encoding="utf-8")
                cap_malformed = assess_machine_capabilities(
                    runtime,
                    runtime_id=runtime_id,
                    agent_state="running",
                    process={"instance_id": "inst-live"},
                    identity_available=True,
                )["idle_job"]
                assert cap_malformed["status"] == "blocked" and cap_malformed["code"] == "malformed_status"
                assert cap_malformed["requires_action"] is True
                assert cap_malformed["detail"]["training_admission_impact"] == "may_block"
            finally:
                with idle_job_guard(runtime.root):
                    clear_idle_job_ownership(runtime.root, "b" * 32)
    finally:
        assert supervisor.shutdown()


def test_spawn_acknowledgement_lost_cannot_seal_or_duplicate_helper(tmp_path, monkeypatch):
    runtime = _runtime(tmp_path)
    supervisor = IdleJobSupervisor(runtime)
    children = []
    spawn = idle_job_effects.spawn_idle_job

    def lose_result(*args, **kwargs):
        children.append(spawn(*args, **kwargs))
        raise OSError("lost return from spawn")

    monkeypatch.setattr(idle_job_effects, "spawn_idle_job", lose_result)
    try:
        assert supervised_tick(supervisor, POLICY)["reason"] == "cleanup_uncertain"
        assert len(children) == 1
        preparation = supervisor._preparation
        assert preparation.endpoint is None
        assert preparation.spawn_state is idle_job_effects.SpawnState.UNKNOWN
        assert read_idle_job_ownership(runtime.root) == preparation.owner
        assert not idle_job_effects.seal_unstarted_idle_job(preparation)
        assert idle_job_effects.spawn_prepared_idle_job(preparation).status is idle_job_effects.EffectStatus.REJECTED
        assert len(children) == 1
        # The caller lost the Popen return. Only the fault injector can reap it.
        children[0].wait(timeout=8)
        _until(supervisor, lambda _: read_idle_job_ownership(runtime.root) is None, demand="busy")
    finally:
        for child in children:
            child.wait(timeout=8)
        assert supervisor.shutdown()


@pytest.mark.parametrize("unlinked", [False, True])
def test_live_release_retry_never_bypasses_backoff(tmp_path, monkeypatch, unlinked):
    runtime = _runtime(tmp_path)
    set_idle_job_config(runtime, command=f'{sys.executable} -c "raise SystemExit(7)"')
    wall = time.time()
    supervisor = IdleJobSupervisor(runtime, wall_clock=lambda: wall)
    clear = idle_job_effects.clear_idle_job_ownership
    attempts = []

    def fail_once(root, instance_id):
        attempts.append(instance_id)
        if len(attempts) == 1:
            if unlinked:
                clear(root, instance_id)
            raise OSError("ownership removal interrupted")
        clear(root, instance_id)

    monkeypatch.setattr(idle_job_effects, "clear_idle_job_ownership", fail_once)
    try:
        _until(supervisor, lambda _: bool(attempts))
        assert len(attempts) == 1
        for _ in range(3):
            status = supervised_tick(supervisor, POLICY)
            assert status["reason"] != "preparing"
            assert status["failure_count"] == 1
            assert status["next_retry_at"] == wall + 1
        assert status["state"] == "backoff"
        assert read_idle_job_ownership(runtime.root) is None
        assert len(list((runtime.root / "idle-job" / "instances").iterdir())) == 1
    finally:
        assert supervisor.shutdown()
