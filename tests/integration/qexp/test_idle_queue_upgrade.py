"""Active Idle Job prepared-owner reconciliation and prior guard diagnostic readability."""

import multiprocessing
import shlex
import sys

import pytest

from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.idle_job import IdleJobSupervisor, idle_job_status
from qqtools.plugins.qexp.agent.idle_job_config import load_idle_job_config, set_idle_job_config
from qqtools.plugins.qexp.agent.idle_job_effects import prepare_idle_job
from qqtools.plugins.qexp.agent.idle_job_process import current_boot_id
from qqtools.plugins.qexp.agent.idle_job_status import state_path, status_path, validate_state
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.runtime.records import utc_now
from qqtools.plugins.qexp.runtime.resources.idle_job import idle_job_guard, read_idle_job_ownership
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from tests.helpers.qexp.lifecycle import LifecycleLab, wait_until
from tests.helpers.qexp.resources import track_and_shutdown_project_io_executors

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


@pytest.fixture(autouse=True)
def _cleanup(monkeypatch):
    yield from track_and_shutdown_project_io_executors(monkeypatch)


@pytest.fixture
def machine(tmp_path):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "test-machine", agent_mode="daemon")
    return runtime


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
