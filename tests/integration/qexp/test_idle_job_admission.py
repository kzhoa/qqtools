"""Idle Job occupancy preempts before GPU or CPU reservation admission."""

import errno
import uuid

import pytest

from qqtools.plugins.qexp.runtime.resources.cpu_lane import reserve_cpu, set_cpu_lane_capacity
from qqtools.plugins.qexp.runtime.resources.idle_job import (
    IdleJobAdmissionBlocked,
    clear_idle_job_ownership,
    idle_job_guard,
    idle_job_instance_path,
    read_idle_job_demand,
    read_idle_job_ownership,
    write_idle_job_ownership,
)
from qqtools.plugins.qexp.runtime.resources.reservations import reservation_snapshot, reserve
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _occupy(root, version=1, phase="running", **identity):
    record = {
        "version": version,
        "runtime_id": "machine-runtime",
        "instance_id": uuid.uuid4().hex,
        "boot_id": str(uuid.uuid4()),
        "phase": phase,
        "config_revision": 1,
        "gpu_ids": [0],
        "parent_pid": 123,
        "parent_start_ticks": 1,
        "created_at": "2026-11-04T00:00:00Z",
        **identity,
    }
    with idle_job_guard(root):
        write_idle_job_ownership(root, record)
    return record


@pytest.mark.parametrize("lane", ["same_gpu", "different_gpu", "cpu"])
@pytest.mark.parametrize(("version", "phase"), [(1, "launching"), (1, "running"), (1, "stopping"), (2, "prepared")])
def test_training_waits_for_entire_idle_job_cleanup(tmp_path, lane, version, phase):
    record = _occupy(tmp_path, version, phase)
    set_cpu_lane_capacity(tmp_path, capacity=1)

    def admit():
        if lane == "cpu":
            return reserve_cpu(tmp_path, "training", 1)
        return reserve(tmp_path, "training", [0 if lane == "same_gpu" else 3])

    with pytest.raises(IdleJobAdmissionBlocked):
        admit()
    assert not reservation_snapshot(tmp_path).reservations
    assert read_idle_job_ownership(tmp_path) == {**record, "phase": "stopping"}
    assert read_idle_job_demand(tmp_path) == 1
    assert (
        read_json(idle_job_instance_path(tmp_path, record["instance_id"]) / "stop.json")["reason"] == "training_demand"
    )
    with idle_job_guard(tmp_path):
        clear_idle_job_ownership(tmp_path, record["instance_id"])
    assert admit()["reservation"]["task_id"] == "training"


def test_ineligible_cpu_work_does_not_interrupt_idle_timer(tmp_path):
    _occupy(tmp_path)
    set_cpu_lane_capacity(tmp_path, capacity=0)
    with pytest.raises(ValueError, match="insufficient"):
        reserve_cpu(tmp_path, "cannot-run", 1)
    assert read_idle_job_demand(tmp_path) == 0
    assert read_idle_job_ownership(tmp_path)["phase"] == "running"


def test_corrupt_ownership_blocks_admission_without_releasing_it(tmp_path):
    path = tmp_path / "idle-job" / "ownership.json"
    atomic_replace(path, {"idle_job": {"instance_id": "../foreign"}})
    with pytest.raises(ValueError):
        reserve(tmp_path, "training", [0])
    assert path.exists()
    assert not reservation_snapshot(tmp_path).reservations


def test_disabled_feature_does_not_create_idle_job_records(tmp_path):
    reserve(tmp_path, "training", [0])
    assert not (tmp_path / "idle-job").exists()


def test_machine_replacement_cannot_discard_uncertain_idle_job(tmp_path):
    from qqtools.plugins.qexp.agent.context import MachineRuntime
    from qqtools.plugins.qexp.agent.setup import SetupOperationalError, initialize_machine

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "test-machine")
    record = _occupy(runtime.root)
    before = runtime.instance_id
    with pytest.raises(SetupOperationalError, match="idle_job"):
        initialize_machine(runtime, "replacement", detach_old_runtime=True, confirmed=True)
    assert runtime.instance_id == before
    assert read_idle_job_ownership(runtime.root) == record


@pytest.mark.parametrize(
    ("evidence", "excluded"),
    [
        ("prior_boot", True),
        ("absent_group", True),
        ("foreign_intent", False),
        ("permission_denied", False),
        ("unsupported_group_probe", False),
        ("reused_guardian_pid", False),
    ],
)
def test_machine_replacement_requires_exit_proof_for_exact_owner(tmp_path, monkeypatch, evidence, excluded):
    from qqtools.plugins.qexp.agent import idle_job_process
    from qqtools.plugins.qexp.agent.context import MachineRuntime
    from qqtools.plugins.qexp.agent.setup import SetupOperationalError, initialize_machine, machine_init_facts
    from qqtools.plugins.qexp.infrastructure.process import ProcessIdentityRead

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "test-machine")
    before = runtime.observe_instance_id()
    boot_id = str(uuid.uuid4()) if evidence in {"prior_boot", "foreign_intent"} else idle_job_process.current_boot_id()
    owner = _occupy(runtime.root, runtime_id=before, boot_id=boot_id)
    directory = idle_job_instance_path(runtime.root, owner["instance_id"])
    identity = {key: owner[key] for key in ("runtime_id", "instance_id", "boot_id")}
    atomic_replace(
        directory / "intent.json",
        {
            "idle_job_intent": {
                **identity,
                "version": owner["version"],
                "parent_pid": owner["parent_pid"],
                "parent_start_ticks": owner["parent_start_ticks"],
                "gpu_ids": [1] if evidence == "foreign_intent" else owner["gpu_ids"],
                "command": ["qexp-idle-test"],
                "working_directory": str(tmp_path),
                "stop_timeout_seconds": 1.0,
            }
        },
    )
    atomic_replace(
        directory / "process.json",
        {
            "idle_job_process": {
                **identity,
                "version": 1,
                "supervisor_pid": 123,
                "supervisor_start_ticks": 10,
                "pid": 456,
                "process_group_id": 456,
                "start_time_ticks": 20,
                "started_at": "2026-12-15T00:00:00Z",
            }
        },
    )
    group_probes = []

    def probe_group(pgid, signum):
        group_probes.append((pgid, signum))
        error = {
            "absent_group": errno.ESRCH,
            "permission_denied": errno.EPERM,
            "unsupported_group_probe": errno.ENOSYS,
        }.get(evidence)
        if error is not None:
            raise OSError(error, "injected group probe result")

    monkeypatch.setattr(idle_job_process.os, "killpg", probe_group)
    monkeypatch.setattr(idle_job_process, "read_process_identity", lambda _pid: ProcessIdentityRead("present", 21))
    assert machine_init_facts(runtime)["local_execution_excluded"] is excluded
    assert group_probes == ([] if evidence in {"prior_boot", "foreign_intent"} else [(456, 0)])
    if not excluded:
        with pytest.raises(SetupOperationalError, match="idle_job:cleanup_unconfirmed"):
            initialize_machine(runtime, "replacement", detach_old_runtime=True, confirmed=True)
    assert runtime.observe_instance_id() == before
    assert read_idle_job_ownership(runtime.root) == owner


@pytest.mark.parametrize(("version", "phase"), [(True, "running"), (1, "prepared"), (3, "running"), (2, "ready")])
def test_unsupported_owner_blocks_training_without_rewrite(tmp_path, version, phase):
    record = _occupy(tmp_path)
    path = tmp_path / "idle-job" / "ownership.json"
    atomic_replace(path, {"idle_job": {**record, "version": version, "phase": phase}})
    original = path.read_bytes()
    with pytest.raises(ValueError):
        reserve(tmp_path, "training", [0])
    assert path.read_bytes() == original
    assert not reservation_snapshot(tmp_path).reservations


def test_ownership_faults_surface_admission_impact_without_blocking_intake(tmp_path):
    from qqtools.plugins.qexp.agent.context import MachineRuntime
    from qqtools.plugins.qexp.agent.idle_job_config import set_idle_job_config
    from qqtools.plugins.qexp.agent.idle_job_process import current_boot_id
    from qqtools.plugins.qexp.agent.intake import assess_machine
    from qqtools.plugins.qexp.agent.setup import initialize_machine

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "g1", agent_mode="daemon")
    runtime_id = runtime.observe_instance_id()
    boot_id = current_boot_id()

    def base_owner(**changes):
        return {
            "version": 2,
            "runtime_id": runtime_id,
            "boot_id": boot_id,
            "instance_id": uuid.uuid4().hex,
            "phase": "running",
            "config_revision": 1,
            "gpu_ids": [0],
            "parent_pid": 123,
            "parent_start_ticks": 1,
            "created_at": "2026-11-04T00:00:00Z",
            **changes,
        }

    # 1. Foreign ownership
    with idle_job_guard(runtime.root):
        write_idle_job_ownership(runtime.root, base_owner(runtime_id="foreign-runtime"))
    cap = assess_machine(runtime)["capabilities"]["idle_job"]
    assert cap["status"] == "blocked" and cap["code"] == "foreign_ownership"
    assert cap["requires_action"] is True and cap["detail"]["training_admission_impact"] == "may_block"

    # 2. Foreign boot
    with idle_job_guard(runtime.root):
        write_idle_job_ownership(runtime.root, base_owner(boot_id=str(uuid.uuid4())))
    cap = assess_machine(runtime)["capabilities"]["idle_job"]
    assert cap["status"] == "blocked" and cap["code"] == "foreign_boot"
    assert cap["requires_action"] is True and cap["detail"]["training_admission_impact"] == "may_block"

    # 3. Malformed ownership & unsupported owner version
    path = runtime.root / "idle-job" / "ownership.json"
    atomic_replace(path, {"idle_job": {"instance_id": "../bad"}})
    with pytest.raises(ValueError):
        reserve(runtime.root, "training", [0])
    cap = assess_machine(runtime)["capabilities"]["idle_job"]
    assert cap["status"] == "blocked" and cap["code"] == "malformed_ownership"
    assert cap["detail"]["training_admission_impact"] == "may_block"

    atomic_replace(path, {"idle_job": {**base_owner(), "version": 99}})
    with pytest.raises(ValueError):
        reserve(runtime.root, "training", [0])
    cap = assess_machine(runtime)["capabilities"]["idle_job"]
    assert cap["status"] == "blocked" and cap["code"] == "malformed_ownership"
    assert cap["detail"]["training_admission_impact"] == "may_block"

    # 4. Disabled config with retained valid ownership (stopped agent)
    set_idle_job_config(runtime, enabled=False)
    with idle_job_guard(runtime.root):
        write_idle_job_ownership(runtime.root, base_owner())
    with pytest.raises(IdleJobAdmissionBlocked):
        reserve(runtime.root, "training", [0])
    cap = assess_machine(runtime)["capabilities"]["idle_job"]
    assert cap["status"] == "blocked"
    assert cap["requires_action"] is True
    assert cap["detail"]["training_admission_impact"] == "may_block"
