"""Control operations require stronger evidence than readable Agent status."""

import os
from contextlib import contextmanager
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent import helpers, lifecycle, process, setup
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.runtime.locks import exclusive
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json

pytestmark = pytest.mark.integration


@pytest.fixture
def runtime(tmp_path: Path) -> MachineRuntime:
    runtime = MachineRuntime(tmp_path / "machine")
    setup.initialize_machine(runtime, "gpu-1")
    return runtime


def _publish(runtime, *, generation=None):
    pid = os.getpid()
    runtime.paths["pid"].write_text(str(pid), encoding="utf-8")
    helpers._publish_process_status(
        runtime,
        instance_id="test-owner",
        pid=pid,
        start_ticks=helpers._pid_start_time_ticks(pid),
        waiting_for_first_registration=False,
        runtime_id=generation or runtime.observe_instance_id(),
    )


def test_failed_status_read_preserves_owner_and_blocks_replacement(runtime, monkeypatch):
    _publish(runtime)
    old = runtime.observe_instance_id()
    monkeypatch.setattr(lifecycle.os, "kill", lambda *_: pytest.fail("unverified signal"))
    with exclusive(runtime.paths["scheduler_lock"], blocking=False) as acquired:
        assert acquired
        with monkeypatch.context() as faults:

            def unavailable(path):
                raise OSError("status unavailable")

            faults.setattr(helpers, "read_json", unavailable)
            with pytest.raises(lifecycle.MachineAgentStopError, match="recovery_blocked"):
                lifecycle.stop_machine_agent(runtime)
        assert runtime.paths["pid"].read_text() == str(os.getpid())
        assert helpers._active_machine_identity(runtime)[1] == "test-owner"
        runtime.paths["pid"].unlink()
        for detach in (False, True):
            with pytest.raises(setup.SetupOperationalError):
                setup.initialize_machine(runtime, "gpu-2", confirmed=True, detach_old_runtime=detach)
        assert runtime.observe_instance_id() == old
        assert not runtime.paths["replacement_transaction"].exists()
    assert setup.initialize_machine(runtime, "gpu-2", confirmed=True)["new_runtime_id"] != old


def test_interrupted_shutdown_cannot_start_successor(runtime, monkeypatch):
    monkeypatch.setattr(process, "spawn_machine_agent_process", lambda *_a, **_kw: pytest.fail("premature spawn"))
    with exclusive(runtime.paths["scheduler_lock"], blocking=False) as acquired:
        assert acquired
        with pytest.raises(lifecycle.MachineAgentStopError, match="recovery_blocked"):
            lifecycle.restart_machine_agent(runtime)
    assert lifecycle.stop_machine_agent(runtime) is False


@pytest.mark.parametrize("fault", ["foreign", "unreadable", "malformed_pid"])
def test_unverified_live_pid_is_neither_signalled_nor_removed(runtime, monkeypatch, fault):
    _publish(runtime, generation="foreign" if fault == "foreign" else None)
    if fault == "unreadable":
        (runtime.paths["agent"] / "status.json").write_text("{")
    if fault == "malformed_pid":
        runtime.paths["pid"].write_text("bad")
    before = runtime.paths["pid"].read_bytes()
    monkeypatch.setattr(lifecycle.os, "kill", lambda *_: pytest.fail("unverified signal"))
    with pytest.raises(lifecycle.MachineAgentStopError, match="recovery_blocked"):
        lifecycle.stop_machine_agent(runtime)
    assert runtime.paths["pid"].read_bytes() == before


def test_resume_requires_scheduler_exclusion_without_recreating_identity(runtime, monkeypatch):
    original = setup._clear_old_local_state

    def interrupt(target):
        original(target)
        raise OSError("after archive")

    with monkeypatch.context() as faults:
        faults.setattr(setup, "_clear_old_local_state", interrupt)
        with pytest.raises(OSError, match="after archive"):
            setup.initialize_machine(runtime, "gpu-2", confirmed=True)
    transaction = read_json(runtime.paths["replacement_transaction"])["replacement"]
    assert transaction["phase"] == "archived"
    with runtime.scheduler_authority(blocking=False) as acquired:
        assert acquired
        assert not runtime.paths["identity"].exists()
        with pytest.raises(setup.SetupOperationalError):
            setup.initialize_machine(runtime, "gpu-2", confirmed=True)
        assert not runtime.paths["identity"].exists()
    assert setup.initialize_machine(runtime, "gpu-2", confirmed=True)["new_runtime_id"] == transaction["new_runtime_id"]


def test_foreground_activation_rechecks_generation_under_scheduler_lock(runtime, monkeypatch):
    original = runtime.scheduler_authority

    @contextmanager
    def changed(**kwargs):
        with original(**kwargs) as acquired:
            assert acquired
            atomic_replace(runtime.paths["identity"], {"machine_runtime": {"instance_id": "replacement"}})
            yield True

    monkeypatch.setattr(runtime, "scheduler_authority", changed)
    monkeypatch.setattr(lifecycle.ProjectIOExecutor, "begin_epoch", lambda *_: pytest.fail("epoch created"))
    with pytest.raises(lifecycle.MachineAgentStartBlockedError):
        lifecycle.run_machine_agent_loop(runtime)
    assert not runtime.paths["pid"].exists()


def test_transient_status_error_leaves_running_agent_stoppable(runtime, monkeypatch):
    child = lifecycle.start_machine_agent(runtime, available_gpus=[], loop_interval=0.1)
    try:
        before = helpers._active_machine_identity(runtime)
        assert before and before[0] == child.pid
        with monkeypatch.context() as faults:

            def unavailable(path):
                raise OSError("status unavailable")

            faults.setattr(helpers, "read_json", unavailable)
            with pytest.raises(lifecycle.MachineAgentStopError, match="recovery_blocked"):
                lifecycle.stop_machine_agent(runtime)
        assert child.poll() is None
        assert helpers._active_machine_identity(runtime) == before
        assert not setup.machine_init_facts(runtime)["local_execution_excluded"]
        assert lifecycle.stop_machine_agent(runtime)
        child.wait(timeout=5)
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=10)


@pytest.mark.parametrize("detach", [True, False])
@pytest.mark.parametrize("phase", ["staged", "archived"])
def test_pending_replacement_rechecks_execution(runtime, monkeypatch, detach, phase):
    def interrupt(*args, **kwargs):
        if phase == "archived":
            clear(runtime)
        raise OSError("interrupted")

    clear = setup._clear_old_local_state
    with monkeypatch.context() as faults:
        faults.setattr(setup, "_archive_tree" if phase == "staged" else "_clear_old_local_state", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            setup.initialize_machine(runtime, "gpu-2", confirmed=True, detach_old_runtime=detach)
    transaction = runtime.paths["replacement_transaction"].read_bytes()
    identity = runtime.paths["identity"]
    before = identity.read_bytes() if identity.exists() else None
    runtime.paths["pid"].parent.mkdir(parents=True, exist_ok=True)
    for value in ("invalid", str(os.getpid())):
        runtime.paths["pid"].write_text(value)
        with pytest.raises(setup.SetupOperationalError, match="live or ambiguous"):
            setup.initialize_machine(runtime, "gpu-2", confirmed=True, detach_old_runtime=detach)
        assert runtime.paths["pid"].read_text() == value
        assert runtime.paths["replacement_transaction"].read_bytes() == transaction
        assert (identity.read_bytes() if identity.exists() else None) == before
    if phase == "archived":
        path = runtime.paths["replacement_transaction"]
        damaged = read_json(path)
        del damaged["replacement"]["old_runtime_id"]
        atomic_replace(path, damaged)
        with pytest.raises(setup.SetupOperationalError, match="previous runtime identity"):
            setup.initialize_machine(runtime, "gpu-2", confirmed=True, detach_old_runtime=detach)
        assert runtime.paths["pid"].read_text() == str(os.getpid())
        path.write_bytes(transaction)
    runtime.paths["pid"].unlink()
    assert (
        setup.initialize_machine(runtime, "gpu-2", confirmed=True, detach_old_runtime=detach)["action"]
        == "reinitialized"
    )


def test_identity_read_failure_never_replaces_existing_generation(runtime, monkeypatch):
    from qqtools.plugins.qexp.agent import identity

    before = runtime.paths["identity"].read_bytes()

    def unavailable(path):
        raise OSError("unavailable")

    monkeypatch.setattr(identity, "read_json", unavailable)
    with pytest.raises(identity.MachineRuntimeIdentityError):
        _ = runtime.instance_id
    assert runtime.paths["identity"].read_bytes() == before
