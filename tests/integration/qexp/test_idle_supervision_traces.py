"""Machine ingress denies permission for busy and unknown training signals."""

import sys
import time

import pytest

from qqtools.plugins.qexp.agent import idle_job_integration
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.idle_job import IdleJobSupervisor
from qqtools.plugins.qexp.agent.idle_job_config import set_idle_job_config
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.gpu_policy import GpuDiscovery, GpuReservationPolicy
from qqtools.plugins.qexp.runtime.resources.idle_job import read_idle_job_ownership
from tests.helpers.qexp.idle_supervision import idle_view, supervised_tick

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize(("training", "reason"), [("busy", "busy"), ("unknown", "unknown_demand")])
def test_training_signal_cannot_prepare_or_send_permit(tmp_path, prepared, training, reason):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "test-machine", agent_mode="daemon")
    marker = tmp_path / "ran"
    set_idle_job_config(
        runtime,
        enabled=True,
        command=f"""{sys.executable} -c "from pathlib import Path; Path('{marker}').touch()" """,
        idle_delay_seconds=0,
        stop_timeout_seconds=0.2,
    )
    supervisor = IdleJobSupervisor(runtime)
    policy = GpuReservationPolicy(GpuDiscovery((0,), "available"), None, "unset")
    gpu_observation = (policy, idle_view(supervisor, policy))
    held_endpoint = None
    try:
        if prepared:
            assert supervised_tick(supervisor, policy)["reason"] == "preparing"
            assert read_idle_job_ownership(runtime.root)["phase"] == "prepared"
            # Keep the helper alive through reconciliation. Otherwise closing the
            # permit can let it exit before the supervisor observes a live owner.
            endpoint = supervisor._preparation.endpoint
            held_endpoint = endpoint.dup()
            deadline = time.monotonic() + 5
            directory = runtime.root / "idle-job" / "instances" / read_idle_job_ownership(runtime.root)["instance_id"]
            while not (directory / "process.json").exists():
                assert time.monotonic() < deadline
                time.sleep(0.01)
        status = idle_job_integration.advance_machine_idle_job(
            supervisor,
            training=training,
            gpu_observation=gpu_observation,
            instance_id="test",
            enablement_converged=True,
            partition_observation="clear",
        )
        assert status["reason"] == reason
        if prepared:
            assert status["state"] == "stopping"
            assert endpoint.fileno() == -1
            assert read_idle_job_ownership(runtime.root)["phase"] == "stopping"
        else:
            assert read_idle_job_ownership(runtime.root) is None
            assert not (runtime.root / "idle-job" / "instances").exists()
    finally:
        if held_endpoint is not None:
            held_endpoint.close()
        assert supervisor.shutdown()
    assert not marker.exists()
