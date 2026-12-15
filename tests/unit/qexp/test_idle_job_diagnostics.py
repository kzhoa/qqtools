"""The listener receives only local evidence and delivers one observation."""

from unittest.mock import Mock

import pytest

from qqtools.plugins.qexp.agent.idle_job_integration import advance_machine_idle_job
from qqtools.plugins.qexp.agent.idle_job_observation import DemandObservation


@pytest.mark.parametrize(
    ("training", "converged", "partition", "gpu", "expected"),
    [
        ("busy", False, "blocked", False, DemandObservation("busy")),
        ("unknown", True, "clear", True, DemandObservation("unknown", "dispatch_cycle_incomplete")),
        ("quiet", False, "clear", True, DemandObservation("unknown", "enablement_unready")),
        ("quiet", True, "blocked", True, DemandObservation("unknown", "partition_unknown")),
        ("quiet", True, None, True, DemandObservation("unknown", "partition_unknown")),
        ("quiet", True, "clear", False, DemandObservation("unknown", "gpu_policy_unknown")),
        ("quiet", True, "pending", True, DemandObservation("idle")),
        ("quiet", True, "clear", True, DemandObservation("idle")),
    ],
)
def test_dispatch_delivery(training, converged, partition, gpu, expected):
    supervisor = Mock(spec=["tick"])
    policy, view = (object(), object()) if gpu else (None, None)
    result = advance_machine_idle_job(
        supervisor,
        training=training,
        gpu_observation=(policy, view) if gpu else None,
        instance_id="agent-a",
        partition_observation=partition,
        enablement_converged=converged,
    )
    assert result is supervisor.tick.return_value
    supervisor.tick.assert_called_once_with(
        expected, gpu_policy=policy, gpu_view=view, launch_allowed=partition == "clear", agent_instance_id="agent-a"
    )
