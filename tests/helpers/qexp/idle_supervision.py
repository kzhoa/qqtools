"""Drive direct local supervision with the GPU view normally supplied by dispatch."""

from unittest.mock import patch

from qqtools.plugins.qexp.agent import idle_job
from qqtools.plugins.qexp.agent.idle_job_observation import DemandObservation
from qqtools.plugins.qexp.gpu_policy import resolve_gpu_policy


def idle_view(supervisor, policy):
    return resolve_gpu_policy(
        supervisor.root,
        discovery=policy.discovery,
        environment_gpu_ids=policy.environment_gpu_ids,
        environment_status=policy.environment_status,
    )


def supervised_tick(supervisor, policy, *, demand="idle", budget=1.0, **kwargs):
    """Keep the existing simulated countdown and barrier budgets in direct tests."""
    view = idle_view(supervisor, policy) if demand == "idle" else None
    with patch.object(idle_job, "IDLE_DECISION_SECONDS", budget):
        return supervisor.tick(DemandObservation(demand), gpu_policy=policy, gpu_view=view, **kwargs)
