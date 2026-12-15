"""Deliver one local dispatch observation without consulting Projects."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .idle_job_observation import DemandObservation

if TYPE_CHECKING:
    from ..gpu_policy import GpuPolicyView, GpuReservationPolicy
    from .context import TrainingSignal
    from .idle_job import IdleJobSupervisor


def advance_machine_idle_job(
    supervisor: IdleJobSupervisor,
    *,
    training: TrainingSignal,
    gpu_observation: tuple[GpuReservationPolicy, GpuPolicyView] | None,
    instance_id: str,
    partition_observation: str | None,
    enablement_converged: bool,
) -> dict[str, Any]:
    """Deliver at most one tick, even if publication or supervision fails."""
    if training == "busy":
        facts = DemandObservation("busy")
    elif training != "quiet":
        facts = DemandObservation("unknown", "dispatch_cycle_incomplete")
    elif not enablement_converged:
        facts = DemandObservation("unknown", "enablement_unready")
    elif partition_observation not in ("clear", "pending"):
        facts = DemandObservation("unknown", "partition_unknown")
    elif gpu_observation is None:
        facts = DemandObservation("unknown", "gpu_policy_unknown")
    else:
        facts = DemandObservation("idle")
    policy, view = gpu_observation or (None, None)
    try:
        return supervisor.tick(
            facts,
            gpu_policy=policy,
            gpu_view=view,
            launch_allowed=partition_observation == "clear",
            agent_instance_id=instance_id,
        )
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError, KeyError):
        # tick invalidates credit and closes the permit before propagating.
        return {}
