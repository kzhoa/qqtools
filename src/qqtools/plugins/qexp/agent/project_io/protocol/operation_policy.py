"""Handler-free operation policy metadata shared by Executor and Worker."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .records import PROJECT_IO_OPERATIONS

WorkerExitOutcome = Literal["outcome_unknown", "retryable_error"]


@dataclass(frozen=True, slots=True)
class OperationPolicy:
    """Handler-free recovery and mutation policy for one Project I/O operation."""

    operation_kind: str
    mutating: bool
    worker_exit_outcome: WorkerExitOutcome

    def __post_init__(self) -> None:
        expected_outcome: WorkerExitOutcome = "outcome_unknown" if self.mutating else "retryable_error"
        if self.worker_exit_outcome != expected_outcome:
            raise ValueError(
                f"Operation {self.operation_kind!r} has inconsistent worker_exit_outcome "
                f"{self.worker_exit_outcome!r} for mutating={self.mutating!r}."
            )


def _policy(operation_kind: str, *, mutating: bool) -> OperationPolicy:
    return OperationPolicy(
        operation_kind=operation_kind,
        mutating=mutating,
        worker_exit_outcome="outcome_unknown" if mutating else "retryable_error",
    )


def _build_operation_policies() -> dict[str, OperationPolicy]:
    policies = (
        _policy("validate_binding", mutating=False),
        _policy("upgrade_service", mutating=True),
        _policy("submission_control_service", mutating=True),
        _policy("observation_service", mutating=True),
        _policy("group_service_probe", mutating=False),
        _policy("group_service_advance", mutating=True),
        _policy("progress_projection", mutating=True),
        _policy("legacy_capture_read", mutating=False),
        _policy("legacy_capture_scan", mutating=False),
        _policy("recovery_source_hold", mutating=True),
        _policy("recovery_admission", mutating=True),
        _policy("recovery_source_release", mutating=True),
        _policy("recovery_group_authority", mutating=True),
        _policy("recovery_capture_transition", mutating=True),
        _policy("scheduler_observe", mutating=False),
        _policy("scheduler_primary_probe", mutating=False),
        _policy("scheduler_verify_primary_emptiness", mutating=False),
        _policy("scheduler_quiescence_probe", mutating=False),
        _policy("idle_job_probe", mutating=False),
        _policy("idle_decision_guard", mutating=False),
        _policy("scheduler_claim", mutating=True),
        _policy("scheduler_launch_authorize", mutating=True),
        _policy("scheduler_reservation_reconcile", mutating=True),
        # QQTOOLS-COMPAT-0037: non-mutating worker no-op for v1.4.6 scheduler_due_offer requests.
        _policy("scheduler_due_offer", mutating=False),
        _policy("scheduler_ready_index_build", mutating=True),
        _policy("maintenance_descriptor_advance", mutating=True),
        _policy("maintenance_flush_event", mutating=True),
        _policy("machine_snapshot_publish", mutating=True),
        _policy("registration_renew", mutating=True),
        _policy("activation_observe", mutating=False),
        _policy("activation_consumer_register", mutating=True),
        _policy("activation_consumer_ack", mutating=True),
        _policy("activation_consumer_retire", mutating=True),
        _policy("scheduling_readiness_publish", mutating=True),
        _policy("authority_service", mutating=False),
        _policy("authority_renewal", mutating=False),
        _policy("authority_orphan_recovery", mutating=True),
        _policy("authority_termination_commit", mutating=True),
        _policy("authority_terminal_observe", mutating=False),
        _policy("authority_terminal_publish", mutating=True),
        _policy("authority_running_publish", mutating=True),
    )
    mapping = {policy.operation_kind: policy for policy in policies}
    if len(mapping) != len(policies) or frozenset(mapping) != PROJECT_IO_OPERATIONS:
        raise RuntimeError("OPERATION_POLICIES must exactly partition PROJECT_IO_OPERATIONS.")
    return mapping


OPERATION_POLICIES: dict[str, OperationPolicy] = _build_operation_policies()

OUTCOME_UNKNOWN_ON_WORKER_EXIT: frozenset[str] = frozenset(
    kind for kind, policy in OPERATION_POLICIES.items() if policy.worker_exit_outcome == "outcome_unknown"
)
RETRYABLE_ON_WORKER_EXIT: frozenset[str] = frozenset(
    kind for kind, policy in OPERATION_POLICIES.items() if policy.worker_exit_outcome == "retryable_error"
)

if (
    OUTCOME_UNKNOWN_ON_WORKER_EXIT & RETRYABLE_ON_WORKER_EXIT
    or OUTCOME_UNKNOWN_ON_WORKER_EXIT | RETRYABLE_ON_WORKER_EXIT != PROJECT_IO_OPERATIONS
):
    raise RuntimeError("Project I/O worker-exit recovery policy must partition every operation.")


__all__ = [
    "OPERATION_POLICIES",
    "OUTCOME_UNKNOWN_ON_WORKER_EXIT",
    "OperationPolicy",
    "RETRYABLE_ON_WORKER_EXIT",
    "WorkerExitOutcome",
]
