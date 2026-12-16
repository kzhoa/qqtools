"""Operation membership and transient observation outcomes for Project I/O drivers."""

from __future__ import annotations

from enum import Enum

ORDINARY_ACTIVATION = frozenset(
    {
        "activation_consumer_ack",
        "activation_consumer_register",
        "activation_consumer_retire",
        "activation_observe",
        "authority_service",
        "legacy_capture_read",
        "legacy_capture_scan",
        "observation_service",
        "progress_projection",
        "recovery_admission",
        "recovery_capture_transition",
        "recovery_group_authority",
        "recovery_source_hold",
        "recovery_source_release",
        "scheduling_readiness_publish",
        "submission_control_service",
    }
)

PREVALIDATION_ACTIVATION = frozenset(
    {
        "authority_orphan_recovery",
        "authority_renewal",
        "authority_running_publish",
        "authority_terminal_observe",
        "authority_terminal_publish",
        "authority_termination_commit",
    }
)

ACTIVATION_OPERATIONS = ORDINARY_ACTIVATION | PREVALIDATION_ACTIVATION


LOSS_BACKOFF_OPERATIONS = frozenset(
    {"maintenance_descriptor_advance", "scheduler_launch_authorize", "scheduler_ready_index_build"}
)
# An operation's loss policy must never grant admission to this path.
SERVICE_OPERATIONS = ACTIVATION_OPERATIONS | {
    "maintenance_descriptor_advance",
    "maintenance_flush_event",
    "scheduler_launch_authorize",
    "scheduler_ready_index_build",
}


class RequestWait(Enum):
    """Observations without a result. A start hint is not proof of execution."""

    PROCESS_PRESENT = "process_present"
    NO_START_HINT = "no_start_hint"
    START_DISAPPEARED = "start_disappeared"
