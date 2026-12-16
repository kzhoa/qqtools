"""Operation membership and transient observation outcomes for Project I/O drivers."""

from __future__ import annotations

from enum import Enum

# Exact business arguments selected at grant. Legacy captures accept a variable shape.
BACKGROUND_FIELDS = (
    ("activation_consumer_ack", ("process_fence", "epoch", "sequence", "reconstructed_floor", "require_current")),
    ("activation_consumer_register", ("process_fence",)),
    ("activation_consumer_retire", ()),
    ("activation_observe", ("replay_epoch", "replay_sequence")),
    ("legacy_capture_read", None),
    ("legacy_capture_scan", None),
    ("observation_service", ()),
    ("progress_projection", ("context", "projection")),
    ("recovery_admission", ()),
    ("recovery_capture_transition", ("completion_digest", "phase")),
    ("recovery_group_authority", ("completion_digest",)),
    ("recovery_source_hold", ("capture_id",)),
    ("recovery_source_release", ("completion_digest",)),
    ("scheduling_readiness_publish", None),
    ("submission_control_service", ("continuation",)),
)
BACKGROUND_ACTIVATION = frozenset(kind for kind, _ in BACKGROUND_FIELDS)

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

ACTIVATION_OPERATIONS = BACKGROUND_ACTIVATION | PREVALIDATION_ACTIVATION | {"authority_service"}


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
