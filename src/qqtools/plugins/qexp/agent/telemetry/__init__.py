"""Pure L0 leaf facade for ``qexp.agent.telemetry``.

Depends strictly on Python stdlib + ``kernel`` + ``storage``.
"""

from __future__ import annotations

from .faults import (
    ACTIVE_FAULTS_LIMIT,
    AGENT_REASON_NAMESPACE,
    FAULTS_MAX_BYTES,
    HISTORY_RING_LIMIT,
    ROSTER_CURSOR_MAX_BYTES,
    AgentReasonCode,
    FaultCoverage,
    FaultRecord,
    FaultSeverity,
    FaultStore,
    ResolvedFaultEntry,
    RosterCursor,
    agent_reason,
)
from .health import (
    CLOCK_DOMAIN_MONOTONIC,
    DIAGNOSTICS_DIR_NAME,
    HEALTH_MAX_BYTES,
    INSTANCE_FILENAME,
    TELEMETRY_FILENAME,
    TELEMETRY_MAX_BYTES,
    TELEMETRY_SCHEMA_VERSION,
    LaneHealthState,
    SummaryHealthState,
    TelemetryCoverage,
    TelemetryReader,
    TelemetrySnapshotView,
    VerifiedProcessIdentity,
    classify_lane_health,
)
from .instance import (
    INSTANCE_MAX_BYTES,
    INSTANCE_SCHEMA_VERSION,
    InstancePhase,
    LogCaptureHealth,
    LogCaptureMode,
    build_instance_payload,
    verify_private_log_dir,
)

__all__ = (
    "ACTIVE_FAULTS_LIMIT",
    "AGENT_REASON_NAMESPACE",
    "CLOCK_DOMAIN_MONOTONIC",
    "DIAGNOSTICS_DIR_NAME",
    "FAULTS_MAX_BYTES",
    "TELEMETRY_FILENAME",
    "TELEMETRY_MAX_BYTES",
    "HEALTH_MAX_BYTES",
    "TELEMETRY_SCHEMA_VERSION",
    "HISTORY_RING_LIMIT",
    "INSTANCE_FILENAME",
    "INSTANCE_MAX_BYTES",
    "INSTANCE_SCHEMA_VERSION",
    "ROSTER_CURSOR_MAX_BYTES",
    "AgentReasonCode",
    "FaultCoverage",
    "FaultRecord",
    "FaultSeverity",
    "FaultStore",
    "InstancePhase",
    "LaneHealthState",
    "LogCaptureHealth",
    "LogCaptureMode",
    "ResolvedFaultEntry",
    "RosterCursor",
    "SummaryHealthState",
    "TelemetryCoverage",
    "TelemetryReader",
    "TelemetrySnapshotView",
    "VerifiedProcessIdentity",
    "agent_reason",
    "build_instance_payload",
    "classify_lane_health",
    "verify_private_log_dir",
)
