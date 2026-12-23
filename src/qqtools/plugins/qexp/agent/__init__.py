"""PEP 562 lazy facade for ``qexp.agent``.

Zero eager top-level imports: lightweight callers such as ``qexp agent status``
load only ``agent.telemetry`` without pulling runtime orchestration subsystems
(``daemon``, ``reactor``, ``dispatch``, ``idle_controller``, ``progress_mailbox``,
``working_set``, ``sync_adapter``, ``local_probes``, ``local_lanes``, ``machine``,
``isolation``, ``execution``, ``project``, or ``app``) into ``sys.modules``.
"""

from __future__ import annotations

_TELEMETRY_EXPORTS: frozenset[str] = frozenset(
    {
        "ACTIVE_FAULTS_LIMIT",
        "AGENT_REASON_NAMESPACE",
        "CLOCK_DOMAIN_MONOTONIC",
        "DIAGNOSTICS_DIR_NAME",
        "FAULTS_FILENAME",
        "FAULTS_MAX_BYTES",
        "FAULTS_SCHEMA_VERSION",
        "HEALTH_FILENAME",
        "HEALTH_MAX_BYTES",
        "HEALTH_SCHEMA_VERSION",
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
    }
)

_STATE_EXPORTS: frozenset[str] = frozenset(
    {
        "AgentModeLiteral",
        "BindingResidency",
        "BindingRuntimeState",
        "BorrowGrant",
        "CommitKey",
        "DegradedAdmissionState",
        "IdleCommitKey",
        "InFlightLocalCommit",
        "LaneQuiescence",
        "LaneQuiescenceState",
        "LocalCleanupKey",
        "LocalCleanupStage",
        "LocalCommitKind",
        "MachineTimer",
        "PendingLocalCleanup",
        "PrimaryEmptinessProof",
        "QuiescenceLane",
        "ReactorState",
        "RetainedCandidate",
    }
)

_LOCAL_LANES_EXPORTS: frozenset[str] = frozenset(
    {
        "IDLE_STATUS_MAX_BYTES",
        "AdmissionDecision",
        "LocalCommitCompletion",
        "LocalCommitLane",
        "LocalCommitOp",
        "LocalCommitOutcome",
        "PreemptibleGoGate",
        "PreemptibleRevokeResult",
        "SnapshotChannel",
        "TelemetryChannel",
        "TelemetryWriter",
        "compose_monotonic_status_seq",
    }
)

_LOCAL_PROBES_EXPORTS: frozenset[str] = frozenset(
    {
        "GPU_PROBE_THREAD_NAME",
        "IDLE_READ_DEFAULT_TIMEOUT_S",
        "IDLE_READ_THREAD_NAME",
        "GpuProbeRequest",
        "GpuProbeSlot",
        "GpuProbeSnapshot",
        "GpuProbeStatus",
        "IdleReadSlot",
        "IdleReadSnapshot",
    }
)

_PROGRESS_MAILBOX_EXPORTS: frozenset[str] = frozenset(
    {
        "MAX_SIGNED_INT64",
        "PROGRESS_BATCH_LIMIT",
        "PROGRESS_MAILBOX_FILENAME",
        "PROGRESS_MAILBOX_READ_MAX_BYTES",
        "PROGRESS_MAILBOX_SDK_MAX_BYTES",
        "PROGRESS_SEQ_STRIDE",
        "AttemptKey",
        "LiveAttemptRef",
        "ProgressMailboxReader",
        "ProgressSample",
        "compute_progress_seq",
    }
)

_WORKING_SET_EXPORTS: frozenset[str] = frozenset(
    {
        "ALL_QUIESCENCE_LANES",
        "DAEMON_COLD_RESCAN_SECONDS",
        "DORMANT_COLD_PROBES_PER_CYCLE",
        "ON_DEMAND_COLD_RESCAN_SECONDS",
        "ColdProbeMode",
        "IdleExitProof",
        "QuiescenceProof",
        "TrainingSignal",
        "TrainingSignalState",
        "WorkingSetManager",
    }
)

_SYNC_ADAPTER_EXPORTS: frozenset[str] = frozenset(
    {
        "AgentDiagnosticSink",
        "AgentExecutionSyncSink",
        "AgentResponsibilitySink",
        "BindingContext",
        "build_pinned_cleanup_ack_payload",
        "extract_pinned_cleanup_ack_evidence",
        "to_wire_cleanup_ack_evidence",
    }
)

_IDLE_CONTROLLER_EXPORTS: frozenset[str] = frozenset(
    {
        "DEFAULT_GO_PERMIT_TTL_SECONDS",
        "DEFAULT_IDLE_BACKOFF_BASE_SECONDS",
        "DEFAULT_IDLE_BACKOFF_MAX_SECONDS",
        "DEFAULT_KILL_DRAIN_GRACE_SECONDS",
        "IDLE_JOB_STATUS_V1_VERSION",
        "IDLE_LOG_RETENTION_LIMIT",
        "IDLE_STATUS_SCHEMA_VERSION",
        "ControllerPhase",
        "IdleController",
        "IdleControllerState",
    }
)

_DISPATCH_EXPORTS: frozenset[str] = frozenset(
    {
        "DEFAULT_CLEANUP_DEFERRAL_SECONDS",
        "DEFAULT_PORT_IO_TIMEOUT_SECONDS",
        "MAX_LAUNCHES_PER_TICK",
        "MAX_PORT_SUBMIT_BUDGET_SECONDS",
        "RENEWAL_ROTATION_WINDOW",
        "SNAPSHOT_TOP_ITEMS_LIMIT",
        "ClaimProposal",
        "DispatchCoordinator",
        "DispatchTickSummary",
        "IdlePreemptionCallback",
        "PendingSendGate",
        "RegistrationRenewalHealth",
        "RenewalStatus",
        "SnapshotProgressionItem",
    }
)

_REACTOR_EXPORTS: frozenset[str] = frozenset(
    {
        "LOCAL_CLEANUP_DEFERRAL_SECONDS",
        "AgentReactor",
        "ReactorTickOutcome",
    }
)

_DAEMON_EXPORTS: frozenset[str] = frozenset(
    {
        "AgentDaemon",
        "AgentDaemonConfig",
        "AgentRunResult",
        "LocalSchedulerAuthorityLockRank",
        "PeriodicHook",
    }
)

_SUBMODULES: frozenset[str] = frozenset(
    {
        "telemetry",
        "state",
        "local_lanes",
        "local_probes",
        "progress_mailbox",
        "working_set",
        "sync_adapter",
        "idle_controller",
        "dispatch",
        "reactor",
        "daemon",
    }
)

__all__ = tuple(
    sorted(
        _SUBMODULES
        | _TELEMETRY_EXPORTS
        | _STATE_EXPORTS
        | _LOCAL_LANES_EXPORTS
        | _LOCAL_PROBES_EXPORTS
        | _PROGRESS_MAILBOX_EXPORTS
        | _WORKING_SET_EXPORTS
        | _SYNC_ADAPTER_EXPORTS
        | _IDLE_CONTROLLER_EXPORTS
        | _DISPATCH_EXPORTS
        | _REACTOR_EXPORTS
        | _DAEMON_EXPORTS
    )
)


def _load_submodule(sub_name: str) -> object:
    if sub_name == "telemetry":
        from .telemetry import faults as _sym  # noqa: F401
    elif sub_name == "state":
        from .state import IdleCommitKey as _sym  # noqa: F401
    elif sub_name == "local_lanes":
        from .local_lanes import LocalCommitLane as _sym  # noqa: F401
    elif sub_name == "local_probes":
        from .local_probes import GpuProbeSlot as _sym  # noqa: F401
    elif sub_name == "progress_mailbox":
        from .progress_mailbox import ProgressMailboxReader as _sym  # noqa: F401
    elif sub_name == "working_set":
        from .working_set import WorkingSetManager as _sym  # noqa: F401
    elif sub_name == "sync_adapter":
        from .sync_adapter import AgentExecutionSyncSink as _sym  # noqa: F401
    elif sub_name == "idle_controller":
        from .idle_controller import IdleController as _sym  # noqa: F401
    elif sub_name == "dispatch":
        from .dispatch import DispatchCoordinator as _sym  # noqa: F401
    elif sub_name == "reactor":
        from .reactor import AgentReactor as _sym  # noqa: F401
    elif sub_name == "daemon":
        from .daemon import AgentDaemon as _sym  # noqa: F401
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {sub_name!r}")
    return globals()[sub_name]


def __getattr__(name: str) -> object:
    if name in _SUBMODULES:
        return _load_submodule(name)
    for sub_name, exports in (
        ("telemetry", _TELEMETRY_EXPORTS),
        ("state", _STATE_EXPORTS),
        ("local_lanes", _LOCAL_LANES_EXPORTS),
        ("local_probes", _LOCAL_PROBES_EXPORTS),
        ("progress_mailbox", _PROGRESS_MAILBOX_EXPORTS),
        ("working_set", _WORKING_SET_EXPORTS),
        ("sync_adapter", _SYNC_ADAPTER_EXPORTS),
        ("idle_controller", _IDLE_CONTROLLER_EXPORTS),
        ("dispatch", _DISPATCH_EXPORTS),
        ("reactor", _REACTOR_EXPORTS),
        ("daemon", _DAEMON_EXPORTS),
    ):
        if name in exports:
            value = getattr(_load_submodule(sub_name), name)
            globals()[name] = value
            return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
