"""PEP 562 lazy public facade for all 8 ``qexp.isolation`` submodules.

Submodules are imported only on explicit attribute access so lightweight leaf
entry points such as ``isolation._epoch_io`` never pull ``kernel/`` or heavy
``isolation/`` submodules into ``sys.modules``. Static relative imports are
used instead of ``importlib`` to satisfy dynamic-loading gates.
"""

from __future__ import annotations

_EXPORTS: dict[str, tuple[str, str]] = {
    # arbiter
    "BACKOFF_BASE_SECONDS": ("arbiter", "BACKOFF_BASE_SECONDS"),
    "BACKOFF_CAP_SECONDS": ("arbiter", "BACKOFF_CAP_SECONDS"),
    "BACKOFF_FACTOR": ("arbiter", "BACKOFF_FACTOR"),
    "MAX_CRITICAL_CHAIN_CREDIT": ("arbiter", "MAX_CRITICAL_CHAIN_CREDIT"),
    "MAX_PROGRESS_COLD_CREDIT": ("arbiter", "MAX_PROGRESS_COLD_CREDIT"),
    "MAX_URGENT_AUTHORITY_BATCH": ("arbiter", "MAX_URGENT_AUTHORITY_BATCH"),
    "ProjectArbiter": ("arbiter", "ProjectArbiter"),
    "WorkIntent": ("arbiter", "WorkIntent"),
    # codec
    "FRAME_FLAG_RESPONSE": ("codec", "FRAME_FLAG_RESPONSE"),
    "FRAME_FLAG_WORKER_RETIRING": ("codec", "FRAME_FLAG_WORKER_RETIRING"),
    "FRAME_HEADER_FORMAT": ("codec", "FRAME_HEADER_FORMAT"),
    "FRAME_HEADER_SIZE": ("codec", "FRAME_HEADER_SIZE"),
    "FRAME_MAGIC": ("codec", "FRAME_MAGIC"),
    "MAX_FRAME_BYTES": ("codec", "MAX_FRAME_BYTES"),
    "PROTOCOL_VERSION": ("codec", "PROTOCOL_VERSION"),
    "CodecConstraintError": ("codec", "CodecConstraintError"),
    "CodecDepthError": ("codec", "CodecDepthError"),
    "CodecDuplicateKeyError": ("codec", "CodecDuplicateKeyError"),
    "CodecError": ("codec", "CodecError"),
    "CodecSchemaError": ("codec", "CodecSchemaError"),
    "CodecSizeError": ("codec", "CodecSizeError"),
    "CodecTypeError": ("codec", "CodecTypeError"),
    "CodecValueError": ("codec", "CodecValueError"),
    "CompiledSchema": ("codec", "CompiledSchema"),
    "FrameError": ("codec", "FrameError"),
    "FrameProtocolError": ("codec", "FrameProtocolError"),
    "FrameReader": ("codec", "FrameReader"),
    "FrameTruncatedError": ("codec", "FrameTruncatedError"),
    "FrameWriter": ("codec", "FrameWriter"),
    "IntRange": ("codec", "IntRange"),
    "MappingRule": ("codec", "MappingRule"),
    "SchemaCodec": ("codec", "SchemaCodec"),
    "SchemaDefinitionError": ("codec", "SchemaDefinitionError"),
    "StrRule": ("codec", "StrRule"),
    "TupleRule": ("codec", "TupleRule"),
    # contracts
    "DRAIN_CONVERGENCE_OBLIGATIONS": ("contracts", "DRAIN_CONVERGENCE_OBLIGATIONS"),
    "ISOLATION_REASON_NAMESPACE": ("contracts", "ISOLATION_REASON_NAMESPACE"),
    "OPERATION_CONTRACTS": ("contracts", "OPERATION_CONTRACTS"),
    "is_drain_allowed_obligation": ("contracts", "is_drain_allowed_obligation"),
    "AdvanceObligationStepRequestPayload": ("contracts", "AdvanceObligationStepRequestPayload"),
    "AdvanceObligationStepResponsePayload": ("contracts", "AdvanceObligationStepResponsePayload"),
    "AuthorizeLaunchRequestPayload": ("contracts", "AuthorizeLaunchRequestPayload"),
    "AuthorizeLaunchResponsePayload": ("contracts", "AuthorizeLaunchResponsePayload"),
    "BindingKey": ("contracts", "BindingKey"),
    "BindingPolicy": ("contracts", "BindingPolicy"),
    "CommitClaimRequestPayload": ("contracts", "CommitClaimRequestPayload"),
    "CommitClaimResponsePayload": ("contracts", "CommitClaimResponsePayload"),
    "CommitTerminalAttemptRequestPayload": ("contracts", "CommitTerminalAttemptRequestPayload"),
    "CommitTerminalAttemptResponsePayload": ("contracts", "CommitTerminalAttemptResponsePayload"),
    "CommitTerminationSignalRequestPayload": ("contracts", "CommitTerminationSignalRequestPayload"),
    "CommitTerminationSignalResponsePayload": ("contracts", "CommitTerminationSignalResponsePayload"),
    "ContractViolationError": ("contracts", "ContractViolationError"),
    "DelegatorPrincipal": ("contracts", "DelegatorPrincipal"),
    "EffectModel": ("contracts", "EffectModel"),
    "EpochMode": ("contracts", "EpochMode"),
    "IsolationReasonCode": ("contracts", "IsolationReasonCode"),
    "LocalCleanupAckEvidence": ("contracts", "LocalCleanupAckEvidence"),
    "LocalCleanupIntent": ("contracts", "LocalCleanupIntent"),
    "ObserveCandidatesRequestPayload": ("contracts", "ObserveCandidatesRequestPayload"),
    "ObserveCandidatesResponsePayload": ("contracts", "ObserveCandidatesResponsePayload"),
    "ObserveScopeStateRequestPayload": ("contracts", "ObserveScopeStateRequestPayload"),
    "ObserveScopeStateResponsePayload": ("contracts", "ObserveScopeStateResponsePayload"),
    "ObservedTaskState": ("contracts", "ObservedTaskState"),
    "OperationContract": ("contracts", "OperationContract"),
    "OperationKind": ("contracts", "OperationKind"),
    "PoolEnvelope": ("contracts", "PoolEnvelope"),
    "PoolHealthSnapshot": ("contracts", "PoolHealthSnapshot"),
    "PortEvent": ("contracts", "PortEvent"),
    "PortRequest": ("contracts", "PortRequest"),
    "PublishMachineSnapshotRequestPayload": ("contracts", "PublishMachineSnapshotRequestPayload"),
    "PublishMachineSnapshotResponsePayload": ("contracts", "PublishMachineSnapshotResponsePayload"),
    "PublishProgressRequestPayload": ("contracts", "PublishProgressRequestPayload"),
    "PublishProgressResponsePayload": ("contracts", "PublishProgressResponsePayload"),
    "ReconcileTxRequestPayload": ("contracts", "ReconcileTxRequestPayload"),
    "ReconcileTxResponsePayload": ("contracts", "ReconcileTxResponsePayload"),
    "RequestEnvelope": ("contracts", "RequestEnvelope"),
    "ResponseEnvelope": ("contracts", "ResponseEnvelope"),
    "ServiceClass": ("contracts", "ServiceClass"),
    "SlotDiagnostic": ("contracts", "SlotDiagnostic"),
    "StopEpochSummary": ("contracts", "StopEpochSummary"),
    "SubmitReceipt": ("contracts", "SubmitReceipt"),
    "SyncRunningAttemptRequestPayload": ("contracts", "SyncRunningAttemptRequestPayload"),
    "SyncRunningAttemptResponsePayload": ("contracts", "SyncRunningAttemptResponsePayload"),
    "TaskPhaseLiteral": ("contracts", "TaskPhaseLiteral"),
    "TerminalCommitMode": ("contracts", "TerminalCommitMode"),
    "ValidateAndRenewRegistrationRequestPayload": ("contracts", "ValidateAndRenewRegistrationRequestPayload"),
    "ValidateAndRenewRegistrationResponsePayload": ("contracts", "ValidateAndRenewRegistrationResponsePayload"),
    "validate_port_request": ("contracts", "validate_port_request"),
    # oneshot
    "OneShotCommandBuilder": ("oneshot", "OneShotCommandBuilder"),
    "OneShotIsolatedPort": ("oneshot", "OneShotIsolatedPort"),
    "run_isolated_readonly_json": ("oneshot", "run_isolated_readonly_json"),
    # pool
    "SHUTDOWN_TOTAL_BUDGET_SECONDS": ("pool", "SHUTDOWN_TOTAL_BUDGET_SECONDS"),
    "PooledWorkerPort": ("pool", "PooledWorkerPort"),
    "ProjectPort": ("pool", "ProjectPort"),
    # sandbox
    "DEFAULT_OVERDUE_SECONDS": ("sandbox", "DEFAULT_OVERDUE_SECONDS"),
    "ENVELOPE_OVERHEAD_BYTES": ("sandbox", "ENVELOPE_OVERHEAD_BYTES"),
    "EPOCH_FILE_MAX_BYTES": ("sandbox", "EPOCH_FILE_MAX_BYTES"),
    "SLOT_TAG_MAX_BYTES": ("sandbox", "SLOT_TAG_MAX_BYTES"),
    "SUPPORTED_HANG_LIMIT": ("sandbox", "SUPPORTED_HANG_LIMIT"),
    "WORKER_SLOT_CAPACITY": ("sandbox", "WORKER_SLOT_CAPACITY"),
    "EpochFenceRecord": ("sandbox", "EpochFenceRecord"),
    "EpochFenceStore": ("sandbox", "EpochFenceStore"),
    "IdentityMismatchError": ("sandbox", "IdentityMismatchError"),
    "SlotLockTable": ("sandbox", "SlotLockTable"),
    "SlotOwnerTag": ("sandbox", "SlotOwnerTag"),
    "SlotState": ("sandbox", "SlotState"),
    "WorkerCommandBuilder": ("sandbox", "WorkerCommandBuilder"),
    "WorkerSandbox": ("sandbox", "WorkerSandbox"),
    "decode_slot_tag": ("sandbox", "decode_slot_tag"),
    "default_worker_command_builder": ("sandbox", "default_worker_command_builder"),
    "encode_slot_tag": ("sandbox", "encode_slot_tag"),
    "is_operation_mutating": ("sandbox", "is_operation_mutating"),
    "max_request_frame_bytes": ("sandbox", "max_request_frame_bytes"),
    "max_response_frame_bytes": ("sandbox", "max_response_frame_bytes"),
    "verify_response_identity": ("sandbox", "verify_response_identity"),
    # send_gate
    "AdmitSend": ("send_gate", "AdmitSend"),
    "AuthoritySnapshot": ("send_gate", "AuthoritySnapshot"),
    "CommitSendGate": ("send_gate", "CommitSendGate"),
    "GateDecision": ("send_gate", "GateDecision"),
    "PendingGateSpec": ("send_gate", "PendingGateSpec"),
    "SendGateError": ("send_gate", "SendGateError"),
    "SendGateTicket": ("send_gate", "SendGateTicket"),
    "SendGateTokenReusedError": ("send_gate", "SendGateTokenReusedError"),
    "StaleGateCompletion": ("send_gate", "StaleGateCompletion"),
    # worker
    "BindingAuthorityFenced": ("worker", "BindingAuthorityFenced"),
    "BindingAuthorityGuard": ("worker", "BindingAuthorityGuard"),
    "ExecutorEpochFenced": ("worker", "ExecutorEpochFenced"),
    "FrozenHandlerRegistry": ("worker", "FrozenHandlerRegistry"),
    "HandlerRegistry": ("worker", "HandlerRegistry"),
    "HandlerResult": ("worker", "HandlerResult"),
    "WorkerHandler": ("worker", "WorkerHandler"),
    "WorkerMutationFence": ("worker", "WorkerMutationFence"),
    "WorkerRuntime": ("worker", "WorkerRuntime"),
}

__all__ = tuple(sorted(_EXPORTS))


def _load_submodule(mod_name: str) -> object:
    if mod_name == "arbiter":
        from . import arbiter

        return arbiter
    if mod_name == "codec":
        from . import codec

        return codec
    if mod_name == "contracts":
        from . import contracts

        return contracts
    if mod_name == "oneshot":
        from . import oneshot

        return oneshot
    if mod_name == "pool":
        from . import pool

        return pool
    if mod_name == "sandbox":
        from . import sandbox

        return sandbox
    if mod_name == "send_gate":
        from . import send_gate

        return send_gate
    if mod_name == "worker":
        from . import worker

        return worker
    raise AttributeError(f"Unknown isolation submodule {mod_name!r}")


def __getattr__(name: str) -> object:
    spec = _EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    module = _load_submodule(mod_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
