"""PEP 562 lazy public facade for ``qexp.execution``.

Submodules are imported only on explicit attribute access so runner, guardian,
and idle-guardian entrypoints never pull ``machine/`` or ``supervisor.py`` into
``sys.modules``. Explicit in-function relative imports are used instead of
``importlib`` to keep the package compliant with static dynamic-loading gates.
"""

from __future__ import annotations

_EXPORTS: dict[str, tuple[str, str]] = {
    # errors
    "EXECUTION_REASON_NAMESPACE": ("errors", "EXECUTION_REASON_NAMESPACE"),
    "AlreadyClaimedByOtherError": ("errors", "AlreadyClaimedByOtherError"),
    "EvidenceCorruptError": ("errors", "EvidenceCorruptError"),
    "ExecutionError": ("errors", "ExecutionError"),
    "ExecutionReasonCode": ("errors", "ExecutionReasonCode"),
    "LaunchGateError": ("errors", "LaunchGateError"),
    "TaskEnvResolutionError": ("errors", "TaskEnvResolutionError"),
    # runner_port
    "ConsumeLaunchResult": ("runner_port", "ConsumeLaunchResult"),
    "LaunchExecutionPayload": ("runner_port", "LaunchExecutionPayload"),
    "RunnerClaimantSeed": ("runner_port", "RunnerClaimantSeed"),
    "RunnerLaunchGatePort": ("runner_port", "RunnerLaunchGatePort"),
    # process_probe
    "ProbeVerdict": ("process_probe", "ProbeVerdict"),
    "ProcessProbeResult": ("process_probe", "ProcessProbeResult"),
    "current_process_identity_parts": ("process_probe", "current_process_identity_parts"),
    "probe_claimant_process": ("process_probe", "probe_claimant_process"),
    "probe_process_group": ("process_probe", "probe_process_group"),
    "probe_wrapper_process": ("process_probe", "probe_wrapper_process"),
    # evidence
    "EVIDENCE_MAX_BYTES": ("evidence", "EVIDENCE_MAX_BYTES"),
    "EVIDENCE_SCHEMA_VERSION": ("evidence", "EVIDENCE_SCHEMA_VERSION"),
    "PROGRESS_MAILBOX_FILENAME": ("evidence", "PROGRESS_MAILBOX_FILENAME"),
    "EvidenceRecord": ("evidence", "EvidenceRecord"),
    "ExitRecord": ("evidence", "ExitRecord"),
    "IntentPendingRecord": ("evidence", "IntentPendingRecord"),
    "LaunchAbortedRecord": ("evidence", "LaunchAbortedRecord"),
    "LaunchIntentRecord": ("evidence", "LaunchIntentRecord"),
    "RegistrationRecord": ("evidence", "RegistrationRecord"),
    "attempt_evidence_dir": ("evidence", "attempt_evidence_dir"),
    "evidence_record_digest": ("evidence", "evidence_record_digest"),
    "exit_path": ("evidence", "exit_path"),
    "intent_path": ("evidence", "intent_path"),
    "intent_pending_path": ("evidence", "intent_pending_path"),
    "launch_aborted_path": ("evidence", "launch_aborted_path"),
    "progress_mailbox_path": ("evidence", "progress_mailbox_path"),
    "read_exit": ("evidence", "read_exit"),
    "read_intent_pending": ("evidence", "read_intent_pending"),
    "read_launch_aborted": ("evidence", "read_launch_aborted"),
    "read_launch_intent": ("evidence", "read_launch_intent"),
    "read_registration": ("evidence", "read_registration"),
    "registration_path": ("evidence", "registration_path"),
    "termination_dir": ("evidence", "termination_dir"),
    "write_exit": ("evidence", "write_exit"),
    "write_intent_pending": ("evidence", "write_intent_pending"),
    "write_launch_aborted": ("evidence", "write_launch_aborted"),
    "write_launch_intent": ("evidence", "write_launch_intent"),
    "write_registration": ("evidence", "write_registration"),
    # env
    "GUARDIAN_TARGET_ENV_PREFIX": ("env", "GUARDIAN_TARGET_ENV_PREFIX"),
    "PORTABLE_ENV_KEYS": ("env", "PORTABLE_ENV_KEYS"),
    "TASK_ENV_CURATED_KEYS": ("env", "TASK_ENV_CURATED_KEYS"),
    "TASK_ENV_SCHEMA_VERSION": ("env", "TASK_ENV_SCHEMA_VERSION"),
    "TOOLCHAIN_ENV_KEYS": ("env", "TOOLCHAIN_ENV_KEYS"),
    "decode_guardian_target_env": ("env", "decode_guardian_target_env"),
    "encode_guardian_target_env": ("env", "encode_guardian_target_env"),
    "is_reserved_env_key": ("env", "is_reserved_env_key"),
    "resolve_task_env": ("env", "resolve_task_env"),
    "verify_task_env_digest": ("env", "verify_task_env_digest"),
    # launch_gate
    "LaunchGateLock": ("launch_gate", "LaunchGateLock"),
    "LocalLaunchGateLockRank": ("launch_gate", "LocalLaunchGateLockRank"),
    "claim_intent_pending": ("launch_gate", "claim_intent_pending"),
    "commit_launch_intent": ("launch_gate", "commit_launch_intent"),
    "launch_gate_lock_key": ("launch_gate", "launch_gate_lock_key"),
    "launch_gate_lock_path": ("launch_gate", "launch_gate_lock_path"),
    "seal_launch_aborted": ("launch_gate", "seal_launch_aborted"),
    # guardian
    "EX_CONFIG": ("guardian", "EX_CONFIG"),
    "run_guardian": ("guardian", "run_guardian"),
    "run_guardian_fail_closed": ("guardian", "run_guardian_fail_closed"),
    # idle_guardian
    "IDLE_COMMAND_LOG_MAX_BYTES": ("idle_guardian", "IDLE_COMMAND_LOG_MAX_BYTES"),
    "IDLE_EXIT_RECEIPT_MAX_BYTES": ("idle_guardian", "IDLE_EXIT_RECEIPT_MAX_BYTES"),
    "IDLE_EXIT_RECEIPT_SCHEMA_VERSION": ("idle_guardian", "IDLE_EXIT_RECEIPT_SCHEMA_VERSION"),
    "IDLE_GUARDIAN_GO_BYTE": ("idle_guardian", "IDLE_GUARDIAN_GO_BYTE"),
    "IdleCommandStartedMessage": ("idle_guardian", "IdleCommandStartedMessage"),
    "IdleExitReceipt": ("idle_guardian", "IdleExitReceipt"),
    "IdleGuardianConfig": ("idle_guardian", "IdleGuardianConfig"),
    "IdleGuardianReadyMessage": ("idle_guardian", "IdleGuardianReadyMessage"),
    "read_exit_receipt": ("idle_guardian", "read_exit_receipt"),
    "run_idle_guardian": ("idle_guardian", "run_idle_guardian"),
    # runner
    "GuardianCommandBuilder": ("runner", "GuardianCommandBuilder"),
    "RunnerOutcomeStatus": ("runner", "RunnerOutcomeStatus"),
    "RunnerRunOutcome": ("runner", "RunnerRunOutcome"),
    "run_attempt": ("runner", "run_attempt"),
    # ports
    "AckReleaseDueRequest": ("ports", "AckReleaseDueRequest"),
    "BlockedOrphanEvidence": ("ports", "BlockedOrphanEvidence"),
    "BlockedWriterActive": ("ports", "BlockedWriterActive"),
    "CensusStatus": ("ports", "CensusStatus"),
    "CleanupDeferredLockBusy": ("ports", "CleanupDeferredLockBusy"),
    "CleanupPendingProgress": ("ports", "CleanupPendingProgress"),
    "CleanupProofKind": ("ports", "CleanupProofKind"),
    "CleanupReadyForAck": ("ports", "CleanupReadyForAck"),
    "CloseUnconsumedLaunchRequest": ("ports", "CloseUnconsumedLaunchRequest"),
    "CommitTerminalRequest": ("ports", "CommitTerminalRequest"),
    "CommitTerminationSignalRequest": ("ports", "CommitTerminationSignalRequest"),
    "CompletedTransitionEvent": ("ports", "CompletedTransitionEvent"),
    "DiagnosticSink": ("ports", "DiagnosticSink"),
    "DrainSettledResult": ("ports", "DrainSettledResult"),
    "ExecutionQuiescenceSummary": ("ports", "ExecutionQuiescenceSummary"),
    "ExecutionSyncResult": ("ports", "ExecutionSyncResult"),
    "ExecutionSyncSink": ("ports", "ExecutionSyncSink"),
    "LocalAbsenceAttestation": ("ports", "LocalAbsenceAttestation"),
    "LocalCleanupAckEvidence": ("ports", "LocalCleanupAckEvidence"),
    "LocalCleanupIntent": ("ports", "LocalCleanupIntent"),
    "LocalCleanupStepOutcome": ("ports", "LocalCleanupStepOutcome"),
    "ObserveAttemptRequest": ("ports", "ObserveAttemptRequest"),
    "ReconcileStepResult": ("ports", "ReconcileStepResult"),
    "ReconcileTxRequest": ("ports", "ReconcileTxRequest"),
    "ResponsibilitySink": ("ports", "ResponsibilitySink"),
    "SafetyStepResult": ("ports", "SafetyStepResult"),
    "SyncOperationKey": ("ports", "SyncOperationKey"),
    "SyncRequest": ("ports", "SyncRequest"),
    "SyncRunningKind": ("ports", "SyncRunningKind"),
    "SyncRunningRequest": ("ports", "SyncRunningRequest"),
    "SyncTicket": ("ports", "SyncTicket"),
    "sync_operation_key_for_request": ("ports", "sync_operation_key_for_request"),
    "TerminationSignalKind": ("ports", "TerminationSignalKind"),
    "TransitionAppliedImmediate": ("ports", "TransitionAppliedImmediate"),
    "TransitionRejectedImmediate": ("ports", "TransitionRejectedImmediate"),
    "TransitionSubmitOutcome": ("ports", "TransitionSubmitOutcome"),
    "TransitionSubmitted": ("ports", "TransitionSubmitted"),
    "compute_absence_attestation_digest": ("ports", "compute_absence_attestation_digest"),
    # proofs
    "ProofCheckVerdict": ("proofs", "ProofCheckVerdict"),
    "ProofVerification": ("proofs", "ProofVerification"),
    "classify_evidence_consistency": ("proofs", "classify_evidence_consistency"),
    "compute_termination_decision_id": ("proofs", "compute_termination_decision_id"),
    "verify_cleanup_receipt_proof": ("proofs", "verify_cleanup_receipt_proof"),
    "verify_exit_proof": ("proofs", "verify_exit_proof"),
    "verify_historical_terminal_proof": ("proofs", "verify_historical_terminal_proof"),
    "verify_release_due_proof": ("proofs", "verify_release_due_proof"),
    "verify_running_proof": ("proofs", "verify_running_proof"),
    "verify_unstarted_close_proof": ("proofs", "verify_unstarted_close_proof"),
    # launcher
    "MAX_LAUNCH_HANDOFF_TIMEOUT_SECONDS": ("launcher", "MAX_LAUNCH_HANDOFF_TIMEOUT_SECONDS"),
    "MIN_LAUNCH_HANDOFF_TIMEOUT_SECONDS": ("launcher", "MIN_LAUNCH_HANDOFF_TIMEOUT_SECONDS"),
    "DetachedRunnerLauncher": ("launcher", "DetachedRunnerLauncher"),
    "LaunchHandle": ("launcher", "LaunchHandle"),
    "LaunchHandoffState": ("launcher", "LaunchHandoffState"),
    "LaunchHandoffTracker": ("launcher", "LaunchHandoffTracker"),
    "LaunchTicket": ("launcher", "LaunchTicket"),
    # termination
    "DEFAULT_SIGTERM_GRACE_SECONDS": ("termination", "DEFAULT_SIGTERM_GRACE_SECONDS"),
    "TERMINATION_MAX_BYTES": ("termination", "TERMINATION_MAX_BYTES"),
    "TERMINATION_SCHEMA_VERSION": ("termination", "TERMINATION_SCHEMA_VERSION"),
    "LocalAttemptControlLockRank": ("termination", "LocalAttemptControlLockRank"),
    "SharedCommitmentState": ("termination", "SharedCommitmentState"),
    "SignalAttemptRecord": ("termination", "SignalAttemptRecord"),
    "SignalStepOutcome": ("termination", "SignalStepOutcome"),
    "SignalStepStatus": ("termination", "SignalStepStatus"),
    "TerminationDecision": ("termination", "TerminationDecision"),
    "TerminationState": ("termination", "TerminationState"),
    "attempt_control_lock_key": ("termination", "attempt_control_lock_key"),
    "attempt_control_lock_path": ("termination", "attempt_control_lock_path"),
    "create_or_load_termination_decision": ("termination", "create_or_load_termination_decision"),
    "list_termination_decisions": ("termination", "list_termination_decisions"),
    "mark_termination_shared_committed": ("termination", "mark_termination_shared_committed"),
    "mark_termination_superseded": ("termination", "mark_termination_superseded"),
    "read_termination_decision": ("termination", "read_termination_decision"),
    "step_termination_signal": ("termination", "step_termination_signal"),
    "termination_decision_path": ("termination", "termination_decision_path"),
    # cleanup
    "MAX_CLEANUP_FILES_PER_SLICE": ("cleanup", "MAX_CLEANUP_FILES_PER_SLICE"),
    "EvidenceCleanupCoordinator": ("cleanup", "EvidenceCleanupCoordinator"),
    "EvidenceDeleteOutcome": ("cleanup", "EvidenceDeleteOutcome"),
    "EvidenceDeleteStatus": ("cleanup", "EvidenceDeleteStatus"),
    "build_cleanup_receipt": ("cleanup", "build_cleanup_receipt"),
    "delete_attempt_evidence_slice": ("cleanup", "delete_attempt_evidence_slice"),
    "verify_attempt_evidence_absent_and_attest": ("cleanup", "verify_attempt_evidence_absent_and_attest"),
    # reconciliation
    "AdvanceEvidenceCleanup": ("reconciliation", "AdvanceEvidenceCleanup"),
    "CreateOrAdvanceTermination": ("reconciliation", "CreateOrAdvanceTermination"),
    "EvidenceBundle": ("reconciliation", "EvidenceBundle"),
    "NoopWait": ("reconciliation", "NoopWait"),
    "ReconcileAction": ("reconciliation", "ReconcileAction"),
    "ReconcilePlan": ("reconciliation", "ReconcilePlan"),
    "RecordFault": ("reconciliation", "RecordFault"),
    "ResolveFault": ("reconciliation", "ResolveFault"),
    "SealCompensatedClosed": ("reconciliation", "SealCompensatedClosed"),
    "SharedAttemptObservation": ("reconciliation", "SharedAttemptObservation"),
    "SharedSyncRequest": ("reconciliation", "SharedSyncRequest"),
    "SubmitResponsibilityTransition": ("reconciliation", "SubmitResponsibilityTransition"),
    "SubmitSharedSync": ("reconciliation", "SubmitSharedSync"),
    "plan_attempt_reconciliation": ("reconciliation", "plan_attempt_reconciliation"),
    # supervisor
    "COLD_START_CENSUS_MAX_RECORDS": ("supervisor", "COLD_START_CENSUS_MAX_RECORDS"),
    "DEFAULT_LIVE_OBSERVATION_TTL_SECONDS": ("supervisor", "DEFAULT_LIVE_OBSERVATION_TTL_SECONDS"),
    "AttemptSupervisor": ("supervisor", "AttemptSupervisor"),
}

__all__ = tuple(sorted(_EXPORTS))


def _load_submodule(mod_name: str) -> object:
    if mod_name == "errors":
        from . import errors

        return errors
    if mod_name == "runner_port":
        from . import runner_port

        return runner_port
    if mod_name == "process_probe":
        from . import process_probe

        return process_probe
    if mod_name == "evidence":
        from . import evidence

        return evidence
    if mod_name == "env":
        from . import env

        return env
    if mod_name == "launch_gate":
        from . import launch_gate

        return launch_gate
    if mod_name == "guardian":
        from . import guardian

        return guardian
    if mod_name == "idle_guardian":
        from . import idle_guardian

        return idle_guardian
    if mod_name == "runner":
        from . import runner

        return runner
    if mod_name == "ports":
        from . import ports

        return ports
    if mod_name == "proofs":
        from . import proofs

        return proofs
    if mod_name == "launcher":
        from . import launcher

        return launcher
    if mod_name == "termination":
        from . import termination

        return termination
    if mod_name == "cleanup":
        from . import cleanup

        return cleanup
    if mod_name == "reconciliation":
        from . import reconciliation

        return reconciliation
    if mod_name == "supervisor":
        from . import supervisor

        return supervisor
    raise AttributeError(f"Unknown execution submodule {mod_name!r}")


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
