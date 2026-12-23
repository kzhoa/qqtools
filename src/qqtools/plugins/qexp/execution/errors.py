"""Execution-domain exceptions and namespaced ``execution:*`` reason codes.

Pure runner leaf: imports only stdlib and L0 ``kernel/`` (zero ``machine/`` imports).
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Final

from ..kernel import AuthorityDomain, QexpError, ReasonRef

EXECUTION_REASON_NAMESPACE: Final[str] = "execution"


class ExecutionReasonCode(StrEnum):
    """Structured reason codes emitted under the ``execution`` namespace."""

    HOST_MISMATCH = "host_mismatch"
    HOST_UNREADABLE = "host_unreadable"
    REBOOTED_SAME_HOST = "rebooted_same_host"
    BOOT_ID_UNREADABLE = "boot_id_unreadable"
    PID_NS_MISMATCH = "pid_ns_mismatch"
    PID_NS_UNREADABLE = "pid_ns_unreadable"
    IDENTITY_MISMATCH = "identity_mismatch"
    LEADER_REAPED_MEMBERS_ALIVE = "leader_reaped_members_alive"
    PROCESS_ABSENT = "process_absent"
    PROCESS_ZOMBIE = "process_zombie"
    PROCESS_REUSED = "process_reused"
    PROBE_UNKNOWN = "probe_unknown"
    ALREADY_CLAIMED_BY_OTHER = "already_claimed_by_other"
    LAUNCH_ABORTED = "launch_aborted"
    EVIDENCE_CORRUPT = "evidence_corrupt"
    TASK_ENV_INVALID = "task_env_invalid"
    FAIL_CLOSED_GUARDIAN = "fail_closed_guardian"

    def to_ref(self) -> ReasonRef:
        """Return the namespaced ``ReasonRef('execution', code)`` carrier."""
        return ReasonRef(EXECUTION_REASON_NAMESPACE, self.value)


class ExecutionError(QexpError):
    """Base exception for all ``execution/`` subsystem failures."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        reason: ReasonRef | None = None,
        retryable: bool = False,
        details: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            code,
            message,
            domain=AuthorityDomain.EXECUTION,
            reason=reason,
            retryable=retryable,
            details=details,
        )


class LaunchGateError(ExecutionError):
    """Local launch-gate creation, locking, or sealing failure."""


class AlreadyClaimedByOtherError(LaunchGateError):
    """Another runner already won exclusive creation of ``intent_pending.json``."""

    def __init__(
        self,
        code: str = ExecutionReasonCode.ALREADY_CLAIMED_BY_OTHER.value,
        message: str = "launch attempt is already claimed by another runner",
        *,
        reason: ReasonRef | None = None,
        retryable: bool = False,
        details: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            code,
            message,
            reason=ExecutionReasonCode.ALREADY_CLAIMED_BY_OTHER.to_ref() if reason is None else reason,
            retryable=retryable,
            details=details,
        )


class EvidenceCorruptError(ExecutionError):
    """Immutable evidence record failed schema, strict JSON, or integrity validation."""

    def __init__(
        self,
        code: str = ExecutionReasonCode.EVIDENCE_CORRUPT.value,
        message: str = "execution evidence record is corrupt",
        *,
        reason: ReasonRef | None = None,
        retryable: bool = False,
        details: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            code,
            message,
            reason=ExecutionReasonCode.EVIDENCE_CORRUPT.to_ref() if reason is None else reason,
            retryable=retryable,
            details=details,
        )


class TaskEnvResolutionError(ExecutionError):
    """Launch-time ``task_env`` digest verification or resolution failure."""

    def __init__(
        self,
        code: str = ExecutionReasonCode.TASK_ENV_INVALID.value,
        message: str = "task environment could not be resolved",
        *,
        reason: ReasonRef | None = None,
        retryable: bool = False,
        details: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            code,
            message,
            reason=ExecutionReasonCode.TASK_ENV_INVALID.to_ref() if reason is None else reason,
            retryable=retryable,
            details=details,
        )


__all__ = (
    "EXECUTION_REASON_NAMESPACE",
    "AlreadyClaimedByOtherError",
    "EvidenceCorruptError",
    "ExecutionError",
    "ExecutionReasonCode",
    "LaunchGateError",
    "TaskEnvResolutionError",
)
