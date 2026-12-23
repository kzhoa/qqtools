"""Domain errors, reason codes, and lock-yield outcome for ``qexp.machine``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final

from ..kernel import AuthorityDomain, FailClosedError, QexpError, ReasonRef

MACHINE_REASON_NAMESPACE: Final[str] = "machine"


class MachineReasonCode(StrEnum):
    """Machine-owned reason codes carried across domains via ``kernel.ReasonRef``."""

    BUSY_LOCK_YIELD = "busy_lock_yield"
    VOLUME_SHARED_OR_UNKNOWN = "volume_shared_or_unknown"
    VOLUME_VOLATILE = "volume_volatile"
    UNCANONICAL_SHARED_ROOT = "uncanonical_shared_root"
    LIFECYCLE_STATE_CORRUPT = "lifecycle_state_corrupt"
    CENSUS_INCOMPLETE = "census_incomplete"
    BACKPRESSURE_CAP_EXCEEDED = "backpressure_cap_exceeded"
    CAPACITY_UNCERTAIN = "capacity_uncertain"
    WAITING_FOR_IDLE_EXIT = "waiting_for_idle_exit"
    BORROW_GRANT_INVALID = "borrow_grant_invalid"
    BORROW_GRANT_CONSUMED = "borrow_grant_consumed"
    IDLE_GO_OWNER_MISMATCH = "idle_go_owner_mismatch"
    IDLE_GO_CONFIG_CHANGED = "idle_go_config_changed"
    IDLE_GO_HANDOFF_CHANGED = "idle_go_handoff_changed"
    IDLE_GO_PERMIT_EXPIRED = "idle_go_permit_expired"
    IDLE_GO_DEMAND_CHANGED = "idle_go_demand_changed"
    IDLE_GO_STOP_PENDING = "idle_go_stop_pending"
    IDLE_GO_LANE_OCCUPIED = "idle_go_lane_occupied"
    NAME_MISMATCH = "name_mismatch"
    RECOVERY_ACTIVE = "recovery_active"
    CAS_CONFLICT = "cas_conflict"

    def to_reason_ref(self) -> ReasonRef:
        """Convert this code to a namespaced ``ReasonRef(namespace='machine', ...)``."""
        return ReasonRef(namespace=MACHINE_REASON_NAMESPACE, code=self.value)


class MachineError(QexpError):
    """Base exception for all ``machine/`` authority failures."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        domain: AuthorityDomain | None = AuthorityDomain.MACHINE,
        reason: ReasonRef | None = None,
        retryable: bool = False,
        details: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            code,
            message,
            domain=domain,
            reason=reason,
            retryable=retryable,
            details=details,
        )


class MachineVolumeError(MachineError):
    """Raised when a machine runtime root fails local persistent volume qualification."""


class MachineIdentityError(MachineError):
    """Raised on corrupt, mismatched, or missing-with-data machine identity state."""


class LifecycleStateCorruptError(FailClosedError):
    """Raised when non-fresh ``agent/lifecycle.json`` is missing, corrupt, or non-monotonic."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        domain: AuthorityDomain | None = AuthorityDomain.MACHINE,
        reason: ReasonRef | None = None,
        retryable: bool = False,
        details: Mapping[str, object] | None = None,
    ) -> None:
        resolved_reason = MachineReasonCode.LIFECYCLE_STATE_CORRUPT.to_reason_ref() if reason is None else reason
        super().__init__(
            code,
            message,
            domain=domain,
            reason=resolved_reason,
            retryable=retryable,
            details=details,
        )


class RegistryError(MachineError):
    """Raised on ``projects-registry.json`` validation, selector, or persistence failures."""


class RecoveryMutationBlocked(RegistryError):
    """Raised when a normal binding mutation targets a project with an active recovery fence."""


class ResponsibilityTransitionError(MachineError):
    """Raised on invalid ``LocalResponsibility`` state transitions or invariant violations."""


class MachineConfigError(MachineError):
    """Raised on invalid or mutually conflicting machine/idle configuration updates."""


@dataclass(frozen=True, slots=True)
class BusyLockYield:
    """Non-blocking ``LOCK_NB`` lock contention yield returned instead of raising."""

    lock_name: str
    reason: ReasonRef = field(default_factory=MachineReasonCode.BUSY_LOCK_YIELD.to_reason_ref)

    def __post_init__(self) -> None:
        if type(self.lock_name) is not str or not self.lock_name:
            raise ValueError(f"lock_name must be a non-empty str, got {self.lock_name!r}")
        if type(self.reason) is not ReasonRef:
            raise TypeError(f"reason must be a ReasonRef, got {type(self.reason).__name__}")


__all__ = (
    "MACHINE_REASON_NAMESPACE",
    "BusyLockYield",
    "LifecycleStateCorruptError",
    "MachineConfigError",
    "MachineError",
    "MachineIdentityError",
    "MachineReasonCode",
    "MachineVolumeError",
    "RecoveryMutationBlocked",
    "RegistryError",
    "ResponsibilityTransitionError",
)
