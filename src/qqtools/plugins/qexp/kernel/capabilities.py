"""Principal capability bitmasks, worker delegation attenuation, and VerifiedActor."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntFlag, StrEnum
from types import MappingProxyType
from typing import Final

from .errors import QexpError, ValidationError
from .ids import Epoch, Incarnation, InstanceId, MachineName, RuntimeId


class PrincipalKind(StrEnum):
    """Exact five principal kinds in the qexp authority model."""

    LIVE_AGENT = "live_agent"
    CLI = "cli"
    CLI_DRAIN = "cli_drain"
    WORKER = "worker"
    RUNNER = "runner"


class PrincipalCapabilities(IntFlag):
    """Exact 15-bit capability mask governing M/W/E/G operations."""

    NONE = 0
    OBSERVE = 1 << 0
    SUBMIT_WORK = 1 << 1
    MUTATE_QUEUE_CONTROL = 1 << 2
    MUTATE_GROUP_WORKERS = 1 << 3
    MUTATE_REGISTRATION = 1 << 4
    ADVANCE_OBLIGATION = 1 << 5
    CLAIM_AND_RENEW = 1 << 6
    PUBLISH_EXECUTION_STATE = 1 << 7
    CONSUME_LAUNCH_GATE = 1 << 8
    WRITE_RUNNER_EVIDENCE = 1 << 9
    SPAWN_RUNNER = 1 << 10
    SEND_SIGNAL = 1 << 11
    MUTATE_CAPACITY = 1 << 12
    RECONCILE_SETTLED_CLEANUP = 1 << 13
    CLEANUP_RECEIPT = 1 << 14


WORKER_SANDBOX_CEILING: Final[PrincipalCapabilities] = (
    PrincipalCapabilities.OBSERVE
    | PrincipalCapabilities.SUBMIT_WORK
    | PrincipalCapabilities.MUTATE_QUEUE_CONTROL
    | PrincipalCapabilities.MUTATE_GROUP_WORKERS
    | PrincipalCapabilities.MUTATE_REGISTRATION
    | PrincipalCapabilities.ADVANCE_OBLIGATION
    | PrincipalCapabilities.CLAIM_AND_RENEW
    | PrincipalCapabilities.PUBLISH_EXECUTION_STATE
    | PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
)

PRINCIPAL_CAPABILITY_CEILINGS: Final[Mapping[PrincipalKind, PrincipalCapabilities]] = MappingProxyType(
    {
        PrincipalKind.LIVE_AGENT: (
            PrincipalCapabilities.OBSERVE
            | PrincipalCapabilities.MUTATE_REGISTRATION
            | PrincipalCapabilities.ADVANCE_OBLIGATION
            | PrincipalCapabilities.CLAIM_AND_RENEW
            | PrincipalCapabilities.PUBLISH_EXECUTION_STATE
            | PrincipalCapabilities.SPAWN_RUNNER
            | PrincipalCapabilities.SEND_SIGNAL
            | PrincipalCapabilities.MUTATE_CAPACITY
            | PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
            | PrincipalCapabilities.CLEANUP_RECEIPT
        ),
        PrincipalKind.CLI: (
            PrincipalCapabilities.OBSERVE
            | PrincipalCapabilities.SUBMIT_WORK
            | PrincipalCapabilities.MUTATE_QUEUE_CONTROL
            | PrincipalCapabilities.MUTATE_GROUP_WORKERS
            | PrincipalCapabilities.MUTATE_REGISTRATION
            | PrincipalCapabilities.ADVANCE_OBLIGATION
        ),
        PrincipalKind.CLI_DRAIN: (
            PrincipalCapabilities.OBSERVE
            | PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
            | PrincipalCapabilities.CLEANUP_RECEIPT
        ),
        PrincipalKind.WORKER: WORKER_SANDBOX_CEILING,
        PrincipalKind.RUNNER: (PrincipalCapabilities.CONSUME_LAUNCH_GATE | PrincipalCapabilities.WRITE_RUNNER_EVIDENCE),
    }
)

_ALLOWED_WORKER_DELEGATORS: Final[frozenset[PrincipalKind]] = frozenset(
    {
        PrincipalKind.LIVE_AGENT,
        PrincipalKind.CLI,
        PrincipalKind.CLI_DRAIN,
    }
)


def effective_capabilities(
    principal: PrincipalKind,
    *,
    delegator: PrincipalKind | None = None,
) -> PrincipalCapabilities:
    """Compute the maximum permitted capability mask for ``principal`` and optional ``delegator``."""
    if type(principal) is not PrincipalKind:
        raise ValidationError(
            "invalid_principal",
            f"principal must be PrincipalKind, got {type(principal).__name__}.",
        )
    if principal is PrincipalKind.WORKER:
        if delegator is None:
            raise ValidationError(
                "worker_requires_delegator",
                "WORKER principal requires an explicit delegator in {LIVE_AGENT, CLI, CLI_DRAIN}.",
            )
        if type(delegator) is not PrincipalKind or delegator not in _ALLOWED_WORKER_DELEGATORS:
            raise ValidationError(
                "invalid_worker_delegator",
                f"WORKER delegator must be in {{LIVE_AGENT, CLI, CLI_DRAIN}}, got {delegator!r}.",
            )
        return WORKER_SANDBOX_CEILING & PRINCIPAL_CAPABILITY_CEILINGS[delegator]

    if delegator is not None:
        raise ValidationError(
            "unexpected_delegator",
            f"Non-WORKER principal {principal.value!r} must not specify a delegator.",
        )
    return PRINCIPAL_CAPABILITY_CEILINGS[principal]


class CapabilityDeniedError(QexpError):
    """Raised when a verified actor lacks one or more required capability bits."""

    def __init__(
        self,
        *,
        principal: PrincipalKind,
        delegator: PrincipalKind | None,
        required: PrincipalCapabilities,
        granted: PrincipalCapabilities,
        operation: str,
    ) -> None:
        self.principal = principal
        self.delegator = delegator
        self.required = required
        self.granted = granted
        self.operation = operation
        actor_label = principal.value if delegator is None else f"{principal.value}({delegator.value})"
        message = f"Principal {actor_label} denied operation {operation!r}: required={required!r}, granted={granted!r}."
        super().__init__(
            "capability_denied",
            message,
            details={
                "principal": principal.value,
                "delegator": None if delegator is None else delegator.value,
                "required": required.value,
                "granted": granted.value,
                "operation": operation,
            },
        )


@dataclass(frozen=True, slots=True)
class VerifiedActor:
    """Validated actor identity and attenuated capability mask."""

    principal: PrincipalKind
    machine_name: MachineName
    capabilities: PrincipalCapabilities
    delegator: PrincipalKind | None = None
    runtime_id: RuntimeId | None = None
    instance_id: InstanceId | None = None
    executor_epoch: Epoch | None = None
    registration_generation: Incarnation | None = None

    def __post_init__(self) -> None:
        if type(self.principal) is not PrincipalKind:
            raise ValidationError(
                "invalid_principal",
                f"principal must be PrincipalKind, got {type(self.principal).__name__}.",
            )
        if type(self.machine_name) is not MachineName:
            raise ValidationError(
                "invalid_machine_name",
                f"machine_name must be MachineName, got {type(self.machine_name).__name__}.",
            )
        if type(self.capabilities) is not PrincipalCapabilities:
            raise ValidationError(
                "invalid_capabilities",
                f"capabilities must be PrincipalCapabilities, got {type(self.capabilities).__name__}.",
            )
        if self.delegator is not None and type(self.delegator) is not PrincipalKind:
            raise ValidationError(
                "invalid_delegator",
                f"delegator must be PrincipalKind or None, got {type(self.delegator).__name__}.",
            )
        if self.runtime_id is not None and type(self.runtime_id) is not RuntimeId:
            raise ValidationError("invalid_runtime_id", "runtime_id must be RuntimeId or None.")
        if self.instance_id is not None and type(self.instance_id) is not InstanceId:
            raise ValidationError("invalid_instance_id", "instance_id must be InstanceId or None.")
        if self.executor_epoch is not None and type(self.executor_epoch) is not Epoch:
            raise ValidationError("invalid_epoch", "executor_epoch must be Epoch or None.")
        if self.registration_generation is not None and type(self.registration_generation) is not Incarnation:
            raise ValidationError("invalid_incarnation", "registration_generation must be Incarnation or None.")

        ceiling = effective_capabilities(self.principal, delegator=self.delegator)
        if (self.capabilities.value & ~ceiling.value) != 0:
            raise ValidationError(
                "capability_exceeds_ceiling",
                f"Granted capabilities {self.capabilities!r} exceed ceiling {ceiling!r} "
                f"for principal={self.principal.value!r}, delegator={self.delegator!r}.",
            )
        if PrincipalCapabilities.CLAIM_AND_RENEW in self.capabilities and (
            self.runtime_id is None or self.executor_epoch is None or self.registration_generation is None
        ):
            raise ValidationError(
                "claim_actor_missing_metadata",
                "Actors with CLAIM_AND_RENEW require runtime_id, executor_epoch, and registration_generation.",
            )

    @classmethod
    def for_principal(
        cls,
        principal: PrincipalKind,
        *,
        machine_name: MachineName,
        delegator: PrincipalKind | None = None,
        capabilities: PrincipalCapabilities | None = None,
        runtime_id: RuntimeId | None = None,
        instance_id: InstanceId | None = None,
        executor_epoch: Epoch | None = None,
        registration_generation: Incarnation | None = None,
    ) -> VerifiedActor:
        """Construct a ``VerifiedActor``, defaulting ``capabilities`` to the effective ceiling."""
        resolved_caps = effective_capabilities(principal, delegator=delegator) if capabilities is None else capabilities
        return cls(
            principal=principal,
            machine_name=machine_name,
            capabilities=resolved_caps,
            delegator=delegator,
            runtime_id=runtime_id,
            instance_id=instance_id,
            executor_epoch=executor_epoch,
            registration_generation=registration_generation,
        )

    def require(self, required: PrincipalCapabilities, *, operation: str) -> None:
        """Assert that this actor holds all bits in ``required``, else raise ``CapabilityDeniedError``."""
        if type(required) is not PrincipalCapabilities:
            raise ValidationError(
                "invalid_capabilities",
                f"required must be PrincipalCapabilities, got {type(required).__name__}.",
            )
        if type(operation) is not str or not operation:
            raise ValidationError("invalid_operation", "operation must be a non-empty string.")
        if (self.capabilities.value & required.value) != required.value:
            raise CapabilityDeniedError(
                principal=self.principal,
                delegator=self.delegator,
                required=required,
                granted=self.capabilities,
                operation=operation,
            )


__all__ = (
    "PRINCIPAL_CAPABILITY_CEILINGS",
    "WORKER_SANDBOX_CEILING",
    "CapabilityDeniedError",
    "PrincipalCapabilities",
    "PrincipalKind",
    "VerifiedActor",
    "effective_capabilities",
)
