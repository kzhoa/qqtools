"""Shared admission fencing before retained local writer capture."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..config_types import RootConfig
from ..layout import validate_root_contract
from .locks import schema_lock
from .registration_authority import (
    RegistrationIdentity,
    publish_recovery_registration_locked,
    registration_state,
    registration_write_guard,
)
from .registration_protocol import has_recovery_protocol

if TYPE_CHECKING:
    from ..agent.bindings import ProjectBinding
    from ..agent.context import MachineRuntime


@dataclass(frozen=True)
class RecoveryAdmission:
    is_fenced: bool
    blockers: tuple[str, ...] = ()


@dataclass(frozen=True)
class RecoveryPreparation:
    is_registration_prepared: bool
    admission: RecoveryAdmission


def _upgrade_blocker(cfg: RootConfig) -> str | None:
    from .upgrade.framework import UpgradeCoordinator, upgrade_blocks_recovery

    return "upgrade_coordinator_pending" if upgrade_blocks_recovery(UpgradeCoordinator(cfg).status()) else None


def _fence_recovery_capability_locked(
    cfg: RootConfig,
    project_id: str,
    *,
    registration_is_current: Callable[[], bool],
    before_shared_write: Callable[[], None] | None = None,
) -> RecoveryAdmission:
    """Publish the existing capability while shared registration ownership is held."""
    with schema_lock(cfg.shared_root, blocking=False) as acquired:
        if not acquired:
            return RecoveryAdmission(False, ("schema_busy",))
        validate_root_contract(cfg)
        if before_shared_write is not None:
            before_shared_write()
        if not registration_is_current():
            return RecoveryAdmission(False, ("registration_ineligible",))
        return RecoveryAdmission(True)


def prepare_shared_recovery_admission(
    cfg: RootConfig,
    identity: RegistrationIdentity,
    *,
    is_current: Callable[[], bool],
    before_registration_conversion: Callable[[], None],
    before_shared_write: Callable[[], None] | None = None,
) -> RecoveryPreparation:
    """Prepare registration and root admission under one shared ownership scope.

    The caller owns local rollback absence/durability and migration eligibility.
    This transaction creates no capture proof or local ledger/registry record.
    """
    with registration_write_guard(
        cfg, identity, is_current=is_current, before_shared_write=before_shared_write
    ) as registration:
        if registration is None:
            return RecoveryPreparation(False, RecoveryAdmission(False, ("registration_ineligible",)))
        if not has_recovery_protocol(registration):
            before_registration_conversion()
        publish_recovery_registration_locked(cfg, registration, before_shared_write=before_shared_write)
        admission = _fence_recovery_capability_locked(
            cfg,
            identity.project_id,
            registration_is_current=lambda: is_current() and registration_state(registration) == "eligible",
            before_shared_write=before_shared_write,
        )
        return RecoveryPreparation(True, admission)


def fence_shared_recovery_admission(
    cfg: RootConfig,
    identity: RegistrationIdentity,
    *,
    is_current: Callable[[], bool],
    before_shared_write: Callable[[], None] | None = None,
) -> RecoveryAdmission:
    """Fence shared admission with no MachineRuntime locks or capture effects.

    Shared registration ownership precedes the nonblocking schema lock. Local
    preparation/capture belongs to the caller; this transaction inventories
    only shared participants and publishes the existing root capability.
    """
    with registration_write_guard(
        cfg, identity, is_current=is_current, before_shared_write=before_shared_write
    ) as registration:
        if registration is None:
            return RecoveryAdmission(False, ("registration_ineligible",))
        if not has_recovery_protocol(registration):
            return RecoveryAdmission(False, ("local_registration_not_prepared",))
        return _fence_recovery_capability_locked(
            cfg,
            identity.project_id,
            registration_is_current=lambda: is_current() and registration_state(registration) == "eligible",
            before_shared_write=before_shared_write,
        )


def fence_recovery_admission(runtime: MachineRuntime, binding: ProjectBinding) -> RecoveryAdmission:
    """Install the root capability only after every participant is fenced.

    The registration fence precedes the nonblocking schema fence, matching the
    registered claim path. A busy schema defers activation rather than introducing
    a registration/schema lock inversion. This inventories machine metadata only;
    it neither scans execution history nor certifies any local capture.
    """
    if runtime._scheduler_authority_pid != os.getpid():
        raise RuntimeError("recovery admission fencing requires machine scheduler authority")
    with runtime._scheduler_authority_gate:
        if runtime._scheduler_authority_pid != os.getpid():
            raise RuntimeError("recovery admission fencing requires machine scheduler authority")
        with runtime.registry_guard(blocking=False) as registered:
            if not registered:
                return RecoveryAdmission(False, ("registry_busy",))
            if binding not in runtime.load_registry()[1]:
                return RecoveryAdmission(False, ("binding_changed",))
            cfg = binding.root_config()
            identity = RegistrationIdentity(
                binding.project_id, binding.registration_generation, binding.runtime_instance_id, str(runtime.root)
            )
            return fence_shared_recovery_admission(
                cfg,
                identity,
                is_current=lambda: (
                    binding.runtime_instance_id == runtime.instance_id
                    and binding.runtime_root in {None, str(runtime.root)}
                ),
            )


def inspect_recovery_admission(
    runtime: MachineRuntime, binding: ProjectBinding, *, runtime_id: str | None = None
) -> dict:
    """Read an advisory enrollment snapshot without activating or repairing state."""
    try:
        cfg = binding.root_config()
        status = (
            runtime.registration_status(binding)
            if runtime_id is None
            else runtime.registration_status(binding, runtime_id=runtime_id)
        )
        if status["state"] in {"superseded", "retired"}:
            return {"state": status["state"], "blockers": [], "diagnostic_only": True}
        blockers = []
        if status["state"] == "expired":
            blockers.append("registration_expired")
        elif not status["write_eligible"]:
            blockers.append("registration_ineligible")
        if status["recovery_prepared"] is not True:
            blockers.append("local_registration_not_prepared")
        if blockers:
            return {"state": "waiting", "blockers": sorted(blockers), "diagnostic_only": True}
        validate_root_contract(cfg)
        return {"state": "admission_fenced", "blockers": [], "diagnostic_only": True}
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        return {"state": "unavailable", "blockers": [str(exc)], "diagnostic_only": True}
