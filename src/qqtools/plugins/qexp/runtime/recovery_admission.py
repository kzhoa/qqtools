"""Shared admission fencing before retained local writer capture."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..config_types import RootConfig
from .locks import schema_lock
from .project_contract import validate_root_contract
from .registration_authority import (
    RegistrationIdentity,
    publish_recovery_registration_locked,
    registration_state,
    registration_write_guard,
)
from .registration_protocol import has_recovery_protocol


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
