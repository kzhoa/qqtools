"""Shared admission fencing before retained local writer capture."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ..config_types import RootConfig
from ..layout import LOCAL_RECOVERY_CAPABILITY, load_machine_record, load_machine_registration, validate_root_contract
from .locks import schema_lock
from .paths import machine_registration_path, shared_paths
from .registration_authority import (
    RegistrationIdentity,
    publish_recovery_registration_locked,
    registration_state,
    registration_write_guard,
    validate_registration_record,
)
from .registration_protocol import RECOVERY_PROTOCOL, has_recovery_protocol
from .responsibility_store import DurableIO
from .store import atomic_replace, read_json
from .upgrade.framework import UpgradeCoordinator, upgrade_blocks_recovery
from .upgrade.production import upgrade_journal_manifest_ready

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
    if not upgrade_journal_manifest_ready(cfg):
        return "upgrade_manifest_not_ready"
    status = UpgradeCoordinator(cfg).status()
    if upgrade_blocks_recovery(status):
        return "upgrade_coordinator_pending"
    return None


def _participants(project_id: str, cfg: RootConfig) -> tuple[list[Path], list[str]]:
    directories = []
    blockers = []
    with os.scandir(shared_paths(cfg.shared_root)["machines"]) as entries:
        for entry in entries:
            if not entry.is_dir(follow_symlinks=False):
                blockers.append(f"invalid_machine_entry:{entry.name}")
                continue
            peer = RootConfig(cfg.shared_root, cfg.project_root, entry.name, cfg.runtime_root)
            metadata = load_machine_record(peer)
            machine = metadata.get("machine") if isinstance(metadata, dict) else None
            if not isinstance(machine, dict) or any(
                machine.get(key) != value
                for key, value in {
                    "machine_name": entry.name,
                    "project_id": project_id,
                    "shared_root": str(cfg.shared_root),
                    "agent_runtime": "machine",
                }.items()
            ):
                blockers.append(f"machine_not_prepared:{entry.name}")
                continue
            standalone_root = machine.get("runtime_root")
            # This path belongs to the peer host. Check its persisted canonical
            # spelling without resolving that host's symlinks on this machine.
            if (
                not isinstance(standalone_root, str)
                or not standalone_root
                or "\x00" in standalone_root
                or not Path(standalone_root).is_absolute()
                or str(Path(standalone_root)) != standalone_root
                or ".." in Path(standalone_root).parts
            ):
                blockers.append(f"machine_not_prepared:{entry.name}")
                continue
            raw = load_machine_registration(peer)
            record = raw.get("registration") if isinstance(raw, dict) else None
            try:
                if not isinstance(record, dict):
                    raise ValueError("missing registration")
                validate_registration_record(record, project_id, peer)
            except (RuntimeError, ValueError):
                blockers.append(f"invalid_registration:{entry.name}")
                continue
            if record.get("state") == "retired":
                continue
            if record.get("state") == "superseded":
                if (
                    not isinstance(record.get("superseded_by_generation"), str)
                    or not record["superseded_by_generation"]
                ):
                    blockers.append(f"invalid_supersession:{entry.name}")
                    continue
            elif record.get("state") != "eligible" or not has_recovery_protocol(record):
                # An expired or offline registration still owns its logical name.
                # Heartbeat absence is never evidence of durable retirement.
                blockers.append(f"registration_not_prepared:{entry.name}")
                continue
            directories.append(machine_registration_path(cfg.shared_root, entry.name).parent)
    return directories, blockers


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
        path = shared_paths(cfg.shared_root)["schema"] / "version.json"
        schema = read_json(path)
        capabilities = schema["schema"]["required_capabilities"]
        io = DurableIO()
        if not registration_is_current():
            return RecoveryAdmission(False, ("registration_ineligible",))
        if LOCAL_RECOVERY_CAPABILITY in capabilities:
            if before_shared_write is not None:
                before_shared_write()
            io.sync_directory(path.parent, "recovery_admission")
            return RecoveryAdmission(True)
        if (upgrade_blocker := _upgrade_blocker(cfg)) is not None:
            return RecoveryAdmission(False, (upgrade_blocker,))
        directories, blockers = _participants(project_id, cfg)
        if blockers:
            return RecoveryAdmission(False, tuple(sorted(blockers)))
        for directory in directories:
            if before_shared_write is not None:
                before_shared_write()
            io.sync_directory(directory, "recovery_participant")
        if not registration_is_current():
            return RecoveryAdmission(False, ("registration_ineligible",))
        schema["schema"]["required_capabilities"] = [*capabilities, LOCAL_RECOVERY_CAPABILITY]
        if before_shared_write is not None:
            before_shared_write()
        atomic_replace(path, schema)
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
        if status["recovery_protocol"] != RECOVERY_PROTOCOL:
            blockers.append("local_registration_not_prepared")
        if blockers:
            return {"state": "waiting", "blockers": sorted(blockers), "diagnostic_only": True}
        if (
            LOCAL_RECOVERY_CAPABILITY
            in read_json(shared_paths(cfg.shared_root)["schema"] / "version.json")["schema"]["required_capabilities"]
        ):
            return {"state": "admission_fenced", "blockers": [], "diagnostic_only": True}
        elif (upgrade_blocker := _upgrade_blocker(cfg)) is not None:
            blockers = [upgrade_blocker]
        else:
            _directories, blockers = _participants(binding.project_id, cfg)
            if not blockers:
                blockers = ["admission_fence_pending"]
        return {"state": "waiting", "blockers": sorted(blockers), "diagnostic_only": True}
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        return {"state": "unavailable", "blockers": [str(exc)], "diagnostic_only": True}
