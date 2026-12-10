"""Agent-scoped admission fencing and enrollment inspection."""

from __future__ import annotations

import os

from ..runtime.project_contract import validate_root_contract
from ..runtime.recovery_admission import RecoveryAdmission, fence_shared_recovery_admission
from ..runtime.registration_authority import RegistrationIdentity
from .bindings import ProjectBinding
from .context import MachineRuntime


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
