"""Project registration and enablement workflows."""

from __future__ import annotations

import shlex
from dataclasses import dataclass, replace
from pathlib import Path

from ..config_types import RootConfig
from ..layout import load_machine_registration, load_root_config
from ..runtime.registration_authority import RegistrationIdentity
from .context import MachineRuntime, ProjectBinding, default_machine_runtime_root


@dataclass(frozen=True, slots=True)
class ProjectRegistration:
    """Result of an idempotent current-generation project registration."""

    binding: ProjectBinding
    is_added: bool
    is_adopted: bool = False

    @property
    def message(self) -> str:
        """Return the stable operator-facing registration result."""
        if self.is_adopted:
            state = "enabled" if self.binding.enabled else "disabled"
            admission = "enabled" if self.binding.enabled else "disabled"
            return (
                f"Project registration ownership was adopted and remains {state}. "
                f"Registration checks passed; new task admission is {admission}."
            )
        if self.binding.enabled:
            return (
                "Project registration checks passed; new task admission is enabled."
                if self.is_added
                else "Project is already registered and remains enabled. Registration checks passed."
            )
        return "Project is already registered and remains disabled. Registration checks passed; new task admission is disabled."


def register_project(
    runtime: MachineRuntime | str | Path | None,
    shared_root: str | Path,
    machine_name: str,
    *,
    enabled: bool = True,
    adopt_existing: bool = False,
    expected_adoption: RegistrationIdentity | None = None,
    expected_project_id: str | None = None,
) -> ProjectRegistration:
    """Register a current-generation project with the machine agent.

    Args:
        runtime: Machine runtime instance or root.
        shared_root: Initialized project control root.
        machine_name: Project-local machine name.

    Returns:
        The persisted binding and whether this call created it.

    Raises:
        ValueError: If the project still requires explicit legacy migration.
    """
    machine_runtime = runtime if isinstance(runtime, MachineRuntime) else MachineRuntime(runtime)
    try:
        cfg = load_root_config(shared_root, machine_name, require_initialized=True)
    except RuntimeError as exc:
        from qqtools.version import __version__

        raise RuntimeError(
            f"qexp registration preflight failed for installed qqtools {__version__}: {exc} "
            "Install a supported qqtools version before registering this project."
        ) from exc
    previous = machine_runtime.matching_binding(cfg)
    binding, is_added = machine_runtime.ensure_binding(
        shared_root,
        machine_name,
        enabled=enabled,
        adopt_existing=adopt_existing,
        **({"expected_project_id": expected_project_id} if expected_project_id is not None else {}),
        **({"expected_adoption": expected_adoption} if expected_adoption is not None else {}),
    )
    is_generation_replaced = bool(
        previous is not None and previous.registration_generation != binding.registration_generation
    )
    return ProjectRegistration(
        binding,
        is_added,
        adopt_existing and (is_added or is_generation_replaced),
    )


def adoption_warning_generation(runtime: MachineRuntime, cfg: RootConfig) -> str | None:
    """Return the generation that explicit adoption would replace, when mutation is possible."""
    raw = load_machine_registration(cfg)
    registration = raw.get("registration") if isinstance(raw, dict) else None
    if not isinstance(registration, dict):
        return None
    generation = registration.get("generation")
    if not isinstance(generation, str) or not generation:
        return None
    current = runtime.matching_binding(cfg)
    is_same_owner = bool(
        current is not None
        and current.registration_generation == generation
        and current.runtime_instance_id == runtime.instance_id
        and registration.get("runtime_instance_id") == runtime.instance_id
        and registration.get("runtime_root") == str(runtime.root)
    )
    if is_same_owner or runtime._registration_state(registration) == "eligible":
        return None
    return generation


def unregister_project(runtime: MachineRuntime | str | Path | None, identifier: str | Path) -> ProjectBinding:
    return (runtime if isinstance(runtime, MachineRuntime) else MachineRuntime(runtime)).remove_binding(identifier)


def set_project_enabled(
    runtime: MachineRuntime | str | Path | None, identifier: str | Path, enabled: bool
) -> ProjectBinding:
    return (runtime if isinstance(runtime, MachineRuntime) else MachineRuntime(runtime)).set_enabled(
        identifier, enabled
    )


def _enable_command(machine_runtime: MachineRuntime, binding: ProjectBinding) -> str:
    """Build a copyable command using the actual runtime selected by the caller."""
    project = shlex.quote(binding.project_id)
    if machine_runtime.root == default_machine_runtime_root():
        return f"qexp project enable {project}"
    return f"qexp --machine-runtime-root {shlex.quote(str(machine_runtime.root))} project enable {project}"


def enable_project(runtime: MachineRuntime | str | Path | None, identifier: str | Path) -> ProjectBinding:
    """Revalidate a binding's current generation and enable new admission."""
    from .project_recovery import assert_binding_mutation_allowed

    machine_runtime = runtime if isinstance(runtime, MachineRuntime) else MachineRuntime(runtime)
    observed_revision, observed_bindings = machine_runtime.load_registry()
    observed = machine_runtime._find_binding(observed_bindings, identifier)
    is_eligible = machine_runtime.binding_write_eligible(observed, renew=True)
    status = None if is_eligible else machine_runtime.registration_status(observed)

    with machine_runtime.registry_guard():
        revision, bindings = machine_runtime.load_registry()
        try:
            current = machine_runtime._find_binding(bindings, observed.project_id)
        except ValueError:
            raise RuntimeError("Project registry changed during enablement validation; retry.") from None
        if revision != observed_revision or current != observed:
            raise RuntimeError("Project registry changed during enablement validation; retry.")
        assert_binding_mutation_allowed(machine_runtime.root, current.project_id, current)
        if not is_eligible:
            raise RuntimeError(
                f"cannot enable project {observed.project_id!r}: registration is "
                f"{status.get('state', 'unavailable')}; resolve registration authority first."
            )
        updated = replace(current, enabled=True, _canonical_paths=True)
        machine_runtime._save_registry(revision + 1, [updated if item == current else item for item in bindings])
    return updated
