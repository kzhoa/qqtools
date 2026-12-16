"""QQTOOLS-COMPAT-0039: coordinated observation activation for registered Projects."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config_types import RootConfig
from ..runtime.locks import schema_lock
from ..runtime.observation import projection
from ..runtime.project_activation import _read_regular_json
from ..runtime.project_contract import pending_initialization
from ..runtime.project_format import (
    LEGACY_TASK_EVENTS_CAPABILITY,
    TASK_EVENTS_CAPABILITY,
    classify_project_activation_state,
    project_id,
    read_project_schema,
    schema_version_path,
    validate_project_schema_for_activation,
)
from ..runtime.store import atomic_replace
from .bindings import ProjectBinding
from .context import MachineRuntime


def _upgrade_project(cfg: RootConfig, *, expected_project_id: str) -> bool:
    """Commit by schema replacement. A pre-commit crash can only leave an unusable index."""
    root = cfg.shared_root
    locks = root / "locks"
    if not locks.is_dir() or locks.is_symlink():
        raise RuntimeError(f"Project lock directory is unavailable: {locks}")
    with schema_lock(root, blocking=False) as acquired:
        if not acquired:
            raise RuntimeError(f"Project schema lock is busy: {root}")
        if pending_initialization(cfg) is not None:
            raise RuntimeError(f"Project initialization is incomplete: {root}")
        identity = _read_regular_json(root / "project" / "identity.json")
        if identity != {"project": {"project_id": expected_project_id, "shared_root": str(root)}}:
            raise RuntimeError(f"Project identity mismatch for {root}.")
        schema = read_project_schema(cfg)
        validate_project_schema_for_activation(schema)
        caps = schema.get("required_capabilities", [])
        if TASK_EVENTS_CAPABILITY in caps:
            return False
        projection.write_state(cfg, projection.new_state(cfg, state="degraded") | {"dirty": True})
        schema["required_capabilities"] = [
            TASK_EVENTS_CAPABILITY,
            *(c for c in caps if c != LEGACY_TASK_EVENTS_CAPABILITY),
        ]
        atomic_replace(schema_version_path(cfg), {"schema": schema})
        return True


def _discovery_roots_locked(runtime: MachineRuntime) -> list[tuple[ProjectBinding, str]]:
    """Cover every root startup rollback will open, even before its first registry commit."""
    revision, bindings = runtime.load_registry_uncached()
    targets = [(binding, "machine_registry") for binding in bindings]
    pending = runtime.registration.read_pending_transaction_locked()
    if pending is None:
        return targets

    transaction, previous = pending
    if transaction["revision"] > revision or (transaction["revision"] == revision and previous != bindings):
        raise RuntimeError("Registration recovery registry identity changed. Preserve the local transaction journal.")
    known = {binding.shared_root for binding in bindings}
    prior = {binding.shared_root: binding.project_id for binding in previous}
    for item in [*transaction["registrations"], *transaction["machine_records"]]:
        root = Path(item["shared_root"])
        if root in known:
            continue
        # First enrollment has no binding or prior registration. Initialization derives
        # the Project ID from the canonical root. Verify both fields under schema_lock.
        stable_id = prior.get(root, project_id(root))
        binding = ProjectBinding.from_canonical_paths(stable_id, root, item["machine_name"], enabled=False)
        targets.append((binding, "registration_transaction"))
        known.add(root)
    return targets


def upgrade_registered_task_events(runtime: MachineRuntime) -> dict[str, Any]:
    """Exclude the local agent while advancing each registered root, disabled bindings included."""
    runtime.require_initialized()
    projects = []
    errors = []
    with runtime.agent_lifecycle_guard(), runtime.scheduler_authority() as owns:
        if not owns:
            raise RuntimeError(
                "Stop all qexp agents before upgrading task-events-v2. Local scheduler authority is busy."
            )
        with runtime.registry_guard():
            targets = _discovery_roots_locked(runtime)
            for binding, source in targets:
                root = binding.shared_root
                item = {
                    "project_id": binding.project_id,
                    "shared_root": str(root),
                    "enabled": binding.enabled,
                    "discovery_source": source,
                }
                try:
                    cfg = RootConfig.from_canonical_paths(
                        shared_root=root,
                        project_root=root.parent,
                        machine_name=binding.machine_name,
                        runtime_root=Path(binding.runtime_root) if binding.runtime_root else root,
                    )
                    changed = _upgrade_project(cfg, expected_project_id=binding.project_id)
                    ranked_state = classify_project_activation_state(cfg)
                except (OSError, RuntimeError, ValueError) as exc:
                    errors.append({**item, "error": str(exc)})
                    continue
                needs_ranked = ranked_state != "ranked"
                projects.append(
                    {
                        **item,
                        "phase": TASK_EVENTS_CAPABILITY,
                        "state": "upgraded" if changed else "already_active",
                        "ranked_activation_state": ranked_state,
                        "pending": needs_ranked,
                        "admission_blocked": needs_ranked,
                        "blockers": [f"ranked_queue_activation:{ranked_state}"] if needs_ranked else [],
                    }
                )
    result = {
        "discovery_scope": "local_registry_and_pending_registration",
        "projects": projects,
        "inaccessible_projects": errors,
        "all_roots_complete": not errors,
        "aggregate_state": "inaccessible" if errors else "complete",
    }
    if not errors and any(item["pending"] for item in projects):
        result.update(
            outcome="completed",
            reason="Observation cutover complete. Ranked queue activation still blocks admission on some Projects.",
            next_action="After all machines complete observation cutover, run `qexp agent start` for ranked activation.",
        )
    return result
