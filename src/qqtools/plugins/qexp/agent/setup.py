"""Machine setup, Project enrollment and recoverable identity replacement."""

from __future__ import annotations

import hashlib
import os
import shutil
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

from ..infrastructure.host import host_instance_id
from ..layout import (
    initialize_shared_root,
    load_root_config,
    pending_initialization,
    project_id,
    read_schema_version,
    validate_root_contract,
)
from ..runtime.authority_scan import iter_evidence_files
from ..runtime.paths import shared_paths
from ..runtime.process_evidence import inspect_local_group_identity, inspect_wrapper_identity
from ..runtime.registration_authority import RegistrationIdentity
from ..runtime.store import AtomicReplaceError, atomic_replace, read_json
from .bindings import REGISTRY_VERSION, ProjectBinding
from .config import (
    DEFAULT_AGENT_MODE,
    AgentConfig,
    agent_config_payload,
    initialize_agent_config,
    load_agent_config,
    set_agent_config,
    validate_agent_mode,
    validate_agent_name,
)
from .context import MachineRuntime
from .identity import load_identity_record, require_fresh_runtime
from .inventory import (
    InventoryReconciliation,
    ProjectInventoryEntry,
    canonical_shared_root,
    exact_binding_for_entry,
    find_inventory_entries,
    inventory_selection_error,
    inventory_status,
    load_inventory,
    reconcile_live_bindings_locked,
    save_inventory_locked,
)
from .project_admin import register_project, unregister_project
from .project_recovery import RecoveryMutationBlocked, assert_binding_mutation_allowed
from .registration_replacement import (
    ReplacementOperationalError,
    ReplacementUsageError,
    replace_current_project_registration,
)


class SetupUsageError(ValueError):
    """A setup request contains an invalid user-controlled value."""


class InventorySelectionError(SetupUsageError):
    """A local selector has no unique match."""


class SetupOperationalError(RuntimeError):
    """A recognized machine or Project state blocks setup progress."""


class ProjectRegistrationUnavailable(SetupOperationalError):
    """Enablement is fenced by an unavailable shared registration."""

    def __init__(self, binding: ProjectBinding, state: str) -> None:
        self.binding = binding
        self.state = state
        super().__init__(
            f"cannot enable project {binding.project_id!r}: registration is "
            f"{state}; resolve registration authority first."
        )


class MachineResetConfirmationRequired(SetupOperationalError):
    """Raised before a replacement mutates state when confirmation is absent."""

    def __init__(self, facts: dict[str, Any]):
        self.facts = facts
        super().__init__("machine identity replacement requires confirmation or --yes.")


def _runtime(value: MachineRuntime | str | Path | None) -> MachineRuntime:
    return value if isinstance(value, MachineRuntime) else MachineRuntime(value)


def _identity_record(runtime: MachineRuntime) -> dict[str, Any] | None:
    return load_identity_record(runtime.paths["identity"])


def _effective_runtime_id(seed: str) -> str:
    if len(seed) == 64 and all(char in "0123456789abcdef" for char in seed):
        return seed
    return hashlib.sha256(f"{seed}\0{host_instance_id()}".encode()).hexdigest()


def _current_runtime_id(runtime: MachineRuntime) -> str | None:
    record = _identity_record(runtime)
    if record is None:
        return None
    effective = record.get("runtime_id")
    return effective if isinstance(effective, str) else _effective_runtime_id(record["instance_id"])


def _read_pid(runtime: MachineRuntime) -> int | None:
    try:
        return int(runtime.paths["pid"].read_text(encoding="utf-8").strip())
    except (FileNotFoundError, OSError, ValueError):
        return None


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _active_identity(runtime: MachineRuntime) -> tuple[int, str, int] | None:
    from .helpers import _active_machine_identity

    try:
        return _active_machine_identity(runtime)
    except (OSError, ValueError, TypeError):
        return None


def _execution_evidence_blockers(paths: dict[str, Path], *, prefix: str = "") -> list[str]:
    """Return live or unverifiable runner evidence without mutating it."""
    blockers: list[str] = []
    record_keys = {
        "processes": "process",
        "registrations": "process_registration",
        "launch_intents": "launch_intent",
        "wrappers": None,
    }
    for name, record_key in record_keys.items():
        root = paths.get(name)
        if root is None:
            continue
        try:
            evidence_paths = list(iter_evidence_files(root, recursive=True))
        except OSError:
            blockers.append(f"{prefix}{name}:unavailable")
            continue
        for path in evidence_paths:
            if record_key is None:
                blockers.append(f"{prefix}{name}:{path.stem}:ambiguous")
                continue
            try:
                value = read_json(path)
                record = value.get(record_key) if isinstance(value, dict) else None
            except (OSError, ValueError, TypeError):
                record = None
            if not isinstance(record, dict):
                blockers.append(f"{prefix}{name}:{path.stem}:unavailable")
                continue
            observations = []
            if "process_group_id" in record or "process_group_start_time_ticks" in record:
                observations.append(inspect_local_group_identity(record))
            if "wrapper_pid" in record or "wrapper_start_time_ticks" in record:
                observations.append(inspect_wrapper_identity(record))
            if not observations:
                blockers.append(f"{prefix}{name}:{path.stem}:missing_identity")
                continue
            unresolved = next((item for item in observations if item.state != "absent"), None)
            if unresolved is not None:
                detail = unresolved.state if unresolved.reason is None else unresolved.reason
                blockers.append(f"{prefix}{name}:{path.stem}:{detail}")
    return blockers


def _local_obligations(runtime: MachineRuntime) -> tuple[list[str], bool]:
    """Return durable local obligations and whether local execution is excluded."""
    obligations: list[str] = []
    active = _active_identity(runtime)
    if active is not None:
        obligations.append(f"agent:{active[0]}")
    pid = _read_pid(runtime)
    if pid is not None and _pid_alive(pid) and active is None:
        obligations.append(f"ambiguous_agent_pid:{pid}")

    try:
        _revision, bindings = runtime.load_registry()
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        return [f"registry_unavailable:{exc}"], False
    execution_blockers: list[str] = []
    # Idle Job owns machine-local processes independently of Project records.
    # Retain this obligation through replacement, including a dead agent whose
    # guardian has not yet confirmed cleanup.
    from ..runtime.resources.idle_job import idle_job_instance_path, read_idle_job_ownership
    from .idle_job_process import idle_job_processes_exited

    try:
        idle_owner = read_idle_job_ownership(runtime.root)
        if idle_owner is not None:
            obligations.append("idle_job:ownership")
            if not idle_job_processes_exited(idle_job_instance_path(runtime.root, idle_owner["instance_id"])):
                execution_blockers.append("idle_job:cleanup_unconfirmed")
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        execution_blockers.append("idle_job:ownership_unavailable")
    for binding in bindings:
        try:
            blockers = runtime.binding_blockers(binding)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            blockers = [f"{binding.project_id}:recovery_unavailable:{exc}"]
        obligations.extend(f"{binding.project_id}:{blocker}" for blocker in blockers)
        execution_blockers.extend(
            f"{binding.project_id}:{blocker}"
            for blocker in _execution_evidence_blockers(runtime.project_paths(binding.project_id))
        )
        try:
            legacy_paths = runtime._legacy_evidence_paths(binding)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            execution_blockers.append(f"{binding.project_id}:legacy:execution_evidence_unavailable")
        else:
            if legacy_paths is not None:
                execution_blockers.extend(
                    f"{binding.project_id}:{blocker}"
                    for blocker in _execution_evidence_blockers(legacy_paths, prefix="legacy:")
                )
    obligations.extend(item for item in execution_blockers if item not in obligations)
    # A copied runtime can contain local evidence even when its old registry was
    # lost.  Treat readable evidence as an unresolved obligation; detachment
    # preserves it while ordinary replacement rejects it.
    for name in (
        "active",
        "provisional",
        "cpu_active",
        "cpu_provisional",
        "processes",
        "registrations",
        "launch_intents",
    ):
        path = runtime.paths.get(name)
        if path is None:
            continue
        try:
            if next(iter_evidence_files(path, recursive=True), None) is not None:
                marker = f"runtime:{name}"
                if marker not in obligations:
                    obligations.append(marker)
        except OSError:
            obligations.append(f"runtime:{name}:unavailable")
    local_execution_excluded = not active and not (pid is not None and _pid_alive(pid)) and not execution_blockers
    return obligations, local_execution_excluded


def machine_init_facts(runtime: MachineRuntime | str | Path | None) -> dict[str, Any]:
    """Read replacement facts without creating a machine runtime."""
    machine_runtime = _runtime(runtime)
    old_id = _current_runtime_id(machine_runtime)
    if old_id is None and _read_replacement(machine_runtime) is None:
        require_fresh_runtime(machine_runtime.root)
    config: AgentConfig | None = None
    try:
        config = load_agent_config(machine_runtime, require_initialized=False)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        config = None
    obligations, execution_excluded = _local_obligations(machine_runtime) if old_id else ([], True)
    return {
        "old_runtime_id": old_id,
        "current_name": config.name if config else None,
        "current_agent_mode": config.agent_mode if config else None,
        "obligations": obligations,
        "local_execution_excluded": execution_excluded,
    }


def _read_replacement(runtime: MachineRuntime) -> dict[str, Any] | None:
    path = runtime.paths["replacement_transaction"]
    if not path.exists():
        return None
    value = read_json(path)
    transaction = value.get("replacement")
    if not isinstance(transaction, dict):
        raise SetupOperationalError("machine replacement transaction is malformed.")
    for key in ("version", "target_name", "new_runtime_id", "policy", "phase", "detach_old_runtime"):
        if key not in transaction:
            raise SetupOperationalError("machine replacement transaction is malformed.")
    if (
        type(transaction["version"]) is not int
        or transaction["version"] != 1
        or transaction["phase"] not in {"staged", "archived", "published"}
    ):
        raise SetupOperationalError("machine replacement transaction is unsupported.")
    try:
        validate_agent_name(transaction["target_name"])
        validate_agent_mode(transaction["policy"])
    except (TypeError, ValueError) as exc:
        raise SetupOperationalError("machine replacement transaction is malformed.") from exc
    new_runtime_id = transaction["new_runtime_id"]
    if (
        not isinstance(new_runtime_id, str)
        or len(new_runtime_id) != 64
        or any(char not in "0123456789abcdef" for char in new_runtime_id)
    ):
        raise SetupOperationalError("machine replacement transaction has an invalid target runtime ID.")
    if type(transaction["detach_old_runtime"]) is not bool:
        raise SetupOperationalError("machine replacement transaction has an invalid reset policy.")
    archive = Path(transaction.get("archive_path", ""))
    try:
        if archive.parent.resolve() != runtime.paths["archives"].resolve():
            raise ValueError
    except (OSError, RuntimeError, ValueError) as exc:
        raise SetupOperationalError("machine replacement transaction has an invalid archive path.") from exc
    return transaction


def pending_machine_replacement(runtime: MachineRuntime) -> dict[str, Any] | None:
    """Return validated facts needed to resume a pending identity replacement."""
    transaction = _read_replacement(runtime)
    return dict(transaction) if transaction is not None else None


def _validate_pending_target(transaction: dict[str, Any], name: str, mode: str | None, detach: bool) -> str:
    if transaction["target_name"] != name:
        raise SetupOperationalError(
            f"machine replacement is pending for target {transaction['target_name']!r}; "
            "retry that target before choosing another name."
        )
    requested = mode if mode is not None else transaction["policy"]
    if requested != transaction["policy"]:
        raise SetupOperationalError("machine replacement is pending with a different agent mode.")
    if transaction.get("detach_old_runtime") and not detach:
        raise SetupOperationalError("the pending replacement requires --detach-old-runtime to resume.")
    return transaction["new_runtime_id"]


def _archive_tree(runtime: MachineRuntime, archive: Path, *, transaction: dict[str, Any] | None = None) -> None:
    """Copy all old local authority state into an immutable sibling archive."""
    staging = archive.parent / f".{archive.name}.staging-{uuid.uuid4().hex}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=False)
    try:
        excluded = {"archives", "locks", "config.json", "inventory.json"}
        for child in runtime.root.iterdir():
            if child.name in excluded or child == staging:
                continue
            target = staging / child.name
            if child.is_dir():
                shutil.copytree(child, target, symlinks=True)
            elif child.is_file():
                shutil.copy2(child, target)
            else:
                raise SetupOperationalError(f"cannot archive non-regular machine runtime entry: {child}")
        manifest = {
            "archive": {
                "version": 1,
                "old_runtime_id": (
                    transaction.get("old_runtime_id")
                    if transaction and transaction.get("old_runtime_id")
                    else _current_runtime_id(runtime)
                ),
                "new_runtime_id": transaction.get("new_runtime_id") if transaction else None,
                "archive_path": str(archive),
                "policy": transaction.get("policy") if transaction else None,
                "obligations": list(transaction.get("obligations", ())) if transaction else [],
                "created_at": time.time(),
            }
        }
        atomic_replace(staging / "manifest.json", manifest)
        archive.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging, archive)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def _clear_old_local_state(runtime: MachineRuntime) -> None:
    preserved = {
        "archives",
        "locks",
        "config.json",
        "inventory.json",
        "replacement-transaction.json",
    }
    for child in list(runtime.root.iterdir()):
        if child.name in preserved:
            continue
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def _ensure_machine_dirs(runtime: MachineRuntime) -> None:
    runtime.root.mkdir(parents=True, exist_ok=True)
    if not os.access(runtime.root, os.W_OK | os.X_OK):
        raise SetupOperationalError(f"machine runtime root is not writable: {runtime.root}")
    for name in (
        "locks",
        "agent",
        "provisional",
        "active",
        "released",
        "cpu_provisional",
        "cpu_active",
        "cpu_released",
        "projects",
        "upgrades",
        "diagnostics",
        "archives",
        "generations",
        "scheduler",
    ):
        runtime.paths[name].mkdir(parents=True, exist_ok=True)
    runtime.paths["cpu_policy"].parent.mkdir(parents=True, exist_ok=True)


def initialize_machine(
    runtime: MachineRuntime | str | Path | None,
    name: str,
    *,
    agent_mode: str | None = None,
    detach_old_runtime: bool = False,
    confirmed: bool = False,
    expected_old_runtime_id: str | None = None,
    yes: bool | None = None,
) -> dict[str, Any]:
    """Initialize or replace one machine identity with a staged commit."""
    machine_runtime = _runtime(runtime)
    try:
        target_name = validate_agent_name(name)
        selected_mode = validate_agent_mode(agent_mode) if agent_mode is not None else None
    except ValueError as exc:
        raise SetupUsageError(str(exc)) from exc
    if yes is not None:
        confirmed = confirmed or yes

    if _identity_record(machine_runtime) is None and _read_replacement(machine_runtime) is None:
        require_fresh_runtime(machine_runtime.root)
    with machine_runtime.agent_lifecycle_guard():
        machine_runtime.assert_no_pending_project_registration()
        transaction = _read_replacement(machine_runtime)
        if transaction is None and (machine_runtime.root / "project-recovery").exists():
            with machine_runtime.registry_guard():
                _, bindings = machine_runtime.load_registry_uncached()
                for binding in bindings:
                    assert_binding_mutation_allowed(machine_runtime.root, binding.project_id, binding)
        if transaction is not None:
            new_id = _validate_pending_target(transaction, target_name, selected_mode, detach_old_runtime)
            selected_mode = transaction["policy"]
        else:
            new_id = None
        old_id = _current_runtime_id(machine_runtime)
        if expected_old_runtime_id is not None and old_id != expected_old_runtime_id:
            raise SetupOperationalError(
                "machine identity changed after confirmation was requested; inspect the current identity and retry."
            )
        if old_id is None and transaction is not None:
            old_id = transaction.get("old_runtime_id")
        reported_old_id = transaction.get("old_runtime_id") if transaction is not None else old_id
        if transaction is not None and transaction.get("phase") in {"staged", "archived"}:
            with machine_runtime.inventory_guard():
                with machine_runtime.registry_guard():
                    reconciliation = _reconcile_inventory_for_intent(machine_runtime)
                _require_unblocked_reconciliation(reconciliation)
        if old_id is None and transaction is None:
            require_fresh_runtime(machine_runtime.root)
            # Empty detachment is intentionally a no-op and is never persisted.
            _ensure_machine_dirs(machine_runtime)
            if selected_mode is None:
                selected_mode = DEFAULT_AGENT_MODE
            seed = uuid.uuid4().hex
            new_id = _effective_runtime_id(seed)
            initialize_agent_config(machine_runtime, target_name, agent_mode=selected_mode)
            atomic_replace(
                machine_runtime.paths["identity"],
                {"machine_runtime": {"instance_id": seed, "runtime_id": new_id, "created_at": time.time()}},
            )
            atomic_replace(
                machine_runtime.paths["current_generation"],
                {"current_generation": {"version": 1, "runtime_id": new_id, "published_at": time.time()}},
            )
            if not machine_runtime.paths["registry"].exists():
                atomic_replace(
                    machine_runtime.paths["registry"],
                    {"registry": {"version": REGISTRY_VERSION, "revision": 0, "bindings": []}},
                )
            if not machine_runtime.paths["inventory"].exists():
                atomic_replace(
                    machine_runtime.paths["inventory"], {"inventory": {"version": 1, "revision": 0, "entries": []}}
                )
            return {
                "action": "initialized",
                "machine_runtime_root": str(machine_runtime.root),
                "agent_name": target_name,
                "agent_mode": selected_mode,
                "old_runtime_id": None,
                "new_runtime_id": new_id,
                "detached": False,
                "archive_path": None,
                "obligations": [],
            }

        facts = machine_init_facts(machine_runtime)
        if transaction is None:
            if not facts["local_execution_excluded"]:
                raise SetupOperationalError(
                    "cannot reinitialize machine while local agent/process ownership is live or ambiguous: "
                    + ", ".join(facts["obligations"])
                )
            if facts["obligations"] and not detach_old_runtime:
                raise SetupOperationalError(
                    "cannot reinitialize machine with unresolved recovery obligations: "
                    + ", ".join(facts["obligations"])
                )
            if not confirmed:
                facts.update({"requested_name": target_name, "requested_agent_mode": selected_mode})
                raise MachineResetConfirmationRequired(facts)
            with machine_runtime.inventory_guard():
                with machine_runtime.registry_guard():
                    reconciliation = _reconcile_inventory_for_intent(machine_runtime)
                _require_unblocked_reconciliation(reconciliation)
            if selected_mode is None:
                try:
                    current = load_agent_config(machine_runtime)
                except RuntimeError:
                    # A runtime can have an identity without a feature-era
                    # config (for example an interrupted first setup).  The
                    # production default remains daemon in that case.
                    selected_mode = DEFAULT_AGENT_MODE
                else:
                    selected_mode = current.agent_mode
            new_id = _effective_runtime_id(uuid.uuid4().hex)
            archive = machine_runtime.paths["archives"] / f"{old_id}-{new_id}"
            transaction = {
                "version": 1,
                "phase": "staged",
                "old_runtime_id": old_id,
                "new_runtime_id": new_id,
                "target_name": target_name,
                "policy": selected_mode,
                "detach_old_runtime": detach_old_runtime,
                "archive_path": str(archive),
                "obligations": facts["obligations"],
                "created_at": time.time(),
            }
            atomic_replace(machine_runtime.paths["replacement_transaction"], {"replacement": transaction})
        else:
            # Pending transitions only resume after the same target has been
            # confirmed; no second random ID is ever allocated.
            if not confirmed:
                facts.update({"requested_name": target_name, "requested_agent_mode": transaction["policy"]})
                raise MachineResetConfirmationRequired(facts)
            new_id = transaction["new_runtime_id"]
            selected_mode = transaction["policy"]

        archive = Path(transaction["archive_path"])
        if transaction["phase"] == "staged":
            if archive.exists() and not (archive / "manifest.json").is_file():
                if archive.is_dir():
                    shutil.rmtree(archive)
                else:
                    archive.unlink()
            if not archive.exists():
                _archive_tree(machine_runtime, archive, transaction=transaction)
            transaction["phase"] = "archived"
            atomic_replace(machine_runtime.paths["replacement_transaction"], {"replacement": transaction})
        if transaction["phase"] == "archived":
            # Archive must contain the manifest before any current authority is
            # removed.  A failed archive therefore leaves the old identity intact.
            if not (archive / "manifest.json").is_file():
                raise SetupOperationalError(
                    "machine replacement archive is incomplete; current identity remains active."
                )
            _clear_old_local_state(machine_runtime)
            _ensure_machine_dirs(machine_runtime)
            old_revision = 0
            try:
                old_revision = read_json(archive / "registry.json").get("registry", {}).get("revision", 0)
            except (OSError, ValueError, TypeError, KeyError):
                pass
            atomic_replace(
                machine_runtime.paths["registry"],
                {"registry": {"version": REGISTRY_VERSION, "revision": old_revision + 1, "bindings": []}},
            )
            # Keep the reusable inventory, but update global config only after
            # all old effective authority has been isolated.
            initialize_agent_config(machine_runtime, target_name, agent_mode=selected_mode)
            atomic_replace(
                machine_runtime.paths["current_generation"],
                {
                    "current_generation": {
                        "version": 1,
                        "runtime_id": new_id,
                        "old_runtime_id": old_id,
                        "published_at": time.time(),
                    }
                },
            )
            seed = uuid.uuid4().hex
            calculated = _effective_runtime_id(seed)
            if calculated != new_id:
                # Keep the staged public ID stable across retries; this branch is
                # only relevant to an injected host-identity change.
                atomic_replace(
                    machine_runtime.paths["identity"],
                    {
                        "machine_runtime": {
                            "instance_id": seed,
                            "runtime_id": new_id,
                            "created_at": time.time(),
                        }
                    },
                )
            else:
                atomic_replace(
                    machine_runtime.paths["identity"],
                    {"machine_runtime": {"instance_id": seed, "runtime_id": new_id, "created_at": time.time()}},
                )
            transaction["phase"] = "published"
            atomic_replace(machine_runtime.paths["replacement_transaction"], {"replacement": transaction})
        machine_runtime.paths["replacement_transaction"].unlink(missing_ok=True)
        return {
            "action": "reinitialized",
            "machine_runtime_root": str(machine_runtime.root),
            "agent_name": target_name,
            "agent_mode": selected_mode,
            "old_runtime_id": reported_old_id,
            "new_runtime_id": new_id,
            "detached": bool(transaction.get("detach_old_runtime")),
            "archive_path": str(archive),
            "obligations": list(transaction.get("obligations", [])),
        }


def initialize_project(shared_root: str | Path | None = None) -> dict[str, Any]:
    """Create shared Project truth without machine enrollment or activation."""
    root = canonical_shared_root(shared_root or Path.cwd())
    cfg = load_root_config(root, "project-init", require_initialized=False)
    if read_schema_version(cfg) is not None and pending_initialization(cfg) is None:
        validate_root_contract(cfg)
        identity = read_json(shared_paths(root)["project"] / "identity.json").get("project", {})
        stable_id = identity.get("project_id")
        if not isinstance(stable_id, str) or not stable_id:
            raise SetupOperationalError("qexp Project identity is malformed.")
        return {
            "action": "project_already_initialized",
            "project_id": stable_id,
            "shared_root": str(root),
            "created": False,
        }
    initialize_shared_root(cfg)
    stable_id = project_id(root)
    return {"action": "project_initialized", "project_id": stable_id, "shared_root": str(root), "created": True}


def _entry_by_identity(
    entries: list[ProjectInventoryEntry], stable_id: str, root: Path
) -> ProjectInventoryEntry | None:
    matches = [entry for entry in entries if entry.project_id == stable_id or entry.shared_root == root]
    if len(matches) > 1 or any(entry.project_id != stable_id or entry.shared_root != root for entry in matches):
        raise SetupOperationalError("Project inventory identity and shared path conflict.")
    return matches[0] if matches else None


def _reconcile_inventory_for_intent(machine_runtime: MachineRuntime):
    try:
        result = reconcile_live_bindings_locked(machine_runtime)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        raise SetupOperationalError(
            "machine registry or Project inventory is unavailable; preserve local state and retry."
        ) from exc
    return result


def _require_unblocked_reconciliation(result: Any) -> None:
    if not result.converged:
        blockers = ", ".join(result.blockers) or "inventory_mirror_incomplete"
        raise SetupOperationalError(f"Project inventory reconciliation is incomplete: {blockers}.")


def _enablement_result(
    entry: ProjectInventoryEntry,
    binding: Any,
    *,
    requested_enabled: bool,
    status: str,
    registry_revision: int | None,
    inventory_revision: int | None,
    inventory_converged: bool,
    reason: str | None,
) -> dict[str, Any]:
    result = _result_for_binding(
        entry,
        binding,
        status=status,
        reason=reason,
    )
    result.update(
        {
            "action": "project_enabled" if requested_enabled else "project_disabled",
            "requested_enabled": requested_enabled,
            "effective_enabled": binding.enabled if status != "outcome_unknown" else None,
            "registry_revision": registry_revision,
            "inventory_revision": inventory_revision,
            "inventory_converged": inventory_converged,
            "reason": reason,
        }
    )
    if status == "outcome_unknown":
        result["enabled"] = None
    return result


def _result_for_binding(
    entry: ProjectInventoryEntry,
    binding: Any | None,
    *,
    status: str,
    reason: str | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "project_id": entry.project_id,
        "shared_root": str(entry.shared_root),
        "enabled": entry.enabled,
        "name_source": entry.name_source,
        "name_override": entry.name_override,
        "status": status,
    }
    if binding is not None:
        result.update(
            {
                "machine_name": binding.machine_name,
                "enabled": binding.enabled,
                "registration_generation": binding.registration_generation,
                "runtime_instance_id": binding.runtime_instance_id,
            }
        )
    elif entry.name_override is not None:
        result["machine_name"] = entry.name_override
    if reason is not None:
        result["reason"] = reason
    return result


def _load_project_identity(root: Path) -> str:
    if not root.is_dir():
        raise SetupUsageError(f"Project path is missing or not mounted: {root}")
    identity_path = shared_paths(root)["project"] / "identity.json"
    if not identity_path.is_file():
        raise SetupUsageError(f"Project is not initialized: {root}; run 'qexp project init {root.parent}'.")
    identity = read_json(identity_path).get("project")
    if not isinstance(identity, dict) or identity.get("shared_root") != str(root):
        raise SetupUsageError(f"Project identity is malformed: {identity_path}")
    stable_id = identity.get("project_id")
    if not isinstance(stable_id, str) or not stable_id:
        raise SetupUsageError(f"Project identity has no stable ID: {identity_path}")
    return stable_id


def _validate_project_enrollment(root: Path) -> None:
    load_root_config(root, "project-enrollment", require_initialized=True)


def _name_intent(
    runtime: MachineRuntime,
    config: AgentConfig,
    entry: ProjectInventoryEntry | None,
    binding: Any | None,
    *,
    machine_name: str | None,
    name_source: str | None,
) -> tuple[str, str, str | None]:
    if machine_name is not None and name_source == "default":
        raise SetupUsageError("--machine and --name-source default are mutually exclusive.")
    requested_source = "explicit" if machine_name is not None else name_source
    if requested_source is not None and requested_source not in {"default", "explicit"}:
        raise SetupUsageError("--name-source must be default or explicit for registration.")
    if entry is not None and entry.name_source == "unresolved" and requested_source is None:
        raise SetupUsageError("name_source_unresolved")
    source = requested_source or (entry.name_source if entry is not None else "default")
    override = machine_name if machine_name is not None else (entry.name_override if entry is not None else None)
    if source == "default":
        override = None
    if binding is not None:
        if machine_name is not None and machine_name != binding.machine_name:
            raise SetupUsageError(
                f"Project {binding.project_id!r} is already registered as {binding.machine_name!r}; "
                "ordinary registration cannot adopt or rename it."
            )
        effective = binding.machine_name
        # Source confirmation changes only future inventory intent; effective
        # registration name remains frozen.
        return effective, source, override
    if source == "explicit" and override is None:
        effective = config.name
    else:
        effective = override or config.name
    return validate_agent_name(effective), source, override


def register_projects(
    runtime: MachineRuntime | str | Path | None,
    paths: Iterable[str | Path] = (),
    *,
    from_pool: bool = False,
    machine_name: str | None = None,
    name_source: str | None = None,
    adopt_existing: bool = False,
    replace_current: bool = False,
    cancel_replacement: bool = False,
    expected_adoption: RegistrationIdentity | None = None,
    expected_runtime_id: str | None = None,
    expected_machine_name: str | None = None,
    expected_project_id: str | None = None,
) -> dict[str, Any]:
    """Enroll explicit Projects or the saved local inventory incrementally."""
    machine_runtime = _runtime(runtime)
    machine_runtime.require_initialized()
    selected_paths = list(paths)
    if replace_current or cancel_replacement:
        if replace_current and cancel_replacement:
            raise SetupUsageError("--replace-current and --cancel-replacement are mutually exclusive.")
        if from_pool or len(selected_paths) != 1:
            raise SetupUsageError("replacement requires exactly one explicit Project path.")
        if name_source is not None or adopt_existing:
            raise SetupUsageError("replacement does not accept --name-source or --adopt-existing.")
        if cancel_replacement and machine_name is not None:
            raise SetupUsageError("--cancel-replacement does not accept --machine.")
        if replace_current and machine_name is None:
            raise SetupUsageError("--replace-current requires --machine NAME.")
        try:
            return replace_current_project_registration(
                machine_runtime,
                selected_paths[0],
                machine_name,
                cancel_replacement=cancel_replacement,
            )
        except ReplacementUsageError as exc:
            raise SetupUsageError(str(exc)) from exc
        except ReplacementOperationalError as exc:
            raise SetupOperationalError(str(exc)) from exc
    if from_pool and selected_paths:
        raise SetupUsageError("Project register paths and --from-pool are mutually exclusive.")
    if not from_pool and not selected_paths:
        raise SetupUsageError("project register requires at least one Project path or --from-pool.")
    if machine_name is not None and (from_pool or len(selected_paths) != 1):
        raise SetupUsageError("--machine requires exactly one explicit Project path.")
    if machine_name is not None and name_source == "default":
        raise SetupUsageError("--machine and --name-source default are mutually exclusive.")
    if from_pool and (machine_name is not None or name_source is not None):
        raise SetupUsageError("--from-pool does not accept --machine or --name-source.")
    if adopt_existing and (from_pool or len(selected_paths) != 1 or machine_name is None):
        raise SetupUsageError("--adopt-existing requires one Project path and --machine NAME.")
    if expected_adoption is not None and not adopt_existing:
        raise SetupUsageError("An adoption witness requires explicit adoption.")
    config = load_agent_config(machine_runtime)
    with machine_runtime.agent_lifecycle_guard():
        if expected_runtime_id is not None and machine_runtime.observe_instance_id() != expected_runtime_id:
            raise SetupOperationalError("The local machine identity changed before registration.")
        with machine_runtime.inventory_guard():
            with machine_runtime.registry_guard():
                reconciliation = _reconcile_inventory_for_intent(machine_runtime)
            _require_unblocked_reconciliation(reconciliation)
            revision = reconciliation.inventory_revision
            entries = list(reconciliation.entries)
            selection_failures: list[dict[str, Any]] = []
            if from_pool:
                selected_entries = list(entries)
            else:
                selected_entries = []
                for value in selected_paths:
                    root = canonical_shared_root(value)
                    known_entry = next((item for item in entries if item.shared_root == root), None)
                    try:
                        stable_id = _load_project_identity(root)
                    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                        selection_failures.append(
                            {
                                "project_id": known_entry.project_id if known_entry is not None else None,
                                "shared_root": str(root),
                                "enabled": known_entry.enabled if known_entry is not None else True,
                                "name_source": (
                                    known_entry.name_source
                                    if known_entry is not None
                                    else ("explicit" if machine_name is not None else (name_source or "default"))
                                ),
                                "name_override": (
                                    known_entry.name_override if known_entry is not None else machine_name
                                ),
                                "status": "conflicting",
                                "reason": str(exc),
                            }
                        )
                        continue
                    if expected_project_id is not None and stable_id != expected_project_id:
                        raise SetupOperationalError("Project identity changed before registration.")
                    current = _entry_by_identity(entries, stable_id, root)
                    exact_entry = current or ProjectInventoryEntry(stable_id, root)
                    binding, binding_conflict = exact_binding_for_entry(exact_entry, reconciliation.bindings)
                    if binding_conflict:
                        raise SetupOperationalError("Project registry identity and shared path conflict.")
                    try:
                        _validate_project_enrollment(root)
                        with machine_runtime.registry_guard():
                            assert_binding_mutation_allowed(machine_runtime.root, stable_id, binding)
                    except (OSError, RuntimeError, ValueError) as exc:
                        selection_failures.append(
                            _result_for_binding(exact_entry, binding, status="conflicting", reason=str(exc))
                        )
                        continue
                    effective, source, override = _name_intent(
                        machine_runtime,
                        config,
                        current,
                        binding,
                        machine_name=machine_name,
                        name_source=name_source,
                    )
                    if expected_machine_name is not None and effective != expected_machine_name:
                        raise SetupOperationalError("The planned Project registration name changed.")
                    updated = ProjectInventoryEntry(
                        stable_id, root, current.enabled if current else True, source, override
                    )
                    entries = [updated if item == current else item for item in entries]
                    if current is None:
                        entries.append(updated)
                    selected_entries.append(updated)
            if entries != load_inventory(machine_runtime)[1]:
                revision += 1
                save_inventory_locked(machine_runtime, revision, entries)

            results: list[dict[str, Any]] = list(selection_failures)
            for selected in selected_entries:
                entry = next((item for item in entries if item.project_id == selected.project_id), selected)
                binding, binding_conflict = exact_binding_for_entry(entry, reconciliation.bindings)
                if binding_conflict:
                    raise SetupOperationalError("Project registry identity and shared path conflict.")
                if from_pool and entry.name_source == "unresolved":
                    results.append(
                        _result_for_binding(entry, binding, status="conflicting", reason="name_source_unresolved")
                    )
                    continue
                if not entry.shared_root.is_dir():
                    results.append(_result_for_binding(entry, binding, status="inventory_only", reason="missing_mount"))
                    continue
                try:
                    with machine_runtime.registry_guard():
                        assert_binding_mutation_allowed(machine_runtime.root, entry.project_id, binding)
                    if _load_project_identity(entry.shared_root) != entry.project_id:
                        raise SetupOperationalError("Project identity changed before registration.")
                    _validate_project_enrollment(entry.shared_root)
                    effective, source, override = _name_intent(
                        machine_runtime,
                        config,
                        entry,
                        binding,
                        machine_name=machine_name if not from_pool else None,
                        name_source=name_source if not from_pool else None,
                    )
                    if expected_machine_name is not None and effective != expected_machine_name:
                        raise SetupOperationalError("The planned Project registration name changed.")
                    if source != entry.name_source or override != entry.name_override:
                        replacement = ProjectInventoryEntry(
                            entry.project_id, entry.shared_root, entry.enabled, source, override
                        )
                        entries = [replacement if item == entry else item for item in entries]
                        entry = replacement
                        revision += 1
                        save_inventory_locked(machine_runtime, revision, entries)
                    registration = register_project(
                        machine_runtime,
                        entry.shared_root,
                        effective,
                        enabled=entry.enabled,
                        adopt_existing=adopt_existing,
                        **({"expected_project_id": expected_project_id} if expected_project_id is not None else {}),
                        **({"expected_adoption": expected_adoption} if expected_adoption is not None else {}),
                    )
                    result_status = "registered" if registration.binding.enabled else "disabled"
                    results.append(_result_for_binding(entry, registration.binding, status=result_status))
                except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                    results.append(_result_for_binding(entry, binding, status="conflicting", reason=str(exc)))
            return {
                "revision": revision,
                "runtime_id": machine_runtime.instance_id,
                "agent_name": config.name,
                "projects": results,
            }


def list_projects(runtime: MachineRuntime | str | Path | None) -> dict[str, Any]:
    machine_runtime = _runtime(runtime)
    # Preserve identity as the first trust boundary. Inventory reconciliation
    # must not replace a missing/corrupt MachineRuntime identity with a generic
    # registry-availability error.
    machine_runtime.require_initialized()
    try:
        return inventory_status(machine_runtime)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        raise SetupOperationalError(
            "machine Project registry or inventory is unavailable; registry enablement cannot fall back to inventory."
        ) from exc


def renew_local_registration(runtime: MachineRuntime, binding: ProjectBinding) -> None:
    """Recheck the local binding and renew its exact shared registration."""
    with runtime.agent_lifecycle_guard():
        runtime.assert_no_pending_project_registration()
        with runtime.registry_guard():
            _, bindings = runtime.load_registry_uncached()
            if binding not in bindings or runtime.observe_instance_id() != binding.runtime_instance_id:
                raise RuntimeError("The local binding changed after confirmation.")
            assert_binding_mutation_allowed(runtime.root, binding.project_id, binding)
        if not runtime.registration.reactivate_binding(binding, repair_invalid_expiry=False):
            raise RuntimeError("The shared registration changed after confirmation.")


def _selected_entry(entries: list[ProjectInventoryEntry], selector: str | Path) -> ProjectInventoryEntry:
    matches = find_inventory_entries(entries, selector)
    if len(matches) != 1:
        raise InventorySelectionError(inventory_selection_error(selector, matches, entries))
    return matches[0]


def _reconciled_entry(
    entries: list[ProjectInventoryEntry] | tuple[ProjectInventoryEntry, ...], selected: ProjectInventoryEntry
) -> ProjectInventoryEntry:
    entry = next(
        (
            item
            for item in entries
            if item.project_id == selected.project_id and item.shared_root == selected.shared_root
        ),
        None,
    )
    if entry is None:
        raise SetupOperationalError("Project inventory selection changed during reconciliation; retry.")
    return entry


def remove_project(runtime: MachineRuntime | str | Path | None, selector: str | Path) -> dict[str, Any]:
    """Remove one local enrollment entry, preserving shared Project truth."""
    machine_runtime = _runtime(runtime)
    machine_runtime.require_initialized()
    with machine_runtime.agent_lifecycle_guard():
        machine_runtime.assert_no_pending_project_registration()
        with machine_runtime.inventory_guard():
            with machine_runtime.registry_guard():
                selected = _selected_entry(load_inventory(machine_runtime)[1], selector)
                reconciliation = _reconcile_inventory_for_intent(machine_runtime)
            _require_unblocked_reconciliation(reconciliation)
            revision = reconciliation.inventory_revision
            entries = list(reconciliation.entries)
            entry = _reconciled_entry(entries, selected)
            if machine_runtime.paths["replacement_transaction"].exists():
                raise SetupOperationalError("Project removal is blocked by a pending machine replacement.")
            if machine_runtime.paths["registration_transaction"].exists():
                raise SetupOperationalError("Project removal is blocked by pending registration recovery.")
            binding, binding_conflict = exact_binding_for_entry(entry, reconciliation.bindings)
            if binding_conflict:
                raise SetupOperationalError("Project registry identity and shared path conflict.")
            if binding is not None:
                unregister_project(machine_runtime, binding.project_id)
            entries = [item for item in entries if item != entry]
            save_inventory_locked(machine_runtime, revision + 1, entries)
            return {
                "action": "project_removed",
                "project_id": entry.project_id,
                "shared_root": str(entry.shared_root),
                "local_only": True,
                "inventory_revision": revision + 1,
            }


def _prepare_project_enablement(
    machine_runtime: MachineRuntime,
    selector: str | Path,
    enabled: bool,
    *,
    expected_binding: ProjectBinding | None = None,
) -> tuple[InventoryReconciliation, ProjectInventoryEntry, ProjectBinding, dict[str, Any] | None]:
    """Prepare local enablement state while lifecycle, inventory, and registry guards are held."""
    selected = _selected_entry(load_inventory(machine_runtime)[1], selector)
    reconciliation = _reconcile_inventory_for_intent(machine_runtime)
    entry = _reconciled_entry(reconciliation.entries, selected)
    binding, binding_conflict = exact_binding_for_entry(entry, reconciliation.bindings)
    if binding_conflict:
        raise SetupOperationalError("Project registry identity and shared path conflict.")
    if expected_binding is not None and binding != expected_binding:
        raise SetupOperationalError("The local binding changed after confirmation.")
    if binding is None:
        raise SetupUsageError(f"Project {entry.project_id!r} is not registered.")
    if (
        binding.runtime_instance_id != machine_runtime.instance_id
        or binding.runtime_root not in {None, str(machine_runtime.root)}
        or not isinstance(binding.registration_generation, str)
        or not binding.registration_generation
    ):
        raise SetupOperationalError("Project binding belongs to a different runtime generation.")
    try:
        assert_binding_mutation_allowed(machine_runtime.root, binding.project_id, binding)
    except RecoveryMutationBlocked as exc:
        result = _enablement_result(
            entry,
            binding,
            requested_enabled=enabled,
            status="not_committed",
            registry_revision=reconciliation.registry_revision,
            inventory_revision=reconciliation.inventory_revision,
            inventory_converged=entry.enabled == binding.enabled,
            reason="project_recovery_confirmation_required",
        )
        result.update(operation_id=exc.operation_id, phase=exc.phase, next_actions=exc.next_actions)
        return reconciliation, entry, binding, result
    structural_blockers = [blocker for blocker in reconciliation.blockers if blocker != "inventory_mirror_incomplete"]
    if structural_blockers:
        raise SetupOperationalError(
            "Project inventory reconciliation is blocked: " + ", ".join(structural_blockers) + "."
        )

    early_result = None
    if "inventory_mirror_incomplete" in reconciliation.blockers:
        if binding.enabled == enabled:
            early_result = _enablement_result(
                entry,
                binding,
                requested_enabled=enabled,
                status="partially_committed",
                registry_revision=reconciliation.registry_revision,
                inventory_revision=reconciliation.inventory_revision,
                inventory_converged=False,
                reason="inventory_mirror_incomplete",
            )
        else:
            raise SetupOperationalError(
                "Project inventory mirror repair is incomplete; retry before changing enablement."
            )
    return reconciliation, entry, binding, early_result


def set_project_enablement(
    runtime: MachineRuntime | str | Path | None,
    selector: str | Path,
    enabled: bool,
    *,
    expected_binding: ProjectBinding | None = None,
    expected_registry_revision: int | None = None,
) -> dict[str, Any]:
    if type(enabled) is not bool:
        raise SetupUsageError("project enablement must be a bool.")
    machine_runtime = _runtime(runtime)
    machine_runtime.require_initialized()

    if enabled:
        with machine_runtime.agent_lifecycle_guard():
            machine_runtime.assert_no_pending_project_registration()
            with machine_runtime.inventory_guard():
                with machine_runtime.registry_guard():
                    reconciliation, entry, binding, early_result = _prepare_project_enablement(
                        machine_runtime,
                        selector,
                        enabled,
                        expected_binding=expected_binding,
                    )
                    if early_result is not None:
                        return early_result
        selector = binding.project_id
        observed_binding = binding
        observed_registry_revision = reconciliation.registry_revision
        is_eligible = machine_runtime.binding_write_eligible(observed_binding, renew=True)
        authority = None if is_eligible else machine_runtime.registration_status(observed_binding)

    with machine_runtime.agent_lifecycle_guard():
        machine_runtime.assert_no_pending_project_registration()
        with machine_runtime.inventory_guard():
            with machine_runtime.registry_guard():
                if (
                    expected_registry_revision is not None
                    and machine_runtime.load_registry_uncached()[0] != expected_registry_revision
                ):
                    raise SetupOperationalError("Project registry changed before the enablement update; retry.")
                if enabled:
                    current_revision, current_bindings = machine_runtime.load_registry_uncached()
                    if current_revision != observed_registry_revision or observed_binding not in current_bindings:
                        raise SetupOperationalError("Project registry changed during enablement validation; retry.")
                    if not is_eligible:
                        raise ProjectRegistrationUnavailable(observed_binding, authority.get("state", "unavailable"))
                reconciliation, entry, binding, early_result = _prepare_project_enablement(
                    machine_runtime,
                    selector,
                    enabled,
                    expected_binding=expected_binding,
                )
                if early_result is not None:
                    return early_result

                entries = list(reconciliation.entries)
                registry_revision = reconciliation.registry_revision
                inventory_revision = reconciliation.inventory_revision
                updated_binding = replace(binding, enabled=enabled, _canonical_paths=True)
                updated_bindings = [updated_binding if item == binding else item for item in reconciliation.bindings]
                try:
                    persisted_registry = machine_runtime.registration.save_registry_locked(
                        registry_revision + 1,
                        updated_bindings,
                    )
                except OSError as exc:
                    atomic_error = exc if isinstance(exc, AtomicReplaceError) else None
                    reread_revision: int | None = None
                    reread_binding = None
                    try:
                        reread_revision, reread_bindings = machine_runtime.load_registry_uncached()
                        reread_binding, reread_conflict = exact_binding_for_entry(entry, reread_bindings)
                        if reread_conflict:
                            reread_binding = None
                    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                        reread_revision = None
                        reread_binding = None
                    same_runtime = machine_runtime.instance_id == binding.runtime_instance_id
                    prior_is_visible = (
                        atomic_error is not None
                        and atomic_error.stage == "pre_replace"
                        and reread_revision == registry_revision
                        and reread_binding == binding
                        and same_runtime
                    )
                    if prior_is_visible:
                        return _enablement_result(
                            entry,
                            binding,
                            requested_enabled=enabled,
                            status="not_committed",
                            registry_revision=registry_revision,
                            inventory_revision=inventory_revision,
                            inventory_converged=True,
                            reason="registry_not_committed",
                        )
                    return _enablement_result(
                        entry,
                        binding,
                        requested_enabled=enabled,
                        status="outcome_unknown",
                        registry_revision=reread_revision,
                        inventory_revision=inventory_revision,
                        inventory_converged=False,
                        reason="registry_outcome_unknown",
                    )
                if persisted_registry is None:
                    reread_revision = None
                    try:
                        reread_revision, _reread_bindings = machine_runtime.load_registry_uncached()
                    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                        pass
                    return _enablement_result(
                        entry,
                        binding,
                        requested_enabled=enabled,
                        status="outcome_unknown",
                        registry_revision=reread_revision,
                        inventory_revision=inventory_revision,
                        inventory_converged=False,
                        reason="registry_outcome_unknown",
                    )

                committed_revision = registry_revision + 1
                if entry.enabled == enabled:
                    return _enablement_result(
                        entry,
                        updated_binding,
                        requested_enabled=enabled,
                        status="committed",
                        registry_revision=committed_revision,
                        inventory_revision=inventory_revision,
                        inventory_converged=True,
                        reason=None,
                    )
                updated_entry = ProjectInventoryEntry(
                    entry.project_id,
                    entry.shared_root,
                    enabled,
                    entry.name_source,
                    entry.name_override,
                    _canonical_paths=True,
                )
                updated_entries = [updated_entry if item == entry else item for item in entries]
                try:
                    persisted_inventory = save_inventory_locked(
                        machine_runtime,
                        inventory_revision + 1,
                        updated_entries,
                    )
                except OSError:
                    persisted_inventory = None
                if persisted_inventory is None:
                    observed_inventory_revision: int | None = None
                    try:
                        observed_inventory_revision, _observed_entries = load_inventory(machine_runtime)
                    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                        pass
                    return _enablement_result(
                        updated_entry,
                        updated_binding,
                        requested_enabled=enabled,
                        status="partially_committed",
                        registry_revision=committed_revision,
                        inventory_revision=observed_inventory_revision,
                        inventory_converged=False,
                        reason="inventory_mirror_incomplete",
                    )
                return _enablement_result(
                    updated_entry,
                    updated_binding,
                    requested_enabled=enabled,
                    status="committed",
                    registry_revision=committed_revision,
                    inventory_revision=inventory_revision + 1,
                    inventory_converged=True,
                    reason=None,
                )


def get_agent_config(runtime: MachineRuntime | str | Path | None) -> dict[str, Any]:
    return agent_config_payload(_runtime(runtime))


__all__ = [
    "MachineResetConfirmationRequired",
    "SetupOperationalError",
    "SetupUsageError",
    "get_agent_config",
    "initialize_machine",
    "initialize_project",
    "list_projects",
    "machine_init_facts",
    "register_projects",
    "remove_project",
    "set_agent_config",
    "set_project_enablement",
]
