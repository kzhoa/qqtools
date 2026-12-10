"""Explicit recovery of a retired Project registration generation."""

from __future__ import annotations

import hmac
import json
import os
import re
import shlex
import stat
import time
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from typing import TYPE_CHECKING, Any

from qqtools.version import __version__

from ..config_types import RootConfig
from ..layout import load_machine_record, load_machine_registration, load_root_config, save_machine_registration
from ..machine_config import MACHINE_AGENT_RUNTIME
from ..notifications import deliver_project_readiness_event
from ..runtime.lease import lease_expiry, load_lease_policy
from ..runtime.locks import exclusive
from ..runtime.paths import machine_registration_path, shared_paths
from ..runtime.project_activation import project_activation_transaction, recover_project_activation
from ..runtime.project_activation_consumers import read_consumer_progress
from ..runtime.project_readiness import publish_project_readiness
from ..runtime.records import utc_now
from ..runtime.registration_authority import RegistrationIdentity
from ..runtime.registration_protocol import _read_protocol_record, assert_name_unreserved, validate_registration
from ..runtime.responsibility_store import DurableIO
from ..runtime.store import atomic_replace, read_json
from .bindings import ProjectBinding
from .config import load_agent_config
from .inventory import (
    ProjectInventoryEntry,
    canonical_shared_root,
    exact_binding_for_entry,
    read_inventory_record,
    save_inventory_locked,
)
from .legacy_naming import legacy_inventory_entry
from .machine_naming import name_mismatch_details

if TYPE_CHECKING:
    from .context import MachineRuntime

_OPERATION_ID = re.compile(r"[0-9a-f]{32}\Z", re.ASCII)
_EXPECTED = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)
_PHASES = frozenset({"prepared", "awaiting_precheck", "precheck_failed", "awaiting_confirmation", "confirmed"})
PRECHECK_TIMEOUT_SECONDS = 5.0
_PUBLICATION_TIMEOUT_SECONDS = 1.0
_OBSERVATION_ERRORS = (OSError, RuntimeError, ValueError, TypeError, KeyError)


class RecoveryUsageError(ValueError):
    """The recovery options do not identify a single authorized request."""


class RecoveryOperationalError(RuntimeError):
    """The available evidence cannot authorize a recovery transition."""


@dataclass(frozen=True, slots=True)
class RecoveryOperation:
    operation_id: str
    old: ProjectBinding
    entry: ProjectInventoryEntry
    target_generation: str
    expected: str
    retirement: dict[str, Any]
    root_identity: tuple[int, int]
    machine_config_digest: str
    phase: str = "prepared"
    confirmed_at: str | None = None

    @property
    def successor(self) -> ProjectBinding:
        return replace(
            self.old,
            enabled=False,
            registration_generation=self.target_generation,
            recovery_operation_id=self.operation_id,
            recovery_generation=self.old.registration_generation,
            recovery_confirmed_at=None,
            _canonical_paths=True,
        )

    @property
    def disabled_entry(self) -> ProjectInventoryEntry:
        return replace(self.entry, enabled=False, _canonical_paths=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_recovery": {
                "version": 1,
                "operation_id": self.operation_id,
                "old": self.old.to_dict(),
                "entry": self.entry.to_dict(),
                "target_generation": self.target_generation,
                "expected": self.expected,
                "retirement": self.retirement,
                "root_identity": list(self.root_identity),
                "machine_config_digest": self.machine_config_digest,
                "phase": self.phase,
                "confirmed_at": self.confirmed_at,
            }
        }

    @classmethod
    def from_dict(cls, document: dict[str, Any], runtime_root: Path) -> RecoveryOperation:
        try:
            value = document["project_recovery"]
            old = ProjectBinding.from_dict(value["old"])
            entry_value = value["entry"]
            if isinstance(entry_value, dict) and set(entry_value) - {"project_id", "shared_root", "enabled"}:
                # QQTOOLS-COMPAT-0032: a recovery prepared by qexp 1.4.0 records naming fields.
                entry_value = legacy_inventory_entry(entry_value, old.machine_name, runtime_root=runtime_root)
            entry = ProjectInventoryEntry.from_dict(entry_value)
            result = cls(
                value["operation_id"],
                old,
                entry,
                value["target_generation"],
                value["expected"],
                value["retirement"],
                tuple(value["root_identity"]),
                value["machine_config_digest"],
                value["phase"],
                value["confirmed_at"],
            )
            if (
                type(value["version"]) is not int
                or value["version"] != 1
                or not _OPERATION_ID.fullmatch(result.operation_id)
                or not _OPERATION_ID.fullmatch(result.target_generation)
                or result.target_generation == old.registration_generation
                or not _EXPECTED.fullmatch(result.expected)
                or not _EXPECTED.fullmatch(result.machine_config_digest)
                or old.runtime_root != str(runtime_root)
                or not old.runtime_instance_id
                or not old.registration_generation
                or old.project_id != entry.project_id
                or old.shared_root != entry.shared_root
                or old.enabled != entry.enabled
                or len(result.root_identity) != 2
                or any(type(item) is not int for item in result.root_identity)
                or not isinstance(result.retirement, dict)
                or result.retirement.get("state") != "retired"
                or result.phase not in _PHASES
                or ((result.phase == "confirmed") != bool(result.confirmed_at))
            ):
                raise ValueError("invalid operation scope")
            return result
        except (KeyError, TypeError, ValueError) as exc:
            raise RecoveryOperationalError("Project recovery journal is malformed.") from exc


def _digest(value: Any) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _directory(root: Path) -> Path:
    directory = root / "project-recovery"
    try:
        metadata = directory.lstat()
    except FileNotFoundError:
        return directory
    if not stat.S_ISDIR(metadata.st_mode):
        raise RecoveryOperationalError("Project recovery journal directory is not a real directory.")
    return directory


def _journal_path(root: Path, project_id: str) -> Path:
    return _directory(root) / f"current-{_digest(project_id)}.json"


def _receipt_path(root: Path, operation_id: str) -> Path:
    return _directory(root) / f"receipt-{operation_id}.json"


def _read_operation(root: Path, path: Path) -> RecoveryOperation | None:
    value = _read_protocol_record(path)
    return None if value is None else RecoveryOperation.from_dict(value, root)


def _read_current(root: Path, project_id: str) -> RecoveryOperation | None:
    operation = _read_operation(root, _journal_path(root, project_id))
    if operation is not None and operation.old.project_id != project_id:
        raise RecoveryOperationalError("Project recovery journal identity changed.")
    return operation


def _save_operation(root: Path, operation: RecoveryOperation, *, receipt: bool = False) -> None:
    path = _receipt_path(root, operation.operation_id) if receipt else _journal_path(root, operation.old.project_id)
    if atomic_replace(path, operation.to_dict()) is None:
        raise OSError("Could not verify durable Project recovery journal publication.")
    DurableIO().sync_directory(root, "project_recovery_journal_parent")


def _record_confirmation(root: Path, operation: RecoveryOperation, current: ProjectBinding) -> RecoveryOperation:
    if current.recovery_confirmed_at is None:
        raise RecoveryOperationalError("The Project recovery confirmation receipt is missing.")
    DurableIO().sync_directory(root, "project_recovery_confirmation")
    confirmed = replace(operation, phase="confirmed", confirmed_at=current.recovery_confirmed_at)
    _save_operation(root, confirmed, receipt=True)
    _save_operation(root, confirmed)
    return confirmed


class RecoveryMutationBlocked(RecoveryOperationalError):
    """A pending recovery owns this Project's local binding mutation."""

    def __init__(self, root: Path, operation: RecoveryOperation) -> None:
        self.operation_id = operation.operation_id
        self.phase = operation.phase
        self.next_actions = [_continue_command(root, operation)]
        super().__init__(
            f"Project {operation.old.project_id!r} has recovery operation {self.operation_id} "
            f"at {self.phase}. Continue with {self.next_actions[0]}"
        )


def assert_binding_mutation_allowed(
    root: Path, project_id: str, current: ProjectBinding | None, *, read_only: bool = False
) -> None:
    """Fence ordinary mutations while the registry guard is held."""
    operation = _read_current(root, project_id)
    if operation is None:
        if current is not None and current.recovery_operation_id and current.recovery_confirmed_at is None:
            raise RecoveryOperationalError("The Project recovery journal is missing. Preserve the binding.")
        return
    if operation.phase == "confirmed":
        return
    if current is not None and _is_confirmed_binding(operation, current):
        if not read_only:
            _record_confirmation(root, operation, current)
        return
    raise RecoveryMutationBlocked(root, operation)


def validate_registry_recovery_transition(
    root: Path, previous: list[ProjectBinding], updated: list[ProjectBinding], operation_id: str | None
) -> None:
    """Check all changed bindings at the authoritative registry write."""

    def by_project(bindings: list[ProjectBinding]) -> dict[str, list[ProjectBinding]]:
        result: dict[str, list[ProjectBinding]] = {}
        for binding in bindings:
            result.setdefault(binding.project_id, []).append(binding)
        return result

    before_projects, after_projects = by_project(previous), by_project(updated)
    changed = before_projects.keys() | after_projects.keys()
    for project_id in changed:
        before = before_projects.get(project_id, [])
        after = after_projects.get(project_id, [])
        if before == after:
            continue
        current = before[0] if len(before) == 1 else None
        if operation_id is None:
            assert_binding_mutation_allowed(root, project_id, current)
            continue
        operation = _read_current(root, project_id)
        if operation is None or operation.operation_id != operation_id or len(after) != 1:
            raise RecoveryOperationalError("Project registry write does not match the authorized recovery operation.")
        successor = after[0]
        if operation.phase == "prepared" and current == operation.old and successor == operation.successor:
            continue
        if (
            operation.phase == "awaiting_confirmation"
            and current == operation.successor
            and successor.enabled
            and _is_confirmed_binding(operation, successor)
        ):
            continue
        raise RecoveryOperationalError("Project registry write does not match the authorized recovery phase.")


def _is_confirmed_binding(operation: RecoveryOperation, binding: ProjectBinding) -> bool:
    return (
        binding.recovery_confirmed_at is not None
        and replace(binding, enabled=False, recovery_confirmed_at=None, _canonical_paths=True) == operation.successor
    )


def recovery_stage(runtime: MachineRuntime, binding: ProjectBinding) -> str | None:
    """Read the durable recovery stage for a local binding without changing it."""
    if binding.recovery_confirmed_at is not None:
        return "enabled_verifying" if binding.enabled else None
    if binding.recovery_operation_id is not None:
        operation = _read_current(runtime.root, binding.project_id)
        if operation is not None and operation.operation_id == binding.recovery_operation_id:
            return (
                operation.phase
                if operation.phase in {"awaiting_confirmation", "precheck_failed"}
                else "awaiting_precheck"
            )
        return "awaiting_precheck"
    operation = _read_current(runtime.root, binding.project_id)
    if operation is not None and operation.old == binding and operation.phase == "prepared":
        return "awaiting_precheck"
    return None


def _read_inventory(runtime: MachineRuntime) -> tuple[int, list[ProjectInventoryEntry]]:
    path = runtime.paths["inventory"]
    if not stat.S_ISREG(path.lstat().st_mode):
        raise RecoveryOperationalError("Machine Project inventory must be a regular non-symlink file.")
    return read_inventory_record(runtime, path)


def _matching_entry(binding: ProjectBinding, entries: list[ProjectInventoryEntry]) -> ProjectInventoryEntry:
    matches = [
        entry for entry in entries if entry.project_id == binding.project_id or entry.shared_root == binding.shared_root
    ]
    if len(matches) != 1 or (matches[0].project_id, matches[0].shared_root) != (
        binding.project_id,
        binding.shared_root,
    ):
        raise RecoveryOperationalError("Project inventory conflicts with the selected binding.")
    return matches[0]


def _select(runtime: MachineRuntime, identifier: str | Path, bindings: list[ProjectBinding]) -> ProjectBinding:
    matches = [binding for binding in bindings if binding.project_id == str(identifier)]
    if not matches:
        root = canonical_shared_root(identifier)
        matches = [binding for binding in bindings if binding.shared_root == root]
    if len(matches) != 1:
        raise RecoveryOperationalError("Select one current Project binding by its Project ID or path.")
    binding = matches[0]
    if binding.runtime_instance_id != runtime.observe_instance_id() or binding.runtime_root != str(runtime.root):
        raise RecoveryOperationalError("The selected binding has a different or ambiguous MachineRuntime owner.")
    return binding


def _require_scope(identifier: str | Path, binding: ProjectBinding) -> None:
    if str(identifier) != binding.project_id and canonical_shared_root(identifier) != binding.shared_root:
        raise RecoveryOperationalError("The selected Project does not match the recorded recovery operation.")


def _project_config(
    binding: ProjectBinding, root_identity: tuple[int, int] | None = None
) -> tuple[RootConfig, tuple[int, int]]:
    cfg = load_root_config(binding.shared_root, binding.machine_name, require_initialized=True)
    if cfg.shared_root != binding.shared_root:
        raise RecoveryOperationalError("The shared Project path no longer identifies the original root.")
    metadata = cfg.shared_root.lstat()
    witness = metadata.st_dev, metadata.st_ino
    identity = _read_protocol_record(shared_paths(cfg.shared_root)["project"] / "identity.json")
    project = identity.get("project") if identity is not None else None
    if (
        not stat.S_ISDIR(metadata.st_mode)
        or (root_identity is not None and witness != root_identity)
        or not isinstance(project, dict)
        or project.get("project_id") != binding.project_id
        or project.get("shared_root") != str(binding.shared_root)
    ):
        raise RecoveryOperationalError("The shared Project identity changed.")
    return cfg, witness


def _machine_config_digest(cfg: RootConfig, project_id: str) -> str:
    machine_document = load_machine_record(cfg)
    machine = machine_document.get("machine") if machine_document is not None else None
    if (
        not isinstance(machine, dict)
        or machine.get("machine_name") != cfg.machine_name
        or machine.get("project_id") != project_id
        or machine.get("shared_root") != str(cfg.shared_root)
        or machine.get("agent_runtime") != MACHINE_AGENT_RUNTIME
    ):
        raise RecoveryOperationalError("The selected logical machine has missing or conflicting Project configuration.")
    return _digest(machine)


def _registration(cfg: RootConfig, binding: ProjectBinding) -> dict[str, Any]:
    document = load_machine_registration(cfg)
    record = document.get("registration") if document is not None else None
    if not isinstance(record, dict):
        raise RecoveryOperationalError("The shared Project registration is missing.")
    validate_registration(record, binding.project_id, cfg)
    if (
        record["runtime_instance_id"] != binding.runtime_instance_id
        or record["runtime_root"] != binding.runtime_root
        or record["state"] != "eligible"
    ):
        raise RecoveryOperationalError("The shared Project registration owner has changed or been superseded.")
    assert_name_unreserved(cfg)
    return record


def _retirement(binding: ProjectBinding) -> dict[str, Any] | None:
    if binding.registration_generation is None or binding.runtime_instance_id is None:
        raise RecoveryOperationalError("The binding has no exact registration generation or owner.")
    document = read_consumer_progress(
        binding.shared_root,
        runtime_id=binding.runtime_instance_id,
        project_id=binding.project_id,
        registration_generation=binding.registration_generation,
    )
    if document is None or document["project_activation_consumer"]["state"] != "retired":
        return None
    return document["project_activation_consumer"]


def _require_write_access(runtime: MachineRuntime, cfg: RootConfig) -> None:
    directory = machine_registration_path(cfg.shared_root, cfg.machine_name).parent
    if any(
        not os.access(path, os.W_OK | os.X_OK, effective_ids=True)
        for path in (runtime.root, directory, cfg.shared_root / "operations")
    ):
        raise RecoveryOperationalError(
            "The runtime administrator needs write access to local and shared registration state."
        )


def _new_operation(
    runtime: MachineRuntime,
    binding: ProjectBinding,
    entry: ProjectInventoryEntry,
    operation_id: str,
    registry_revision: int,
    inventory_revision: int,
) -> RecoveryOperation:
    if entry.enabled != binding.enabled:
        raise RecoveryOperationalError("Resolve the Project inventory's enablement before recovery.")
    machine_name = load_agent_config(runtime).name
    if binding.machine_name != machine_name:
        raise RecoveryOperationalError(
            name_mismatch_details(runtime.root, binding.shared_root, binding.machine_name, machine_name)["message"]
        )
    cfg, root_identity = _project_config(binding)
    record = _registration(cfg, binding)
    if record["generation"] != binding.registration_generation:
        raise RecoveryOperationalError("The shared Project registration generation changed.")
    retirement = _retirement(binding)
    if retirement is None:
        raise RecoveryOperationalError("This Project's current registration generation is not proven retired.")
    config_digest = _machine_config_digest(cfg, binding.project_id)
    _require_write_access(runtime, cfg)
    expected = _digest(
        [
            operation_id,
            binding.to_dict(),
            entry.to_dict(),
            root_identity,
            config_digest,
            retirement,
            registry_revision,
            inventory_revision,
        ]
    )
    return RecoveryOperation(
        operation_id,
        binding,
        entry,
        uuid.uuid4().hex,
        expected,
        retirement,
        root_identity,
        config_digest,
    )


def _verify_shared(runtime: MachineRuntime, operation: RecoveryOperation, cfg: RootConfig) -> dict[str, Any]:
    _project_config(operation.old, operation.root_identity)
    if _machine_config_digest(cfg, operation.old.project_id) != operation.machine_config_digest:
        raise RecoveryOperationalError("The frozen logical machine configuration changed.")
    if _retirement(operation.old) != operation.retirement:
        raise RecoveryOperationalError("The old registration retirement evidence changed.")
    _require_write_access(runtime, cfg)
    return _registration(cfg, operation.old)


def _verify_successor(operation: RecoveryOperation, record: dict[str, Any]) -> None:
    if (
        record["generation"] != operation.target_generation
        or record.get("recovery_operation_id") != operation.operation_id
        or record.get("recovery_previous_generation") != operation.old.registration_generation
    ):
        raise RecoveryOperationalError("The shared registration does not match this recovery's selected successor.")


def _save_inventory(
    runtime: MachineRuntime,
    revision: int,
    entries: list[ProjectInventoryEntry],
    current: ProjectInventoryEntry,
    updated: ProjectInventoryEntry,
) -> None:
    if (
        current != updated
        and save_inventory_locked(runtime, revision + 1, [updated if entry == current else entry for entry in entries])
        is None
    ):
        raise OSError("Could not verify durable Project recovery inventory publication.")
    DurableIO().sync_directory(runtime.root, "project_recovery_inventory")


def _quiescence_blockers(runtime: MachineRuntime, binding: ProjectBinding) -> list[str]:
    return runtime.binding_blockers(binding, read_only=True)


def _publish_successor(
    runtime: MachineRuntime, operation: RecoveryOperation, current: ProjectBinding, cfg: RootConfig
) -> None:
    record = _verify_shared(runtime, operation, cfg)
    if record["generation"] == operation.old.registration_generation and current == operation.old:
        successor = record.copy()
        now = utc_now()
        successor.update(
            generation=operation.target_generation,
            recovery_previous_generation=current.registration_generation,
            recovery_operation_id=operation.operation_id,
            state="eligible",
            client_version=__version__,
            created_at=now,
            updated_at=now,
            eligibility_expires_at=lease_expiry(load_lease_policy(cfg)),
        )
        with project_activation_transaction(cfg, "registration_reactivation"):
            save_machine_registration(cfg, {"registration": successor})
    else:
        _verify_successor(operation, record)
        DurableIO().sync_directory(
            machine_registration_path(cfg.shared_root, cfg.machine_name).parent, "project_recovery_registration"
        )
        recover_project_activation(cfg.shared_root)


def _install_successor(runtime, operation, current, revision, bindings, inventory_revision, entries, entry):
    if current == operation.old:
        if (
            runtime.registration.save_registry_locked(
                revision + 1,
                [operation.successor if item == current else item for item in bindings],
                recovery_operation_id=operation.operation_id,
            )
            is None
        ):
            raise OSError("Could not verify durable Project recovery binding publication.")
    _save_inventory(runtime, inventory_revision, entries, entry, operation.disabled_entry)
    advanced = replace(operation, phase="awaiting_precheck")
    _save_operation(runtime.root, advanced)
    return advanced


def _offline_precheck(runtime: MachineRuntime, operation: RecoveryOperation) -> None:
    if runtime.observe_instance_id() != operation.old.runtime_instance_id:
        raise RecoveryOperationalError("MachineRuntime ownership changed.")
    cfg, _ = _project_config(operation.old, operation.root_identity)
    _verify_successor(operation, _verify_shared(runtime, operation, cfg))
    _, bindings = runtime.load_registry_uncached()
    chosen = _select(runtime, operation.old.project_id, bindings)
    _, entries = _read_inventory(runtime)
    if chosen != operation.successor or _matching_entry(chosen, entries) != operation.disabled_entry:
        raise RecoveryOperationalError("The disabled successor or its frozen inventory configuration changed.")
    if _read_current(runtime.root, chosen.project_id) != operation:
        raise RecoveryOperationalError("The recovery operation changed during offline precheck.")


def _bounded_precheck(runtime: MachineRuntime, operation: RecoveryOperation) -> tuple[str | None, str | None]:
    results: Queue[Exception | None] = Queue(maxsize=1)

    def observe() -> None:
        try:
            _offline_precheck(runtime, operation)
        except _OBSERVATION_ERRORS as exc:
            results.put_nowait(exc)
        else:
            results.put_nowait(None)

    # A timed-out observer cannot write, hold a mutation lock, or publish a late result.
    Thread(target=observe, name="qexp-recovery-precheck", daemon=True).start()
    try:
        failure = results.get(timeout=PRECHECK_TIMEOUT_SECONDS)
    except Empty:
        return "recovery_precheck_timeout", f"Offline precheck exceeded {PRECHECK_TIMEOUT_SECONDS:g} seconds."
    if failure is not None:
        return "recovery_precheck_failed", str(failure)
    return None, None


def _require_no_other_transactions(runtime: MachineRuntime) -> None:
    runtime.assert_no_pending_project_registration()
    for key in ("replacement_transaction", "registration_transaction"):
        try:
            runtime.paths[key].lstat()
        except FileNotFoundError:
            continue
        raise RecoveryOperationalError(f"A pending {key.replace('_', ' ')} must be resolved before Project recovery.")


def _base_command(root: Path) -> list[str]:
    # The explicit root also overrides a different QEXP_MACHINE_RUNTIME_ROOT.
    return ["qexp", "--machine-runtime-root", str(root)]


def _recovery_command(root: Path, project_id: str, *options: str) -> str:
    return shlex.join([*_base_command(root), "admin", "recover", project_id, *options])


def _continue_command(root: Path, operation: RecoveryOperation) -> str:
    options = ["--operation-id", operation.operation_id]
    if operation.phase == "awaiting_confirmation":
        options.extend(["--confirm-generation", operation.target_generation])
    return _recovery_command(root, operation.old.project_id, *options)


def _result(
    runtime: MachineRuntime,
    operation: RecoveryOperation | None,
    status: str,
    *,
    reason: str | None = None,
    detail: str | None = None,
    blockers: list[str] | None = None,
    current: ProjectBinding | None = None,
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "action": "project_recovery",
        "status": status,
        "phase": status,
        "reason": reason,
        "detail": detail,
        "responsible_role": "runtime_administrator",
        "blockers": (blockers or [])[:20],
        "next_actions": [],
    }
    if operation is None:
        return value
    old = operation.old
    value.update(
        phase=operation.phase if status != "preview" else "preview",
        project_id=old.project_id,
        shared_root=str(old.shared_root),
        runtime_id=old.runtime_instance_id,
        runtime_root=str(runtime.root),
        machine_name=old.machine_name,
        old_generation=old.registration_generation,
        new_generation=operation.target_generation if status != "preview" and operation.phase != "prepared" else None,
        registration_generation=current.registration_generation if current is not None else None,
        original_enabled=old.enabled,
        enabled=current.enabled if current is not None else None,
        retirement_evidence=operation.retirement,
        operation_id=operation.operation_id,
        expected=operation.expected,
        confirmed_at=operation.confirmed_at,
    )
    if status == "preview":
        value["next_actions"] = [
            _recovery_command(
                runtime.root,
                old.project_id,
                "--operation-id",
                operation.operation_id,
                "--expected",
                operation.expected,
                "--authorize-rebind",
            )
        ]
    elif status in {"awaiting_precheck", "precheck_failed", "awaiting_confirmation", "outcome_unknown"}:
        if status == "outcome_unknown":
            value["enabled"] = None
        options = ["--operation-id", operation.operation_id]
        value["next_actions"] = [
            _recovery_command(runtime.root, old.project_id, *options)
            if status == "outcome_unknown"
            else _continue_command(runtime.root, operation)
        ]
    elif status == "blocked":
        value["next_actions"] = [_recovery_command(runtime.root, old.project_id)]
    elif status in {"enabled_awaiting_agent", "enabled_verifying"}:
        agent_status = shlex.join([*_base_command(runtime.root), "agent", "status"])
        agent_start = shlex.join([*_base_command(runtime.root), "agent", "start"])
        value.update(agent_status_command=agent_status, agent_start_command=agent_start)
        value["next_actions"] = [agent_status, agent_start] if status == "enabled_awaiting_agent" else [agent_status]
    return value


def _enabled_result(
    runtime: MachineRuntime, operation: RecoveryOperation, current: ProjectBinding | None
) -> dict[str, Any]:
    from .helpers import _active_machine_identity

    if current is None or not current.enabled or not _is_confirmed_binding(operation, current):
        return _result(runtime, operation, "enabled_committed", current=current)
    try:
        is_running = _active_machine_identity(runtime) is not None
    except _OBSERVATION_ERRORS:
        is_running = False
    status = "enabled_verifying" if is_running else "enabled_awaiting_agent"
    return _result(runtime, operation, status, current=current)


def _replay_enabled(
    runtime: MachineRuntime,
    operation: RecoveryOperation,
    current: ProjectBinding,
    inventory_revision: int,
    entries: list[ProjectInventoryEntry],
    entry: ProjectInventoryEntry,
) -> dict[str, Any]:
    latest = _read_current(runtime.root, operation.old.project_id)
    if latest is None or latest.operation_id != operation.operation_id or latest.phase == "confirmed":
        receipt = _read_operation(runtime.root, _receipt_path(runtime.root, operation.operation_id))
        if (
            receipt is None
            or receipt.phase != "confirmed"
            or receipt.operation_id != operation.operation_id
            or receipt.old != operation.old
        ):
            raise RecoveryOperationalError("The recovery operation changed during confirmation replay.")
        return _enabled_result(runtime, receipt, current)
    # Registry truth is authoritative even if the CLI was interrupted before inventory mirroring.
    if replace(entry, enabled=False, _canonical_paths=True) != operation.disabled_entry:
        raise RecoveryOperationalError("Project inventory changed during recovery confirmation.")
    _save_inventory(
        runtime, inventory_revision, entries, entry, replace(entry, enabled=current.enabled, _canonical_paths=True)
    )
    return _enabled_result(runtime, _record_confirmation(runtime.root, operation, current), current)


def _finish_precheck(
    runtime: MachineRuntime,
    operation: RecoveryOperation,
    current: ProjectBinding,
) -> dict[str, Any]:
    reason, detail = _bounded_precheck(runtime, operation)
    with runtime.inventory_guard(), runtime.registry_guard():
        latest = _read_current(runtime.root, operation.old.project_id)
        if latest is None or latest.operation_id != operation.operation_id:
            raise RecoveryOperationalError("The recovery operation changed during offline precheck.")
        _, bindings = runtime.load_registry_uncached()
        current = _select(runtime, operation.old.project_id, bindings)
        if _is_confirmed_binding(latest, current):
            return _enabled_result(runtime, latest, current)
        _, entries = _read_inventory(runtime)
        if current != operation.successor or _matching_entry(current, entries) != operation.disabled_entry:
            raise RecoveryOperationalError("The disabled successor or its configuration changed during precheck.")
        if latest.phase == "awaiting_confirmation":
            return _result(runtime, latest, latest.phase, current=current)
        operation = replace(latest, phase="awaiting_confirmation" if reason is None else "precheck_failed")
        _save_operation(runtime.root, operation)
    return _result(runtime, operation, operation.phase, reason=reason, detail=detail, current=current)


def _confirm(
    runtime: MachineRuntime,
    operation: RecoveryOperation,
    current: ProjectBinding,
    revision: int,
    bindings: list[ProjectBinding],
    inventory_revision: int,
    entries: list[ProjectInventoryEntry],
    entry: ProjectInventoryEntry,
) -> dict[str, Any]:
    if operation.phase != "awaiting_confirmation":
        raise RecoveryOperationalError("The disabled successor must pass its offline precheck before enablement.")
    if current != operation.successor or entry != operation.disabled_entry:
        raise RecoveryOperationalError("The disabled successor or its frozen configuration changed.")
    updated = replace(current, enabled=True, recovery_confirmed_at=utc_now(), _canonical_paths=True)
    if (
        runtime.registration.save_registry_locked(
            revision + 1,
            [updated if item == current else item for item in bindings],
            recovery_operation_id=operation.operation_id,
        )
        is None
    ):
        raise OSError("Could not verify durable Project recovery enablement.")
    return _replay_enabled(runtime, operation, updated, inventory_revision, entries, entry)


@contextmanager
def _local_recovery_commit(runtime, project_id):
    # A Project writer can already hold these local locks while waiting on
    # shared registration. Never wait for it in the inverse order.
    deadline = time.monotonic() + 1
    while True:
        with ExitStack() as locks:
            held = all(
                locks.enter_context(guard(blocking=False))
                for guard in (
                    runtime.agent_lifecycle_guard,
                    runtime.inventory_guard,
                    runtime.migration_guard,
                    runtime.registry_guard,
                )
            )
            if held:
                _require_no_other_transactions(runtime)
                revision, bindings = runtime.load_registry_uncached()
                binding = _select(runtime, project_id, bindings)
                inventory_revision, entries = _read_inventory(runtime)
                entry = _matching_entry(binding, entries)
                matched, conflict = exact_binding_for_entry(entry, bindings)
                if conflict or matched != binding:
                    raise RecoveryOperationalError("Project registry and inventory conflict.")
                yield binding, revision, bindings, inventory_revision, entries, entry
                return
        if time.monotonic() >= deadline:
            raise RecoveryOperationalError("Machine binding management is busy. Retry this operation.")
        time.sleep(0.01)


def _verify_confirmation(runtime, operation, cfg):
    record = _verify_shared(runtime, operation, cfg)
    _verify_successor(operation, record)
    if runtime._registration_state(record) == "expired":
        record = {**record, "eligibility_expires_at": lease_expiry(load_lease_policy(cfg)), "updated_at": utc_now()}
        with project_activation_transaction(cfg, "registration_reactivation"):
            save_machine_registration(cfg, {"registration": record})


def _recover_project(
    runtime: MachineRuntime,
    identifier: str | Path,
    *,
    operation_id: str | None = None,
    expected: str | None = None,
    authorize_rebind: bool = False,
    confirm_generation: str | None = None,
) -> dict[str, Any]:
    if operation_id is not None and (not isinstance(operation_id, str) or not _OPERATION_ID.fullmatch(operation_id)):
        raise RecoveryUsageError("Provide the operation ID shown by Project recovery.")
    if authorize_rebind and (
        operation_id is None or not isinstance(expected, str) or not _EXPECTED.fullmatch(expected)
    ):
        raise RecoveryUsageError("Rebinding requires --operation-id, --expected and --authorize-rebind.")
    if expected is not None and not authorize_rebind:
        raise RecoveryUsageError("--expected requires --authorize-rebind.")
    if confirm_generation is not None and (operation_id is None or authorize_rebind):
        raise RecoveryUsageError("Confirmation requires --operation-id and --confirm-generation.")
    operation = None
    current = None
    try:
        runtime.require_initialized()
        if operation_id is not None:
            receipt = _read_operation(runtime.root, _receipt_path(runtime.root, operation_id))
            if receipt is not None:
                _require_scope(identifier, receipt.old)
                if receipt.phase != "confirmed" or receipt.operation_id != operation_id:
                    raise RecoveryOperationalError("The recovery confirmation receipt has conflicting identity.")
                _validate_request(receipt, expected, confirm_generation)
                _, bindings = runtime.load_registry_uncached()
                current = next((binding for binding in bindings if binding.project_id == receipt.old.project_id), None)
                return _enabled_result(runtime, receipt, current)

        _, bindings = runtime.load_registry_uncached()
        current = _select(runtime, identifier, bindings)
        if operation_id is None:
            operation = _read_current(runtime.root, current.project_id)
            if operation is not None and operation.phase != "confirmed":
                if _is_confirmed_binding(operation, current):
                    return _enabled_result(runtime, operation, current)
                phase = "awaiting_precheck" if operation.phase == "prepared" else operation.phase
                return _result(runtime, operation, phase, current=current)
            if operation is not None and _is_confirmed_binding(operation, current) and _retirement(current) is None:
                return _enabled_result(runtime, operation, current)
            revision, bindings = runtime.load_registry_uncached()
            if current != _select(runtime, identifier, bindings):
                raise RecoveryOperationalError("The selected Project binding changed. Preview again.")
            inventory_revision, entries = _read_inventory(runtime)
            entry = _matching_entry(current, entries)
            operation = _new_operation(runtime, current, entry, uuid.uuid4().hex, revision, inventory_revision)
            blockers = _quiescence_blockers(runtime, current)
            if blockers:
                return _result(
                    runtime, operation, "blocked", reason="active_local_work", blockers=blockers, current=current
                )
            return _result(runtime, operation, "preview", current=current)

        project_id = current.project_id
        operation = _read_current(runtime.root, project_id)
        if operation is not None and operation.operation_id == operation_id:
            _validate_request(operation, expected, confirm_generation)
            if _is_confirmed_binding(operation, current):
                with _local_recovery_commit(runtime, project_id) as state:
                    current, _, _, inventory_revision, entries, entry = state
                    if _is_confirmed_binding(operation, current):
                        return _replay_enabled(runtime, operation, current, inventory_revision, entries, entry)
            if confirm_generation is None and operation.phase in {"awaiting_precheck", "precheck_failed"}:
                return _finish_precheck(runtime, operation, current)
            if confirm_generation is None and operation.phase == "awaiting_confirmation":
                return _result(runtime, operation, operation.phase, current=current)

        cfg, _ = _project_config(current)
        with runtime._registration_guard(cfg), runtime.binding_commit_guard(current, blocking=False) as acquired:
            if not acquired:
                raise RecoveryOperationalError("The Project binding is busy. Retry this operation.")
            operation = _read_current(runtime.root, project_id)
            if operation is not None and operation.operation_id != operation_id:
                if operation.phase != "confirmed":
                    return _result(
                        runtime,
                        operation,
                        "blocked",
                        reason="recovery_operation_conflict",
                        detail=str(RecoveryMutationBlocked(runtime.root, operation)),
                    )
                operation = None
            with _local_recovery_commit(runtime, project_id) as state:
                current, revision, _, inventory_revision, _, entry = state
                if operation is not None:
                    _validate_request(operation, expected, confirm_generation)
                    if operation.phase == "confirmed":
                        return _enabled_result(runtime, operation, current)
                    if _is_confirmed_binding(operation, current):
                        return _replay_enabled(runtime, operation, current, *state[3:])
            if operation is None:
                if not authorize_rebind:
                    raise RecoveryOperationalError("The operation has no rebind authorization.")
                candidate = _new_operation(runtime, current, entry, operation_id, revision, inventory_revision)
                _validate_request(candidate, expected, None)
                with _local_recovery_commit(runtime, project_id) as fresh:
                    if (fresh[0], fresh[1], fresh[3], fresh[5]) != (current, revision, inventory_revision, entry):
                        raise RecoveryOperationalError("The preview identity or configuration changed.")
                    blockers = _quiescence_blockers(runtime, current)
                    if blockers:
                        return _result(
                            runtime,
                            candidate,
                            "blocked",
                            reason="active_local_work",
                            blockers=blockers,
                            current=current,
                        )
                    operation = candidate
                    # Older local writers must reject the roster before a protected operation exists.
                    from .helpers import _active_machine_identity

                    with exclusive(runtime.paths["scheduler_lock"], blocking=False) as stopped:
                        if not stopped:
                            identity = _active_machine_identity(runtime)
                            status = (
                                read_json(runtime.paths["agent"] / "status.json")["machine_agent"] if identity else {}
                            )
                            if (
                                identity is None
                                or (status.get("pid"), status.get("instance_id"), status.get("pid_start_time_ticks"))
                                != identity
                                or status.get("supports_project_recovery") is not True
                            ):
                                raise RecoveryOperationalError(
                                    "Verify or restart the agent with the recovery-capable package before rebind."
                                )
                        if (
                            runtime.registration.save_registry_locked(
                                revision, fresh[2], require_recovery_protocol=True
                            )
                            is None
                        ):
                            raise OSError("Recovery registry protocol publication could not be verified.")
                    _save_operation(runtime.root, operation)
            if current not in (operation.old, operation.successor) or entry not in (
                operation.entry,
                operation.disabled_entry,
            ):
                raise RecoveryOperationalError("The selected binding or its frozen configuration changed.")
            if confirm_generation is not None:
                if (
                    operation.phase != "awaiting_confirmation"
                    or current != operation.successor
                    or entry != operation.disabled_entry
                ):
                    raise RecoveryOperationalError(
                        "The disabled successor must pass its offline precheck before enablement."
                    )
                _verify_confirmation(runtime, operation, cfg)
                with _local_recovery_commit(runtime, project_id) as state:
                    return _confirm(runtime, operation, *state)
            if operation.phase == "prepared":
                DurableIO().sync_directory(_directory(runtime.root), "project_recovery_prepared")
                DurableIO().sync_directory(runtime.root, "project_recovery_prepared_parent")
                blockers = _quiescence_blockers(runtime, current)
                if blockers:
                    return _result(
                        runtime, operation, "blocked", reason="active_local_work", blockers=blockers, current=current
                    )
                _publish_successor(runtime, operation, current, cfg)
                with _local_recovery_commit(runtime, project_id) as state:
                    if state[0] not in (operation.old, operation.successor) or state[5] not in (
                        operation.entry,
                        operation.disabled_entry,
                    ):
                        raise RecoveryOperationalError("The Project binding changed while publishing its successor.")
                    operation = _install_successor(runtime, operation, *state)
                    current = operation.successor
        if operation.phase in {"awaiting_precheck", "precheck_failed"}:
            return _finish_precheck(runtime, operation, current)
        return _result(runtime, operation, operation.phase, current=current)
    except OSError as exc:
        status = "outcome_unknown" if operation is not None and operation_id is not None else "blocked"
        return _result(runtime, operation, status, reason="recovery_io_failed", detail=str(exc), current=current)
    except (RecoveryOperationalError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        return _result(
            runtime, operation, "blocked", reason="recovery_preconditions_changed", detail=str(exc), current=current
        )


def _validate_request(
    operation: RecoveryOperation,
    expected: str | None,
    confirm_generation: str | None,
) -> None:
    if expected is not None and not hmac.compare_digest(expected, operation.expected):
        raise RecoveryOperationalError("The preview identity or configuration changed. Run a fresh preview.")
    if confirm_generation is not None and confirm_generation != operation.target_generation:
        raise RecoveryOperationalError("The expected generation does not match this recovery's successor.")


def _publish_recovery_status(runtime: MachineRuntime, result: dict[str, Any]) -> None:
    reasons = {
        "awaiting_precheck": "recovery_waiting_precheck",
        "precheck_failed": "recovery_precheck_failed",
        "awaiting_confirmation": "recovery_waiting_enable",
        "enabled_awaiting_agent": "recovery_waiting_agent",
        "enabled_verifying": "recovery_verifying",
    }
    reason = reasons.get(result["status"])
    generation = result.get("new_generation")
    if reason is None or not generation or generation != result.get("registration_generation"):
        return
    deadline = time.monotonic() + _PUBLICATION_TIMEOUT_SECONDS
    identity = RegistrationIdentity(result["project_id"], generation, result["runtime_id"], str(runtime.root))

    def require_current() -> None:
        if time.monotonic() >= deadline:
            raise RecoveryOperationalError("Project recovery readiness publication expired.")
        _, bindings = runtime.load_registry_uncached()
        binding = _select(runtime, identity.project_id, bindings)
        if binding.recovery_operation_id != result["operation_id"] or binding.registration_generation != generation:
            raise RecoveryOperationalError("Project recovery readiness binding changed.")
        stage = recovery_stage(runtime, binding)
        expected_stage = "enabled_verifying" if result["status"] == "enabled_awaiting_agent" else result["status"]
        if stage != expected_stage or time.monotonic() >= deadline:
            raise RecoveryOperationalError("Project recovery readiness phase changed or publication expired.")

    def publish() -> None:
        try:
            cfg = load_root_config(result["shared_root"], result["machine_name"])
            if str(cfg.shared_root) != result["shared_root"]:
                return
            publish_project_readiness(
                cfg,
                identity,
                status="recovering",
                reason=reason,
                before_write=require_current,
                confirmed_at=utc_now(),
                deliver_event=deliver_project_readiness_event,
            )
        except _OBSERVATION_ERRORS:
            # The committed recovery phase remains authoritative if its projection is unavailable.
            return

    publisher = Thread(target=publish, daemon=True, name="qexp-recovery-readiness")
    publisher.start()
    publisher.join(timeout=_PUBLICATION_TIMEOUT_SECONDS)


def recover_project(
    runtime: MachineRuntime | str | Path | None,
    identifier: str | Path,
    *,
    operation_id: str | None = None,
    expected: str | None = None,
    authorize_rebind: bool = False,
    confirm_generation: str | None = None,
) -> dict[str, Any]:
    """Preview, execute, resume, or confirm one exact retired binding recovery."""
    from .context import MachineRuntime

    machine_runtime = runtime if isinstance(runtime, MachineRuntime) else MachineRuntime(runtime)
    result = _recover_project(
        machine_runtime,
        identifier,
        operation_id=operation_id,
        expected=expected,
        authorize_rebind=authorize_rebind,
        confirm_generation=confirm_generation,
    )
    if operation_id is not None:
        _publish_recovery_status(machine_runtime, result)
    return result
