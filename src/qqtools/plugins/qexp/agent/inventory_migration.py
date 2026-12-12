"""Bounded L1 v1-to-v2 migration for machine-local Project inventory.

QQTOOLS-COMPAT-0035: Temporary migration and read-only eligibility inspection
for historical v1 ``inventory.json`` records (1.4.0-1.4.3). Production
``decode_inventory`` remains strict v2-only. Delete this module when
QQTOOLS-COMPAT-0035 is purged in 1.5.0.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import stat
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ..infrastructure.filesystem import fsync_directory, read_regular_bytes_limited
from ..runtime.store import AtomicReplaceError, atomic_replace
from .bindings import ProjectBinding, decode_registry
from .config import load_agent_config
from .inventory import (
    INVENTORY_VERSION,
    BindingIndex,
    DuplicateInventoryEntry,
    ProjectInventoryEntry,
    _encode,
    decode_inventory,
)

LEGACY_INVENTORY_VERSION = 1
LEGACY_REGISTRATION_INTENT = "project-registration-replacement.json"
BACKUP_DIR_NAME = "inventory-v1-backups"
INVENTORY_ROSTER_LIMIT = 16 * 1024 * 1024

_LEGACY_NAME_SOURCES = frozenset({"default", "explicit", "unresolved"})
_V1_ENTRY_KEYS = frozenset({"project_id", "shared_root", "enabled", "name_source", "name_override"})
_V1_REQUIRED_ENTRY_KEYS = frozenset({"project_id", "shared_root", "enabled"})
_INVENTORY_ENVELOPE_KEYS = frozenset({"version", "revision", "entries"})
_REG_OPEN_FLAGS = (
    os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
)


class UnsafeInventoryFileError(RuntimeError):
    """Raised when an inventory or registry path is a symlink or non-regular file."""


class OversizedInventoryError(RuntimeError):
    """Raised when an inventory or registry file exceeds the bounded roster limit."""


@dataclass(frozen=True, slots=True)
class InventoryMigrationPlan:
    """Pure read-only inspection and conversion plan for ``inventory.json``."""

    status: str
    migration_needed: bool
    eligible: bool
    repairable_enablement_mismatch: bool
    version: int | None
    source_revision: int | None
    target_revision: int | None
    source_sha256: str | None
    backup_path: Path | None
    runtime_id: str | None
    agent_name: str | None
    blocker_code: str | None
    blocker_message: str | None
    blockers: tuple[dict[str, Any], ...]
    enablement_mismatches: tuple[dict[str, Any], ...]
    source_entries: tuple[ProjectInventoryEntry, ...]
    expected_entries: tuple[ProjectInventoryEntry, ...]
    candidate_document: dict[str, Any] | None
    raw_bytes: bytes | None = None
    source_stat: os.stat_result | None = None


@dataclass(frozen=True, slots=True)
class InventoryMigrationOutcome:
    """Result of executing guarded v1-to-v2 inventory migration."""

    status: str
    previous_revision: int | None = None
    inventory_revision: int | None = None
    backup_path: Path | None = None
    entry_count: int = 0
    blocker_code: str | None = None
    error: str | None = None
    outcome_detail: str | None = None
    plan: InventoryMigrationPlan | None = None


def _as_runtime(runtime: Any):
    if hasattr(runtime, "paths") and hasattr(runtime, "load_registry_uncached"):
        return runtime
    from .context import MachineRuntime

    return MachineRuntime(runtime)


def _is_path_present(path: Path) -> bool:
    """Only ENOENT proves absence; treat symlinks and inaccessible entries as present."""
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return True


def _read_regular_bytes_with_stat(
    path: Path,
    *,
    max_bytes: int = INVENTORY_ROSTER_LIMIT,
    record_type: str = "machine inventory",
) -> tuple[bytes, os.stat_result]:
    """Read bounded bytes from a regular non-symlink file with O_NOFOLLOW."""
    lstat_info = path.lstat()
    if not stat.S_ISREG(lstat_info.st_mode):
        raise UnsafeInventoryFileError(f"{record_type} is not a regular non-symlink file: {path}")
    if lstat_info.st_size < 0 or lstat_info.st_size > max_bytes:
        raise OversizedInventoryError(f"{record_type} exceeds {max_bytes} bytes: {path}")

    fd = os.open(path, _REG_OPEN_FLAGS)
    try:
        fstat_info = os.fstat(fd)
        if not stat.S_ISREG(fstat_info.st_mode):
            raise UnsafeInventoryFileError(f"{record_type} is not a regular non-symlink file: {path}")
        if fstat_info.st_size < 0 or fstat_info.st_size > max_bytes:
            raise OversizedInventoryError(f"{record_type} exceeds {max_bytes} bytes: {path}")
        buf = bytearray()
        while len(buf) <= max_bytes:
            chunk = os.read(fd, min(8192, max_bytes + 1 - len(buf)))
            if not chunk:
                break
            buf.extend(chunk)
        if len(buf) > max_bytes:
            raise OversizedInventoryError(f"{record_type} exceeds {max_bytes} bytes: {path}")
        if len(buf) != fstat_info.st_size:
            raise RuntimeError(f"{record_type} changed while reading: {path}")
        return bytes(buf), fstat_info
    finally:
        os.close(fd)


def _backup_path_for(runtime_root: Path, source_sha256: str) -> Path:
    return runtime_root / BACKUP_DIR_NAME / f"inventory-v1-{source_sha256}.json"


def _blocked_plan(
    *,
    status: str = "blocked",
    version: int | None = None,
    source_revision: int | None = None,
    source_sha256: str | None = None,
    backup_path: Path | None = None,
    runtime_id: str | None = None,
    agent_name: str | None = None,
    blocker_code: str,
    blocker_message: str,
    blockers: tuple[dict[str, Any], ...] = (),
    enablement_mismatches: tuple[dict[str, Any], ...] = (),
    raw_bytes: bytes | None = None,
    source_stat: os.stat_result | None = None,
) -> InventoryMigrationPlan:
    all_blockers = blockers if blockers else ({"code": blocker_code, "message": blocker_message},)
    return InventoryMigrationPlan(
        status=status,
        migration_needed=version == LEGACY_INVENTORY_VERSION,
        eligible=False,
        repairable_enablement_mismatch=False,
        version=version,
        source_revision=source_revision,
        target_revision=None,
        source_sha256=source_sha256,
        backup_path=backup_path,
        runtime_id=runtime_id,
        agent_name=agent_name,
        blocker_code=blocker_code,
        blocker_message=blocker_message,
        blockers=all_blockers,
        enablement_mismatches=enablement_mismatches,
        source_entries=(),
        expected_entries=(),
        candidate_document=None,
        raw_bytes=raw_bytes,
        source_stat=source_stat,
    )


def _check_project_recovery_state(runtime_root: Path) -> dict[str, Any] | None:
    """Return a blocker if active or unrecognized v3 project-recovery state exists."""
    recovery_dir = runtime_root / "project-recovery"
    try:
        info = recovery_dir.lstat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        return {
            "code": "active_recovery_operation",
            "message": f"Cannot verify project-recovery state at {recovery_dir}: {exc}",
        }
    if not stat.S_ISDIR(info.st_mode):
        return {
            "code": "active_recovery_operation",
            "message": f"MachineRuntime holds an invalid project-recovery entry at {recovery_dir}.",
        }
    from .project_recovery import RecoveryOperation, RecoveryOperationalError

    try:
        with os.scandir(recovery_dir) as entries:
            for entry in entries:
                if entry.name.startswith("."):
                    return {
                        "code": "active_recovery_operation",
                        "message": f"MachineRuntime holds an unfinished project-recovery file ({entry.path}).",
                    }
                if not entry.is_file(follow_symlinks=False):
                    return {
                        "code": "active_recovery_operation",
                        "message": f"MachineRuntime holds an unsafe project-recovery entry ({entry.path}).",
                    }
                if not (
                    (entry.name.startswith("current-") or entry.name.startswith("receipt-"))
                    and entry.name.endswith(".json")
                ):
                    return {
                        "code": "active_recovery_operation",
                        "message": f"MachineRuntime holds an unrecognized project-recovery record ({entry.path}).",
                    }
                raw = read_regular_bytes_limited(
                    Path(entry.path),
                    max_bytes=INVENTORY_ROSTER_LIMIT,
                    record_type="project recovery record",
                )
                doc = json.loads(raw.decode("utf-8"))
                if not isinstance(doc, dict):
                    raise ValueError("recovery record must be a JSON object.")
                operation = RecoveryOperation.from_dict(doc, runtime_root)
                if operation.phase != "confirmed":
                    return {
                        "code": "active_recovery_operation",
                        "message": (
                            f"Project {operation.old.project_id!r} has active recovery operation "
                            f"{operation.operation_id} ({operation.phase})."
                        ),
                        "project_id": operation.old.project_id,
                        "operation_id": operation.operation_id,
                    }
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, RecoveryOperationalError) as exc:
        return {
            "code": "active_recovery_operation",
            "message": f"MachineRuntime holds active or unreadable project-recovery state: {exc}",
        }
    return None


def _read_registry_local(
    runtime: Any,
) -> tuple[int | None, tuple[ProjectBinding, ...], dict[str, Any] | None]:
    """Read and validate registry.json locally without probing shared project roots."""
    registry_path = runtime.paths["registry"]
    try:
        reg_bytes, _ = _read_regular_bytes_with_stat(
            registry_path,
            max_bytes=INVENTORY_ROSTER_LIMIT,
            record_type="machine registry",
        )
    except FileNotFoundError:
        return (
            None,
            (),
            {
                "code": "registry_missing",
                "message": f"Machine registry is missing at {registry_path}.",
            },
        )
    except (OSError, RuntimeError, ValueError) as exc:
        return (
            None,
            (),
            {
                "code": "registry_unavailable",
                "message": f"Machine registry cannot be read safely: {exc}",
            },
        )
    try:
        reg_doc = json.loads(reg_bytes.decode("utf-8"))
        if type(reg_doc) is not dict:
            raise ValueError("machine registry must be a JSON object.")
        registry_revision, bindings = decode_registry(reg_doc)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RuntimeError, TypeError) as exc:
        return (
            None,
            (),
            {
                "code": "registry_malformed",
                "message": f"Machine registry is invalid: {exc}",
            },
        )
    if len({b.project_id for b in bindings}) != len(bindings) or len({b.shared_root for b in bindings}) != len(
        bindings
    ):
        return (
            None,
            (),
            {
                "code": "duplicate_registry_identity",
                "message": "Machine registry contains duplicate project ID or shared root.",
            },
        )
    for binding in bindings:
        if binding.recovery_operation_id is not None:
            return (
                None,
                (),
                {
                    "code": "active_recovery_operation",
                    "message": (
                        f"Project {binding.project_id!r} has v3 recovery binding state "
                        f"(operation {binding.recovery_operation_id})."
                    ),
                    "project_id": binding.project_id,
                    "operation_id": binding.recovery_operation_id,
                },
            )
    return registry_revision, bindings, None


def _validate_v1_entry(
    raw_entry: Any,
    agent_name: str,
) -> tuple[ProjectInventoryEntry | None, dict[str, Any] | None]:
    """Validate one v1 inventory entry and prove strict machine-name equivalence."""
    if not isinstance(raw_entry, dict):
        return None, {
            "code": "malformed_v1_record",
            "message": "Inventory v1 entry must be a JSON object.",
        }
    unknown = sorted(set(raw_entry) - _V1_ENTRY_KEYS)
    if unknown:
        return None, {
            "code": "malformed_v1_record",
            "message": f"Inventory v1 entry contains unknown key(s): {', '.join(unknown)}.",
            "project_id": raw_entry.get("project_id") if isinstance(raw_entry.get("project_id"), str) else None,
        }
    missing = sorted(_V1_REQUIRED_ENTRY_KEYS - set(raw_entry))
    if missing:
        return None, {
            "code": "malformed_v1_record",
            "message": f"Inventory v1 entry is missing required key(s): {', '.join(missing)}.",
            "project_id": raw_entry.get("project_id") if isinstance(raw_entry.get("project_id"), str) else None,
        }
    project_id = raw_entry["project_id"]
    shared_root = raw_entry["shared_root"]
    enabled = raw_entry["enabled"]
    if type(enabled) is not bool:
        return None, {
            "code": "malformed_v1_record",
            "message": f"Inventory v1 entry for {project_id!r} has non-boolean enabled value.",
            "project_id": project_id if isinstance(project_id, str) else None,
        }
    if not isinstance(shared_root, str) or not shared_root:
        return None, {
            "code": "malformed_v1_record",
            "message": "Inventory v1 entry has invalid shared_root.",
            "project_id": project_id if isinstance(project_id, str) else None,
        }
    try:
        projected = ProjectInventoryEntry(
            project_id=project_id,
            shared_root=Path(shared_root),
            enabled=enabled,
            _canonical_paths=True,
        )
    except (TypeError, ValueError) as exc:
        return None, {
            "code": "malformed_v1_record",
            "message": f"Inventory v1 entry has invalid identity or canonical path: {exc}",
            "project_id": project_id if isinstance(project_id, str) else None,
        }

    name_source = raw_entry.get("name_source", "default")
    name_override = raw_entry.get("name_override", None)
    if not isinstance(name_source, str) or name_source not in _LEGACY_NAME_SOURCES:
        return None, {
            "code": "malformed_v1_record",
            "message": f"Project {projected.project_id!r} has invalid legacy name_source {name_source!r}.",
            "project_id": projected.project_id,
            "shared_root": str(projected.shared_root),
        }
    if name_override is not None and (not isinstance(name_override, str) or not name_override):
        return None, {
            "code": "malformed_v1_record",
            "message": f"Project {projected.project_id!r} has malformed legacy name_override.",
            "project_id": projected.project_id,
            "shared_root": str(projected.shared_root),
        }

    if name_source == "unresolved":
        return None, {
            "code": "unresolved_name",
            "message": (
                f"Project {projected.project_id!r} has unresolved legacy naming (`name_source = 'unresolved'`)."
            ),
            "project_id": projected.project_id,
            "shared_root": str(projected.shared_root),
            "machine_name": agent_name,
        }
    if name_source == "default":
        if name_override is not None:
            return None, {
                "code": "invalid_name_combination",
                "message": (
                    f"Project {projected.project_id!r} has invalid v1 naming combination "
                    f"('default', {name_override!r})."
                ),
                "project_id": projected.project_id,
                "shared_root": str(projected.shared_root),
                "registered_name": name_override,
                "machine_name": agent_name,
            }
        return projected, None

    # name_source == "explicit"
    if name_override is None:
        return None, {
            "code": "invalid_name_combination",
            "message": f"Project {projected.project_id!r} has invalid v1 naming combination ('explicit', None).",
            "project_id": projected.project_id,
            "shared_root": str(projected.shared_root),
            "machine_name": agent_name,
        }
    if name_override != agent_name:
        return None, {
            "code": "name_conflict",
            "message": (
                f"Project {projected.project_id!r} was enrolled as {name_override!r}, "
                f"but this MachineRuntime is named {agent_name!r}."
            ),
            "project_id": projected.project_id,
            "shared_root": str(projected.shared_root),
            "registered_name": name_override,
            "machine_name": agent_name,
        }
    return projected, None


def _check_local_registry_consistency(
    entries: list[ProjectInventoryEntry],
    bindings: tuple[ProjectBinding, ...],
    *,
    runtime_id: str,
    runtime_root: Path,
    agent_name: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Check v1 entries against local registry bindings without shared Project I/O."""
    blockers: list[dict[str, Any]] = []
    enablement_mismatches: list[dict[str, Any]] = []
    binding_index = BindingIndex(bindings)
    entry_by_id = {entry.project_id: entry for entry in entries}
    entry_by_root = {entry.shared_root: entry for entry in entries}
    runtime_root_str = str(runtime_root)

    for entry in entries:
        _binding, conflict = binding_index.match(entry)
        if conflict:
            blockers.append(
                {
                    "code": "inventory_identity_path_conflict",
                    "message": f"Project {entry.project_id!r} conflicts with local registry identity or path.",
                    "project_id": entry.project_id,
                    "shared_root": str(entry.shared_root),
                }
            )

    for binding in bindings:
        matched_entry = entry_by_id.get(binding.project_id)
        if matched_entry is None or matched_entry.shared_root != binding.shared_root:
            conflict = matched_entry is not None or binding.shared_root in entry_by_root
            blockers.append(
                {
                    "code": "inventory_identity_path_conflict" if conflict else "inventory_entry_missing",
                    "message": (
                        f"Registry binding for {binding.project_id!r} conflicts with inventory."
                        if conflict
                        else f"Registry binding for {binding.project_id!r} is missing from inventory."
                    ),
                    "project_id": binding.project_id,
                    "shared_root": str(binding.shared_root),
                }
            )
            continue
        if (
            binding.runtime_instance_id != runtime_id
            or binding.runtime_root not in {None, runtime_root_str}
            or not isinstance(binding.registration_generation, str)
            or not binding.registration_generation
        ):
            blockers.append(
                {
                    "code": "binding_identity_changed",
                    "message": f"Binding for {binding.project_id!r} belongs to another runtime identity or generation.",
                    "project_id": binding.project_id,
                    "shared_root": str(binding.shared_root),
                }
            )
            continue
        if binding.machine_name != agent_name:
            blockers.append(
                {
                    "code": "binding_name_mismatch",
                    "message": (
                        f"Project {binding.project_id!r} is registered as {binding.machine_name!r}, "
                        f"but this MachineRuntime is named {agent_name!r}."
                    ),
                    "project_id": binding.project_id,
                    "shared_root": str(binding.shared_root),
                    "registered_name": binding.machine_name,
                    "machine_name": agent_name,
                }
            )
            continue
        if matched_entry.enabled != binding.enabled:
            enablement_mismatches.append(
                {
                    "project_id": binding.project_id,
                    "shared_root": str(binding.shared_root),
                    "inventory_enabled": matched_entry.enabled,
                    "effective_enabled": binding.enabled,
                }
            )
    return blockers, enablement_mismatches


def _build_verified_candidate(
    target_revision: int,
    entries: list[ProjectInventoryEntry],
) -> tuple[dict[str, Any], tuple[ProjectInventoryEntry, ...]]:
    """Build v2 JSON candidate and validate it through production decode_inventory."""
    candidate = _encode(target_revision, entries)
    decoded_revision, decoded_entries = decode_inventory(candidate)
    expected_sorted = tuple(sorted(entries, key=lambda item: item.project_id))
    if decoded_revision != target_revision or tuple(decoded_entries) != expected_sorted:
        raise RuntimeError("Converted v2 inventory failed production candidate verification.")
    return candidate, expected_sorted


def inspect_v1_inventory_migration(
    runtime: Any,
    *,
    repair_enablement_mismatch: bool = False,
) -> InventoryMigrationPlan:
    """Inspect local inventory and return a pure v1-to-v2 conversion plan.

    Strictly read-only: creates no directories, lock files, or runtime records,
    and performs no shared Project I/O.
    """
    machine_runtime = _as_runtime(runtime)
    inventory_path = machine_runtime.paths["inventory"]

    try:
        runtime_id = machine_runtime.observe_instance_id()
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        return _blocked_plan(
            status="unreadable",
            blocker_code="identity_unavailable",
            blocker_message=f"Cannot verify local machine identity: {exc}",
        )

    try:
        agent_config = load_agent_config(machine_runtime)
        agent_name = agent_config.name
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        return _blocked_plan(
            status="unreadable",
            runtime_id=runtime_id,
            blocker_code="config_unavailable",
            blocker_message=f"Cannot verify machine global agent configuration: {exc}",
        )

    try:
        raw_bytes, source_stat = _read_regular_bytes_with_stat(
            inventory_path,
            max_bytes=INVENTORY_ROSTER_LIMIT,
            record_type="machine inventory",
        )
    except FileNotFoundError:
        return InventoryMigrationPlan(
            status="missing",
            migration_needed=False,
            eligible=False,
            repairable_enablement_mismatch=False,
            version=None,
            source_revision=None,
            target_revision=None,
            source_sha256=None,
            backup_path=None,
            runtime_id=runtime_id,
            agent_name=agent_name,
            blocker_code=None,
            blocker_message=None,
            blockers=(),
            enablement_mismatches=(),
            source_entries=(),
            expected_entries=(),
            candidate_document=None,
        )
    except (UnsafeInventoryFileError, OversizedInventoryError, PermissionError, OSError, RuntimeError) as exc:
        code = "permission_denied" if isinstance(exc, PermissionError) else "unreadable"
        return _blocked_plan(
            status="unreadable",
            runtime_id=runtime_id,
            agent_name=agent_name,
            blocker_code=code,
            blocker_message=f"Local inventory cannot be read safely: {exc}",
        )

    source_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    backup_path = _backup_path_for(machine_runtime.root, source_sha256)
    try:
        doc = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        return _blocked_plan(
            status="malformed",
            source_sha256=source_sha256,
            backup_path=backup_path,
            runtime_id=runtime_id,
            agent_name=agent_name,
            blocker_code="invalid_json",
            blocker_message=f"Local inventory is invalid JSON: {exc}",
            raw_bytes=raw_bytes,
            source_stat=source_stat,
        )

    if type(doc) is not dict or set(doc) != {"inventory"} or not isinstance(doc.get("inventory"), dict):
        return _blocked_plan(
            status="malformed",
            source_sha256=source_sha256,
            backup_path=backup_path,
            runtime_id=runtime_id,
            agent_name=agent_name,
            blocker_code="malformed_record",
            blocker_message="Local inventory envelope is malformed.",
            raw_bytes=raw_bytes,
            source_stat=source_stat,
        )

    raw_inventory = doc["inventory"]
    version = raw_inventory.get("version")
    if type(version) is not int:
        return _blocked_plan(
            status="malformed",
            source_sha256=source_sha256,
            backup_path=backup_path,
            runtime_id=runtime_id,
            agent_name=agent_name,
            blocker_code="malformed_record",
            blocker_message="Local inventory version must be an integer.",
            raw_bytes=raw_bytes,
            source_stat=source_stat,
        )

    if version == INVENTORY_VERSION:
        try:
            current_revision, current_entries = decode_inventory(doc)
        except (DuplicateInventoryEntry, RuntimeError, ValueError, TypeError) as exc:
            return _blocked_plan(
                status="malformed_v2",
                version=version,
                source_sha256=source_sha256,
                backup_path=backup_path,
                runtime_id=runtime_id,
                agent_name=agent_name,
                blocker_code="malformed_record",
                blocker_message=f"Local v2 inventory is invalid: {exc}",
                raw_bytes=raw_bytes,
                source_stat=source_stat,
            )
        return InventoryMigrationPlan(
            status="already_v2",
            migration_needed=False,
            eligible=False,
            repairable_enablement_mismatch=False,
            version=INVENTORY_VERSION,
            source_revision=current_revision,
            target_revision=current_revision,
            source_sha256=source_sha256,
            backup_path=None,
            runtime_id=runtime_id,
            agent_name=agent_name,
            blocker_code=None,
            blocker_message=None,
            blockers=(),
            enablement_mismatches=(),
            source_entries=tuple(current_entries),
            expected_entries=tuple(current_entries),
            candidate_document=None,
            raw_bytes=raw_bytes,
            source_stat=source_stat,
        )

    if version != LEGACY_INVENTORY_VERSION:
        return _blocked_plan(
            status="unsupported_version",
            version=version,
            source_sha256=source_sha256,
            backup_path=backup_path,
            runtime_id=runtime_id,
            agent_name=agent_name,
            blocker_code="unsupported_version",
            blocker_message=f"Local inventory is v{version}; v{INVENTORY_VERSION} is required.",
            raw_bytes=raw_bytes,
            source_stat=source_stat,
        )

    # Validate v1 envelope strictly.
    unknown_envelope = sorted(set(raw_inventory) - _INVENTORY_ENVELOPE_KEYS)
    missing_envelope = sorted(_INVENTORY_ENVELOPE_KEYS - set(raw_inventory))
    revision = raw_inventory.get("revision")
    raw_entries = raw_inventory.get("entries")
    if (
        unknown_envelope
        or missing_envelope
        or type(revision) is not int
        or revision < 0
        or not isinstance(raw_entries, list)
    ):
        return _blocked_plan(
            status="blocked",
            version=version,
            source_revision=revision if type(revision) is int else None,
            source_sha256=source_sha256,
            backup_path=backup_path,
            runtime_id=runtime_id,
            agent_name=agent_name,
            blocker_code="malformed_v1_record",
            blocker_message="Local v1 inventory header is malformed.",
            raw_bytes=raw_bytes,
            source_stat=source_stat,
        )

    blockers: list[dict[str, Any]] = []
    # Check active local transactions and recovery journals.
    if _is_path_present(machine_runtime.root / LEGACY_REGISTRATION_INTENT):
        blockers.append(
            {
                "code": "pending_legacy_replacement",
                "message": (f"MachineRuntime holds an unfinished legacy {LEGACY_REGISTRATION_INTENT} transaction."),
            }
        )
    if _is_path_present(machine_runtime.paths["registration_transaction"]):
        blockers.append(
            {
                "code": "pending_registration_transaction",
                "message": "MachineRuntime holds a pending registration-transaction.json.",
            }
        )
    if _is_path_present(machine_runtime.paths["replacement_transaction"]):
        blockers.append(
            {
                "code": "pending_replacement_transaction",
                "message": "MachineRuntime holds a pending replacement-transaction.json.",
            }
        )
    if recovery_blocker := _check_project_recovery_state(machine_runtime.root):
        blockers.append(recovery_blocker)

    # Validate ALL v1 entries (all-or-none; never stop before inspecting every entry).
    projected_entries: list[ProjectInventoryEntry] = []
    for raw_entry in raw_entries:
        projected, entry_blocker = _validate_v1_entry(raw_entry, agent_name)
        if entry_blocker is not None:
            blockers.append(entry_blocker)
        elif projected is not None:
            projected_entries.append(projected)

    # Check duplicate IDs / roots across valid projected entries.
    if len(projected_entries) == len(raw_entries):
        ids = [entry.project_id for entry in projected_entries]
        roots = [entry.shared_root for entry in projected_entries]
        if len(ids) != len(set(ids)) or len(roots) != len(set(roots)):
            blockers.append(
                {
                    "code": "duplicate_identity",
                    "message": "Local v1 inventory contains duplicate project_id or shared_root.",
                }
            )

    _registry_revision, bindings, registry_blocker = _read_registry_local(machine_runtime)
    if registry_blocker is not None:
        blockers.append(registry_blocker)

    enablement_mismatches: list[dict[str, Any]] = []
    if not blockers:
        consistency_blockers, enablement_mismatches = _check_local_registry_consistency(
            projected_entries,
            bindings,
            runtime_id=runtime_id,
            runtime_root=machine_runtime.root,
            agent_name=agent_name,
        )
        blockers.extend(consistency_blockers)

    if blockers:
        return _blocked_plan(
            status="blocked",
            version=version,
            source_revision=revision,
            source_sha256=source_sha256,
            backup_path=backup_path,
            runtime_id=runtime_id,
            agent_name=agent_name,
            blocker_code=blockers[0]["code"],
            blocker_message=blockers[0]["message"],
            blockers=tuple(blockers),
            enablement_mismatches=tuple(enablement_mismatches),
            raw_bytes=raw_bytes,
            source_stat=source_stat,
        )

    if enablement_mismatches and not repair_enablement_mismatch:
        first = enablement_mismatches[0]
        return InventoryMigrationPlan(
            status="enablement_mismatch",
            migration_needed=True,
            eligible=False,
            repairable_enablement_mismatch=True,
            version=version,
            source_revision=revision,
            target_revision=revision + 1,
            source_sha256=source_sha256,
            backup_path=backup_path,
            runtime_id=runtime_id,
            agent_name=agent_name,
            blocker_code="enablement_mismatch",
            blocker_message=(
                f"Project {first['project_id']!r} inventory enabled={first['inventory_enabled']} "
                f"diverges from authoritative registry enabled={first['effective_enabled']}."
            ),
            blockers=(
                {
                    "code": "enablement_mismatch",
                    "message": (
                        f"Project {first['project_id']!r} inventory enabled={first['inventory_enabled']} "
                        f"diverges from authoritative registry enabled={first['effective_enabled']}."
                    ),
                    "project_id": first["project_id"],
                    "shared_root": first["shared_root"],
                },
            ),
            enablement_mismatches=tuple(enablement_mismatches),
            source_entries=tuple(projected_entries),
            expected_entries=(),
            candidate_document=None,
            raw_bytes=raw_bytes,
            source_stat=source_stat,
        )

    binding_by_id = {binding.project_id: binding for binding in bindings}
    target_entries = [
        replace(entry, enabled=binding_by_id[entry.project_id].enabled, _canonical_paths=True)
        if repair_enablement_mismatch and entry.project_id in binding_by_id
        else entry
        for entry in projected_entries
    ]
    target_revision = revision + 1
    try:
        candidate, expected_sorted = _build_verified_candidate(target_revision, target_entries)
    except (RuntimeError, ValueError, TypeError) as exc:
        return _blocked_plan(
            status="blocked",
            version=version,
            source_revision=revision,
            source_sha256=source_sha256,
            backup_path=backup_path,
            runtime_id=runtime_id,
            agent_name=agent_name,
            blocker_code="candidate_verification_failed",
            blocker_message=f"Converted v2 candidate failed verification: {exc}",
            raw_bytes=raw_bytes,
            source_stat=source_stat,
        )

    return InventoryMigrationPlan(
        status="eligible",
        migration_needed=True,
        eligible=True,
        repairable_enablement_mismatch=bool(enablement_mismatches),
        version=version,
        source_revision=revision,
        target_revision=target_revision,
        source_sha256=source_sha256,
        backup_path=backup_path,
        runtime_id=runtime_id,
        agent_name=agent_name,
        blocker_code=None,
        blocker_message=None,
        blockers=(),
        enablement_mismatches=tuple(enablement_mismatches),
        source_entries=tuple(projected_entries),
        expected_entries=expected_sorted,
        candidate_document=candidate,
        raw_bytes=raw_bytes,
        source_stat=source_stat,
    )


def _ensure_private_backup(runtime_root: Path, backup_path: Path, raw_bytes: bytes) -> Path:
    """Persist or verify a private (0o600), byte-exact, non-overwriting backup."""
    backup_dir = backup_path.parent
    dir_created = False
    try:
        dir_stat = backup_dir.lstat()
    except FileNotFoundError:
        os.mkdir(backup_dir, 0o700)
        dir_created = True
    else:
        if not stat.S_ISDIR(dir_stat.st_mode):
            raise UnsafeInventoryFileError(f"v1 inventory backup directory is not a real directory: {backup_dir}")
    if dir_created:
        fsync_directory(runtime_root)

    def verify_existing(path: Path) -> Path:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise UnsafeInventoryFileError(f"Existing v1 inventory backup is not a regular file: {path}")
        if stat.S_IMODE(info.st_mode) & 0o077:
            raise UnsafeInventoryFileError(f"Existing v1 inventory backup has non-private permissions: {path}")
        existing = read_regular_bytes_limited(path, max_bytes=INVENTORY_ROSTER_LIMIT, record_type="inventory backup")
        if existing != raw_bytes:
            raise RuntimeError(f"Existing v1 inventory backup does not match source bytes: {path}")
        fsync_directory(backup_dir)
        return path

    if _is_path_present(backup_path):
        return verify_existing(backup_path)

    temp_path: str | None = None
    try:
        fd, temp_path = tempfile.mkstemp(prefix=".inventory-v1-backup.", dir=backup_dir)
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temp_path, backup_path)
        except FileExistsError:
            return verify_existing(backup_path)
        except OSError as exc:
            if exc.errno not in {errno.EPERM, errno.ENOTSUP, getattr(errno, "EOPNOTSUPP", errno.ENOTSUP)}:
                raise
            if _is_path_present(backup_path):
                return verify_existing(backup_path)
            os.replace(temp_path, backup_path)
            temp_path = None
        fsync_directory(backup_dir)
        return verify_existing(backup_path)
    finally:
        if temp_path is not None:
            try:
                os.unlink(temp_path)
            except OSError:
                pass


def _verify_post_write(
    machine_runtime: Any,
    plan: InventoryMigrationPlan,
) -> tuple[bool, str | None]:
    """Re-read the converted v2 inventory and verify registry consistency without repair."""
    inventory_path = machine_runtime.paths["inventory"]
    try:
        written_bytes, _ = _read_regular_bytes_with_stat(
            inventory_path,
            max_bytes=INVENTORY_ROSTER_LIMIT,
            record_type="converted machine inventory",
        )
        doc = json.loads(written_bytes.decode("utf-8"))
        if type(doc) is not dict:
            return False, "Converted inventory is not a JSON object."
        decoded_revision, decoded_entries = decode_inventory(doc)
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        DuplicateInventoryEntry,
        RuntimeError,
        ValueError,
    ) as exc:
        return False, f"Post-write v2 inventory validation failed: {exc}"

    if decoded_revision != plan.target_revision:
        return False, f"Post-write revision mismatch: expected {plan.target_revision}, got {decoded_revision}."
    if tuple(decoded_entries) != plan.expected_entries:
        return False, "Post-write inventory entries do not match converted plan."

    _reg_rev, bindings, reg_blocker = _read_registry_local(machine_runtime)
    if reg_blocker is not None:
        return False, f"Post-write registry consistency check failed: {reg_blocker['message']}"
    consistency_blockers, mismatches = _check_local_registry_consistency(
        decoded_entries,
        bindings,
        runtime_id=plan.runtime_id or "",
        runtime_root=machine_runtime.root,
        agent_name=plan.agent_name or "",
    )
    if consistency_blockers or mismatches:
        detail = consistency_blockers[0]["message"] if consistency_blockers else "enablement mirror mismatch remained"
        return False, f"Post-write registry consistency check failed: {detail}"
    return True, None


def _matches_expected_v2(
    inventory_path: Path,
    plan: InventoryMigrationPlan,
) -> tuple[bool, bool, str | None]:
    """Inspect durable inventory after uncertain replacement.

    Returns ``(is_expected_v2, is_original_v1, error_message)``.
    """
    try:
        current_bytes, _ = _read_regular_bytes_with_stat(
            inventory_path,
            max_bytes=INVENTORY_ROSTER_LIMIT,
            record_type="machine inventory",
        )
    except (OSError, RuntimeError) as exc:
        return False, False, str(exc)
    if plan.raw_bytes is not None and current_bytes == plan.raw_bytes:
        return False, True, None
    try:
        doc = json.loads(current_bytes.decode("utf-8"))
        if type(doc) is not dict:
            return False, False, "inventory is not a JSON object"
        rev, entries = decode_inventory(doc)
        if rev == plan.target_revision and tuple(entries) == plan.expected_entries:
            return True, False, None
        return False, False, "inventory contents diverged from migration candidate"
    except (UnicodeDecodeError, json.JSONDecodeError, DuplicateInventoryEntry, RuntimeError, ValueError) as exc:
        return False, False, str(exc)


def migrate_v1_inventory_locked(
    runtime: Any,
    *,
    repair_enablement_mismatch: bool = False,
    expected_source_sha256: str | None = None,
) -> InventoryMigrationOutcome:
    """Convert an eligible v1 inventory to v2 while holding all required guards.

    Caller must hold locks in strict order:
    ``agent_lifecycle_guard -> config_guard -> inventory_guard -> registry_guard``.
    """
    machine_runtime = _as_runtime(runtime)
    if (
        not getattr(machine_runtime, "_config_lock_depth", 0)
        or not getattr(machine_runtime, "_inventory_lock_depth", 0)
        or not machine_runtime._registry_guard_depth.get()
    ):
        raise RuntimeError(
            "v1 inventory migration requires agent_lifecycle_guard -> config_guard -> "
            "inventory_guard -> registry_guard."
        )

    plan = inspect_v1_inventory_migration(
        machine_runtime,
        repair_enablement_mismatch=repair_enablement_mismatch,
    )
    if expected_source_sha256 is not None and plan.source_sha256 != expected_source_sha256:
        return InventoryMigrationOutcome(
            status="blocked",
            blocker_code="plan_stale",
            error="Local inventory changed before migration apply; rerun inspection.",
            plan=plan,
        )

    if plan.status in {"missing", "already_v2"}:
        return InventoryMigrationOutcome(
            status="not_needed",
            previous_revision=plan.source_revision,
            inventory_revision=plan.target_revision,
            entry_count=len(plan.expected_entries),
            plan=plan,
        )

    if not plan.eligible or plan.candidate_document is None or plan.raw_bytes is None or plan.backup_path is None:
        return InventoryMigrationOutcome(
            status="blocked",
            previous_revision=plan.source_revision,
            blocker_code=plan.blocker_code,
            error=plan.blocker_message,
            plan=plan,
        )

    try:
        backup_path = _ensure_private_backup(machine_runtime.root, plan.backup_path, plan.raw_bytes)
    except (OSError, RuntimeError, ValueError) as exc:
        return InventoryMigrationOutcome(
            status="failed",
            previous_revision=plan.source_revision,
            error=f"Failed to create verified v1 inventory backup: {exc}",
            outcome_detail="backup_failed",
            plan=plan,
        )

    inventory_path = machine_runtime.paths["inventory"]
    try:
        current_bytes, _ = _read_regular_bytes_with_stat(
            inventory_path,
            max_bytes=INVENTORY_ROSTER_LIMIT,
            record_type="machine inventory",
        )
        if current_bytes != plan.raw_bytes:
            return InventoryMigrationOutcome(
                status="blocked",
                previous_revision=plan.source_revision,
                backup_path=backup_path,
                blocker_code="concurrent_inventory_change",
                error="Local v1 inventory changed after planning.",
                plan=plan,
            )
    except (OSError, RuntimeError) as exc:
        return InventoryMigrationOutcome(
            status="failed",
            previous_revision=plan.source_revision,
            backup_path=backup_path,
            error=f"Could not re-read v1 inventory before commit: {exc}",
            outcome_detail="not_replaced",
            plan=plan,
        )

    try:
        try:
            atomic_replace(inventory_path, plan.candidate_document)
        finally:
            machine_runtime.invalidate_inventory_cache()
    except AtomicReplaceError as exc:
        is_v2, is_v1, inspect_err = _matches_expected_v2(inventory_path, plan)
        if exc.stage == "pre_replace":
            return InventoryMigrationOutcome(
                status="failed",
                previous_revision=plan.source_revision,
                backup_path=backup_path,
                error=f"v1 inventory replacement failed before replace ({exc.original_exception}).",
                outcome_detail="not_replaced" if is_v1 else "replacement_unknown",
                plan=plan,
            )
        if exc.stage == "replace_unknown":
            if is_v1:
                return InventoryMigrationOutcome(
                    status="failed",
                    previous_revision=plan.source_revision,
                    backup_path=backup_path,
                    error=f"v1 inventory replacement failed; source v1 remains on disk ({exc.original_exception}).",
                    outcome_detail="not_replaced",
                    plan=plan,
                )
            if is_v2:
                try:
                    fsync_directory(inventory_path.parent)
                except OSError as sync_exc:
                    return InventoryMigrationOutcome(
                        status="failed",
                        previous_revision=plan.source_revision,
                        backup_path=backup_path,
                        error=f"v2 inventory appeared after replace_unknown, but parent dir fsync failed: {sync_exc}",
                        outcome_detail="durability_unknown",
                        plan=plan,
                    )
            else:
                return InventoryMigrationOutcome(
                    status="failed",
                    previous_revision=plan.source_revision,
                    backup_path=backup_path,
                    error=(
                        f"v1 inventory replacement outcome uncertain ({exc.original_exception}): "
                        f"{inspect_err or 'unrecognized contents'}"
                    ),
                    outcome_detail="replacement_unknown",
                    plan=plan,
                )
        else:
            # exc.stage == "post_replace": re-read must verify expected v2 AND re-fsync parent dir.
            if not is_v2:
                return InventoryMigrationOutcome(
                    status="failed",
                    previous_revision=plan.source_revision,
                    backup_path=backup_path,
                    error=(
                        f"Post-replace verification failed ({exc.original_exception}): "
                        f"{inspect_err or 'unexpected contents'}"
                    ),
                    outcome_detail="durability_unknown",
                    plan=plan,
                )
            try:
                fsync_directory(inventory_path.parent)
            except OSError as sync_exc:
                return InventoryMigrationOutcome(
                    status="failed",
                    previous_revision=plan.source_revision,
                    backup_path=backup_path,
                    error=f"Parent directory fsync failed on post_replace reread: {sync_exc}",
                    outcome_detail="durability_unknown",
                    plan=plan,
                )
    except OSError as exc:
        return InventoryMigrationOutcome(
            status="failed",
            previous_revision=plan.source_revision,
            backup_path=backup_path,
            error=f"v1 inventory replacement failed: {exc}",
            outcome_detail="replacement_unknown",
            plan=plan,
        )

    valid, validation_error = _verify_post_write(machine_runtime, plan)
    if not valid:
        return InventoryMigrationOutcome(
            status="failed",
            previous_revision=plan.source_revision,
            backup_path=backup_path,
            error=validation_error,
            outcome_detail="post_write_validation_failed",
            plan=plan,
        )

    return InventoryMigrationOutcome(
        status="migrated",
        previous_revision=plan.source_revision,
        inventory_revision=plan.target_revision,
        backup_path=backup_path,
        entry_count=len(plan.expected_entries),
        plan=plan,
    )


__all__ = [
    "BACKUP_DIR_NAME",
    "INVENTORY_ROSTER_LIMIT",
    "LEGACY_INVENTORY_VERSION",
    "LEGACY_REGISTRATION_INTENT",
    "InventoryMigrationOutcome",
    "InventoryMigrationPlan",
    "OversizedInventoryError",
    "UnsafeInventoryFileError",
    "inspect_v1_inventory_migration",
    "migrate_v1_inventory_locked",
]
