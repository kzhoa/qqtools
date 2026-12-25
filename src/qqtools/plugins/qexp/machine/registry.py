"""Single authoritative ``projects-registry.json`` store for ``qexp.machine``.

Enforces zero-symlink canonical ``shared_root``
validation via component-wise ``os.lstat`` walks without calling ``Path.resolve()``.
"""

from __future__ import annotations

import os
import posixpath
import stat
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from ..kernel import (
    Digest,
    ExpectedRevision,
    Incarnation,
    MachineName,
    OperationId,
    ProjectId,
    ReasonRef,
    Revision,
    RuntimeId,
    ValidationError,
    is_valid_utc_timestamp,
    require_bounded_utf8,
    require_strict_bool,
    require_strict_int,
)
from ..storage import (
    AtomicReplaceError,
    InvalidFileTypeError,
    LockHierarchy,
    LockKey,
    RecordSizeError,
    StorageError,
    StrictJsonError,
    SymlinkRejectedError,
    atomic_replace_json,
    ensure_directory,
    fsync_directory,
    read_json_limited,
)
from .errors import BusyLockYield, MachineIdentityError, MachineReasonCode, RecoveryMutationBlocked, RegistryError
from .identity import MachineIdentity, _validate_record_exact_keys, require_archived_replacement_transaction
from .paths import MACHINE_SCHEMA_VERSION, MachinePaths

REGISTRY_MAX_BYTES: Final[int] = 1_048_576
MAX_CONFIRMED_RECOVERIES: Final[int] = 128
_MAX_PHASE_BYTES: Final[int] = 128
_MAX_PATH_BYTES: Final[int] = 4_096
_DOUBLE_STAT_ATTEMPTS: Final[int] = 4


class LocalRegistryLockRank(IntEnum):
    """Local lock rank owned exclusively by ``machine/registry.py``."""

    INVENTORY = 25
    REGISTRY = 30


_REGISTRY_KEYS: Final[frozenset[str]] = frozenset({"schema_version", "revision", "bindings", "active_recoveries"})
_REGISTRY_OPTIONAL_KEYS: Final[frozenset[str]] = frozenset({"confirmed_recoveries"})
_CONFIRMED_RECOVERY_KEYS: Final[frozenset[str]] = frozenset(
    {"operation_id", "project_id", "successor_generation", "confirmed_at", "registry_revision", "receipt_digest"}
)
_BINDING_KEYS: Final[frozenset[str]] = frozenset(
    {
        "project_id",
        "shared_root",
        "machine_name",
        "enabled",
        "binding_generation",
        "runtime_id",
        "runtime_root",
        "recovery_operation_id",
        "recovery_previous_generation",
        "recovery_confirmed_at",
    }
)
_FENCE_KEYS: Final[frozenset[str]] = frozenset({"operation_id", "phase"})


def _selector_candidates(selector: str | Path, *, cwd: Path | None = None) -> tuple[str, ...]:
    normalized = _normalize_selector_path(selector, cwd=cwd)
    if normalized is None:
        return ()
    return (
        (normalized,)
        if posixpath.basename(normalized) == ".qexp"
        else (normalized, posixpath.join(normalized, ".qexp"))
    )


def _validate_inventory_payload(raw: Any, inv_path: Path) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise RegistryError("inventory_corrupt", f"Invalid projects-inventory.json root at {inv_path}.")
    if raw.get("schema_version") != 2:
        raise RegistryError("inventory_corrupt", f"Unsupported inventory schema_version at {inv_path}.")
    if "revision" not in raw:
        raise RegistryError("inventory_corrupt", f"Missing inventory revision at {inv_path}.")
    revision = raw["revision"]
    if type(revision) is not int or revision < 0:
        raise RegistryError("inventory_corrupt", f"Invalid inventory revision {revision!r} at {inv_path}.")
    raw_entries = raw.get("entries")
    if not isinstance(raw_entries, list):
        raise RegistryError("inventory_corrupt", f"Inventory entries must be a list at {inv_path}.")
    entries: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_roots: set[str] = set()
    for idx, item in enumerate(raw_entries):
        if not isinstance(item, Mapping):
            raise RegistryError("inventory_corrupt", f"Inventory entry {idx} is not an object at {inv_path}.")
        raw_pid = item.get("project_id")
        raw_root = item.get("shared_root")
        raw_enabled = item.get("enabled")
        if type(raw_pid) is not str or not raw_pid:
            raise RegistryError("inventory_corrupt", f"Inventory entry {idx} missing valid project_id at {inv_path}.")
        try:
            pid = ProjectId(raw_pid).value
        except ValidationError as exc:
            raise RegistryError("inventory_corrupt", f"Inventory entry {idx} invalid project_id: {exc}") from exc
        if type(raw_root) is not str or not raw_root:
            raise RegistryError("inventory_corrupt", f"Inventory entry {idx} missing valid shared_root at {inv_path}.")
        canonical_root = _validate_lexical_canonical_path(raw_root, f"inventory.entries[{idx}].shared_root")
        if type(raw_enabled) is not bool:
            raise RegistryError(
                "inventory_corrupt", f"Inventory entry {idx} enabled must be strict bool at {inv_path}."
            )
        if pid in seen_ids:
            raise RegistryError("inventory_corrupt", f"Duplicate project_id {pid!r} in inventory at {inv_path}.")
        if canonical_root in seen_roots:
            raise RegistryError(
                "inventory_corrupt", f"Duplicate shared_root {canonical_root!r} in inventory at {inv_path}."
            )
        seen_ids.add(pid)
        seen_roots.add(canonical_root)
        normalized_entry = dict(item)
        normalized_entry["project_id"] = pid
        normalized_entry["shared_root"] = canonical_root
        normalized_entry["enabled"] = raw_enabled
        entries.append(normalized_entry)
    return {"schema_version": 2, "revision": revision, "entries": entries}


def _validate_exact_keys(
    data: object,
    expected: frozenset[str],
    record_name: str,
    *,
    optional: frozenset[str] = frozenset(),
) -> Mapping[str, object]:
    return _validate_record_exact_keys(
        data, expected, record_name, error_cls=RegistryError, code_prefix="registry", optional=optional
    )


def _validate_lexical_canonical_path(value: object, field_name: str, *, reason: ReasonRef | None = None) -> str:
    err_code = MachineReasonCode.UNCANONICAL_SHARED_ROOT.value if reason is not None else "invalid_registry_path"
    if isinstance(value, Path):
        raw = os.fspath(value)
    elif type(value) is str:
        raw = value
    else:
        raise RegistryError(
            err_code,
            f"{field_name} must be a str or Path, got {type(value).__name__}.",
            reason=reason,
        )
    if not raw or "\x00" in raw:
        raise RegistryError(err_code, f"{field_name} must be non-empty without NUL bytes: {raw!r}.", reason=reason)
    if len(raw.encode("utf-8")) > _MAX_PATH_BYTES:
        raise RegistryError(err_code, f"{field_name} exceeds {_MAX_PATH_BYTES} UTF-8 bytes.", reason=reason)
    if not raw.startswith("/"):
        raise RegistryError(err_code, f"{field_name} must be an absolute path: {raw!r}.", reason=reason)
    if "//" in raw:
        raise RegistryError(err_code, f"{field_name} must not contain repeated slashes: {raw!r}.", reason=reason)
    if len(raw) > 1 and raw.endswith("/"):
        raise RegistryError(err_code, f"{field_name} must not have a trailing slash: {raw!r}.", reason=reason)
    segments = raw.split("/")[1:]
    if not segments or segments == [""]:
        raise RegistryError(err_code, f"{field_name} must not be the filesystem root '/': {raw!r}.", reason=reason)
    for segment in segments:
        if segment in {".", ".."}:
            raise RegistryError(
                err_code,
                f"{field_name} must not contain '.' or '..' segments: {raw!r}.",
                reason=reason,
            )
    return raw


def validate_canonical_shared_root(shared_root: str | Path) -> str:
    """Validate that ``shared_root`` is lexically canonical and has zero symlink components.

    Walks every existing path component from ``/`` to ``shared_root`` with ``os.lstat``
    without calling ``Path.resolve()``.
    """
    reason = MachineReasonCode.UNCANONICAL_SHARED_ROOT.to_reason_ref()
    raw = _validate_lexical_canonical_path(shared_root, "shared_root", reason=reason)
    parts = raw.split("/")[1:]
    current = ""
    for part in parts:
        current = f"{current}/{part}"
        try:
            st = os.lstat(current)
        except FileNotFoundError:
            # Remaining suffix does not exist yet; cannot contain a symlink on disk.
            break
        except OSError as exc:
            raise RegistryError(
                MachineReasonCode.UNCANONICAL_SHARED_ROOT.value,
                f"Failed to lstat shared_root component {current}: {exc}",
                reason=reason,
                details={"shared_root": raw, "component": current, "errno": exc.errno},
            ) from exc
        if stat.S_ISLNK(st.st_mode):
            raise RegistryError(
                MachineReasonCode.UNCANONICAL_SHARED_ROOT.value,
                f"shared_root contains symlink component {current}: {raw}",
                reason=reason,
                details={"shared_root": raw, "component": current},
            )
        if not stat.S_ISDIR(st.st_mode):
            raise RegistryError(
                MachineReasonCode.UNCANONICAL_SHARED_ROOT.value,
                f"shared_root component is not a directory {current}: {raw}",
                reason=reason,
                details={"shared_root": raw, "component": current},
            )
    return raw


_CANONICAL_ROOT_SEAL: Final[object] = object()


class VerifiedCanonicalSharedRoot:
    """Immutable proof token bound to one physically verified ``shared_root`` path."""

    __slots__ = ("_bound_seal", "_path")

    def __init__(self, path: str, *, _seal: object) -> None:
        if _seal is not _CANONICAL_ROOT_SEAL:
            raise RegistryError(
                MachineReasonCode.UNCANONICAL_SHARED_ROOT.value,
                "VerifiedCanonicalSharedRoot must be created via verify_canonical_shared_root().",
                reason=MachineReasonCode.UNCANONICAL_SHARED_ROOT.to_reason_ref(),
            )
        object.__setattr__(self, "_path", path)
        object.__setattr__(self, "_bound_seal", (_CANONICAL_ROOT_SEAL, path))

    @property
    def path(self) -> str:
        return self._path

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("VerifiedCanonicalSharedRoot is immutable.")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("VerifiedCanonicalSharedRoot is immutable.")

    def __repr__(self) -> str:
        return f"VerifiedCanonicalSharedRoot(path={self._path!r})"

    def __eq__(self, other: object) -> bool:
        if type(other) is not VerifiedCanonicalSharedRoot:
            return NotImplemented
        return self._path == other._path

    def __hash__(self) -> int:
        return hash(self._path)


def _is_verified_shared_root_for(token: object, expected_path: str) -> bool:
    if type(token) is not VerifiedCanonicalSharedRoot:
        return False
    bound = object.__getattribute__(token, "_bound_seal")
    return (
        type(bound) is tuple
        and len(bound) == 2
        and bound[0] is _CANONICAL_ROOT_SEAL
        and bound[1] == expected_path
        and token.path == expected_path
    )


def verify_canonical_shared_root(shared_root: str | Path) -> VerifiedCanonicalSharedRoot:
    """Validate ``shared_root`` physically (zero symlinks) outside local locks and return a proof token."""
    return VerifiedCanonicalSharedRoot(validate_canonical_shared_root(shared_root), _seal=_CANONICAL_ROOT_SEAL)


def _validate_runtime_root_lexical(value: object) -> str:
    return _validate_lexical_canonical_path(value, "runtime_root")


def _validate_optional_timestamp(value: object, field_name: str) -> str | None:
    if value is None:
        return None
    if type(value) is not str or not is_valid_utc_timestamp(value):
        raise RegistryError(
            "invalid_registry_timestamp",
            f"{field_name} must be a strict ISO-8601 UTC timestamp or None, got {value!r}.",
        )
    return value


@dataclass(frozen=True, slots=True)
class ProjectBinding:
    """Authoritative machine-side binding record for one project in ``projects-registry.json``."""

    project_id: ProjectId
    shared_root: str
    machine_name: MachineName
    enabled: bool
    binding_generation: Incarnation
    runtime_id: RuntimeId
    runtime_root: str
    recovery_operation_id: OperationId | None = None
    recovery_previous_generation: Incarnation | None = None
    recovery_confirmed_at: str | None = None

    def __post_init__(self) -> None:
        if type(self.project_id) is not ProjectId:
            raise RegistryError(
                "invalid_project_binding",
                f"binding.project_id must be ProjectId, got {type(self.project_id).__name__}.",
            )
        _validate_lexical_canonical_path(
            self.shared_root,
            "binding.shared_root",
            reason=MachineReasonCode.UNCANONICAL_SHARED_ROOT.to_reason_ref(),
        )
        if type(self.machine_name) is not MachineName:
            raise RegistryError(
                "invalid_project_binding",
                f"binding.machine_name must be MachineName, got {type(self.machine_name).__name__}.",
            )
        try:
            require_strict_bool(self.enabled, "binding.enabled")
        except ValidationError as exc:
            raise RegistryError("invalid_project_binding", exc.message) from exc
        if type(self.binding_generation) is not Incarnation:
            raise RegistryError(
                "invalid_project_binding",
                f"binding.binding_generation must be Incarnation, got {type(self.binding_generation).__name__}.",
            )
        if type(self.runtime_id) is not RuntimeId:
            raise RegistryError(
                "invalid_project_binding",
                f"binding.runtime_id must be RuntimeId, got {type(self.runtime_id).__name__}.",
            )
        _validate_runtime_root_lexical(self.runtime_root)
        if self.recovery_operation_id is not None and type(self.recovery_operation_id) is not OperationId:
            raise RegistryError(
                "invalid_project_binding",
                (
                    "binding.recovery_operation_id must be OperationId or None, "
                    f"got {type(self.recovery_operation_id).__name__}."
                ),
            )
        if self.recovery_previous_generation is not None and type(self.recovery_previous_generation) is not Incarnation:
            raise RegistryError(
                "invalid_project_binding",
                (
                    "binding.recovery_previous_generation must be Incarnation or None, "
                    f"got {type(self.recovery_previous_generation).__name__}."
                ),
            )
        _validate_optional_timestamp(self.recovery_confirmed_at, "binding.recovery_confirmed_at")

    def to_dict(self) -> dict[str, object]:
        """Serialize to canonical JSON-compatible dictionary."""
        return {
            "project_id": self.project_id.value,
            "shared_root": self.shared_root,
            "machine_name": self.machine_name.value,
            "enabled": self.enabled,
            "binding_generation": self.binding_generation.value,
            "runtime_id": self.runtime_id.value,
            "runtime_root": self.runtime_root,
            "recovery_operation_id": (None if self.recovery_operation_id is None else self.recovery_operation_id.value),
            "recovery_previous_generation": (
                None if self.recovery_previous_generation is None else self.recovery_previous_generation.value
            ),
            "recovery_confirmed_at": self.recovery_confirmed_at,
        }

    @classmethod
    def from_dict(cls, data: object) -> ProjectBinding:
        """Strictly validate and parse a binding dictionary (pure lexical check; zero NFS lstat)."""
        mapping = _validate_exact_keys(data, _BINDING_KEYS, "registry.binding")
        try:
            project_id = ProjectId(mapping["project_id"])  # type: ignore[arg-type]
            machine_name = MachineName(mapping["machine_name"])  # type: ignore[arg-type]
            enabled = require_strict_bool(mapping["enabled"], "binding.enabled")
            binding_generation = Incarnation(mapping["binding_generation"])  # type: ignore[arg-type]
            runtime_id = RuntimeId(mapping["runtime_id"])  # type: ignore[arg-type]
            raw_op = mapping["recovery_operation_id"]
            recovery_operation_id = None if raw_op is None else OperationId(raw_op)  # type: ignore[arg-type]
            raw_prev_gen = mapping["recovery_previous_generation"]
            recovery_previous_generation = (
                None if raw_prev_gen is None else Incarnation(raw_prev_gen)  # type: ignore[arg-type]
            )
        except ValidationError as exc:
            raise RegistryError("invalid_project_binding", exc.message) from exc
        shared_root = _validate_lexical_canonical_path(
            mapping["shared_root"],
            "binding.shared_root",
            reason=MachineReasonCode.UNCANONICAL_SHARED_ROOT.to_reason_ref(),
        )
        runtime_root = _validate_runtime_root_lexical(mapping["runtime_root"])
        recovery_confirmed_at = _validate_optional_timestamp(
            mapping["recovery_confirmed_at"],
            "binding.recovery_confirmed_at",
        )
        return cls(
            project_id=project_id,
            shared_root=shared_root,
            machine_name=machine_name,
            enabled=enabled,
            binding_generation=binding_generation,
            runtime_id=runtime_id,
            runtime_root=runtime_root,
            recovery_operation_id=recovery_operation_id,
            recovery_previous_generation=recovery_previous_generation,
            recovery_confirmed_at=recovery_confirmed_at,
        )


@dataclass(frozen=True, slots=True)
class ActiveRecoveryFence:
    """In-registry recovery fence blocking ordinary mutations for a project."""

    operation_id: OperationId
    phase: str

    def __post_init__(self) -> None:
        if type(self.operation_id) is not OperationId:
            raise RegistryError(
                "invalid_recovery_fence",
                f"fence.operation_id must be OperationId, got {type(self.operation_id).__name__}.",
            )
        try:
            require_bounded_utf8(
                self.phase,
                "fence.phase",
                max_bytes=_MAX_PHASE_BYTES,
                allow_empty=False,
                reject_control=True,
            )
        except ValidationError as exc:
            raise RegistryError("invalid_recovery_fence", exc.message) from exc

    def to_dict(self) -> dict[str, object]:
        """Serialize to canonical JSON-compatible dictionary."""
        return {
            "operation_id": self.operation_id.value,
            "phase": self.phase,
        }

    @classmethod
    def from_dict(cls, data: object) -> ActiveRecoveryFence:
        """Strictly validate and parse an active recovery fence mapping."""
        mapping = _validate_exact_keys(data, _FENCE_KEYS, "registry.active_recovery")
        try:
            operation_id = OperationId(mapping["operation_id"])  # type: ignore[arg-type]
            phase = require_bounded_utf8(
                mapping["phase"],
                "fence.phase",
                max_bytes=_MAX_PHASE_BYTES,
                allow_empty=False,
                reject_control=True,
            )
        except ValidationError as exc:
            raise RegistryError("invalid_recovery_fence", exc.message) from exc
        return cls(operation_id=operation_id, phase=phase)


@dataclass(frozen=True, slots=True)
class ConfirmedRecoveryRecord:
    """Immutable confirmation proof persisted atomically inside ``projects-registry.json``."""

    operation_id: OperationId
    project_id: ProjectId
    successor_generation: Incarnation
    confirmed_at: str
    registry_revision: Revision
    receipt_digest: Digest

    def __post_init__(self) -> None:
        if type(self.operation_id) is not OperationId:
            raise RegistryError("invalid_confirmed_recovery", "operation_id must be OperationId.")
        if type(self.project_id) is not ProjectId:
            raise RegistryError("invalid_confirmed_recovery", "project_id must be ProjectId.")
        if type(self.successor_generation) is not Incarnation:
            raise RegistryError("invalid_confirmed_recovery", "successor_generation must be Incarnation.")
        if type(self.confirmed_at) is not str or not is_valid_utc_timestamp(self.confirmed_at):
            raise RegistryError("invalid_confirmed_recovery", f"confirmed_at must be UTC: {self.confirmed_at!r}.")
        if type(self.registry_revision) is not Revision or self.registry_revision.value < 1:
            raise RegistryError("invalid_confirmed_recovery", "registry_revision must be Revision >= 1.")
        if type(self.receipt_digest) is not Digest:
            raise RegistryError("invalid_confirmed_recovery", "receipt_digest must be Digest.")

    def to_dict(self) -> dict[str, object]:
        return {
            "operation_id": self.operation_id.value,
            "project_id": self.project_id.value,
            "successor_generation": self.successor_generation.value,
            "confirmed_at": self.confirmed_at,
            "registry_revision": self.registry_revision.value,
            "receipt_digest": self.receipt_digest.value,
        }

    @classmethod
    def from_dict(cls, data: object) -> ConfirmedRecoveryRecord:
        mapping = _validate_exact_keys(data, _CONFIRMED_RECOVERY_KEYS, "confirmed_recovery")
        try:
            op_id = OperationId(mapping["operation_id"])  # type: ignore[arg-type]
            pid = ProjectId(mapping["project_id"])  # type: ignore[arg-type]
            gen = Incarnation(mapping["successor_generation"])  # type: ignore[arg-type]
            rev = Revision(require_strict_int(mapping["registry_revision"], "registry_revision", min_value=1))
            digest = Digest(mapping["receipt_digest"])  # type: ignore[arg-type]
        except ValidationError as exc:
            raise RegistryError("invalid_confirmed_recovery", exc.message) from exc
        confirmed_at = mapping["confirmed_at"]
        if type(confirmed_at) is not str or not is_valid_utc_timestamp(confirmed_at):
            raise RegistryError("invalid_confirmed_recovery", f"confirmed_at must be UTC: {confirmed_at!r}.")
        return cls(
            operation_id=op_id,
            project_id=pid,
            successor_generation=gen,
            confirmed_at=confirmed_at,
            registry_revision=rev,
            receipt_digest=digest,
        )


@dataclass(frozen=True, slots=True)
class RegistrySnapshot:
    """Immutable snapshot of ``projects-registry.json``."""

    revision: Revision
    bindings: tuple[ProjectBinding, ...]
    active_recoveries: Mapping[ProjectId, ActiveRecoveryFence]
    confirmed_recoveries: Mapping[OperationId, ConfirmedRecoveryRecord] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def __post_init__(self) -> None:
        if type(self.revision) is not Revision:
            raise RegistryError(
                "invalid_registry_snapshot",
                f"snapshot.revision must be Revision, got {type(self.revision).__name__}.",
            )
        seen_ids: set[ProjectId] = set()
        seen_roots: set[str] = set()
        normalized_bindings: list[ProjectBinding] = []
        for binding in self.bindings:
            if type(binding) is not ProjectBinding:
                raise RegistryError(
                    "invalid_registry_snapshot",
                    f"snapshot.bindings must contain ProjectBinding instances, got {type(binding).__name__}.",
                )
            if binding.project_id in seen_ids:
                raise RegistryError(
                    "duplicate_project_id",
                    f"Duplicate project_id in registry snapshot: {binding.project_id.value!r}.",
                )
            if binding.shared_root in seen_roots:
                raise RegistryError(
                    "duplicate_shared_root",
                    f"Duplicate shared_root in registry snapshot: {binding.shared_root!r}.",
                )
            seen_ids.add(binding.project_id)
            seen_roots.add(binding.shared_root)
            normalized_bindings.append(binding)
        normalized_bindings.sort(key=lambda item: item.project_id.value)
        object.__setattr__(self, "bindings", tuple(normalized_bindings))

        if not isinstance(self.active_recoveries, Mapping):
            raise RegistryError(
                "invalid_registry_snapshot",
                f"snapshot.active_recoveries must be a Mapping, got {type(self.active_recoveries).__name__}.",
            )
        copied_fences: dict[ProjectId, ActiveRecoveryFence] = {}
        for project_id, fence in self.active_recoveries.items():
            if type(project_id) is not ProjectId or type(fence) is not ActiveRecoveryFence:
                raise RegistryError(
                    "invalid_registry_snapshot",
                    "snapshot.active_recoveries must map ProjectId -> ActiveRecoveryFence.",
                )
            copied_fences[project_id] = fence
        object.__setattr__(self, "active_recoveries", MappingProxyType(copied_fences))
        if not isinstance(self.confirmed_recoveries, Mapping):
            raise RegistryError(
                "invalid_registry_snapshot",
                f"snapshot.confirmed_recoveries must be a Mapping, got {type(self.confirmed_recoveries).__name__}.",
            )
        copied_confirmed: dict[OperationId, ConfirmedRecoveryRecord] = {}
        for op_id, rec in self.confirmed_recoveries.items():
            if type(op_id) is not OperationId or type(rec) is not ConfirmedRecoveryRecord or rec.operation_id != op_id:
                raise RegistryError(
                    "invalid_registry_snapshot",
                    "snapshot.confirmed_recoveries must map OperationId -> matching ConfirmedRecoveryRecord.",
                )
            copied_confirmed[op_id] = rec
        if len(copied_confirmed) > MAX_CONFIRMED_RECOVERIES:
            raise RegistryError(
                "confirmed_recoveries_limit_exceeded",
                f"confirmed_recoveries exceeds cap ({len(copied_confirmed)} > {MAX_CONFIRMED_RECOVERIES}).",
            )
        object.__setattr__(self, "confirmed_recoveries", MappingProxyType(copied_confirmed))

    def to_dict(self) -> dict[str, object]:
        """Serialize to canonical JSON-compatible dictionary."""
        out: dict[str, object] = {
            "schema_version": MACHINE_SCHEMA_VERSION,
            "revision": self.revision.value,
            "bindings": [binding.to_dict() for binding in self.bindings],
            "active_recoveries": {
                project_id.value: fence.to_dict()
                for project_id, fence in sorted(self.active_recoveries.items(), key=lambda pair: pair[0].value)
            },
        }
        if self.confirmed_recoveries:
            out["confirmed_recoveries"] = {
                op_id.value: rec.to_dict()
                for op_id, rec in sorted(self.confirmed_recoveries.items(), key=lambda pair: pair[0].value)
            }
        return out

    @classmethod
    def from_dict(cls, data: object) -> RegistrySnapshot:
        """Strictly validate and parse a ``projects-registry.json`` mapping."""
        mapping = _validate_exact_keys(data, _REGISTRY_KEYS, "projects_registry", optional=_REGISTRY_OPTIONAL_KEYS)
        try:
            schema_version = require_strict_int(mapping["schema_version"], "registry.schema_version", min_value=1)
            revision_int = require_strict_int(mapping["revision"], "registry.revision", min_value=0)
        except ValidationError as exc:
            raise RegistryError("invalid_registry_record", exc.message) from exc
        if schema_version != MACHINE_SCHEMA_VERSION:
            raise RegistryError(
                "invalid_registry_schema_version",
                f"registry.schema_version must be {MACHINE_SCHEMA_VERSION}, got {schema_version}.",
            )
        raw_bindings = mapping["bindings"]
        if not isinstance(raw_bindings, list):
            raise RegistryError(
                "invalid_registry_record",
                f"registry.bindings must be a list, got {type(raw_bindings).__name__}.",
            )
        bindings = tuple(ProjectBinding.from_dict(item) for item in raw_bindings)

        raw_recoveries = mapping["active_recoveries"]
        if not isinstance(raw_recoveries, Mapping):
            raise RegistryError(
                "invalid_registry_record",
                f"registry.active_recoveries must be an object, got {type(raw_recoveries).__name__}.",
            )
        active_recoveries: dict[ProjectId, ActiveRecoveryFence] = {}
        for raw_pid, raw_fence in raw_recoveries.items():
            try:
                pid = ProjectId(raw_pid)
            except ValidationError as exc:
                raise RegistryError("invalid_registry_record", exc.message) from exc
            active_recoveries[pid] = ActiveRecoveryFence.from_dict(raw_fence)

        confirmed_recoveries: dict[OperationId, ConfirmedRecoveryRecord] = {}
        if "confirmed_recoveries" in mapping:
            raw_confirmed = mapping["confirmed_recoveries"]
            if not isinstance(raw_confirmed, Mapping):
                raise RegistryError(
                    "invalid_registry_record",
                    f"registry.confirmed_recoveries must be an object, got {type(raw_confirmed).__name__}.",
                )
            for raw_op_id, raw_rec in raw_confirmed.items():
                try:
                    op_id = OperationId(raw_op_id)
                except ValidationError as exc:
                    raise RegistryError("invalid_registry_record", exc.message) from exc
                rec = ConfirmedRecoveryRecord.from_dict(raw_rec)
                if rec.operation_id != op_id:
                    raise RegistryError(
                        "invalid_confirmed_recovery",
                        f"confirmed_recoveries key {op_id.value!r} does not match record {rec.operation_id.value!r}.",
                    )
                confirmed_recoveries[op_id] = rec

        return cls(
            revision=Revision(revision_int),
            bindings=bindings,
            active_recoveries=MappingProxyType(active_recoveries),
            confirmed_recoveries=MappingProxyType(confirmed_recoveries),
        )


def _stat_witness(st: os.stat_result) -> tuple[int, int, int, int]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _empty_snapshot() -> RegistrySnapshot:
    return RegistrySnapshot(revision=Revision(0), bindings=(), active_recoveries=MappingProxyType({}))


def _normalize_selector_path(selector: str | Path, *, cwd: Path | None) -> str | None:
    raw = os.fspath(selector) if isinstance(selector, Path) else selector
    if type(raw) is not str or not raw or "\x00" in raw:
        return None
    if posixpath.isabs(raw):
        joined = raw
    else:
        base = os.getcwd() if cwd is None else os.fspath(cwd)
        joined = posixpath.join(base, raw)
    normalized = posixpath.normpath(joined)
    if normalized.startswith("//"):
        normalized = "/" + normalized.lstrip("/")
    return normalized


def _binding_identity_tuple(
    binding: ProjectBinding,
) -> tuple[RuntimeId, ProjectId, str, MachineName, Incarnation, bool]:
    return (
        binding.runtime_id,
        binding.project_id,
        binding.shared_root,
        binding.machine_name,
        binding.binding_generation,
        binding.enabled,
    )


def _with_shared_root(binding: ProjectBinding, canonical_shared_root: str) -> ProjectBinding:
    if binding.shared_root == canonical_shared_root:
        return binding
    return ProjectBinding(
        project_id=binding.project_id,
        shared_root=canonical_shared_root,
        machine_name=binding.machine_name,
        enabled=binding.enabled,
        binding_generation=binding.binding_generation,
        runtime_id=binding.runtime_id,
        runtime_root=binding.runtime_root,
        recovery_operation_id=binding.recovery_operation_id,
        recovery_previous_generation=binding.recovery_previous_generation,
        recovery_confirmed_at=binding.recovery_confirmed_at,
    )


class ProjectRegistry:
    """Single authoritative store for ``projects-registry.json`` (Rank 30; zero ``inventory.json``)."""

    def __init__(self, paths: MachinePaths) -> None:
        self._paths = paths
        self._lock_hierarchy = LockHierarchy()
        self._cached_witness: tuple[int, int, int, int] | None = None
        self._cached_snapshot: RegistrySnapshot | None = None

    @property
    def paths(self) -> MachinePaths:
        return self._paths

    def _lock_key(self) -> LockKey:
        return LockKey("local", int(LocalRegistryLockRank.REGISTRY), self._paths.registry_lock)

    def _inventory_lock_key(self) -> LockKey:
        return LockKey("local", int(LocalRegistryLockRank.INVENTORY), self._paths.root / "projects-inventory.lock")

    def _lifecycle_lock_key(self) -> LockKey:
        return LockKey("local", 15, self._paths.agent_lifecycle_lock)

    def _held_local_modes(self) -> dict[str, str]:
        return {k.canonical_path: mode for k, mode in self._lock_hierarchy.held_locks() if k.domain == "local"}

    def _lstat_witness(self) -> tuple[int, int, int, int] | None:
        try:
            st = os.lstat(self._paths.projects_registry_file)
        except (FileNotFoundError, NotADirectoryError):
            return None
        except OSError as exc:
            raise RegistryError(
                "registry_stat_failed", f"Failed to stat {self._paths.projects_registry_file}: {exc}"
            ) from exc
        if stat.S_ISLNK(st.st_mode):
            raise RegistryError(
                "registry_corrupt",
                f"Registry file must not be a symlink: {self._paths.projects_registry_file}",
            )
        if not stat.S_ISREG(st.st_mode):
            raise RegistryError(
                "registry_corrupt",
                f"Registry file is not a regular file: {self._paths.projects_registry_file}",
            )
        return _stat_witness(st)

    def _read_file_snapshot(self) -> RegistrySnapshot:
        try:
            raw = read_json_limited(
                self._paths.projects_registry_file,
                max_bytes=REGISTRY_MAX_BYTES,
                record_type="projects_registry",
            )
        except (FileNotFoundError, NotADirectoryError):
            return _empty_snapshot()
        except (SymlinkRejectedError, InvalidFileTypeError, RecordSizeError, StrictJsonError, OSError) as exc:
            raise RegistryError(
                "registry_corrupt",
                f"Failed to read {self._paths.projects_registry_file}: {exc}",
            ) from exc
        return RegistrySnapshot.from_dict(raw)

    def load_snapshot(self) -> RegistrySnapshot:
        """Read ``projects-registry.json`` using stat-witness caching (read-only, zero lock creation)."""
        witness = self._lstat_witness()
        if witness is None:
            snapshot = _empty_snapshot()
            self._cached_witness = None
            self._cached_snapshot = snapshot
            return snapshot
        if self._cached_snapshot is not None and self._cached_witness == witness:
            return self._cached_snapshot
        snapshot = self._read_file_snapshot()
        self._cached_witness = witness
        self._cached_snapshot = snapshot
        return snapshot

    def load_uncached(self) -> RegistrySnapshot:
        """Read ``projects-registry.json`` with double-stat consistency checks (read-only, zero lock creation)."""
        for _ in range(_DOUBLE_STAT_ATTEMPTS):
            before = self._lstat_witness()
            if before is None:
                snapshot = _empty_snapshot()
                after = self._lstat_witness()
                if after is None:
                    self._cached_witness = None
                    self._cached_snapshot = snapshot
                    return snapshot
                continue
            snapshot = self._read_file_snapshot()
            after = self._lstat_witness()
            if before == after:
                self._cached_witness = after
                self._cached_snapshot = snapshot
                return snapshot
        raise RegistryError(
            "registry_concurrent_mutation",
            f"Registry file changed repeatedly during uncached read: {self._paths.projects_registry_file}",
            retryable=True,
        )

    def resolve_selector(
        self,
        snapshot: RegistrySnapshot,
        selector: str | Path,
        *,
        cwd: Path | None = None,
    ) -> ProjectBinding:
        """Match a binding by ``project_id`` or lexical canonical ``shared_root`` path."""
        if type(selector) is str:
            for binding in snapshot.bindings:
                if binding.project_id.value == selector:
                    return binding
        candidates = _selector_candidates(selector, cwd=cwd)
        if candidates:
            matches = [binding for binding in snapshot.bindings if binding.shared_root in candidates]
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                raise RegistryError("ambiguous_selector", f"Selector matched multiple bindings: {selector!r}.")
        raise RegistryError("project_not_found", f"No project binding matches selector: {selector!r}.")

    def _inventory_file(self) -> Path:
        return self._paths.root / "projects-inventory.json"

    def _acquire_mutation_guards(self, *, blocking: bool) -> Any:
        """Acquire ``lifecycle (15) -> inventory (25) -> registry (30)`` without re-locking held keys."""
        from contextlib import ExitStack, contextmanager

        @contextmanager
        def _ctx():
            held_modes = self._held_local_modes()
            guard_keys = (
                ("lifecycle", self._lifecycle_lock_key()),
                ("inventory", self._inventory_lock_key()),
                ("registry", self._lock_key()),
            )
            seen_missing = False
            for _, key in guard_keys:
                mode = held_modes.get(key.canonical_path)
                if mode is None:
                    seen_missing = True
                    continue
                if mode != "exclusive":
                    raise RegistryError(
                        "incompatible_lock_mode",
                        f"Pre-held mutation guard {key.canonical_path} must be exclusive, got {mode!r}.",
                    )
                if seen_missing:
                    raise RegistryError(
                        "invalid_lock_order",
                        f"Cannot acquire lower-ranked guard after higher-ranked lock {key.canonical_path} is already held.",
                    )
            with ExitStack() as stack:
                for lock_name, key in guard_keys:
                    if key.canonical_path not in held_modes:
                        acq = stack.enter_context(self._lock_hierarchy.exclusive(key, blocking=blocking, create=True))
                        if not acq.acquired:
                            yield BusyLockYield(lock_name=lock_name)
                            return
                yield None

        return _ctx()

    def load_inventory(self) -> dict[str, Any]:
        """Read and fully validate saved project inventory (version 2) without creating locks."""
        inv_path = self._inventory_file()
        try:
            raw = read_json_limited(inv_path, max_bytes=REGISTRY_MAX_BYTES, record_type="projects_inventory")
        except (FileNotFoundError, NotADirectoryError):
            return {"schema_version": 2, "revision": 0, "entries": []}
        except (SymlinkRejectedError, InvalidFileTypeError, RecordSizeError, StrictJsonError, OSError) as exc:
            raise RegistryError("inventory_corrupt", f"Failed to read {inv_path}: {exc}") from exc
        return _validate_inventory_payload(raw, inv_path)

    def _write_inventory(self, inv: Mapping[str, Any]) -> None:
        ensure_directory(self._paths.root, mode=0o755)
        atomic_replace_json(self._inventory_file(), dict(inv), max_bytes=REGISTRY_MAX_BYTES, mode=0o644)
        fsync_directory(self._paths.root)

    def _committed_mirror_error(
        self,
        *,
        action: str,
        project_id: ProjectId,
        registry_revision: int,
        exc: BaseException,
    ) -> RegistryError:
        return RegistryError(
            "inventory_mirror_incomplete",
            f"Registry committed {action} at revision {registry_revision}, but inventory mirror failed: {exc}",
            details={
                "registry_committed": True,
                "project_id": project_id.value,
                "registry_revision": registry_revision,
            },
        )

    def _validate_inventory_membership(
        self,
        inv: Mapping[str, Any],
        project_id: ProjectId,
        shared_root: str,
        *,
        allow_create: bool,
    ) -> int | None:
        entries = inv["entries"]
        for idx, entry in enumerate(entries):
            if entry["project_id"] == project_id.value:
                if entry["shared_root"] != shared_root:
                    raise RegistryError(
                        "inventory_root_conflict",
                        f"Inventory entry for {project_id.value!r} has conflicting root "
                        f"{entry['shared_root']!r} != {shared_root!r}.",
                    )
                return idx
            if entry["shared_root"] == shared_root:
                raise RegistryError(
                    "inventory_root_conflict",
                    f"Inventory root {shared_root!r} already belongs to {entry['project_id']!r}.",
                )
        if not allow_create:
            raise RegistryError(
                "inventory_missing_entry",
                f"Missing exact inventory entry for live binding {project_id.value!r} ({shared_root!r}).",
            )
        return None

    def _create_inventory_entry_locked(
        self,
        inv: Mapping[str, Any],
        project_id: ProjectId,
        shared_root: str,
        enabled: bool,
    ) -> None:
        try:
            entries = list(inv["entries"])
            entries.append({"project_id": project_id.value, "shared_root": shared_root, "enabled": enabled})
            entries.sort(key=lambda e: e["project_id"])
            self._write_inventory({"schema_version": 2, "revision": inv["revision"] + 1, "entries": entries})
        except (RegistryError, StorageError, OSError) as exc:
            if isinstance(exc, RegistryError):
                raise
            raise RegistryError("inventory_mirror_incomplete", f"Inventory mirror failed: {exc}") from exc

    def _update_inventory_enabled_locked(
        self,
        inv: Mapping[str, Any],
        found_idx: int,
        project_id: ProjectId,
        enabled: bool,
        *,
        registry_revision: int,
    ) -> None:
        entries = list(inv["entries"])
        if entries[found_idx]["enabled"] is enabled:
            return
        try:
            updated = dict(entries[found_idx])
            updated["enabled"] = enabled
            entries[found_idx] = updated
            self._write_inventory({"schema_version": 2, "revision": inv["revision"] + 1, "entries": entries})
        except (RegistryError, StorageError, OSError) as exc:
            raise self._committed_mirror_error(
                action="update", project_id=project_id, registry_revision=registry_revision, exc=exc
            ) from exc

    def _remove_inventory_entry_locked(
        self,
        inv: Mapping[str, Any],
        found_idx: int,
        project_id: ProjectId,
        *,
        registry_revision: int,
    ) -> None:
        try:
            entries = list(inv["entries"])
            del entries[found_idx]
            self._write_inventory({"schema_version": 2, "revision": inv["revision"] + 1, "entries": entries})
        except (RegistryError, StorageError, OSError) as exc:
            raise self._committed_mirror_error(
                action="removal", project_id=project_id, registry_revision=registry_revision, exc=exc
            ) from exc

    def _reconcile_inventory_locked(
        self,
        current: RegistrySnapshot,
        inv: Mapping[str, Any],
    ) -> tuple[dict[str, Any], list[str], dict[tuple[str, str], int]]:
        by_key = {(e["project_id"], e["shared_root"]): idx for idx, e in enumerate(inv["entries"])}
        entries = list(inv["entries"])
        repaired: list[str] = []
        for binding in current.bindings:
            idx = by_key.get((binding.project_id.value, binding.shared_root))
            if idx is None:
                raise RegistryError(
                    "inventory_missing_entry",
                    f"Missing exact inventory entry for live binding {binding.project_id.value!r} "
                    f"({binding.shared_root!r}).",
                )
            if entries[idx]["enabled"] is not binding.enabled:
                updated = dict(entries[idx])
                updated["enabled"] = binding.enabled
                entries[idx] = updated
                repaired.append(binding.project_id.value)
        if repaired:
            reconciled = {"schema_version": 2, "revision": inv["revision"] + 1, "entries": entries}
            self._write_inventory(reconciled)
            return reconciled, repaired, by_key
        return dict(inv), repaired, by_key

    def _assert_registry_not_lost(self, inv: Mapping[str, Any]) -> None:
        """Fail closed when ``projects-registry.json`` is missing while inventory records exist."""
        if self._lstat_witness() is None and inv.get("entries"):
            raise RegistryError(
                "binding_registry_lost",
                (
                    f"Machine registry file is missing ({self._paths.projects_registry_file}) "
                    "while saved project inventory has recorded entries; refusing to replay "
                    "potentially stale inventory enablement."
                ),
                details={
                    "registry_path": str(self._paths.projects_registry_file),
                    "inventory_path": str(self._inventory_file()),
                    "inventory_entry_count": len(inv["entries"]),
                },
            )

    def reconcile_inventory_from_registry(self, *, blocking: bool = True) -> dict[str, Any] | BusyLockYield:
        """Repair exact live bindings' ``enabled`` field in inventory from fresh registry evidence."""
        with self._acquire_mutation_guards(blocking=blocking) as busy:
            if busy is not None:
                return busy
            inv = self.load_inventory()
            self._assert_registry_not_lost(inv)
            current = self.load_uncached()
            reconciled, repaired, _ = self._reconcile_inventory_locked(current, inv)
            return {"repaired": repaired, "inventory_revision": reconciled["revision"]}

    def remove_inventory_entry(
        self,
        selector: str | Path,
        *,
        cwd: Path | None = None,
        blocking: bool = True,
    ) -> dict[str, Any] | BusyLockYield:
        """Remove an inventory-only entry under ``lifecycle -> inventory -> registry`` guards."""
        with self._acquire_mutation_guards(blocking=blocking) as busy:
            if busy is not None:
                return busy
            inv = self.load_inventory()
            self._assert_registry_not_lost(inv)
            current = self.load_uncached()
            candidates = _selector_candidates(selector, cwd=cwd)
            matched: list[dict[str, Any]] = []
            remaining: list[dict[str, Any]] = []
            for entry in inv["entries"]:
                if (type(selector) is str and entry["project_id"] == selector) or (entry["shared_root"] in candidates):
                    matched.append(entry)
                else:
                    remaining.append(entry)
            if not matched:
                raise RegistryError("project_not_found", f"No project entry matches selector: {selector!r}.")
            if len(matched) > 1:
                raise RegistryError("ambiguous_selector", f"Selector matched multiple entries: {selector!r}.")
            target_pid = matched[0]["project_id"]
            if any(b.project_id.value == target_pid for b in current.bindings):
                raise RegistryError(
                    "binding_still_active",
                    f"Cannot remove inventory entry {target_pid!r} while a live registry binding exists.",
                )
            self._write_inventory({"schema_version": 2, "revision": inv["revision"] + 1, "entries": remaining})
            return matched[0]

    def _check_expected_revision(self, actual: Revision, expected: ExpectedRevision | None) -> None:
        if expected is None:
            return
        if type(expected) is not ExpectedRevision:
            raise RegistryError(
                "invalid_expected_revision",
                f"Expected ExpectedRevision or None, got {type(expected).__name__}.",
            )
        if not expected.matches(actual):
            raise RegistryError(
                MachineReasonCode.CAS_CONFLICT.value,
                f"Registry revision conflict: expected {expected.value.value}, actual {actual.value}.",
                reason=MachineReasonCode.CAS_CONFLICT.to_reason_ref(),
                details={"expected_revision": expected.value.value, "actual_revision": actual.value},
            )

    def _assert_no_active_recovery(self, snapshot: RegistrySnapshot, project_id: ProjectId) -> None:
        fence = snapshot.active_recoveries.get(project_id)
        if fence is not None:
            raise RecoveryMutationBlocked(
                MachineReasonCode.RECOVERY_ACTIVE.value,
                (
                    f"Binding mutation blocked for project {project_id.value!r}: "
                    f"active recovery {fence.operation_id.value!r} in phase {fence.phase!r}."
                ),
                reason=MachineReasonCode.RECOVERY_ACTIVE.to_reason_ref(),
                details={
                    "project_id": project_id.value,
                    "operation_id": fence.operation_id.value,
                    "phase": fence.phase,
                },
            )

    def _write_snapshot(self, snapshot: RegistrySnapshot) -> None:
        try:
            ensure_directory(self._paths.root, mode=0o755)
            payload = snapshot.to_dict()
        except RegistryError:
            raise
        except Exception as exc:
            raise RegistryError(
                "registry_write_failed",
                f"Failed to prepare registry snapshot: {exc}",
                details={"publication_stage": "pre_replace", "error_type": type(exc).__name__},
            ) from exc
        try:
            atomic_replace_json(
                self._paths.projects_registry_file,
                payload,
                max_bytes=REGISTRY_MAX_BYTES,
                mode=0o644,
            )
        except AtomicReplaceError as exc:
            pub_stage = "pre_replace" if exc.stage == "pre_replace" else "post_replace_uncertain"
            raise RegistryError(
                "registry_write_failed",
                f"Failed to replace registry snapshot ({exc.stage}): {exc}",
                details={
                    "publication_stage": pub_stage,
                    "atomic_replace_stage": exc.stage,
                    "error_type": type(exc).__name__,
                },
            ) from exc
        except (RecordSizeError, StrictJsonError, SymlinkRejectedError, InvalidFileTypeError) as exc:
            raise RegistryError(
                "registry_write_failed",
                f"Failed to serialize or validate registry snapshot: {exc}",
                details={"publication_stage": "pre_replace", "error_type": type(exc).__name__},
            ) from exc
        except OSError as exc:
            raise RegistryError(
                "registry_write_failed",
                f"Uncertain failure replacing registry snapshot: {exc}",
                details={"publication_stage": "post_replace_uncertain", "error_type": type(exc).__name__},
            ) from exc
        try:
            fsync_directory(self._paths.root)
        except OSError as exc:
            raise RegistryError(
                "registry_write_failed",
                f"Failed to fsync registry directory after replacement: {exc}",
                details={"publication_stage": "post_replace_uncertain", "error_type": type(exc).__name__},
            ) from exc
        self._cached_witness = self._lstat_witness()
        self._cached_snapshot = snapshot

    def _assert_binding_runtime_current(self, binding: ProjectBinding) -> None:
        tx_path = self._paths.replacement_transaction_file
        try:
            os.lstat(tx_path)
        except (FileNotFoundError, NotADirectoryError):
            pass
        except OSError as exc:
            raise RegistryError(
                "identity_replacement_active",
                f"Cannot verify replacement transaction state at {tx_path}: {exc}",
            ) from exc
        else:
            raise RegistryError(
                "identity_replacement_active",
                f"Cannot mutate registry while identity replacement is active ({tx_path}).",
                reason=MachineReasonCode.CAS_CONFLICT.to_reason_ref(),
            )
        identity_store = MachineIdentity(self._paths)
        try:
            id_record = identity_store.load_readonly()
            gen_record = identity_store.load_current_generation_readonly()
        except MachineIdentityError as exc:
            raise RegistryError(exc.code, exc.message, details=exc.details) from exc
        if id_record is None:
            raise RegistryError(
                "identity_missing",
                f"Machine identity is required before mutating registry ({self._paths.identity_file}).",
                reason=MachineReasonCode.CAS_CONFLICT.to_reason_ref(),
            )
        if gen_record is None:
            raise RegistryError(
                "current_generation_missing",
                f"Current generation record is required before mutating registry ({self._paths.current_generation_file}).",
                reason=MachineReasonCode.CAS_CONFLICT.to_reason_ref(),
            )
        if gen_record.runtime_id != id_record.runtime_id:
            raise RegistryError(
                MachineReasonCode.CAS_CONFLICT.value,
                (
                    f"current-generation.json runtime_id {gen_record.runtime_id.value!r} does not match "
                    f"identity.json runtime_id {id_record.runtime_id.value!r}."
                ),
                reason=MachineReasonCode.CAS_CONFLICT.to_reason_ref(),
                details={
                    "identity_runtime_id": id_record.runtime_id.value,
                    "current_generation_runtime_id": gen_record.runtime_id.value,
                },
            )
        if id_record.runtime_id != binding.runtime_id:
            raise RegistryError(
                MachineReasonCode.CAS_CONFLICT.value,
                (
                    f"Binding runtime_id {binding.runtime_id.value!r} does not match current "
                    f"machine identity {id_record.runtime_id.value!r}."
                ),
                reason=MachineReasonCode.CAS_CONFLICT.to_reason_ref(),
                details={
                    "expected_runtime_id": id_record.runtime_id.value,
                    "binding_runtime_id": binding.runtime_id.value,
                },
            )

    def _assert_expected_binding_match(
        self,
        actual: ProjectBinding,
        expected: ProjectBinding | None,
        project_id: ProjectId,
    ) -> None:
        if expected is None:
            return
        if type(expected) is not ProjectBinding:
            raise RegistryError(
                "invalid_project_binding",
                f"Expected ProjectBinding or None, got {type(expected).__name__}.",
            )
        if _binding_identity_tuple(actual) != _binding_identity_tuple(expected):
            raise RegistryError(
                MachineReasonCode.CAS_CONFLICT.value,
                f"Binding identity conflict for {project_id.value!r}.",
                reason=MachineReasonCode.CAS_CONFLICT.to_reason_ref(),
                details={
                    "project_id": project_id.value,
                    "expected_runtime_id": expected.runtime_id.value,
                    "actual_runtime_id": actual.runtime_id.value,
                    "expected_generation": expected.binding_generation.value,
                    "actual_generation": actual.binding_generation.value,
                },
            )

    def upsert_binding(
        self,
        binding: ProjectBinding,
        *,
        expected_revision: ExpectedRevision | None = None,
        expected_prior_binding: ProjectBinding | None = None,
        expect_absent: bool = False,
        preserve_existing_enabled: bool = False,
        require_existing_inventory: bool = False,
        blocking: bool = True,
    ) -> RegistrySnapshot | BusyLockYield:
        """Validate zero-symlink canonical ``shared_root`` and upsert a binding under ordered guards."""
        if type(binding) is not ProjectBinding:
            raise RegistryError(
                "invalid_project_binding",
                f"Expected ProjectBinding, got {type(binding).__name__}.",
            )
        if expected_prior_binding is not None and type(expected_prior_binding) is not ProjectBinding:
            raise RegistryError(
                "invalid_project_binding",
                f"Expected ProjectBinding or None for expected_prior_binding, got {type(expected_prior_binding).__name__}.",
            )
        try:
            require_strict_bool(expect_absent, "expect_absent")
        except ValidationError as exc:
            raise RegistryError("invalid_expect_absent", exc.message) from exc
        if expect_absent and expected_prior_binding is not None:
            raise RegistryError(
                "invalid_expected_binding",
                "Cannot specify both expect_absent=True and expected_prior_binding.",
            )
        canonical_root = validate_canonical_shared_root(binding.shared_root)
        normalized = _with_shared_root(binding, canonical_root)

        with self._acquire_mutation_guards(blocking=blocking) as busy:
            if busy is not None:
                return busy
            current = self.load_uncached()
            self._check_expected_revision(current.revision, expected_revision)
            self._assert_no_active_recovery(current, normalized.project_id)
            self._assert_binding_runtime_current(normalized)

            remaining: list[ProjectBinding] = []
            existing_match: ProjectBinding | None = None
            for existing in current.bindings:
                if existing.project_id == normalized.project_id:
                    existing_match = existing
                    continue
                if existing.shared_root == normalized.shared_root:
                    raise RegistryError(
                        "duplicate_shared_root",
                        (
                            f"shared_root {normalized.shared_root!r} is already bound to "
                            f"project {existing.project_id.value!r}."
                        ),
                    )
                remaining.append(existing)
            if expect_absent and existing_match is not None:
                raise RegistryError(
                    MachineReasonCode.CAS_CONFLICT.value,
                    f"Binding already exists for project {normalized.project_id.value!r}.",
                    reason=MachineReasonCode.CAS_CONFLICT.to_reason_ref(),
                )
            if expected_prior_binding is not None:
                if existing_match is None:
                    raise RegistryError(
                        MachineReasonCode.CAS_CONFLICT.value,
                        f"Expected prior binding for project {normalized.project_id.value!r} is absent.",
                        reason=MachineReasonCode.CAS_CONFLICT.to_reason_ref(),
                    )
                self._assert_expected_binding_match(
                    existing_match,
                    expected_prior_binding,
                    normalized.project_id,
                )
            if (
                preserve_existing_enabled
                and existing_match is not None
                and existing_match.enabled != normalized.enabled
            ):
                normalized = ProjectBinding(
                    project_id=normalized.project_id,
                    shared_root=normalized.shared_root,
                    machine_name=normalized.machine_name,
                    enabled=existing_match.enabled,
                    binding_generation=normalized.binding_generation,
                    runtime_id=normalized.runtime_id,
                    runtime_root=normalized.runtime_root,
                    recovery_operation_id=normalized.recovery_operation_id,
                    recovery_previous_generation=normalized.recovery_previous_generation,
                    recovery_confirmed_at=normalized.recovery_confirmed_at,
                )
            remaining.append(normalized)
            remaining.sort(key=lambda item: item.project_id.value)
            next_snapshot = RegistrySnapshot(
                revision=current.revision.next(),
                bindings=tuple(remaining),
                active_recoveries=current.active_recoveries,
                confirmed_recoveries=current.confirmed_recoveries,
            )
            allow_create = existing_match is None and not require_existing_inventory
            inv_pre = self.load_inventory()
            inv_pre, _, _ = self._reconcile_inventory_locked(current, inv_pre)
            found_idx = self._validate_inventory_membership(
                inv_pre, normalized.project_id, normalized.shared_root, allow_create=allow_create
            )
            if found_idx is None:
                if self._lstat_witness() is None:
                    self._write_snapshot(_empty_snapshot())
                self._create_inventory_entry_locked(
                    inv_pre, normalized.project_id, normalized.shared_root, normalized.enabled
                )
                self._write_snapshot(next_snapshot)
            else:
                self._write_snapshot(next_snapshot)
                self._update_inventory_enabled_locked(
                    inv_pre,
                    found_idx,
                    normalized.project_id,
                    normalized.enabled,
                    registry_revision=next_snapshot.revision.value,
                )
            return next_snapshot

    def set_enabled(
        self,
        project_id: ProjectId,
        enabled: bool,
        *,
        expected_machine_name: MachineName,
        expected_revision: ExpectedRevision | None = None,
        expected_binding: ProjectBinding | None = None,
        blocking: bool = True,
    ) -> tuple[RegistrySnapshot, ProjectBinding] | BusyLockYield:
        """Enable or disable a binding under Rank 30 after checking recovery fence and ``machine_name``."""
        if type(project_id) is not ProjectId:
            raise RegistryError("invalid_project_id", f"Expected ProjectId, got {type(project_id).__name__}.")
        try:
            require_strict_bool(enabled, "enabled")
        except ValidationError as exc:
            raise RegistryError("invalid_enabled_flag", exc.message) from exc
        if type(expected_machine_name) is not MachineName:
            raise RegistryError(
                "invalid_machine_name",
                f"Expected MachineName, got {type(expected_machine_name).__name__}.",
            )
        if expected_binding is not None and type(expected_binding) is not ProjectBinding:
            raise RegistryError(
                "invalid_project_binding",
                f"Expected ProjectBinding or None, got {type(expected_binding).__name__}.",
            )

        with self._acquire_mutation_guards(blocking=blocking) as busy:
            if busy is not None:
                return busy
            current = self.load_uncached()
            self._check_expected_revision(current.revision, expected_revision)
            self._assert_no_active_recovery(current, project_id)

            found: ProjectBinding | None = None
            remaining: list[ProjectBinding] = []
            for existing in current.bindings:
                if existing.project_id == project_id:
                    found = existing
                else:
                    remaining.append(existing)
            if found is None:
                raise RegistryError("project_not_found", f"Project binding not found: {project_id.value!r}.")
            self._assert_expected_binding_match(found, expected_binding, project_id)
            if found.machine_name != expected_machine_name:
                raise RegistryError(
                    MachineReasonCode.NAME_MISMATCH.value,
                    (
                        f"Binding machine_name mismatch for {project_id.value!r}: "
                        f"expected {expected_machine_name.value!r}, actual {found.machine_name.value!r}."
                    ),
                    reason=MachineReasonCode.NAME_MISMATCH.to_reason_ref(),
                )
            updated = ProjectBinding(
                project_id=found.project_id,
                shared_root=found.shared_root,
                machine_name=found.machine_name,
                enabled=enabled,
                binding_generation=found.binding_generation,
                runtime_id=found.runtime_id,
                runtime_root=found.runtime_root,
                recovery_operation_id=found.recovery_operation_id,
                recovery_previous_generation=found.recovery_previous_generation,
                recovery_confirmed_at=found.recovery_confirmed_at,
            )
            remaining.append(updated)
            remaining.sort(key=lambda item: item.project_id.value)
            next_snapshot = RegistrySnapshot(
                revision=current.revision.next(),
                bindings=tuple(remaining),
                active_recoveries=current.active_recoveries,
                confirmed_recoveries=current.confirmed_recoveries,
            )
            inv_pre = self.load_inventory()
            inv_pre, _, by_key = self._reconcile_inventory_locked(current, inv_pre)
            found_idx = by_key[(updated.project_id.value, updated.shared_root)]
            self._write_snapshot(next_snapshot)
            self._update_inventory_enabled_locked(
                inv_pre,
                found_idx,
                updated.project_id,
                updated.enabled,
                registry_revision=next_snapshot.revision.value,
            )
            return next_snapshot, updated

    def remove_binding(
        self,
        project_id: ProjectId,
        *,
        blocker_probe: Callable[[ProjectId], Sequence[ReasonRef]] | None = None,
        binding_blocker_probe: Callable[[ProjectBinding], Sequence[ReasonRef]] | None = None,
        extra_blockers: Sequence[ReasonRef] = (),
        expected_revision: ExpectedRevision | None = None,
        expected_binding: ProjectBinding | None = None,
        blocking: bool = True,
    ) -> tuple[RegistrySnapshot, ProjectBinding] | BusyLockYield:
        """Remove a binding under ordered guards after checking recovery fences and blockers."""
        if type(project_id) is not ProjectId:
            raise RegistryError("invalid_project_id", f"Expected ProjectId, got {type(project_id).__name__}.")
        if expected_binding is not None and type(expected_binding) is not ProjectBinding:
            raise RegistryError(
                "invalid_project_binding",
                f"Expected ProjectBinding or None, got {type(expected_binding).__name__}.",
            )

        with self._acquire_mutation_guards(blocking=blocking) as busy:
            if busy is not None:
                return busy
            current = self.load_uncached()
            self._check_expected_revision(current.revision, expected_revision)
            self._assert_no_active_recovery(current, project_id)

            found: ProjectBinding | None = None
            remaining: list[ProjectBinding] = []
            for existing in current.bindings:
                if existing.project_id == project_id:
                    found = existing
                else:
                    remaining.append(existing)
            if found is None:
                raise RegistryError("project_not_found", f"Project binding not found: {project_id.value!r}.")
            self._assert_expected_binding_match(found, expected_binding, project_id)

            probed_by_id = tuple(blocker_probe(project_id)) if blocker_probe is not None else ()
            probed_by_binding = tuple(binding_blocker_probe(found)) if binding_blocker_probe is not None else ()
            blockers = (*probed_by_id, *probed_by_binding, *tuple(extra_blockers))
            if blockers:
                raise RegistryError(
                    "binding_has_blockers",
                    (
                        f"Cannot remove project {project_id.value!r}: "
                        f"{', '.join(f'{r.namespace}:{r.code}' for r in blockers)}."
                    ),
                    reason=blockers[0],
                    details={"blockers": tuple(f"{r.namespace}:{r.code}" for r in blockers)},
                )
            next_snapshot = RegistrySnapshot(
                revision=current.revision.next(),
                bindings=tuple(remaining),
                active_recoveries=current.active_recoveries,
                confirmed_recoveries=current.confirmed_recoveries,
            )
            inv_pre = self.load_inventory()
            inv_pre, _, by_key = self._reconcile_inventory_locked(current, inv_pre)
            found_idx = by_key[(found.project_id.value, found.shared_root)]
            self._write_snapshot(next_snapshot)
            self._remove_inventory_entry_locked(
                inv_pre,
                found_idx,
                found.project_id,
                registry_revision=next_snapshot.revision.value,
            )
            return next_snapshot, found

    def _validate_recovery_transition_args(
        self,
        *,
        operation_id: OperationId,
        project_id: ProjectId,
        expected_revision: ExpectedRevision,
        expected_old: ProjectBinding,
        next_binding: ProjectBinding,
        next_fence: ActiveRecoveryFence | None,
    ) -> None:
        if type(operation_id) is not OperationId:
            raise RegistryError("invalid_operation_id", f"Expected OperationId, got {type(operation_id).__name__}.")
        if type(project_id) is not ProjectId:
            raise RegistryError("invalid_project_id", f"Expected ProjectId, got {type(project_id).__name__}.")
        if type(expected_revision) is not ExpectedRevision:
            raise RegistryError(
                "invalid_expected_revision",
                f"Expected ExpectedRevision, got {type(expected_revision).__name__}.",
            )
        if type(expected_old) is not ProjectBinding or type(next_binding) is not ProjectBinding:
            raise RegistryError("invalid_project_binding", "expected_old and next_binding must be ProjectBinding.")
        if expected_old.project_id != project_id or next_binding.project_id != project_id:
            raise RegistryError("project_id_mismatch", "Recovery transition bindings must match project_id.")
        if next_fence is not None:
            if type(next_fence) is not ActiveRecoveryFence:
                raise RegistryError("invalid_recovery_fence", "next_fence must be ActiveRecoveryFence or None.")
            if next_fence.operation_id != operation_id:
                raise RegistryError(
                    "recovery_operation_mismatch",
                    "next_fence.operation_id must match operation_id.",
                )

    def _commit_recovery_transition_body(
        self,
        *,
        operation_id: OperationId,
        project_id: ProjectId,
        expected_revision: ExpectedRevision,
        expected_old: ProjectBinding,
        normalized_next: ProjectBinding,
        next_fence: ActiveRecoveryFence | None,
        confirmed_recovery: ConfirmedRecoveryRecord | None = None,
    ) -> RegistrySnapshot:
        current = self.load_uncached()
        self._check_expected_revision(current.revision, expected_revision)

        existing_fence = current.active_recoveries.get(project_id)
        if existing_fence is not None and existing_fence.operation_id != operation_id:
            raise RecoveryMutationBlocked(
                MachineReasonCode.RECOVERY_ACTIVE.value,
                (
                    f"Project {project_id.value!r} is fenced by another recovery operation "
                    f"{existing_fence.operation_id.value!r}."
                ),
                reason=MachineReasonCode.RECOVERY_ACTIVE.to_reason_ref(),
            )

        found: ProjectBinding | None = None
        remaining: list[ProjectBinding] = []
        for existing in current.bindings:
            if existing.project_id == project_id:
                found = existing
            elif existing.shared_root == normalized_next.shared_root:
                raise RegistryError(
                    "duplicate_shared_root",
                    (
                        f"shared_root {normalized_next.shared_root!r} is already bound to "
                        f"project {existing.project_id.value!r}."
                    ),
                )
            else:
                remaining.append(existing)
        if found is None or found != expected_old:
            raise RegistryError(
                MachineReasonCode.CAS_CONFLICT.value,
                f"Binding CAS conflict during recovery transition for {project_id.value!r}.",
                reason=MachineReasonCode.CAS_CONFLICT.to_reason_ref(),
            )

        remaining.append(normalized_next)
        remaining.sort(key=lambda item: item.project_id.value)
        next_fences = dict(current.active_recoveries)
        if next_fence is None:
            next_fences.pop(project_id, None)
        else:
            next_fences[project_id] = next_fence

        next_rev = current.revision.next()
        next_confirmed = dict(current.confirmed_recoveries)
        if confirmed_recovery is not None:
            if type(confirmed_recovery) is not ConfirmedRecoveryRecord:
                raise RegistryError("invalid_confirmed_recovery", "Expected ConfirmedRecoveryRecord.")
            if next_fence is not None:
                raise RegistryError(
                    "invalid_confirmed_recovery",
                    "Atomic recovery confirmation must clear active_recoveries (next_fence=None).",
                )
            if (
                confirmed_recovery.operation_id != operation_id
                or confirmed_recovery.project_id != project_id
                or confirmed_recovery.successor_generation != normalized_next.binding_generation
                or confirmed_recovery.confirmed_at != normalized_next.recovery_confirmed_at
                or confirmed_recovery.registry_revision != next_rev
            ):
                raise RegistryError(
                    "invalid_confirmed_recovery",
                    "confirmed_recovery does not match atomic recovery confirmation transition.",
                )
            existing_confirmed = next_confirmed.get(operation_id)
            if existing_confirmed is not None and existing_confirmed != confirmed_recovery:
                raise RegistryError(
                    "confirmed_recovery_conflict",
                    f"Conflicting confirmed recovery record already exists for {operation_id.value!r}.",
                )
            next_confirmed[operation_id] = confirmed_recovery

        next_snapshot = RegistrySnapshot(
            revision=next_rev,
            bindings=tuple(remaining),
            active_recoveries=MappingProxyType(next_fences),
            confirmed_recoveries=MappingProxyType(next_confirmed),
        )
        self._write_snapshot(next_snapshot)
        return next_snapshot

    def mirror_recovery_binding_to_inventory_locked(
        self,
        *,
        project_id: ProjectId,
        new_shared_root: str,
        new_enabled: bool,
        registry_revision: int,
    ) -> None:
        """Mirror a committed recovery transition's ``shared_root``/``enabled`` onto ``projects-inventory.json``."""
        self._lock_hierarchy.assert_held(self._inventory_lock_key(), min_mode="exclusive")
        self._lock_hierarchy.assert_held(self._lock_key(), min_mode="exclusive")
        inv = self.load_inventory()
        entries = list(inv["entries"])
        found_idx: int | None = None
        for idx, entry in enumerate(entries):
            if entry["project_id"] == project_id.value:
                found_idx = idx
            elif entry["shared_root"] == new_shared_root:
                raise self._committed_mirror_error(
                    action="recovery",
                    project_id=project_id,
                    registry_revision=registry_revision,
                    exc=RegistryError(
                        "inventory_root_conflict",
                        f"Inventory root {new_shared_root!r} already belongs to {entry['project_id']!r}.",
                    ),
                )
        if found_idx is None:
            return
        cur_entry = entries[found_idx]
        if cur_entry["shared_root"] == new_shared_root and cur_entry["enabled"] is new_enabled:
            return
        try:
            updated = dict(cur_entry)
            updated["shared_root"] = new_shared_root
            updated["enabled"] = new_enabled
            entries[found_idx] = updated
            self._write_inventory({"schema_version": 2, "revision": inv["revision"] + 1, "entries": entries})
        except (RegistryError, StorageError, OSError) as exc:
            raise self._committed_mirror_error(
                action="recovery",
                project_id=project_id,
                registry_revision=registry_revision,
                exc=exc,
            ) from exc

    def commit_recovery_transition(
        self,
        *,
        operation_id: OperationId,
        project_id: ProjectId,
        expected_revision: ExpectedRevision,
        expected_old: ProjectBinding,
        next_binding: ProjectBinding,
        next_fence: ActiveRecoveryFence | None,
        blocking: bool = False,
    ) -> RegistrySnapshot | BusyLockYield:
        """Atomically update a binding and its ``active_recoveries`` fence in one replacement."""
        self._validate_recovery_transition_args(
            operation_id=operation_id,
            project_id=project_id,
            expected_revision=expected_revision,
            expected_old=expected_old,
            next_binding=next_binding,
            next_fence=next_fence,
        )
        normalized_next = next_binding
        if next_binding.shared_root != expected_old.shared_root:
            canonical_root = validate_canonical_shared_root(next_binding.shared_root)
            normalized_next = _with_shared_root(next_binding, canonical_root)

        with self._lock_hierarchy.exclusive(self._inventory_lock_key(), blocking=blocking, create=True) as inv_acq:
            if not inv_acq.acquired:
                return BusyLockYield(lock_name="inventory")
            with self._lock_hierarchy.exclusive(self._lock_key(), blocking=blocking, create=True) as acq:
                if not acq.acquired:
                    return BusyLockYield(lock_name="registry")
                nxt = self._commit_recovery_transition_body(
                    operation_id=operation_id,
                    project_id=project_id,
                    expected_revision=expected_revision,
                    expected_old=expected_old,
                    normalized_next=normalized_next,
                    next_fence=next_fence,
                )
                if normalized_next.shared_root != expected_old.shared_root or (
                    normalized_next.enabled is not expected_old.enabled
                ):
                    self.mirror_recovery_binding_to_inventory_locked(
                        project_id=project_id,
                        new_shared_root=normalized_next.shared_root,
                        new_enabled=normalized_next.enabled,
                        registry_revision=nxt.revision.value,
                    )
                return nxt

    def commit_recovery_transition_locked(
        self,
        *,
        operation_id: OperationId,
        project_id: ProjectId,
        expected_revision: ExpectedRevision,
        expected_old: ProjectBinding,
        next_binding: ProjectBinding,
        next_fence: ActiveRecoveryFence | None,
        verified_shared_root: VerifiedCanonicalSharedRoot | None = None,
        confirmed_recovery: ConfirmedRecoveryRecord | None = None,
    ) -> RegistrySnapshot:
        """Commit a recovery transition under caller-held Rank 30 (``REGISTRY``) without shared-root I/O."""
        self._lock_hierarchy.assert_held(self._lock_key(), min_mode="exclusive")
        self._validate_recovery_transition_args(
            operation_id=operation_id,
            project_id=project_id,
            expected_revision=expected_revision,
            expected_old=expected_old,
            next_binding=next_binding,
            next_fence=next_fence,
        )
        if next_binding.shared_root != expected_old.shared_root:
            if not _is_verified_shared_root_for(verified_shared_root, next_binding.shared_root):
                raise RegistryError(
                    MachineReasonCode.UNCANONICAL_SHARED_ROOT.value,
                    (
                        "Changing shared_root under Rank 30 requires a matching VerifiedCanonicalSharedRoot "
                        "produced outside local locks."
                    ),
                    reason=MachineReasonCode.UNCANONICAL_SHARED_ROOT.to_reason_ref(),
                )
        return self._commit_recovery_transition_body(
            operation_id=operation_id,
            project_id=project_id,
            expected_revision=expected_revision,
            expected_old=expected_old,
            normalized_next=next_binding,
            next_fence=next_fence,
            confirmed_recovery=confirmed_recovery,
        )

    def prune_confirmed_recoveries_locked(self, operation_ids: Sequence[OperationId]) -> RegistrySnapshot:
        """Compact finalized ``confirmed_recoveries`` entries under caller-held Rank 30 (``REGISTRY``)."""
        self._lock_hierarchy.assert_held(self._lock_key(), min_mode="exclusive")
        to_prune: list[OperationId] = []
        for op_id in operation_ids:
            if type(op_id) is not OperationId:
                raise RegistryError("invalid_operation_id", f"Expected OperationId, got {type(op_id).__name__}.")
            to_prune.append(op_id)
        current = self.load_uncached()
        if not to_prune or not any(op_id in current.confirmed_recoveries for op_id in to_prune):
            return current
        remaining = {op_id: rec for op_id, rec in current.confirmed_recoveries.items() if op_id not in to_prune}
        next_snapshot = RegistrySnapshot(
            revision=current.revision.next(),
            bindings=current.bindings,
            active_recoveries=current.active_recoveries,
            confirmed_recoveries=MappingProxyType(remaining),
        )
        self._write_snapshot(next_snapshot)
        return next_snapshot

    def write_replacement_snapshot_locked(
        self,
        snapshot: RegistrySnapshot,
        *,
        runtime_id: RuntimeId,
        verified_shared_roots: Mapping[ProjectId, VerifiedCanonicalSharedRoot] | None = None,
    ) -> RegistrySnapshot:
        """Persist a replacement ``projects-registry.json`` snapshot under caller-held Rank 30."""
        self._lock_hierarchy.assert_held(self._lock_key(), min_mode="exclusive")
        try:
            require_archived_replacement_transaction(self._paths, runtime_id)
        except MachineIdentityError as exc:
            raise RegistryError(exc.code, exc.message) from exc
        if type(snapshot) is not RegistrySnapshot:
            raise RegistryError(
                "invalid_registry_snapshot", f"Expected RegistrySnapshot, got {type(snapshot).__name__}."
            )
        if snapshot.active_recoveries:
            raise RegistryError(
                "replacement_snapshot_active_recoveries_forbidden",
                "Replacement registry snapshot must not carry active_recoveries.",
            )
        current = self.load_uncached()
        if current.active_recoveries:
            fenced_projects = ", ".join(sorted(pid.value for pid in current.active_recoveries))
            raise RecoveryMutationBlocked(
                MachineReasonCode.RECOVERY_ACTIVE.value,
                (
                    "Cannot overwrite projects-registry.json during replacement while active recoveries exist "
                    f"({fenced_projects})."
                ),
                reason=MachineReasonCode.RECOVERY_ACTIVE.to_reason_ref(),
            )
        for binding in snapshot.bindings:
            token = None if verified_shared_roots is None else verified_shared_roots.get(binding.project_id)
            if not _is_verified_shared_root_for(token, binding.shared_root):
                raise RegistryError(
                    MachineReasonCode.UNCANONICAL_SHARED_ROOT.value,
                    (
                        f"Binding for project {binding.project_id.value!r} requires a matching "
                        "VerifiedCanonicalSharedRoot produced outside local locks."
                    ),
                    reason=MachineReasonCode.UNCANONICAL_SHARED_ROOT.to_reason_ref(),
                )
        self._write_snapshot(snapshot)
        return snapshot


__all__ = (
    "MAX_CONFIRMED_RECOVERIES",
    "REGISTRY_MAX_BYTES",
    "ActiveRecoveryFence",
    "ConfirmedRecoveryRecord",
    "LocalRegistryLockRank",
    "ProjectBinding",
    "ProjectRegistry",
    "RegistrySnapshot",
    "VerifiedCanonicalSharedRoot",
    "validate_canonical_shared_root",
    "verify_canonical_shared_root",
)
