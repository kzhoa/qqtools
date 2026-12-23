"""Machine runtime identity and host-continuity store for ``qexp.machine``."""

from __future__ import annotations

import hashlib
import os
import secrets
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Final

from ..kernel import (
    HostId,
    QexpError,
    RuntimeId,
    ValidationError,
    format_utc_seconds,
    is_valid_utc_timestamp,
    require_bounded_utf8,
    require_strict_int,
)
from ..storage import (
    AlreadyExistsError,
    InvalidFileTypeError,
    LockHierarchy,
    LockKey,
    OsProbeError,
    RecordSizeError,
    StrictJsonError,
    SymlinkRejectedError,
    atomic_replace_json,
    create_if_absent_json,
    ensure_directory,
    fsync_directory,
    inspect_mapping_keys,
    read_host_machine_id,
    read_json_limited,
    require_mapping_exact_keys,
)
from .errors import MachineIdentityError
from .paths import MACHINE_SCHEMA_VERSION, MachinePaths

IDENTITY_MAX_BYTES: Final[int] = 4_096
CURRENT_GENERATION_MAX_BYTES: Final[int] = 4_096
LIFECYCLE_BOOTSTRAP_MARKER_NAME: Final[str] = ".bootstrap-pending"
LIFECYCLE_BOOTSTRAP_MAX_BYTES: Final[int] = 1_024
PREEMPTIBLE_LEASE_BOOTSTRAP_MARKER_NAME: Final[str] = ".preemptible-lease-bootstrap.json"
PREEMPTIBLE_LEASE_BOOTSTRAP_MAX_BYTES: Final[int] = 1_024
_MAX_SEED_BYTES: Final[int] = 256
# Must match machine/lifecycle.py LocalLifecycleLockRank.AGENT_LIFECYCLE (avoid circular import / duplicate IntEnum).
_AGENT_LIFECYCLE_LOCK_RANK: Final[int] = 15

_IDENTITY_KEYS: Final[frozenset[str]] = frozenset({"schema_version", "seed", "runtime_id", "host_id", "created_at"})
_CURRENT_GENERATION_KEYS: Final[frozenset[str]] = frozenset(
    {"schema_version", "runtime_id", "previous_runtime_id", "published_at"}
)
_BOOTSTRAP_KEYS: Final[frozenset[str]] = frozenset({"schema_version", "seed", "runtime_id", "created_at"})
_PREEMPTIBLE_LEASE_BOOTSTRAP_KEYS: Final[frozenset[str]] = frozenset(
    {"schema_version", "runtime_id", "runtime_generation"}
)
_LEGACY_IDLE_LEAF_NAMES: Final[tuple[str, ...]] = ("ownership.json", "demand.json", "state.json")


@dataclass(frozen=True, slots=True)
class _BootstrapIntent:
    schema_version: int
    seed: str
    runtime_id: RuntimeId
    created_at: str

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "seed": self.seed,
            "runtime_id": self.runtime_id.value,
            "created_at": self.created_at,
        }


def lifecycle_bootstrap_marker_path(paths: MachinePaths) -> Path:
    """Return path to the one-shot fresh-runtime lifecycle bootstrap marker."""
    return paths.agent_dir / LIFECYCLE_BOOTSTRAP_MARKER_NAME


def preemptible_lease_bootstrap_marker_path(paths: MachinePaths) -> Path:
    """Return path to the one-shot generation-bound preemptible-lease bootstrap marker."""
    return paths.agent_dir / PREEMPTIBLE_LEASE_BOOTSTRAP_MARKER_NAME


def _validate_preemptible_lease_bootstrap_payload(data: object) -> tuple[RuntimeId, int]:
    try:
        _validate_exact_keys(data, _PREEMPTIBLE_LEASE_BOOTSTRAP_KEYS, "preemptible_lease_bootstrap")  # type: ignore[arg-type]
        version = require_strict_int(data["schema_version"], "preemptible_lease_bootstrap.schema_version")  # type: ignore[index]
        if version != 1:
            raise MachineIdentityError(
                "preemptible_lease_bootstrap_corrupt",
                f"preemptible_lease_bootstrap.schema_version must be 1, got {version}.",
            )
        runtime_id = RuntimeId(data["runtime_id"])  # type: ignore[arg-type,index]
        runtime_generation = require_strict_int(
            data["runtime_generation"],  # type: ignore[index]
            "preemptible_lease_bootstrap.runtime_generation",
            min_value=1,
        )
    except MachineIdentityError as exc:
        raise MachineIdentityError("preemptible_lease_bootstrap_corrupt", exc.message) from exc
    except ValidationError as exc:
        raise MachineIdentityError("preemptible_lease_bootstrap_corrupt", exc.message) from exc
    return (runtime_id, runtime_generation)


def _validate_bootstrap_payload(data: object) -> _BootstrapIntent:
    _validate_exact_keys(data, _BOOTSTRAP_KEYS, "lifecycle_bootstrap")  # type: ignore[arg-type]
    schema_version = _validate_schema_version(data["schema_version"], "lifecycle_bootstrap")  # type: ignore[index]
    seed = _validate_seed(data["seed"])  # type: ignore[index]
    try:
        runtime_id = RuntimeId(data["runtime_id"])  # type: ignore[arg-type,index]
    except ValidationError as exc:
        raise MachineIdentityError("invalid_lifecycle_bootstrap", exc.message) from exc
    created_at = _validate_timestamp(data["created_at"], "lifecycle_bootstrap.created_at")  # type: ignore[index]
    return _BootstrapIntent(
        schema_version=schema_version,
        seed=seed,
        runtime_id=runtime_id,
        created_at=created_at,
    )


def _validate_seed(seed: object) -> str:
    try:
        return require_bounded_utf8(seed, "seed", max_bytes=_MAX_SEED_BYTES, allow_empty=False, reject_control=True)
    except ValidationError as exc:
        raise MachineIdentityError("invalid_identity_seed", exc.message) from exc


def _validate_timestamp(value: object, field_name: str) -> str:
    if type(value) is not str or not is_valid_utc_timestamp(value):
        raise MachineIdentityError(
            "invalid_identity_timestamp",
            f"{field_name} must be a strict ISO-8601 UTC timestamp, got {value!r}.",
        )
    return value


def _validate_schema_version(value: object, record_name: str) -> int:
    try:
        version = require_strict_int(value, f"{record_name}.schema_version")
    except ValidationError as exc:
        raise MachineIdentityError("invalid_schema_version", exc.message) from exc
    if version != MACHINE_SCHEMA_VERSION:
        raise MachineIdentityError(
            "invalid_schema_version",
            f"{record_name}.schema_version must be {MACHINE_SCHEMA_VERSION}, got {version}.",
        )
    return version


def _validate_record_exact_keys(
    data: object,
    expected: frozenset[str],
    record_name: str,
    *,
    error_cls: type[QexpError],
    code_prefix: str,
    optional: frozenset[str] = frozenset(),
) -> Mapping[str, object]:
    """Validate exact mapping keys via ``storage.require_mapping_exact_keys`` with owner-specific errors."""
    try:
        return require_mapping_exact_keys(data, expected, optional=optional, record_type=record_name)
    except StrictJsonError as exc:
        if not isinstance(data, Mapping):
            raise error_cls(
                f"invalid_{code_prefix}_record",
                f"{record_name} must be a JSON object, got {type(data).__name__}.",
            ) from exc
        diff = inspect_mapping_keys(data, expected, optional=optional)
        if diff.non_string_key_types:
            raise error_cls(
                f"invalid_{code_prefix}_record",
                f"{record_name} contains non-string keys: {', '.join(diff.non_string_key_types)}.",
            ) from exc
        if diff.unknown:
            raise error_cls(
                f"unknown_{code_prefix}_keys",
                f"{record_name} contains unknown keys: {', '.join(diff.unknown)}.",
                details={"unknown_keys": diff.unknown},
            ) from exc
        raise error_cls(
            f"missing_{code_prefix}_keys",
            f"{record_name} is missing required keys: {', '.join(diff.missing)}.",
            details={"missing_keys": diff.missing},
        ) from exc


def _validate_exact_keys(data: object, expected: frozenset[str], record_name: str) -> Mapping[str, object]:
    return _validate_record_exact_keys(
        data, expected, record_name, error_cls=MachineIdentityError, code_prefix="identity"
    )


def _read_current_host_id() -> HostId:
    try:
        raw_host_id = read_host_machine_id()
    except OsProbeError as exc:
        raise MachineIdentityError("host_id_unavailable", f"Failed to read host machine-id: {exc}") from exc
    try:
        return HostId(raw_host_id)
    except ValidationError as exc:
        raise MachineIdentityError("host_id_invalid", f"Host machine-id failed validation: {exc.message}") from exc


def require_archived_replacement_transaction(paths: MachinePaths, target_runtime_id: RuntimeId) -> None:
    """Verify ``replacement-transaction.json`` is in ``stage == 'archived'`` for ``target_runtime_id``."""
    if type(target_runtime_id) is not RuntimeId:
        raise MachineIdentityError(
            "invalid_runtime_id",
            f"Expected RuntimeId, got {type(target_runtime_id).__name__}.",
        )
    tx_path = paths.replacement_transaction_file
    try:
        raw = read_json_limited(
            tx_path,
            max_bytes=4_096,
            record_type="replacement_transaction",
        )
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise MachineIdentityError(
            "replacement_transaction_required",
            f"Replacement transaction file is required before replacement writes: {tx_path}",
        ) from exc
    except (SymlinkRejectedError, InvalidFileTypeError, RecordSizeError, StrictJsonError, OSError) as exc:
        raise MachineIdentityError(
            "replacement_transaction_invalid",
            f"Failed to read replacement transaction {tx_path}: {exc}",
        ) from exc
    if not isinstance(raw, Mapping):
        raise MachineIdentityError(
            "replacement_transaction_invalid",
            "replacement-transaction.json must be a JSON object.",
        )
    schema_ver = raw.get("schema_version")
    if type(schema_ver) is not int or schema_ver != MACHINE_SCHEMA_VERSION:
        raise MachineIdentityError(
            "replacement_transaction_invalid",
            f"replacement-transaction.json schema_version must be integer {MACHINE_SCHEMA_VERSION}, got {schema_ver!r}.",
        )
    if raw.get("stage") != "archived":
        raise MachineIdentityError(
            "replacement_transaction_invalid",
            f"replacement-transaction.json stage must be 'archived' before publishing new generation, got {raw.get('stage')!r}.",
        )
    if raw.get("new_runtime_id") != target_runtime_id.value:
        raise MachineIdentityError(
            "replacement_transaction_mismatch",
            (
                "replacement-transaction.json new_runtime_id does not match target runtime_id: "
                f"tx={raw.get('new_runtime_id')!r}, target={target_runtime_id.value!r}."
            ),
        )


def _check_replacement_file_matches_runtime(path: Path, target_runtime_id: RuntimeId, record_type: str) -> None:
    if not _path_entry_exists(path):
        return
    try:
        raw = read_json_limited(path, max_bytes=16_384, record_type=record_type)
    except (FileNotFoundError, NotADirectoryError):
        return
    except (SymlinkRejectedError, InvalidFileTypeError, RecordSizeError, StrictJsonError, OSError) as exc:
        raise MachineIdentityError(
            "unarchived_previous_generation_present",
            f"Existing {record_type} file {path} is corrupt or unreadable during replacement: {exc}",
        ) from exc
    if not isinstance(raw, Mapping) or raw.get("runtime_id") != target_runtime_id.value:
        raise MachineIdentityError(
            "unarchived_previous_generation_present",
            f"Existing {record_type} file {path} belongs to a different runtime_id and must be archived first.",
        )


def compute_runtime_id(seed: str, host_id: HostId) -> RuntimeId:
    """Compute host-bound ``runtime_id = sha256(seed '\\0' host_id)``."""
    checked_seed = _validate_seed(seed)
    if type(host_id) is not HostId:
        raise MachineIdentityError("invalid_host_id", f"Expected HostId, got {type(host_id).__name__}.")
    digest = hashlib.sha256(checked_seed.encode("utf-8") + b"\x00" + host_id.value.encode("utf-8")).hexdigest()
    return RuntimeId(digest)


@dataclass(frozen=True, slots=True)
class MachineIdentityRecord:
    """Authoritative persisted record in ``<MachineRuntime>/identity.json``."""

    schema_version: int
    seed: str
    runtime_id: RuntimeId
    host_id: HostId
    created_at: str

    def __post_init__(self) -> None:
        _validate_schema_version(self.schema_version, "identity")
        _validate_seed(self.seed)
        if type(self.runtime_id) is not RuntimeId:
            raise MachineIdentityError(
                "invalid_runtime_id",
                f"identity.runtime_id must be RuntimeId, got {type(self.runtime_id).__name__}.",
            )
        if type(self.host_id) is not HostId:
            raise MachineIdentityError(
                "invalid_host_id",
                f"identity.host_id must be HostId, got {type(self.host_id).__name__}.",
            )
        _validate_timestamp(self.created_at, "identity.created_at")
        expected_runtime_id = compute_runtime_id(self.seed, self.host_id)
        if self.runtime_id != expected_runtime_id:
            raise MachineIdentityError(
                "runtime_id_mismatch",
                "identity.runtime_id does not match sha256(seed '\\0' host_id).",
            )

    def to_dict(self) -> dict[str, object]:
        """Serialize to canonical JSON-compatible dictionary."""
        return {
            "schema_version": self.schema_version,
            "seed": self.seed,
            "runtime_id": self.runtime_id.value,
            "host_id": self.host_id.value,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> MachineIdentityRecord:
        """Strictly validate and parse an ``identity.json`` dictionary."""
        _validate_exact_keys(data, _IDENTITY_KEYS, "identity")
        schema_version = _validate_schema_version(data["schema_version"], "identity")
        seed = _validate_seed(data["seed"])
        try:
            host_id = HostId(data["host_id"])  # type: ignore[arg-type]
            runtime_id = RuntimeId(data["runtime_id"])  # type: ignore[arg-type]
        except ValidationError as exc:
            raise MachineIdentityError("invalid_identity_field", exc.message) from exc
        created_at = _validate_timestamp(data["created_at"], "identity.created_at")
        return cls(
            schema_version=schema_version,
            seed=seed,
            runtime_id=runtime_id,
            host_id=host_id,
            created_at=created_at,
        )


@dataclass(frozen=True, slots=True)
class CurrentGenerationRecord:
    """Authoritative persisted record in ``<MachineRuntime>/current-generation.json``."""

    schema_version: int
    runtime_id: RuntimeId
    previous_runtime_id: RuntimeId | None
    published_at: str

    def __post_init__(self) -> None:
        _validate_schema_version(self.schema_version, "current_generation")
        if type(self.runtime_id) is not RuntimeId:
            raise MachineIdentityError(
                "invalid_runtime_id",
                f"current_generation.runtime_id must be RuntimeId, got {type(self.runtime_id).__name__}.",
            )
        if self.previous_runtime_id is not None and type(self.previous_runtime_id) is not RuntimeId:
            raise MachineIdentityError(
                "invalid_previous_runtime_id",
                (
                    "current_generation.previous_runtime_id must be RuntimeId or None, "
                    f"got {type(self.previous_runtime_id).__name__}."
                ),
            )
        _validate_timestamp(self.published_at, "current_generation.published_at")

    def to_dict(self) -> dict[str, object]:
        """Serialize to canonical JSON-compatible dictionary."""
        return {
            "schema_version": self.schema_version,
            "runtime_id": self.runtime_id.value,
            "previous_runtime_id": (None if self.previous_runtime_id is None else self.previous_runtime_id.value),
            "published_at": self.published_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> CurrentGenerationRecord:
        """Strictly validate and parse a ``current-generation.json`` dictionary."""
        _validate_exact_keys(data, _CURRENT_GENERATION_KEYS, "current_generation")
        schema_version = _validate_schema_version(data["schema_version"], "current_generation")
        raw_prev = data["previous_runtime_id"]
        try:
            runtime_id = RuntimeId(data["runtime_id"])  # type: ignore[arg-type]
            previous_runtime_id = None if raw_prev is None else RuntimeId(raw_prev)  # type: ignore[arg-type]
        except ValidationError as exc:
            raise MachineIdentityError("invalid_generation_field", exc.message) from exc
        published_at = _validate_timestamp(data["published_at"], "current_generation.published_at")
        return cls(
            schema_version=schema_version,
            runtime_id=runtime_id,
            previous_runtime_id=previous_runtime_id,
            published_at=published_at,
        )


def _path_entry_exists(path: os.PathLike[str]) -> bool:
    try:
        os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError:
        # Fail closed on PermissionError, NotADirectoryError, or any unreadable entry.
        return True
    return True


def _dir_non_dir_symlink_or_unreadable(path: os.PathLike[str]) -> bool:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode)


def _dir_nonempty_or_non_dir(
    path: os.PathLike[str],
    *,
    allowed_empty_subdirs: frozenset[str] = frozenset(),
) -> bool:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        return True
    try:
        with os.scandir(path) as entries:
            for entry in entries:
                if entry.name not in allowed_empty_subdirs:
                    return True
                if _dir_nonempty_or_non_dir(entry.path):
                    return True
    except OSError:
        return True
    return False


_PROJECT_RECOVERY_LAYOUT_SUBDIRS: Final[frozenset[str]] = frozenset({"ops", "receipts"})


def detect_legacy_idle_markers(paths: MachinePaths) -> tuple[str, ...]:
    """Return labels for retired legacy idle-job markers or invalid ``idle-job/`` entry."""
    markers: list[str] = []
    for leaf in _LEGACY_IDLE_LEAF_NAMES:
        if _path_entry_exists(paths.idle_job_dir / leaf):
            markers.append(f"idle-job/{leaf}")
    if _dir_non_dir_symlink_or_unreadable(paths.idle_job_dir):
        markers.append("idle-job/")
    return tuple(markers)


def _authoritative_runtime_markers(
    paths: MachinePaths,
    *,
    include_identity_files: bool = True,
    include_bootstrap_marker: bool = True,
    include_preemptible_lease_bootstrap_marker: bool = True,
) -> tuple[str, ...]:
    """Return labels for every authoritative runtime marker present (fail-closed on unreadable/symlinks)."""
    markers: list[str] = []
    if include_identity_files:
        for label, path in (
            ("identity.json", paths.identity_file),
            ("current-generation.json", paths.current_generation_file),
        ):
            if _path_entry_exists(path):
                markers.append(label)

    for label, path in (
        ("replacement-transaction.json", paths.replacement_transaction_file),
        ("projects-registry.json", paths.projects_registry_file),
        ("config.json", paths.config_file),
        ("gpu-policy.json", paths.gpu_policy_file),
        ("cpu-policy.json", paths.cpu_policy_file),
        ("agent/lifecycle.json", paths.agent_lifecycle_file),
        ("preemptible-lease.json", paths.preemptible_lease_file),
        ("idle-job/config.json", paths.idle_job_config_file),
        ("idle-job/status.json", paths.idle_job_status_file),
    ):
        if _path_entry_exists(path):
            markers.append(label)

    markers.extend(detect_legacy_idle_markers(paths))

    if include_bootstrap_marker:
        if _path_entry_exists(lifecycle_bootstrap_marker_path(paths)):
            markers.append(f"agent/{LIFECYCLE_BOOTSTRAP_MARKER_NAME}")

    if include_preemptible_lease_bootstrap_marker:
        if _path_entry_exists(preemptible_lease_bootstrap_marker_path(paths)):
            markers.append(f"agent/{PREEMPTIBLE_LEASE_BOOTSTRAP_MARKER_NAME}")

    if _dir_non_dir_symlink_or_unreadable(paths.agent_dir):
        markers.append("agent/")

    dir_checks: tuple[tuple[str, os.PathLike[str], frozenset[str]], ...] = (
        ("responsibilities/", paths.responsibilities_dir, frozenset()),
        ("evidence/", paths.evidence_dir, frozenset()),
        ("project-recovery/", paths.project_recovery_dir, _PROJECT_RECOVERY_LAYOUT_SUBDIRS),
        ("idle-job/instances/", paths.idle_job_instances_dir, frozenset()),
        ("archives/", paths.archives_dir, frozenset()),
    )
    for label, path, allowed_empty_subdirs in dir_checks:
        if _dir_nonempty_or_non_dir(path, allowed_empty_subdirs=allowed_empty_subdirs):
            markers.append(label)

    return tuple(markers)


def has_authoritative_runtime_data(
    paths: MachinePaths,
    *,
    include_identity_files: bool = True,
    include_bootstrap_marker: bool = True,
    include_preemptible_lease_bootstrap_marker: bool = True,
) -> bool:
    """Return True if any authoritative runtime state, symlink, or unreadable entry exists on disk."""
    return bool(
        _authoritative_runtime_markers(
            paths,
            include_identity_files=include_identity_files,
            include_bootstrap_marker=include_bootstrap_marker,
            include_preemptible_lease_bootstrap_marker=include_preemptible_lease_bootstrap_marker,
        )
    )


class MachineIdentity:
    """Host-bound machine runtime identity reader and fail-closed initializer."""

    def __init__(self, paths: MachinePaths) -> None:
        self._paths = paths
        self._lock_hierarchy = LockHierarchy()

    def _lifecycle_lock_key(self) -> LockKey:
        return LockKey("local", _AGENT_LIFECYCLE_LOCK_RANK, self._paths.agent_lifecycle_lock)

    @property
    def paths(self) -> MachinePaths:
        return self._paths

    def _authoritative_markers(self, *, include_identity_files: bool = True) -> tuple[str, ...]:
        return _authoritative_runtime_markers(self._paths, include_identity_files=include_identity_files)

    def has_authoritative_data(self) -> bool:
        """Return True if any authoritative runtime state exists on disk."""
        return has_authoritative_runtime_data(self._paths, include_identity_files=True)

    def load_readonly(self) -> MachineIdentityRecord | None:
        """Read and verify ``identity.json`` without writes, directory creation, or locks."""
        try:
            raw = read_json_limited(
                self._paths.identity_file,
                max_bytes=IDENTITY_MAX_BYTES,
                record_type="machine_identity",
            )
        except (FileNotFoundError, NotADirectoryError):
            return None
        except (SymlinkRejectedError, InvalidFileTypeError, RecordSizeError, StrictJsonError, OSError) as exc:
            raise MachineIdentityError(
                "identity_corrupt",
                f"Failed to read machine identity {self._paths.identity_file}: {exc}",
            ) from exc

        record = MachineIdentityRecord.from_dict(raw)
        current_host = _read_current_host_id()
        if record.host_id != current_host:
            raise MachineIdentityError(
                "host_id_mismatch",
                "Persisted machine identity belongs to a different host_id.",
                details={"persisted_host_id": record.host_id.value, "current_host_id": current_host.value},
            )
        expected = compute_runtime_id(record.seed, current_host)
        if record.runtime_id != expected:
            raise MachineIdentityError(
                "runtime_id_mismatch",
                "Persisted machine runtime_id does not match current host identity.",
            )
        return record

    def load_current_generation_readonly(self) -> CurrentGenerationRecord | None:
        """Read and validate ``current-generation.json`` without writes or locks."""
        try:
            raw = read_json_limited(
                self._paths.current_generation_file,
                max_bytes=CURRENT_GENERATION_MAX_BYTES,
                record_type="current_generation",
            )
        except (FileNotFoundError, NotADirectoryError):
            return None
        except (SymlinkRejectedError, InvalidFileTypeError, RecordSizeError, StrictJsonError, OSError) as exc:
            raise MachineIdentityError(
                "current_generation_corrupt",
                f"Failed to read current-generation record {self._paths.current_generation_file}: {exc}",
            ) from exc
        return CurrentGenerationRecord.from_dict(raw)

    def _read_bootstrap_intent_readonly(self) -> tuple[_BootstrapIntent, HostId, int, int] | None:
        marker_path = lifecycle_bootstrap_marker_path(self._paths)
        try:
            st = os.lstat(marker_path)
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise MachineIdentityError(
                "lifecycle_bootstrap_corrupt",
                f"Failed to inspect lifecycle bootstrap marker {marker_path}: {exc}",
            ) from exc
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise MachineIdentityError(
                "lifecycle_bootstrap_corrupt",
                f"Lifecycle bootstrap marker {marker_path} must be a regular non-symlink file.",
            )
        try:
            raw = read_json_limited(
                marker_path,
                max_bytes=LIFECYCLE_BOOTSTRAP_MAX_BYTES,
                record_type="lifecycle_bootstrap",
            )
        except FileNotFoundError:
            return None
        except (SymlinkRejectedError, InvalidFileTypeError, RecordSizeError, StrictJsonError, OSError) as exc:
            raise MachineIdentityError(
                "lifecycle_bootstrap_corrupt",
                f"Failed to read lifecycle bootstrap marker {marker_path}: {exc}",
            ) from exc
        intent = _validate_bootstrap_payload(raw)
        current_host = _read_current_host_id()
        expected_runtime_id = compute_runtime_id(intent.seed, current_host)
        if intent.runtime_id != expected_runtime_id:
            raise MachineIdentityError(
                "runtime_id_mismatch",
                "Lifecycle bootstrap marker runtime_id does not match sha256(seed '\\0' host_id) for current host.",
            )
        return (intent, current_host, st.st_dev, st.st_ino)

    def read_lifecycle_bootstrap_readonly(self) -> tuple[RuntimeId, int, int] | None:
        """Read, validate, and stat ``agent/.bootstrap-pending`` without writes or locks."""
        loaded = self._read_bootstrap_intent_readonly()
        if loaded is None:
            return None
        intent, _host_id, st_dev, st_ino = loaded
        return (intent.runtime_id, st_dev, st_ino)

    def read_preemptible_lease_bootstrap_readonly(self) -> tuple[RuntimeId, int, int, int] | None:
        """Read, validate, and stat ``agent/.preemptible-lease-bootstrap.json`` without writes or locks."""
        marker_path = preemptible_lease_bootstrap_marker_path(self._paths)
        try:
            st = os.lstat(marker_path)
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise MachineIdentityError(
                "preemptible_lease_bootstrap_corrupt",
                f"Failed to inspect preemptible-lease bootstrap marker {marker_path}: {exc}",
            ) from exc
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise MachineIdentityError(
                "preemptible_lease_bootstrap_corrupt",
                f"Preemptible-lease bootstrap marker {marker_path} must be a regular non-symlink file.",
            )
        try:
            raw = read_json_limited(
                marker_path,
                max_bytes=PREEMPTIBLE_LEASE_BOOTSTRAP_MAX_BYTES,
                record_type="preemptible_lease_bootstrap",
            )
        except FileNotFoundError:
            return None
        except (SymlinkRejectedError, InvalidFileTypeError, RecordSizeError, StrictJsonError, OSError) as exc:
            raise MachineIdentityError(
                "preemptible_lease_bootstrap_corrupt",
                f"Failed to read preemptible-lease bootstrap marker {marker_path}: {exc}",
            ) from exc
        runtime_id, runtime_generation = _validate_preemptible_lease_bootstrap_payload(raw)
        return (runtime_id, runtime_generation, st.st_dev, st.st_ino)

    def _build_identity_records(
        self,
        *,
        seed: str,
        host_id: HostId,
        runtime_id: RuntimeId,
        created_at: str,
    ) -> tuple[MachineIdentityRecord, CurrentGenerationRecord]:
        record = MachineIdentityRecord(
            schema_version=MACHINE_SCHEMA_VERSION,
            seed=seed,
            runtime_id=runtime_id,
            host_id=host_id,
            created_at=created_at,
        )
        generation = CurrentGenerationRecord(
            schema_version=MACHINE_SCHEMA_VERSION,
            runtime_id=runtime_id,
            previous_runtime_id=None,
            published_at=created_at,
        )
        return record, generation

    def _publish_identity_file(self, record: MachineIdentityRecord) -> None:
        ensure_directory(self._paths.root, mode=0o755)
        try:
            create_if_absent_json(
                self._paths.identity_file,
                record.to_dict(),
                max_bytes=IDENTITY_MAX_BYTES,
                mode=0o644,
            )
        except AlreadyExistsError as exc:
            existing = self.load_readonly()
            if existing is None or existing != record:
                raise MachineIdentityError(
                    "identity_corrupt",
                    "Concurrent identity.json creation conflicts with bootstrap intent.",
                ) from exc

    def _publish_current_generation_file(self, generation: CurrentGenerationRecord) -> None:
        ensure_directory(self._paths.root, mode=0o755)
        try:
            create_if_absent_json(
                self._paths.current_generation_file,
                generation.to_dict(),
                max_bytes=CURRENT_GENERATION_MAX_BYTES,
                mode=0o644,
            )
        except AlreadyExistsError as exc:
            existing_gen = self.load_current_generation_readonly()
            if existing_gen is None or existing_gen != generation:
                raise MachineIdentityError(
                    "current_generation_corrupt",
                    "Concurrent current-generation.json creation conflicts with bootstrap intent.",
                ) from exc

    def require_fresh_runtime(self) -> None:
        """Raise ``MachineIdentityError`` if ``identity.json`` or authoritative data already exists."""
        if _path_entry_exists(self._paths.identity_file):
            raise MachineIdentityError(
                "runtime_not_fresh",
                f"Machine runtime already contains identity.json: {self._paths.identity_file}",
            )
        markers = self._authoritative_markers()
        if markers:
            raise MachineIdentityError(
                "runtime_not_fresh",
                f"Machine runtime already contains authoritative data: {', '.join(markers)}",
                details={"markers": markers},
            )

    def load_or_initialize(
        self,
        *,
        now_iso: str | None = None,
        seed: str | None = None,
    ) -> MachineIdentityRecord:
        """Load verified identity or initialize a fresh runtime under Rank 15; fail closed if non-fresh."""
        with self._lock_hierarchy.exclusive(self._lifecycle_lock_key(), blocking=True, create=True):
            bootstrap = self._read_bootstrap_intent_readonly()
            if bootstrap is not None:
                intent, host_id, _dev, _ino = bootstrap
                record, generation = self._build_identity_records(
                    seed=intent.seed,
                    host_id=host_id,
                    runtime_id=intent.runtime_id,
                    created_at=intent.created_at,
                )
                other_markers = _authoritative_runtime_markers(
                    self._paths,
                    include_identity_files=False,
                    include_bootstrap_marker=False,
                )
                identity_exists = _path_entry_exists(self._paths.identity_file)
                gen_exists = _path_entry_exists(self._paths.current_generation_file)

                # Publication order is: 1. .bootstrap-pending -> 2. identity.json -> 3. current-generation.json.
                # A missing identity.json with surviving current-generation.json or other authoritative data is
                # never a valid first-install prefix and must fail closed without writing any file.
                if not identity_exists:
                    if other_markers or gen_exists:
                        surviving = (("current-generation.json",) if gen_exists else ()) + other_markers
                        raise MachineIdentityError(
                            "identity_missing_with_data",
                            (
                                "identity.json is missing while authoritative runtime data exists; "
                                f"refusing to publish identity from bootstrap marker ({', '.join(surviving)})."
                            ),
                            details={"markers": surviving},
                        )
                    self._publish_identity_file(record)
                    self._publish_current_generation_file(generation)
                    return record

                existing = self.load_readonly()
                if existing is None:
                    raise MachineIdentityError(
                        "identity_corrupt",
                        f"Failed to read existing identity.json at {self._paths.identity_file}.",
                    )
                if existing != record:
                    raise MachineIdentityError(
                        "lifecycle_bootstrap_conflict",
                        "Existing identity.json does not match lifecycle bootstrap marker.",
                    )

                if gen_exists:
                    existing_gen = self.load_current_generation_readonly()
                    if existing_gen is None:
                        raise MachineIdentityError(
                            "current_generation_corrupt",
                            (
                                "Failed to read existing current-generation.json at "
                                f"{self._paths.current_generation_file}."
                            ),
                        )
                    if existing_gen != generation:
                        raise MachineIdentityError(
                            "lifecycle_bootstrap_conflict",
                            "Existing current-generation.json does not match lifecycle bootstrap marker.",
                        )
                    legacy_markers = detect_legacy_idle_markers(self._paths)
                    if legacy_markers:
                        raise MachineIdentityError(
                            "legacy_idle_layout_detected",
                            (
                                f"Legacy idle-job layout detected in runtime {self._paths.root}: "
                                f"{', '.join(legacy_markers)}"
                            ),
                            details={"markers": legacy_markers},
                        )
                    return existing

                if other_markers:
                    raise MachineIdentityError(
                        "current_generation_missing",
                        f"current-generation.json is missing for established identity {self._paths.identity_file}.",
                    )

                self._publish_current_generation_file(generation)
                return existing

            existing = self.load_readonly()
            if existing is not None:
                legacy_markers = detect_legacy_idle_markers(self._paths)
                if legacy_markers:
                    raise MachineIdentityError(
                        "legacy_idle_layout_detected",
                        (f"Legacy idle-job layout detected in runtime {self._paths.root}: {', '.join(legacy_markers)}"),
                        details={"markers": legacy_markers},
                    )
                existing_gen = self.load_current_generation_readonly()
                if existing_gen is None:
                    raise MachineIdentityError(
                        "current_generation_missing",
                        f"current-generation.json is missing for established identity {self._paths.identity_file}.",
                    )
                if existing_gen.runtime_id != existing.runtime_id:
                    raise MachineIdentityError(
                        "runtime_id_mismatch",
                        (
                            "current-generation.json runtime_id does not match identity.json: "
                            f"generation={existing_gen.runtime_id.value}, identity={existing.runtime_id.value}."
                        ),
                    )
                return existing

            markers = self._authoritative_markers()
            if markers:
                raise MachineIdentityError(
                    "identity_missing_with_data",
                    (
                        "identity.json is missing while authoritative runtime data exists; "
                        f"refusing to mint a new identity ({', '.join(markers)})."
                    ),
                    details={"markers": markers},
                )

            timestamp = format_utc_seconds(datetime.now(timezone.utc)) if now_iso is None else now_iso
            _validate_timestamp(timestamp, "now_iso")
            chosen_seed = secrets.token_hex(32) if seed is None else _validate_seed(seed)
            host_id = _read_current_host_id()
            runtime_id = compute_runtime_id(chosen_seed, host_id)
            record, generation = self._build_identity_records(
                seed=chosen_seed,
                host_id=host_id,
                runtime_id=runtime_id,
                created_at=timestamp,
            )
            intent = _BootstrapIntent(
                schema_version=MACHINE_SCHEMA_VERSION,
                seed=chosen_seed,
                runtime_id=runtime_id,
                created_at=timestamp,
            )

            # Step 1: persist deterministic first-install intent BEFORE exposing identity.json.
            ensure_directory(self._paths.root, mode=0o755)
            ensure_directory(self._paths.agent_dir, mode=0o755)
            try:
                create_if_absent_json(
                    lifecycle_bootstrap_marker_path(self._paths),
                    intent.to_dict(),
                    max_bytes=LIFECYCLE_BOOTSTRAP_MAX_BYTES,
                    mode=0o644,
                )
            except AlreadyExistsError as exc:
                raise MachineIdentityError(
                    "lifecycle_bootstrap_conflict",
                    "Lifecycle bootstrap marker appeared unexpectedly during fresh initialization.",
                ) from exc

            # Step 2: publish identity.json from the durably recorded bootstrap intent.
            self._publish_identity_file(record)

            # Step 3: publish current-generation.json matching the bootstrap intent.
            self._publish_current_generation_file(generation)

            return record

    def publish_replacement_identity_locked(
        self,
        *,
        seed: str,
        host_id: HostId,
        runtime_id: RuntimeId,
        previous_runtime_id: RuntimeId | None,
        published_at: str,
    ) -> tuple[MachineIdentityRecord, CurrentGenerationRecord]:
        """Publish replacement identity + current-generation under caller-held Rank 15 (``AGENT_LIFECYCLE``)."""
        self._lock_hierarchy.assert_held(self._lifecycle_lock_key(), min_mode="exclusive")
        validated_seed = _validate_seed(seed)
        if type(host_id) is not HostId:
            raise MachineIdentityError("invalid_host_id", f"Expected HostId, got {type(host_id).__name__}.")
        current_host = _read_current_host_id()
        if host_id != current_host:
            raise MachineIdentityError(
                "host_id_mismatch",
                "Replacement identity host_id does not match current host_id.",
                details={"requested_host_id": host_id.value, "current_host_id": current_host.value},
            )
        if type(runtime_id) is not RuntimeId:
            raise MachineIdentityError("invalid_runtime_id", f"Expected RuntimeId, got {type(runtime_id).__name__}.")
        if previous_runtime_id is not None and type(previous_runtime_id) is not RuntimeId:
            raise MachineIdentityError(
                "invalid_previous_runtime_id",
                f"Expected RuntimeId or None, got {type(previous_runtime_id).__name__}.",
            )
        _validate_timestamp(published_at, "published_at")
        expected_rid = compute_runtime_id(validated_seed, host_id)
        if runtime_id != expected_rid:
            raise MachineIdentityError(
                "runtime_id_mismatch",
                f"Replacement runtime_id {runtime_id.value!r} does not match derived {expected_rid.value!r}.",
            )
        require_archived_replacement_transaction(self._paths, runtime_id)
        if _path_entry_exists(lifecycle_bootstrap_marker_path(self._paths)):
            raise MachineIdentityError(
                "stale_bootstrap_marker_present",
                "Stale .bootstrap-pending marker must be archived or cleared before publishing replacement identity.",
            )
        legacy_markers = detect_legacy_idle_markers(self._paths)
        if legacy_markers:
            raise MachineIdentityError(
                "legacy_idle_layout_detected",
                f"Legacy idle-job layout detected in runtime {self._paths.root}: {', '.join(legacy_markers)}",
                details={"markers": legacy_markers},
            )
        _check_replacement_file_matches_runtime(self._paths.agent_lifecycle_file, runtime_id, "agent_lifecycle")
        _check_replacement_file_matches_runtime(self._paths.preemptible_lease_file, runtime_id, "preemptible_lease")
        record = MachineIdentityRecord(
            schema_version=MACHINE_SCHEMA_VERSION,
            seed=validated_seed,
            runtime_id=runtime_id,
            host_id=host_id,
            created_at=published_at,
        )
        generation = CurrentGenerationRecord(
            schema_version=MACHINE_SCHEMA_VERSION,
            runtime_id=runtime_id,
            previous_runtime_id=previous_runtime_id,
            published_at=published_at,
        )
        ensure_directory(self._paths.root, mode=0o755)
        atomic_replace_json(
            self._paths.identity_file,
            record.to_dict(),
            max_bytes=IDENTITY_MAX_BYTES,
            mode=0o644,
        )
        atomic_replace_json(
            self._paths.current_generation_file,
            generation.to_dict(),
            max_bytes=CURRENT_GENERATION_MAX_BYTES,
            mode=0o644,
        )
        fsync_directory(self._paths.root)
        return record, generation


__all__ = (
    "CURRENT_GENERATION_MAX_BYTES",
    "IDENTITY_MAX_BYTES",
    "LIFECYCLE_BOOTSTRAP_MARKER_NAME",
    "LIFECYCLE_BOOTSTRAP_MAX_BYTES",
    "PREEMPTIBLE_LEASE_BOOTSTRAP_MARKER_NAME",
    "PREEMPTIBLE_LEASE_BOOTSTRAP_MAX_BYTES",
    "CurrentGenerationRecord",
    "MachineIdentity",
    "MachineIdentityRecord",
    "compute_runtime_id",
    "detect_legacy_idle_markers",
    "has_authoritative_runtime_data",
    "lifecycle_bootstrap_marker_path",
    "preemptible_lease_bootstrap_marker_path",
)
