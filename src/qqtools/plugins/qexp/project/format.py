"""Format-7 project schema, identity, and initialization for ``qexp.project``.

Owns the ``SharedSchemaLockRank.SCHEMA = 10`` lock-rank declaration and enforces
AA-03 physical canonicalization (zero unexpanded symlink components in
``shared_root`` or its ancestors).
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import IntEnum
from pathlib import Path
from typing import Final, TypeVar

from ..kernel import (
    ConflictError,
    FailClosedError,
    ProjectId,
    ValidationError,
    format_utc_seconds,
    is_valid_utc_timestamp,
    require_strict_bool,
    require_strict_int,
)
from ..storage import (
    DurableStore,
    LockHierarchy,
    LockKey,
    StrictJsonError,
    SymlinkRejectedError,
    ensure_lock_file,
    require_mapping_exact_keys,
)
from .events import ProjectReasonCode, project_reason
from .layout import (
    IDENTITY_MAX_BYTES,
    INITIALIZING_SENTINEL_MAX_BYTES,
    SCHEMA_MAX_BYTES,
    ProjectLayout,
    lexical_absolute_path,
    validate_no_symlink_components,
)

FORMAT_VERSION: Final[int] = 7
SCHEMA_NAME: Final[str] = "qexp-runtime"

_SCHEMA_KEYS: Final[frozenset[str]] = frozenset({"name", "format", "minimum_reader_format", "created_at"})
_IDENTITY_KEYS: Final[frozenset[str]] = frozenset({"format", "project_id", "canonical_shared_root", "created_at"})
_T = TypeVar("_T")


class SharedSchemaLockRank(IntEnum):
    """Shared lock rank owned exclusively by ``project/format.py``."""

    SCHEMA = 10


def _derive_project_id(canonical_shared_root: Path) -> ProjectId:
    digest = hashlib.sha256(os.fspath(canonical_shared_root).encode("utf-8")).hexdigest()[:16]
    return ProjectId(digest)


def _coerce_project_id(value: ProjectId | str | None, canonical_shared_root: Path) -> ProjectId:
    if value is None:
        return _derive_project_id(canonical_shared_root)
    if type(value) is ProjectId:
        return value
    if type(value) is str:
        return ProjectId(value)
    raise ValidationError("invalid_project_id", f"Expected ProjectId, str, or None, got {type(value).__name__}.")


def _require_exact_keys(data: object, expected: frozenset[str], record_name: str) -> Mapping[str, object]:
    try:
        return require_mapping_exact_keys(data, expected, record_type=record_name)
    except StrictJsonError as exc:
        raise FailClosedError("corrupt_project_format", str(exc)) from exc


def canonicalize_shared_root(shared_root: Path | str) -> Path:
    """Reject links and traversal before lexical normalization (AA-03)."""
    validate_no_symlink_components(shared_root)
    return lexical_absolute_path(shared_root)


@dataclass(frozen=True, slots=True)
class ProjectSchema:
    """Validated Format-7 ``schema/version.json`` record."""

    name: str
    format: int
    minimum_reader_format: int
    created_at: str

    def __post_init__(self) -> None:
        if type(self.name) is not str or self.name != SCHEMA_NAME:
            raise FailClosedError("unsupported_project_format", f"Expected schema {SCHEMA_NAME!r}, got {self.name!r}.")
        fmt = require_strict_int(self.format, "format")
        if fmt != FORMAT_VERSION:
            raise FailClosedError(
                "unsupported_project_format",
                f"Unsupported project format {fmt!r}; expected Format-{FORMAT_VERSION}.",
            )
        min_fmt = require_strict_int(self.minimum_reader_format, "minimum_reader_format")
        if min_fmt != FORMAT_VERSION:
            raise FailClosedError(
                "unsupported_project_format",
                f"Unsupported minimum_reader_format {min_fmt!r}; expected {FORMAT_VERSION}.",
            )
        if not is_valid_utc_timestamp(self.created_at):
            raise FailClosedError("corrupt_project_format", f"created_at must be strict UTC: {self.created_at!r}.")

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "format": self.format,
            "minimum_reader_format": self.minimum_reader_format,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: object) -> ProjectSchema:
        if isinstance(data, Mapping) and "format" not in data and isinstance(data.get("schema"), Mapping):
            legacy_ver = data["schema"].get("version")
            if type(legacy_ver) is int and legacy_ver >= 1:
                raise FailClosedError(
                    "unsupported_project_format",
                    f"Detected legacy qexp v1 project format (schema.version={legacy_ver}); "
                    f"Format-{FORMAT_VERSION} is a clean break (L3). "
                    "Initialize a fresh project with `qexp project init` or see docs/spec/qexp/qexp_upgrade_guide.md.",
                )
        mapping = _require_exact_keys(data, _SCHEMA_KEYS, "schema/version.json")
        return cls(
            name=mapping["name"],  # type: ignore[arg-type]
            format=mapping["format"],  # type: ignore[arg-type]
            minimum_reader_format=mapping["minimum_reader_format"],  # type: ignore[arg-type]
            created_at=mapping["created_at"],  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class ProjectIdentity:
    """Validated Format-7 ``project/identity.json`` record."""

    format: int
    project_id: ProjectId
    canonical_shared_root: str
    created_at: str

    def __post_init__(self) -> None:
        fmt = require_strict_int(self.format, "format")
        if fmt != FORMAT_VERSION:
            raise FailClosedError(
                "unsupported_project_format",
                f"Unsupported project format {fmt!r}; expected Format-{FORMAT_VERSION}.",
            )
        if type(self.project_id) is not ProjectId:
            raise ValidationError("invalid_project_id", "ProjectIdentity.project_id must be a ProjectId.")
        if type(self.canonical_shared_root) is not str or not self.canonical_shared_root.startswith("/"):
            raise FailClosedError(
                "corrupt_project_identity",
                f"canonical_shared_root must be absolute path: {self.canonical_shared_root!r}.",
            )
        if os.fspath(lexical_absolute_path(self.canonical_shared_root)) != self.canonical_shared_root:
            raise FailClosedError(
                "corrupt_project_identity",
                f"canonical_shared_root is not normalized: {self.canonical_shared_root!r}.",
            )
        if not is_valid_utc_timestamp(self.created_at):
            raise FailClosedError("corrupt_project_identity", f"created_at must be strict UTC: {self.created_at!r}.")

    def to_dict(self) -> dict[str, object]:
        return {
            "format": self.format,
            "project_id": self.project_id.value,
            "canonical_shared_root": self.canonical_shared_root,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: object) -> ProjectIdentity:
        mapping = _require_exact_keys(data, _IDENTITY_KEYS, "project/identity.json")
        raw_project_id = mapping["project_id"]
        if type(raw_project_id) is not str:
            raise FailClosedError("corrupt_project_identity", "project_id must be a string.")
        try:
            pid = ProjectId(raw_project_id)
        except ValidationError as exc:
            raise FailClosedError("corrupt_project_identity", f"Invalid project_id: {raw_project_id!r}.") from exc
        return cls(
            format=mapping["format"],  # type: ignore[arg-type]
            project_id=pid,
            canonical_shared_root=mapping["canonical_shared_root"],  # type: ignore[arg-type]
            created_at=mapping["created_at"],  # type: ignore[arg-type]
        )


def _schema_lock_key(layout: ProjectLayout) -> LockKey:
    return LockKey(
        domain="shared",
        rank=SharedSchemaLockRank.SCHEMA.value,
        path=layout.schema_lock_file,
    )


def _is_schema_lock_held(locks: LockHierarchy, key: LockKey) -> bool:
    canonical = key.canonical_path
    return any(
        held_key.domain == "shared" and held_key.canonical_path == canonical for held_key, _ in locks.held_locks()
    )


def _sentinel_exists(layout: ProjectLayout) -> bool:
    try:
        os.lstat(layout.initializing_sentinel_file)
    except FileNotFoundError:
        return False
    return True


def _assert_not_initializing(layout: ProjectLayout) -> None:
    if _sentinel_exists(layout):
        raise FailClosedError(
            "project_initialization_incomplete",
            f"Shared root has an active initialization sentinel: {layout.initializing_sentinel_file}",
        )


def _read_schema_unlocked(layout: ProjectLayout, storage: DurableStore) -> ProjectSchema:
    _assert_not_initializing(layout)
    try:
        raw = storage.read_json_limited(
            layout.schema_version_file, max_bytes=SCHEMA_MAX_BYTES, record_type="project_schema"
        )
    except FileNotFoundError as exc:
        raise FailClosedError(
            "missing_project_schema", f"Project schema not found: {layout.schema_version_file}"
        ) from exc
    return ProjectSchema.from_dict(raw)


def _read_identity_unlocked(layout: ProjectLayout, storage: DurableStore) -> ProjectIdentity:
    _assert_not_initializing(layout)
    try:
        raw = storage.read_json_limited(
            layout.identity_file, max_bytes=IDENTITY_MAX_BYTES, record_type="project_identity"
        )
    except FileNotFoundError as exc:
        raise FailClosedError(
            "missing_project_identity", f"Project identity not found: {layout.identity_file}"
        ) from exc
    return ProjectIdentity.from_dict(raw)


def _with_schema_read_lock(
    layout: ProjectLayout,
    locks: LockHierarchy | None,
    reader: Callable[[], _T],
    *,
    blocking: bool = True,
) -> _T:
    require_strict_bool(blocking, "blocking")
    hierarchy = locks if locks is not None else LockHierarchy()
    key = _schema_lock_key(layout)
    if _is_schema_lock_held(hierarchy, key):
        return reader()
    with hierarchy.shared(key, blocking=blocking, create=False) as acq:
        if not acq.acquired:
            reason = project_reason(ProjectReasonCode.LOCK_CONTENDED) if (not blocking and not acq.is_missing) else None
            raise FailClosedError(
                "schema_lock_unavailable",
                f"Cannot acquire shared schema lock ({acq.reason}): {layout.schema_lock_file}",
                reason=reason,
            )
        return reader()


def validate_project_schema(
    shared_root: Path | str,
    *,
    storage: DurableStore,
    locks: LockHierarchy | None = None,
) -> ProjectSchema:
    """Validate ``schema/version.json`` under ``SCHEMA(10, SH, create=False)`` (fail-closed if missing)."""
    layout = ProjectLayout(lexical_absolute_path(shared_root))
    return _with_schema_read_lock(layout, locks, lambda: _read_schema_unlocked(layout, storage))


def read_project_identity(
    shared_root: Path | str,
    *,
    storage: DurableStore,
    locks: LockHierarchy | None = None,
    blocking: bool = True,
) -> ProjectIdentity:
    """Read ``project/identity.json`` under ``SCHEMA(10, SH, create=False)`` (fail-closed if missing)."""
    layout = ProjectLayout(lexical_absolute_path(shared_root))
    return _with_schema_read_lock(layout, locks, lambda: _read_identity_unlocked(layout, storage), blocking=blocking)


def _check_identity_match(
    existing: ProjectIdentity,
    canonical_root: Path,
    requested_pid: ProjectId | None,
) -> None:
    if existing.canonical_shared_root != os.fspath(canonical_root):
        raise ConflictError(
            "project_root_mismatch",
            (
                f"Existing canonical_shared_root {existing.canonical_shared_root!r} "
                f"does not match {os.fspath(canonical_root)!r}."
            ),
        )
    if requested_pid is not None and existing.project_id != requested_pid:
        raise ConflictError(
            "project_id_mismatch",
            f"Existing project_id {existing.project_id.value!r} does not match requested {requested_pid.value!r}.",
        )


def _validate_sentinel_and_existing(
    layout: ProjectLayout,
    storage: DurableStore,
    canonical_root: Path,
    requested_pid: ProjectId | None,
) -> tuple[ProjectId, str]:
    sentinel_raw = storage.read_json_limited(
        layout.initializing_sentinel_file,
        max_bytes=INITIALIZING_SENTINEL_MAX_BYTES,
        record_type="initializing_project_sentinel",
    )
    sentinel = ProjectIdentity.from_dict(sentinel_raw)
    _check_identity_match(sentinel, canonical_root, requested_pid)
    if layout.schema_version_file.exists():
        ProjectSchema.from_dict(
            storage.read_json_limited(
                layout.schema_version_file,
                max_bytes=SCHEMA_MAX_BYTES,
                record_type="project_schema",
            )
        )
    if layout.identity_file.exists():
        existing_identity = ProjectIdentity.from_dict(
            storage.read_json_limited(
                layout.identity_file,
                max_bytes=IDENTITY_MAX_BYTES,
                record_type="project_identity",
            )
        )
        _check_identity_match(existing_identity, canonical_root, sentinel.project_id)
        if existing_identity.created_at != sentinel.created_at:
            raise ConflictError(
                "project_identity_mismatch",
                (
                    f"Existing identity created_at {existing_identity.created_at!r} "
                    f"does not match sentinel created_at {sentinel.created_at!r}."
                ),
            )
    return sentinel.project_id, sentinel.created_at


def _unexpected_uninitialized_entries(canonical_root: Path, layout: ProjectLayout) -> list[str]:
    entries = [entry for entry in os.listdir(canonical_root) if entry != "locks"]
    lock_entries = (
        [entry for entry in os.listdir(layout.locks_dir) if entry != layout.schema_lock_file.name]
        if layout.locks_dir.is_dir()
        else []
    )
    if not entries and not lock_entries:
        return []
    return sorted(entries + [f"locks/{entry}" for entry in lock_entries])


def _reject_uninitialized_if_unchanged(canonical_root: Path, layout: ProjectLayout) -> None:
    unexpected = _unexpected_uninitialized_entries(canonical_root, layout)
    if unexpected and not _sentinel_exists(layout) and not layout.schema_version_file.exists():
        raise FailClosedError(
            "uninitialized_project_data",
            f"Shared root contains existing data without Format-7 schema: {unexpected}",
        )


def initialize_shared_root(
    shared_root: Path | str,
    *,
    storage: DurableStore,
    project_id: ProjectId | str | None = None,
    created_at: datetime | None = None,
    locks: LockHierarchy | None = None,
) -> ProjectIdentity:
    """Initialize a Format-7 shared project root with physical canonicalization (AA-03).

    Hard-rejects any symlink component in ``shared_root`` or its ancestors, writes
    ``.initializing-project.json`` sentinel, creates all core directories and
    ``locks/schema.lock``, publishes ``project/identity.json`` and
    ``schema/version.json`` (``format == 7``), then unlinks the sentinel and
    fsyncs ``shared_root``.
    """
    canonical_root = canonicalize_shared_root(shared_root)
    layout = ProjectLayout(canonical_root)
    resolved_pid = _coerce_project_id(project_id, canonical_root)
    if created_at is not None and (type(created_at) is not datetime or created_at.tzinfo is not timezone.utc):
        raise ValidationError("invalid_utc_datetime", "created_at must be a UTC-aware datetime.")
    created_ts = format_utc_seconds(created_at if created_at is not None else datetime.now(timezone.utc))

    if canonical_root.is_dir():
        pre_schema_exists = layout.schema_version_file.exists()
        pre_sentinel_exists = _sentinel_exists(layout)
        if pre_sentinel_exists:
            try:
                _validate_sentinel_and_existing(
                    layout,
                    storage,
                    canonical_root,
                    resolved_pid if project_id is not None else None,
                )
            except FileNotFoundError:
                if layout.schema_version_file.exists():
                    _read_schema_unlocked(layout, storage)
                else:
                    _reject_uninitialized_if_unchanged(canonical_root, layout)
        elif pre_schema_exists:
            _read_schema_unlocked(layout, storage)
        else:
            _reject_uninitialized_if_unchanged(canonical_root, layout)

    storage.ensure_directory(canonical_root, mode=0o755)
    ensure_lock_file(layout.schema_lock_file, mode=0o644)

    hierarchy = locks if locks is not None else LockHierarchy()
    key = _schema_lock_key(layout)
    with hierarchy.exclusive(key, create=False) as acq:
        if not acq.acquired:
            raise FailClosedError(
                "schema_lock_unavailable",
                f"Failed to acquire exclusive schema lock: {layout.schema_lock_file}",
            )

        schema_exists = layout.schema_version_file.exists()
        sentinel_exists = _sentinel_exists(layout)

        if schema_exists and not sentinel_exists:
            _read_schema_unlocked(layout, storage)
            existing_identity = _read_identity_unlocked(layout, storage)
            _check_identity_match(existing_identity, canonical_root, resolved_pid if project_id is not None else None)
            for directory in layout.core_directories():
                storage.ensure_directory(directory, mode=0o755)
            for lock_file in layout.precreated_lock_files():
                if lock_file != layout.schema_lock_file:
                    ensure_lock_file(lock_file, mode=0o644)
            return existing_identity

        if not schema_exists and not sentinel_exists:
            unexpected = _unexpected_uninitialized_entries(canonical_root, layout)
            if unexpected:
                raise FailClosedError(
                    "uninitialized_project_data",
                    f"Shared root contains existing data without Format-7 schema: {unexpected}",
                )

        if sentinel_exists:
            resolved_pid, created_ts = _validate_sentinel_and_existing(
                layout,
                storage,
                canonical_root,
                resolved_pid if project_id is not None else None,
            )

        sentinel_payload: dict[str, object] = {
            "format": FORMAT_VERSION,
            "project_id": resolved_pid.value,
            "canonical_shared_root": os.fspath(canonical_root),
            "created_at": created_ts,
        }
        sentinel_stat = storage.atomic_replace_json(
            layout.initializing_sentinel_file,
            sentinel_payload,
            max_bytes=INITIALIZING_SENTINEL_MAX_BYTES,
        )

        for directory in layout.core_directories():
            storage.ensure_directory(directory, mode=0o755)
        for lock_file in layout.precreated_lock_files():
            if lock_file != layout.schema_lock_file:
                ensure_lock_file(lock_file, mode=0o644)

        identity = ProjectIdentity(
            format=FORMAT_VERSION,
            project_id=resolved_pid,
            canonical_shared_root=os.fspath(canonical_root),
            created_at=created_ts,
        )
        schema = ProjectSchema(
            name=SCHEMA_NAME,
            format=FORMAT_VERSION,
            minimum_reader_format=FORMAT_VERSION,
            created_at=created_ts,
        )
        storage.atomic_replace_json(
            layout.identity_file,
            identity.to_dict(),
            max_bytes=IDENTITY_MAX_BYTES,
        )
        storage.atomic_replace_json(
            layout.schema_version_file,
            schema.to_dict(),
            max_bytes=SCHEMA_MAX_BYTES,
        )

        if sentinel_stat is not None:
            storage.unlink_if_same_inode(
                layout.initializing_sentinel_file,
                sentinel_stat.st_dev,
                sentinel_stat.st_ino,
                sync_parent=True,
            )
        else:
            try:
                os.unlink(layout.initializing_sentinel_file)
            except FileNotFoundError:
                pass
            storage.fsync_directory(canonical_root)

        return identity


__all__ = (
    "FORMAT_VERSION",
    "SCHEMA_NAME",
    "ProjectIdentity",
    "ProjectSchema",
    "SharedSchemaLockRank",
    "canonicalize_shared_root",
    "initialize_shared_root",
    "read_project_identity",
    "validate_project_schema",
)
