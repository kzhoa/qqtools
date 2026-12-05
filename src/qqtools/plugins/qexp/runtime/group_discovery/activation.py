"""Initialization and activation evidence for Group service locators."""

from __future__ import annotations

import os
import stat
import uuid
from pathlib import Path
from typing import Any

from ..group_namespace import group_authority_identity, group_directory, has_completed_group_authority
from ..locks import schema_lock
from ..paths import shared_paths
from ..protocol_compatibility import GROUP_SERVICE_CAPABILITY
from ..records import utc_now
from ..store import atomic_replace, read_json, read_json_limited, require_json_size
from . import locator

PROTOCOL = "group-service-v1"
WRITER_FLOOR = "1.3.22"
ACTIVATION_VERSION = 1
MAX_RECORD_BYTES = 16 * 1024
_CURSOR_NAMES = ("groups", "submissions", "submission_control", "group_control", "cleanup", "discovery_debt")
_CURSOR_FIELDS = frozenset({"directory_revision", "cookie", "complete"})
_REVISION_FIELDS = frozenset({"device", "inode", "size", "mtime_ns", "ctime_ns"})
_RECORD_FIELDS = frozenset(
    {
        "version",
        "revision",
        "protocol",
        "identity",
        "state",
        "activation_epoch",
        "writer_floor",
        "layout",
        "bootstrap",
        "diagnostic",
        "updated_at",
    }
)
_IDENTITY_FIELDS = frozenset({"project_id", "group_directory_identity"})


def activation_path(root: Path) -> Path:
    return Path(root) / "schema" / "group-service.json"


def group_service_routing_state(root: Path) -> str | None:
    """Distinguish an unused service from unavailable canonical evidence."""
    try:
        has_capability = GROUP_SERVICE_CAPABILITY in _read_capabilities(root)
        record = _read_record(root)
        if record is None:
            return "degraded" if has_capability else None
        if not _has_completed_layout(root, record):
            return "degraded"
        return "active" if has_capability else None
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        return "degraded"


def read_group_service_activation_record(root: Path, *, storage: Any | None = None) -> dict[str, Any] | None:
    """Read and validate the activation record, optionally through migration storage."""
    return _read_record(Path(root), storage=storage)


def _identity(root: Path, *, storage: Any | None = None) -> dict[str, Any]:
    authority = group_authority_identity(root, storage=storage)
    return {
        "project_id": authority["project_id"],
        "group_directory_identity": dict(authority["directory_identity"]),
    }


def _uuid_token(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a UUID")
    try:
        parsed = uuid.UUID(value)
    except (ValueError, AttributeError) as exc:
        raise ValueError(f"{label} must be a UUID") from exc
    if parsed.int == 0 or value not in {parsed.hex, str(parsed)}:
        raise ValueError(f"{label} must be a canonical non-zero UUID")
    return value


def _validate_cursor(value: object, label: str) -> dict[str, Any]:
    if type(value) is not dict or set(value) != _CURSOR_FIELDS:
        raise RuntimeError(f"Group service bootstrap cursor {label} has an invalid shape")
    directory_revision = value["directory_revision"]
    if directory_revision is not None and (
        type(directory_revision) is not dict
        or set(directory_revision) != _REVISION_FIELDS
        or any(type(item) is not int or item < 0 for item in directory_revision.values())
    ):
        raise RuntimeError(f"Group service bootstrap cursor {label} has an invalid directory revision")
    if type(value["cookie"]) is not int or not 0 <= value["cookie"] <= (1 << 63) - 1:
        raise RuntimeError(f"Group service bootstrap cursor {label} has an invalid cookie")
    if type(value["complete"]) is not bool:
        raise RuntimeError(f"Group service bootstrap cursor {label} has an invalid completion flag")
    return value


def _validate_bootstrap(value: object) -> dict[str, Any]:
    fields = {"generation", "phase", "cursors", "stable_pass", "post_fence", "completed_at"}
    if type(value) is not dict or set(value) != fields:
        raise RuntimeError("Group service bootstrap record has an invalid shape")
    _uuid_token(value["generation"], "bootstrap generation")
    if value["phase"] != "complete" or value["post_fence"] is not True:
        raise RuntimeError("Group service activation is incomplete")
    cursors = value["cursors"]
    if type(cursors) is not dict or set(cursors) != set(_CURSOR_NAMES):
        raise RuntimeError("Group service bootstrap cursors are invalid")
    for name, cursor in cursors.items():
        _validate_cursor(cursor, name)
    if type(value["stable_pass"]) is not int or value["stable_pass"] < 1:
        raise RuntimeError("Group service bootstrap stable pass is invalid")
    if not isinstance(value["completed_at"], str) or not value["completed_at"]:
        raise RuntimeError("Group service bootstrap completion time is invalid")
    return value


def _validate_record(root: Path, value: object, *, storage: Any | None = None) -> dict[str, Any]:
    if type(value) is not dict or set(value) != _RECORD_FIELDS:
        raise RuntimeError("Group service activation record has an invalid shape")
    if type(value["version"]) is not int or value["version"] != ACTIVATION_VERSION:
        raise RuntimeError("Group service activation record version is unsupported")
    if type(value["revision"]) is not int or value["revision"] < 1:
        raise RuntimeError("Group service activation revision is invalid")
    if value["protocol"] != PROTOCOL or value["state"] != "active":
        raise RuntimeError("Group service activation protocol or state is invalid")
    if type(value["identity"]) is not dict or set(value["identity"]) != _IDENTITY_FIELDS:
        raise RuntimeError("Group service activation identity is invalid")
    if value["identity"] != _identity(root, storage=storage):
        raise RuntimeError("Group service activation identity does not match current authority")
    _uuid_token(value["activation_epoch"], "activation epoch")
    if value["writer_floor"] != WRITER_FLOOR:
        raise RuntimeError("Group service writer floor is invalid")
    layout = value["layout"]
    if (
        type(layout) is not dict
        or set(layout) != {"revision", "manifest_digest"}
        or type(layout["revision"]) is not int
        or layout["revision"] != 1
        or not isinstance(layout["manifest_digest"], str)
        or len(layout["manifest_digest"]) != 64
    ):
        raise RuntimeError("Group service activation layout evidence is invalid")
    _validate_bootstrap(value["bootstrap"])
    diagnostic = value["diagnostic"]
    if diagnostic is not None and (
        type(diagnostic) is not dict
        or set(diagnostic) != {"code", "detail"}
        or not all(isinstance(diagnostic[key], str) and len(diagnostic[key]) <= 512 for key in diagnostic)
    ):
        raise RuntimeError("Group service activation diagnostic is invalid")
    if not isinstance(value["updated_at"], str):
        raise RuntimeError("Group service activation timestamp is invalid")
    return value


def _read_record(root: Path, *, storage: Any | None = None) -> dict[str, Any] | None:
    path = activation_path(root)
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > MAX_RECORD_BYTES:
        raise RuntimeError("Group service activation record is not a bounded regular file")
    value = (
        storage.read_json_limited(path, max_bytes=MAX_RECORD_BYTES)
        if storage is not None
        else read_json_limited(path, max_bytes=MAX_RECORD_BYTES, record_type="group_service_activation")
    )
    return _validate_record(root, value, storage=storage)


def _write_record(root: Path, record: dict[str, Any], *, storage: Any | None = None) -> dict[str, Any]:
    _validate_record(root, record, storage=storage)
    require_json_size(record, max_bytes=MAX_RECORD_BYTES, record_type="group_service_activation")
    path = activation_path(root)
    if storage is None:
        atomic_replace(path, record)
    else:
        storage.atomic_replace(path, record)
    persisted = _read_record(root, storage=storage)
    if persisted is None:
        raise RuntimeError("Group service activation record disappeared while being written")
    if persisted != record:
        raise RuntimeError("Group service activation record changed while being written")
    return persisted


def _read_capabilities(root: Path, *, storage: Any | None = None) -> list[str]:
    read = storage.read_json_limited if storage is not None else read_json_limited
    schema = read(root / "schema" / "version.json", max_bytes=MAX_RECORD_BYTES)["schema"]
    capabilities = schema["required_capabilities"]
    if not isinstance(capabilities, list) or not all(isinstance(item, str) for item in capabilities):
        raise RuntimeError("Group service schema capabilities are malformed")
    return capabilities


def _has_completed_layout(root: Path, record: dict[str, Any], *, storage: Any | None = None) -> bool:
    layout = locator.read_group_service_layout_marker(root, storage=storage)
    return record["layout"] == {"revision": layout["revision"], "manifest_digest": layout["manifest_digest"]}


def is_group_service_active(root: Path, *, storage: Any | None = None) -> bool:
    """Return whether active state, post-fence proof, layout, and capability agree."""
    root = Path(root)
    try:
        record = _read_record(root, storage=storage)
        return (
            record is not None
            and GROUP_SERVICE_CAPABILITY in _read_capabilities(root, storage=storage)
            and _has_completed_layout(root, record, storage=storage)
        )
    except (OSError, RuntimeError, TypeError, ValueError, KeyError):
        return False


def _require_empty_group_namespace(root: Path) -> None:
    with os.scandir(group_directory(root)) as entries:
        if any(entry.name != ".authority-identity" for entry in entries):
            raise RuntimeError("Project Group service must be completed on qqtools 1.3.35 before upgrading.")


def validate_group_service_readiness(root: Path) -> None:
    """A populated isolated namespace requires a completed locator service."""
    if not has_completed_group_authority(root, _read_capabilities(root)):
        raise RuntimeError("Complete Group authority activation on qqtools 1.3.35 before upgrading.")
    state = group_service_routing_state(root)
    if state == "degraded":
        raise RuntimeError("Group service activation evidence is unavailable")
    if state is None:
        _require_empty_group_namespace(root)


def initialize_empty_group_service(cfg: object) -> None:
    """Publish the canonical service record for an empty isolated namespace."""
    root = cfg.shared_root
    _require_empty_group_namespace(root)
    record = _read_record(root)
    if record is not None:
        if not _has_completed_layout(root, record):
            raise RuntimeError("Group service activation layout evidence disagrees with the locator layout")
        return
    layout = locator.ensure_group_service_layout(cfg)
    now = utc_now()
    _write_record(
        root,
        {
            "version": ACTIVATION_VERSION,
            "revision": 1,
            "protocol": PROTOCOL,
            "identity": _identity(root),
            "state": "active",
            "activation_epoch": uuid.uuid4().hex,
            "writer_floor": WRITER_FLOOR,
            "layout": {"revision": layout["revision"], "manifest_digest": layout["manifest_digest"]},
            "bootstrap": {
                "generation": uuid.uuid4().hex,
                "phase": "complete",
                "cursors": {
                    name: {"directory_revision": None, "cookie": 0, "complete": True} for name in _CURSOR_NAMES
                },
                "stable_pass": 1,
                "post_fence": True,
                "completed_at": now,
            },
            "diagnostic": None,
            "updated_at": now,
        },
    )


def ensure_group_service_ready(cfg: object) -> None:
    """Prepare an unused isolated service before the first Group is created."""
    root = cfg.shared_root
    validate_group_service_readiness(root)
    if is_group_service_active(root):
        return
    with schema_lock(root):
        if is_group_service_active(root):
            return
        schema_path = shared_paths(root)["schema"] / "version.json"
        schema = read_json(schema_path)
        capabilities = schema["schema"]["required_capabilities"]
        if GROUP_SERVICE_CAPABILITY in capabilities:
            raise RuntimeError("Group service activation evidence is unavailable")
        initialize_empty_group_service(cfg)
        capabilities.append(GROUP_SERVICE_CAPABILITY)
        atomic_replace(schema_path, schema)
