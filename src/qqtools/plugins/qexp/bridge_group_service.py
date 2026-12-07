"""Offline verification of the released 1.3.35 Group service bootstrap."""

# QQTOOLS-COMPAT-0029

from __future__ import annotations

import stat
import uuid
from pathlib import Path
from typing import Any

from .runtime.group_discovery import locator
from .runtime.group_namespace import group_authority_identity
from .runtime.store import read_json_limited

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
    return root / "schema" / "group-service.json"


def _identity(root: Path) -> dict[str, Any]:
    authority = group_authority_identity(root)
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


def _validate_record(root: Path, value: object) -> dict[str, Any]:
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
    if value["identity"] != _identity(root):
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


def _read_record(root: Path) -> dict[str, Any] | None:
    path = activation_path(root)
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > MAX_RECORD_BYTES:
        raise RuntimeError("Group service activation record is not a bounded regular file")
    value = read_json_limited(path, max_bytes=MAX_RECORD_BYTES, record_type="group_service_activation")
    return _validate_record(root, value)


def validate_bridge_group_service(root: Path) -> None:
    record = _read_record(root)
    layout = locator.read_group_service_layout(root)
    if record is None or record["layout"] != {
        "revision": layout["revision"],
        "manifest_digest": layout["manifest_digest"],
    }:
        raise RuntimeError("Bridge Group service activation disagrees with the locator layout")
