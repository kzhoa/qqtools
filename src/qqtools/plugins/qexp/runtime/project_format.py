"""Shared Project format contract."""

from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path
from typing import Any

from .paths import shared_paths
from .store import read_json, read_json_limited

PROJECT_FORMAT_VERSION = 7
TASK_EVENTS_CAPABILITY = "task-events-v1"
SUPPORTED_REQUIRED_CAPABILITIES = frozenset({TASK_EVENTS_CAPABILITY})


def is_supported_required_capabilities(value: object) -> bool:
    """Return whether `required_capabilities` is a valid, supported capability list."""
    if not isinstance(value, list):
        return False
    if len(set(value)) != len(value):
        return False
    return all(isinstance(item, str) and item in SUPPORTED_REQUIRED_CAPABILITIES for item in value)


class UnsupportedFormatError(RuntimeError):
    def __init__(self, detected: object):
        super().__init__(
            f"Unsupported qexp schema {detected!r}; expected schema {PROJECT_FORMAT_VERSION}. "
            "Complete the qqtools 1.3.35 bridge and the 1.4.0 offline migration "
            "(docs/spec/qexp_upgrade_guide.md)."
        )


def project_id(shared_root: Path) -> str:
    """Return the deterministic 16-hex identifier derived from the shared root path."""
    return hashlib.sha256(str(shared_root).encode()).hexdigest()[:16]


def schema_version_path(cfg: object) -> Path:
    return shared_paths(cfg.shared_root)["schema"] / "version.json"


def _schema_version(value: dict[str, Any]) -> int | None:
    schema = value.get("schema")
    if not isinstance(schema, dict) or schema.get("version") is None:
        raise UnsupportedFormatError(None)
    return schema["version"]


def read_schema_version(cfg: object) -> int | None:
    path = schema_version_path(cfg)
    if not path.exists():
        return None
    return _schema_version(read_json(path))


def validate_project_format(cfg: object) -> None:
    try:
        schema = read_json_limited(
            schema_version_path(cfg),
            max_bytes=65536,
            record_type="Project schema",
        ).get("schema")
    except FileNotFoundError as exc:
        raise UnsupportedFormatError(None) from exc
    except (ValueError, RuntimeError) as exc:
        raise UnsupportedFormatError(f"unreadable schema: {exc}") from exc
    validate_project_schema(schema)


def validate_project_schema(schema: object) -> None:
    if not isinstance(schema, dict):
        raise UnsupportedFormatError(None)
    version = schema.get("version")
    if type(version) is not int or version != PROJECT_FORMAT_VERSION:
        raise UnsupportedFormatError(version)
    if (
        set(schema) - {"name", "version", "minimum_reader_version", "created_at", "required_capabilities"}
        or schema.get("name") != "qexp-runtime"
        or type(schema.get("minimum_reader_version")) is not int
        or schema["minimum_reader_version"] != PROJECT_FORMAT_VERSION
        or not is_supported_required_capabilities(schema.get("required_capabilities", []))
        or not isinstance(schema.get("created_at"), str)
    ):
        raise UnsupportedFormatError(schema)
    try:
        if datetime.fromisoformat(schema["created_at"]).utcoffset() is None:
            raise ValueError
    except (ValueError, OverflowError) as exc:
        raise UnsupportedFormatError(schema) from exc


def validate_machine_document(document: object, path: Path) -> None:
    machine = document.get("machine") if isinstance(document, dict) else None
    if not isinstance(machine, dict) or machine.get("agent_runtime") != "machine":
        raise UnsupportedFormatError(f"machine record at {path}")
