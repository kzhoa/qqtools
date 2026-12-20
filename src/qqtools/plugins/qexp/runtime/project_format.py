"""Shared Project format contract."""

from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path
from typing import Any

from .paths import shared_paths
from .store import read_json, read_json_limited

PROJECT_FORMAT_VERSION = 7
TASK_EVENTS_CAPABILITY = "task-events-v2"
RANKED_QUEUE_CAPABILITY = "ranked-queue-v1"
SUPPORTED_REQUIRED_CAPABILITIES = frozenset({TASK_EVENTS_CAPABILITY, RANKED_QUEUE_CAPABILITY})


def is_supported_required_capabilities(value: object) -> bool:
    """Return whether `required_capabilities` is a valid, supported capability list."""
    return (
        isinstance(value, list)
        and len(value) == len(SUPPORTED_REQUIRED_CAPABILITIES)
        and all(isinstance(item, str) for item in value)
        and set(value) == SUPPORTED_REQUIRED_CAPABILITIES
    )


def _format_unsupported_message(detected: object, message: str | None = None) -> str:
    if message is not None:
        return message
    if isinstance(detected, dict):
        caps = detected.get("required_capabilities")
        if isinstance(caps, list):
            unsupported = [
                item for item in caps if not isinstance(item, str) or item not in SUPPORTED_REQUIRED_CAPABILITIES
            ]
            if unsupported:
                return (
                    f"Unsupported qexp Project required_capabilities {unsupported!r}. "
                    f"This binary expected schema {PROJECT_FORMAT_VERSION} "
                    f"with supported capabilities {sorted(SUPPORTED_REQUIRED_CAPABILITIES)!r}. "
                    "Upgrade qqtools on this machine before accessing this Project."
                )
            missing = sorted(SUPPORTED_REQUIRED_CAPABILITIES - set(caps))
            if missing:
                return (
                    f"Unsupported qexp Project required_capabilities {caps!r}; "
                    f"missing required capabilities {missing!r}. "
                    f"This binary requires schema {PROJECT_FORMAT_VERSION} "
                    f"with capabilities {sorted(SUPPORTED_REQUIRED_CAPABILITIES)!r}."
                )
    return f"Unsupported qexp schema {detected!r}; expected schema {PROJECT_FORMAT_VERSION}."


class UnsupportedFormatError(RuntimeError):
    def __init__(self, detected: object, *, message: str | None = None):
        self.detected = detected
        super().__init__(_format_unsupported_message(detected, message=message))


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


def read_project_schema(cfg: object) -> dict[str, Any]:
    """Read raw schema dict from schema/version.json with bounded I/O."""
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
    if not isinstance(schema, dict):
        raise UnsupportedFormatError(None)
    return schema


def read_project_required_capabilities(cfg: object) -> frozenset[str]:
    """Return the validated required_capabilities set for an admitted Project."""
    schema = read_project_schema(cfg)
    validate_project_schema(schema)
    return frozenset(schema.get("required_capabilities", []))


def project_scheduling_model(cfg: object) -> str:
    """Return 'ranked_queue_v1' after validating the Project schema."""
    read_project_required_capabilities(cfg)
    return "ranked_queue_v1"


def validate_project_format(cfg: object) -> dict[str, Any]:
    schema = read_project_schema(cfg)
    validate_project_schema(schema)
    return schema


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
