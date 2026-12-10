"""Project-level L1 writer capability ledger under ``<project>/.qexp/project/writer-capabilities.json``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config_types import RootConfig
from .locks import schema_lock
from .paths import shared_paths
from .project_contract import validate_root_contract
from .store import atomic_replace, read_json

WRITER_CAPABILITIES_VERSION = 1
TASK_ENV_WRITER_CAPABILITY = "task_env_v1"
_ALLOWED_KEYS = frozenset({"version", TASK_ENV_WRITER_CAPABILITY})


def writer_capabilities_path(shared_root: Path) -> Path:
    return shared_paths(shared_root)["writer_capabilities"]


def validate_writer_capabilities_document(document: Any, path: Path | None = None) -> dict[str, Any]:
    label = f"writer capabilities at {path}" if path is not None else "writer capabilities"
    if not isinstance(document, dict):
        raise RuntimeError(f"{label} must be a JSON object.")
    if set(document) != _ALLOWED_KEYS:
        raise RuntimeError(f"{label} has unexpected or missing fields.")
    if type(document.get("version")) is not int or document["version"] != WRITER_CAPABILITIES_VERSION:
        raise RuntimeError(f"{label} version is unsupported.")
    if type(document.get(TASK_ENV_WRITER_CAPABILITY)) is not bool:
        raise RuntimeError(f"{label}.{TASK_ENV_WRITER_CAPABILITY} must be a boolean.")
    return {
        "version": WRITER_CAPABILITIES_VERSION,
        TASK_ENV_WRITER_CAPABILITY: document[TASK_ENV_WRITER_CAPABILITY],
    }


def write_writer_capabilities(shared_root: Path, *, task_env_v1: bool = True) -> dict[str, Any]:
    document = {
        "version": WRITER_CAPABILITIES_VERSION,
        TASK_ENV_WRITER_CAPABILITY: bool(task_env_v1),
    }
    atomic_replace(writer_capabilities_path(shared_root), document)
    return document


def read_writer_capabilities(shared_root: Path) -> dict[str, Any] | None:
    path = writer_capabilities_path(shared_root)
    if not path.exists():
        return None
    try:
        document = read_json(path)
    except (OSError, ValueError, TypeError) as exc:
        raise RuntimeError(f"Cannot read writer capabilities at {path}: {exc}") from exc
    return validate_writer_capabilities_document(document, path)


def is_task_env_writer_enabled(shared_root: Path) -> bool:
    document = read_writer_capabilities(shared_root)
    if document is None:
        return False
    return bool(document[TASK_ENV_WRITER_CAPABILITY])


def enable_task_env_writers(cfg: RootConfig, *, expected_project_id: str | None = None) -> dict[str, Any]:
    """Enable ``task_env_v1`` writer capability for an upgraded Project."""
    validate_root_contract(cfg)
    identity_path = shared_paths(cfg.shared_root)["project"] / "identity.json"
    identity = read_json(identity_path).get("project")
    if not isinstance(identity, dict) or identity.get("shared_root") != str(cfg.shared_root):
        raise RuntimeError("Project identity does not match the canonical shared root.")
    if expected_project_id is not None and identity.get("project_id") != expected_project_id:
        raise RuntimeError("Project identity changed before task_env writer verification.")
    with schema_lock(cfg.shared_root):
        existing = read_writer_capabilities(cfg.shared_root)
        if existing is not None and existing[TASK_ENV_WRITER_CAPABILITY]:
            return existing
        return write_writer_capabilities(cfg.shared_root, task_env_v1=True)


__all__ = [
    "TASK_ENV_WRITER_CAPABILITY",
    "WRITER_CAPABILITIES_VERSION",
    "enable_task_env_writers",
    "is_task_env_writer_enabled",
    "read_writer_capabilities",
    "validate_writer_capabilities_document",
    "write_writer_capabilities",
    "writer_capabilities_path",
]
