"""Project layout contract validation, machine records, and registration I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config_types import RootConfig
from .attempt_logs import log_admission_status
from .group_discovery.activation import validate_group_service_readiness
from .group_namespace import group_directory
from .group_working_set import require_active_index
from .paths import machine_path, machine_registration_path, shared_paths
from .project_activation import _read_regular_json, read_project_id
from .project_format import UnsupportedFormatError, validate_machine_document, validate_project_format
from .registration_protocol import read_registration_document, validate_registration
from .store import atomic_replace, read_json_limited


def _initialization_path(cfg: RootConfig) -> Path:
    return cfg.shared_root / ".initializing-project.json"


def pending_initialization(cfg: RootConfig) -> dict[str, Any] | None:
    try:
        intent = _read_regular_json(_initialization_path(cfg))
    except FileNotFoundError:
        return None
    if (
        set(intent) != {"version", "shared_root", "created_at"}
        or intent.get("version") != 1
        or intent.get("shared_root") != str(cfg.shared_root)
        or not isinstance(intent.get("created_at"), str)
    ):
        raise RuntimeError("Invalid Project initialization record. Preserve the existing Project.")
    return intent


def validate_project_layout(cfg: RootConfig) -> None:
    """Check the shared directory layout used by both bridge and current Projects."""
    if pending_initialization(cfg) is not None:
        raise RuntimeError("Project initialization is incomplete. Rerun qexp project init.")
    forbidden = {"global", "batches", "resubmit", "resubmit_operations"}
    present = forbidden.intersection(path.name for path in cfg.shared_root.iterdir())
    if present:
        raise RuntimeError(f"Mixed qexp schema root contains obsolete paths: {sorted(present)}.")
    required = {
        "schema",
        "project",
        "clock-observations",
        "tasks",
        "attempts",
        "operations",
        "idempotency",
        "claims",
        "machines",
        "locks",
        "events",
        "indexes",
    }
    missing = [name for name in required if not (cfg.shared_root / name).is_dir()]
    missing.sort()
    if missing:
        raise RuntimeError(f"qexp Project root is incomplete; missing {missing}.")
    group_directory(cfg.shared_root)
    required_subdirs = [
        shared_paths(cfg.shared_root)["availability"],
        shared_paths(cfg.shared_root)["offer_deadlines"],
    ]
    missing_subdirs = sorted(str(path.relative_to(cfg.shared_root)) for path in required_subdirs if not path.is_dir())
    if missing_subdirs:
        raise RuntimeError(f"qexp Project root is incomplete; missing {missing_subdirs}.")


def validate_root_contract(
    cfg: RootConfig, *, check_attempt_logs: bool = True, allow_activating_fence: bool = False
) -> None:
    if allow_activating_fence:
        from .project_format import (
            is_ranked_queue_activating,
            read_project_schema,
            validate_project_schema_for_activation,
        )

        if is_ranked_queue_activating(cfg):
            validate_project_schema_for_activation(read_project_schema(cfg))
        else:
            validate_project_format(cfg)
    else:
        validate_project_format(cfg)
    validate_project_layout(cfg)
    if check_attempt_logs:
        readiness = log_admission_status(cfg.shared_root)
        if readiness["state"] != "ready" and readiness.get("reason") != "current_attempt_log_unavailable":
            raise RuntimeError(f"Project Attempt log readiness is unverified ({readiness['reason']}).")
    require_active_index(cfg.shared_root)
    validate_group_service_readiness(cfg.shared_root)


def load_machine_record(cfg: RootConfig) -> dict[str, Any] | None:
    path = machine_path(cfg.shared_root, cfg.machine_name)
    try:
        document = read_json_limited(path, max_bytes=65536, record_type="machine declaration")
    except FileNotFoundError:
        return None
    except (ValueError, RuntimeError) as exc:
        raise UnsupportedFormatError(f"machine record at {path}") from exc
    validate_machine_document(document, path)
    return document


def save_machine_record(cfg: RootConfig, record: dict[str, Any]) -> None:
    atomic_replace(machine_path(cfg.shared_root, cfg.machine_name), record)


def load_machine_registration(cfg: RootConfig) -> dict[str, Any] | None:
    """Read the project-owned logical-machine registration, when present."""
    return read_registration_document(cfg)


def save_machine_registration(cfg: RootConfig, record: dict[str, Any]) -> None:
    """Publish a current-protocol registration with its required writer fence."""
    validate_registration(record.get("registration"), read_project_id(cfg.shared_root), cfg)
    atomic_replace(machine_registration_path(cfg.shared_root, cfg.machine_name), record)
