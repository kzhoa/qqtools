"""Project schema validation, initialization, and configuration."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from .cli.project_presentation import encode_display_text
from .config_types import RootConfig
from .lease import default_lease_policy_document
from .runtime.group_namespace import group_directory, initialize_group_authority
from .runtime.locks import schema_lock
from .runtime.paths import local_paths, machine_path, machine_registration_path, shared_log_path, shared_paths
from .runtime.project_activation import _read_regular_json, read_project_id
from .runtime.project_format import (
    PROJECT_FORMAT_VERSION,
    UnsupportedFormatError,
    validate_machine_document,
    validate_project_schema,
)
from .runtime.records import utc_now
from .runtime.registration_protocol import validate_registration
from .runtime.store import atomic_replace, read_json, read_json_limited


def _schema_path(cfg: RootConfig) -> Path:
    return shared_paths(cfg.shared_root)["schema"] / "version.json"


def read_schema_version(cfg: RootConfig) -> int | None:
    path = _schema_path(cfg)
    if not path.exists():
        return None
    return _schema_version(read_json(path))


def _schema_version(value: dict[str, Any]) -> int | None:
    schema = value.get("schema")
    if not isinstance(schema, dict) or schema.get("version") is None:
        raise UnsupportedFormatError(None)
    return schema["version"]


def enable_idle_job_activation_writers(cfg: RootConfig, *, expected_project_id: str) -> None:
    validate_root_contract(cfg)
    identity = read_json(cfg.shared_root / "project/identity.json")["project"]
    if identity != {"project_id": expected_project_id, "shared_root": str(cfg.shared_root)}:
        raise RuntimeError("Project identity changed before Idle Job writer verification.")


def validate_project_format(cfg: RootConfig) -> None:
    try:
        schema = read_json_limited(_schema_path(cfg), max_bytes=65536, record_type="Project schema").get("schema")
    except FileNotFoundError as exc:
        raise UnsupportedFormatError(None) from exc
    except (ValueError, RuntimeError) as exc:
        raise UnsupportedFormatError(f"unreadable schema: {exc}") from exc
    validate_project_schema(schema)


def validate_root_contract(cfg: RootConfig) -> None:
    validate_project_format(cfg)
    validate_project_layout(cfg)
    from .runtime.attempt_logs import log_admission_status
    from .runtime.group_discovery.activation import validate_group_service_readiness
    from .runtime.group_working_set_migration import require_active_index

    readiness = log_admission_status(cfg.shared_root)
    if readiness["state"] != "ready" and readiness.get("reason") != "current_attempt_log_unavailable":
        raise RuntimeError(f"Project Attempt log readiness is unverified ({readiness['reason']}).")
    require_active_index(cfg.shared_root)
    validate_group_service_readiness(cfg.shared_root)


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
    groups = group_directory(cfg.shared_root)
    if not groups.is_dir():
        # Activation can atomically move the canonical directory after it was
        # resolved. Re-resolve with journal identity checks before failing.
        groups = group_directory(cfg.shared_root)
        if not groups.is_dir():
            missing.append(groups.name)
    missing.sort()
    if missing:
        raise RuntimeError(f"qexp Project root is incomplete; missing {missing}.")
    required_subdirs = [
        shared_paths(cfg.shared_root)["availability"],
        shared_paths(cfg.shared_root)["offer_deadlines"],
    ]
    missing_subdirs = sorted(str(path.relative_to(cfg.shared_root)) for path in required_subdirs if not path.is_dir())
    if missing_subdirs:
        raise RuntimeError(f"qexp Project root is incomplete; missing {missing_subdirs}.")


def ensure_shared_layout(cfg: RootConfig) -> None:
    paths = shared_paths(cfg.shared_root)
    for name, path in paths.items():
        if name == "groups":
            path = group_directory(cfg.shared_root)
        if name in {
            "lease_policy",
            "notifications",
            "offer_deadlines_migration",
            "upgrade_journal",
            "upgrade_pause_intent",
            "task_dependencies_state",
        }:
            continue
        path.mkdir(parents=True, exist_ok=True)
    (paths["locks"] / "groups").mkdir(exist_ok=True)
    (paths["locks"] / "tasks").mkdir(exist_ok=True)
    (paths["locks"] / "idempotency").mkdir(exist_ok=True)
    from .runtime.ready import ensure_ready_layout

    ensure_ready_layout(cfg)


def ensure_machine_layout(cfg: RootConfig) -> None:
    paths = local_paths(cfg.runtime_root)
    for name, path in paths.items():
        if name == "groups":
            path = group_directory(cfg.shared_root)
        if name in {"clock_health", "lease_policy_cache", "cpu_policy"}:
            continue
        path.mkdir(parents=True, exist_ok=True)
    machine_dir = shared_paths(cfg.shared_root)["machines"] / cfg.machine_name
    for name in ("state", "events"):
        (machine_dir / name).mkdir(parents=True, exist_ok=True)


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


def _validate_initialization_schema(cfg: RootConfig, version: int | None) -> None:
    if version is not None and version != PROJECT_FORMAT_VERSION:
        raise UnsupportedFormatError(version)
    if version is None and pending_initialization(cfg) is None:
        try:
            has_project_data = any(path.name != "locks" for path in cfg.shared_root.iterdir())
        except FileNotFoundError:
            return
        if has_project_data:
            raise RuntimeError("qexp Project data exists without a schema version. Preserve the existing Project.")


def initialize_shared_root(cfg: RootConfig) -> None:
    existing = read_schema_version(cfg)
    _validate_initialization_schema(cfg, existing)
    if existing == PROJECT_FORMAT_VERSION and pending_initialization(cfg) is None:
        validate_root_contract(cfg)
    with schema_lock(cfg.shared_root):
        existing = read_schema_version(cfg)
        _validate_initialization_schema(cfg, existing)
        intent = pending_initialization(cfg)
        if existing == PROJECT_FORMAT_VERSION and intent is None:
            validate_root_contract(cfg)
        elif intent is None:
            intent = {"version": 1, "shared_root": str(cfg.shared_root), "created_at": utc_now()}
            atomic_replace(_initialization_path(cfg), intent)
        ensure_shared_layout(cfg)
        if intent is not None:
            schema = {
                "schema": {
                    "name": "qexp-runtime",
                    "version": PROJECT_FORMAT_VERSION,
                    "minimum_reader_version": PROJECT_FORMAT_VERSION,
                    "created_at": intent["created_at"],
                    "required_capabilities": [],
                }
            }
            from .runtime.attempt_logs import initialize_empty_log_inventory
            from .runtime.dependency_projection import initialize_empty_projection
            from .runtime.group_discovery.activation import initialize_empty_group_service
            from .runtime.group_working_set_migration import initialize_fresh as initialize_group_working_set

            stable_id = project_id(cfg.shared_root)
            if not initialize_empty_log_inventory(cfg.shared_root, stable_id):
                raise RuntimeError("Fresh qexp Project initialization requires an empty Attempt and machine inventory.")
            identity_path = shared_paths(cfg.shared_root)["project"] / "identity.json"
            atomic_replace(identity_path, {"project": {"project_id": stable_id, "shared_root": str(cfg.shared_root)}})
            initialize_empty_projection(cfg)
            initialize_group_authority(cfg.shared_root, stable_id)
            initialize_empty_group_service(cfg)
            initialize_group_working_set(cfg.shared_root)
            atomic_replace(_schema_path(cfg), schema)
            from .runtime.ready.group_members import initialize_group_ready_members

            initialize_group_ready_members(cfg)
            from .runtime.ready.state import _activate_empty_ready_index

            _activate_empty_ready_index(cfg, uuid.uuid4().hex)
            from .runtime.observation.projection import initialize_empty as initialize_observation_empty

            initialize_observation_empty(cfg)
            from .runtime.submission_control import initialize_empty as initialize_submission_control_empty

            initialize_submission_control_empty(cfg)
            from .runtime.responsibility_store import DurableIO

            _initialization_path(cfg).unlink()
            DurableIO().sync_directory(cfg.shared_root, "project_initialized")
    policy_path = shared_paths(cfg.shared_root)["lease_policy"]
    if not policy_path.exists():
        atomic_replace(policy_path, default_lease_policy_document())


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
    from .runtime.registration_protocol import read_registration_document

    return read_registration_document(cfg)


def save_machine_registration(cfg: RootConfig, record: dict[str, Any]) -> None:
    """Publish a current-protocol registration with its required writer fence."""
    validate_registration(record.get("registration"), read_project_id(cfg.shared_root), cfg)
    atomic_replace(machine_registration_path(cfg.shared_root, cfg.machine_name), record)


def project_id(shared_root: Path) -> str:
    import hashlib

    return hashlib.sha256(str(shared_root).encode()).hexdigest()[:16]


def load_root_config(
    shared_root: str | Path,
    machine_name: str,
    runtime_root: str | Path | None = None,
    *,
    require_initialized: bool = False,
) -> RootConfig:
    shared_root = Path(shared_root).expanduser().resolve()
    cfg = RootConfig(
        shared_root,
        shared_root.parent,
        machine_name,
        Path(runtime_root)
        if runtime_root
        else Path.home() / ".qqtools" / "qexp-runtime" / project_id(shared_root) / machine_name,
    )
    if require_initialized:
        validate_root_contract(cfg)
    elif _schema_path(cfg).exists() and pending_initialization(cfg) is None:
        validate_project_format(cfg)
    return cfg


_CONTEXT_PATH = Path.home() / ".qqtools" / "qexp-context.json"


def context_path() -> Path:
    """Return the current local Project-context file locator."""
    return _CONTEXT_PATH


def save_context(shared_root: str | Path) -> Path:
    """Save the canonical local default-project locator."""
    locator = context_path()
    locator.parent.mkdir(parents=True, exist_ok=True)
    root = Path(shared_root).expanduser().resolve()
    atomic_replace(locator, {"shared_root": str(root)})
    return locator


def load_context() -> dict[str, Any] | None:
    locator = context_path()
    if not locator.exists():
        return None
    display_locator = encode_display_text(str(locator))
    try:
        context = read_json(locator)
    except ValueError as exc:
        detail = encode_display_text(str(exc))
        raise ValueError(f"qexp CLI context at {display_locator} is malformed: {detail}") from exc
    if not isinstance(context, dict):
        raise ValueError(f"qexp CLI context at {display_locator} must be an object.")
    shared_root = context.get("shared_root")
    if not isinstance(shared_root, str) or not shared_root:
        raise ValueError(f"qexp CLI context at {display_locator} shared_root must be a non-empty string.")
    return context


def clear_context() -> bool:
    locator = context_path()
    if not locator.exists():
        return False
    locator.unlink()
    return True


def machine_state_path(cfg: RootConfig, name: str) -> Path:
    return shared_paths(cfg.shared_root)["machines"] / cfg.machine_name / "state" / name


def shared_attempt_log_path(cfg: RootConfig, task_id: str, attempt_id: str) -> Path:
    path = shared_log_path(cfg.shared_root, task_id, attempt_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
