"""Project schema validation, initialization, and configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config_types import RootConfig
from .runtime.group_namespace import group_directory, initialize_group_authority
from .runtime.lease import default_lease_policy_document
from .runtime.locks import schema_lock
from .runtime.paths import local_paths, shared_log_path, shared_paths
from .runtime.paths import machine_path as machine_path
from .runtime.project_contract import _initialization_path
from .runtime.project_contract import load_machine_record as load_machine_record
from .runtime.project_contract import load_machine_registration as load_machine_registration
from .runtime.project_contract import pending_initialization as pending_initialization
from .runtime.project_contract import save_machine_record as save_machine_record
from .runtime.project_contract import save_machine_registration as save_machine_registration
from .runtime.project_contract import validate_project_layout as validate_project_layout
from .runtime.project_contract import validate_root_contract as validate_root_contract
from .runtime.project_format import (
    PROJECT_FORMAT_VERSION,
    RANKED_QUEUE_CAPABILITY,
    TASK_EVENTS_CAPABILITY,
    UnsupportedFormatError,
    project_id,
    read_schema_version,
    schema_version_path,
    validate_project_format,
)
from .runtime.project_format import validate_project_schema as validate_project_schema
from .runtime.records import utc_now
from .runtime.store import atomic_replace, read_json
from .saved_context import clear_context as clear_context
from .saved_context import context_path as context_path
from .saved_context import load_context as load_context
from .saved_context import save_context as save_context


def _schema_path(cfg: RootConfig) -> Path:
    return schema_version_path(cfg)


def enable_idle_job_activation_writers(cfg: RootConfig, *, expected_project_id: str) -> None:
    validate_root_contract(cfg)
    identity = read_json(cfg.shared_root / "project/identity.json")["project"]
    if identity != {"project_id": expected_project_id, "shared_root": str(cfg.shared_root)}:
        raise RuntimeError("Project identity changed before Idle Job writer verification.")


def ensure_shared_layout(cfg: RootConfig) -> None:
    paths = shared_paths(cfg.shared_root)
    for name, path in paths.items():
        if name == "groups":
            continue
        if name in {
            "lease_policy",
            "writer_capabilities",
            "notifications",
            "availability",
            "availability_active",
            "offer_deadlines",
            "offer_deadlines_active",
            "offer_deadline_cursors",
            "offer_deadlines_migration",
            "ready",
            "ready_home",
            "ready_shared",
            "ready_catalogs",
            "ready_reservations",
            "ready_cursors",
            "ready_builds",
            "ready_primary",
            "ready_group_members",
            "ready_group_member_groups",
            "ready_locks",
            "upgrade_journal",
            "upgrade_pause_intent",
            "task_dependencies_state",
            "ranked_queue_activation",
            "scheduling",
            "rank_authority",
            "ready_v3",
            "ready_v3_state",
            "ready_v3_owners",
            "ready_v3_dirty",
            "ready_v3_owners_dir",
        }:
            continue
        path.mkdir(parents=True, exist_ok=True)
    (paths["locks"] / "groups").mkdir(exist_ok=True)
    (paths["locks"] / "tasks").mkdir(exist_ok=True)
    (paths["locks"] / "idempotency").mkdir(exist_ok=True)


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
                    "required_capabilities": [TASK_EVENTS_CAPABILITY, RANKED_QUEUE_CAPABILITY],
                }
            }
            from .runtime.attempt_logs import initialize_empty_log_inventory
            from .runtime.dependency_projection import initialize_empty_projection
            from .runtime.group_discovery.activation import initialize_empty_group_service
            from .runtime.group_working_set import initialize_index as initialize_group_working_set
            from .runtime.observation.projection import initialize_empty as initialize_observation_empty
            from .runtime.rank_authority import initialize_rank_authority
            from .runtime.ready_v3 import ensure_ready_v3_initialized
            from .runtime.responsibility_store import DurableIO
            from .runtime.submission_control import initialize_empty as initialize_submission_control_empty
            from .runtime.writer_capabilities import write_writer_capabilities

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
            initialize_rank_authority(cfg, min_rank=0, max_rank=0, revision=0)
            ensure_ready_v3_initialized(cfg)
            initialize_observation_empty(cfg)
            initialize_submission_control_empty(cfg)
            write_writer_capabilities(cfg.shared_root, task_env_v1=True)
            _initialization_path(cfg).unlink()
            DurableIO().sync_directory(cfg.shared_root, "project_initialized")
    policy_path = shared_paths(cfg.shared_root)["lease_policy"]
    if not policy_path.exists():
        atomic_replace(policy_path, default_lease_policy_document())


def load_root_config(
    shared_root: str | Path,
    machine_name: str,
    runtime_root: str | Path | None = None,
    *,
    require_initialized: bool = False,
    allow_activating_fence: bool = False,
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
        from .runtime.project_format import is_ranked_queue_activating

        if not (allow_activating_fence and is_ranked_queue_activating(cfg)):
            validate_project_format(cfg)
    return cfg


def machine_state_path(cfg: RootConfig, name: str) -> Path:
    return shared_paths(cfg.shared_root)["machines"] / cfg.machine_name / "state" / name


def shared_attempt_log_path(cfg: RootConfig, task_id: str, attempt_id: str) -> Path:
    path = shared_log_path(cfg.shared_root, task_id, attempt_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
