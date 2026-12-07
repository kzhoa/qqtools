"""Project schema validation, initialization, and configuration."""

from __future__ import annotations

import stat
import uuid
from pathlib import Path
from typing import Any

from .cli.project_presentation import encode_display_text
from .config_types import RootConfig
from .lease import default_lease_policy_document, parse_utc
from .runtime.group_namespace import group_directory, initialize_group_authority
from .runtime.locks import schema_lock
from .runtime.paths import local_paths, machine_path, machine_registration_path, shared_log_path, shared_paths
from .runtime.project_activation import _read_regular_json
from .runtime.protocol_compatibility import (
    COMPACT_TASK_ID_CAPABILITY,
    CPU_LANE_CAPABILITY,
    CURRENT_READY_WRITER_CAPABILITY,
    DASHBOARD_CAPABILITY,
    DASHBOARD_MIGRATION_FENCE,
    GROUP_AUTHORITY_CAPABILITY,
    GROUP_READY_MEMBERS_CAPABILITY,
    GROUP_SERVICE_CAPABILITY,
    GROUP_WORKING_SET_CAPABILITY,
    IDLE_JOB_ACTIVATION_WRITERS_CAPABILITY,
    OBSERVATION_CAPABILITY,
    READY_WRITER_CAPABILITY,
    REGISTRATION_REPLACEMENT_CAPABILITY,
    STANDARD_ATTEMPT_LOGS_CAPABILITY,
    SUBMISSION_GROUP_PUBLICATION_CAPABILITY,
    SUPPORTED_REQUIRED_CAPABILITIES,
    TASK_DEPENDENCIES_CAPABILITY,
    TASK_DEPENDENCIES_V2_CAPABILITY,
    TASK_ID_MIGRATION_FENCE,
)
from .runtime.protocol_compatibility import LOCAL_RECOVERY_CAPABILITY as LOCAL_RECOVERY_CAPABILITY
from .runtime.records import SCHEMA_VERSION, utc_now
from .runtime.registration_protocol import REGISTRATION_PROTOCOL, TARGET_REGISTRATION_VERSION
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
    if not isinstance(schema, dict):
        raise RuntimeError("qexp schema/version.json is malformed.")
    version = schema.get("version")
    if version != SCHEMA_VERSION:
        return version
    base_fields = {"name", "version", "minimum_reader_version", "created_at"}
    schema_fields = frozenset(schema)
    if schema_fields not in {
        frozenset(base_fields),
        frozenset({*base_fields, "writer_capabilities"}),
        frozenset({*base_fields, "required_capabilities"}),
        frozenset({*base_fields, "writer_capabilities", "required_capabilities"}),
    }:
        raise RuntimeError("qexp schema/version.json is malformed.")
    capabilities = schema.get("writer_capabilities")
    if capabilities is not None and (
        not isinstance(capabilities, list)
        or not all(isinstance(item, str) for item in capabilities)
        or "ready-v1" not in capabilities
    ):
        raise RuntimeError("qexp schema/version.json has unsupported writer capabilities.")
    return version


_SCHEMA_5_BRIDGE_ERROR = (
    "qexp schema 5 requires the released qqtools 1.3.35 bridge. Drain all participants and run "
    "'qexp admin migrate schema --project PATH --machine NAME --to-schema 6' on 1.3.35. "
    "Complete schema-6 activation before upgrading to 1.4.0."
)
_CPU_LANE_REQUIRED_ERROR = (
    "qexp root requires cpu-lane-v1. On the released qqtools 1.3.35 bridge, run "
    "'qexp admin migrate schema6 check --project PATH'. Complete schema-6 activation and "
    "verify readiness before upgrading to 1.4.0."
)
_SUBMISSION_GROUP_REQUIRED_ERROR = (
    "Project requires submission-group-publication-v1. Complete Project upgrades on qqtools 1.3.35 "
    "before upgrading to 1.4.0."
)


def is_cpu_lane_root(cfg: RootConfig) -> bool:
    """Return whether this root uses the canonical CPU-lane record protocol."""
    path = _schema_path(cfg)
    if not path.exists():
        return False
    capabilities = read_json(path).get("schema", {}).get("required_capabilities")
    if capabilities is None:
        raise RuntimeError(_CPU_LANE_REQUIRED_ERROR)
    if not isinstance(capabilities, list) or not all(isinstance(item, str) for item in capabilities):
        raise RuntimeError("qexp schema/version.json has malformed required capabilities.")
    unknown = sorted(set(capabilities) - SUPPORTED_REQUIRED_CAPABILITIES)
    if unknown:
        raise RuntimeError(f"qexp root requires unsupported capabilities: {', '.join(unknown)}.")
    if CPU_LANE_CAPABILITY not in capabilities:
        raise RuntimeError(_CPU_LANE_REQUIRED_ERROR)
    return True


def is_task_dependencies_root(cfg: RootConfig) -> bool:
    """Return whether Task truth must use the canonical dependency protocol."""
    capabilities = read_json(_schema_path(cfg)).get("schema", {}).get("required_capabilities")
    if capabilities is None:
        return False
    if not isinstance(capabilities, list) or not all(isinstance(item, str) for item in capabilities):
        raise RuntimeError("qexp schema/version.json has malformed required capabilities.")
    unknown = sorted(set(capabilities) - SUPPORTED_REQUIRED_CAPABILITIES)
    if unknown:
        raise RuntimeError(f"qexp root requires unsupported capabilities: {', '.join(unknown)}.")
    return TASK_DEPENDENCIES_CAPABILITY in capabilities


def is_group_ready_members_root(cfg: RootConfig, *, require_current_writer: bool = False) -> bool:
    """Return whether the root requires the Group ready-member projection."""
    capabilities = read_json(_schema_path(cfg)).get("schema", {}).get("required_capabilities")
    if require_current_writer:
        _require_offline_cutover(capabilities or [])
    if capabilities is None:
        return False
    if not isinstance(capabilities, list) or not all(isinstance(item, str) for item in capabilities):
        raise RuntimeError("qexp schema/version.json has malformed required capabilities.")
    unknown = sorted(set(capabilities) - SUPPORTED_REQUIRED_CAPABILITIES)
    if isinstance(cfg, _OfflineTaskIdConfig) and unknown == [TASK_ID_MIGRATION_FENCE]:
        unknown = []
    if unknown:
        raise RuntimeError(f"qexp root requires unsupported capabilities: {', '.join(unknown)}.")
    return GROUP_READY_MEMBERS_CAPABILITY in capabilities


def is_submission_group_publication_root(cfg: RootConfig, *, is_required: bool = False) -> bool:
    """Return whether Submission-owned provisional Group publication is fenced."""
    path = _schema_path(cfg)
    if not path.exists():
        if is_required:
            raise RuntimeError(_SUBMISSION_GROUP_REQUIRED_ERROR)
        return False
    capabilities = read_json(path).get("schema", {}).get("required_capabilities")
    if capabilities is None:
        if is_required:
            raise RuntimeError(_SUBMISSION_GROUP_REQUIRED_ERROR)
        return False
    if not isinstance(capabilities, list) or not all(isinstance(item, str) for item in capabilities):
        raise RuntimeError("qexp schema/version.json has malformed required capabilities.")
    unknown = sorted(set(capabilities) - SUPPORTED_REQUIRED_CAPABILITIES)
    if unknown:
        raise RuntimeError(f"qexp root requires unsupported capabilities: {', '.join(unknown)}.")
    if is_required and SUBMISSION_GROUP_PUBLICATION_CAPABILITY not in capabilities:
        raise RuntimeError(_SUBMISSION_GROUP_REQUIRED_ERROR)
    return SUBMISSION_GROUP_PUBLICATION_CAPABILITY in capabilities


def _idle_job_writer_schema(cfg: RootConfig) -> tuple[dict[str, Any], list[str]]:
    value = _read_regular_json(_schema_path(cfg))
    if _schema_version(value) != SCHEMA_VERSION:
        raise RuntimeError(f"Idle Job writer activation requires qexp schema {SCHEMA_VERSION}.")
    schema = value["schema"]
    minimum = schema["minimum_reader_version"]
    if (
        schema["name"] != "qexp-runtime"
        or type(schema["version"]) is not int
        or type(minimum) is not int
        or not 0 < minimum <= SCHEMA_VERSION
        or not isinstance(schema["created_at"], str)
        or parse_utc(schema["created_at"]).utcoffset() is None
    ):
        raise ValueError("Malformed Idle Job writer schema metadata.")
    capabilities = value["schema"].get("required_capabilities")
    if (
        not isinstance(capabilities, list)
        or not all(isinstance(item, str) for item in capabilities)
        or len(set(capabilities)) != len(capabilities)
    ):
        raise RuntimeError("qexp schema/version.json has malformed required capabilities.")
    unknown = sorted(set(capabilities) - SUPPORTED_REQUIRED_CAPABILITIES)
    if unknown:
        raise RuntimeError(f"qexp root requires unsupported capabilities: {', '.join(unknown)}.")
    return value, capabilities


def is_idle_job_activation_writers_root(cfg: RootConfig) -> bool:
    """Read the Idle Job writer floor under the caller's schema fence."""
    _, capabilities = _idle_job_writer_schema(cfg)
    return IDLE_JOB_ACTIVATION_WRITERS_CAPABILITY in capabilities


def enable_idle_job_activation_writers(cfg: RootConfig, *, expected_project_id: str) -> None:
    """Fence earlier writers after the operator confirms the Project cutover."""
    validate_root_contract(cfg)
    with schema_lock(cfg.shared_root, blocking=False) as acquired:
        if not acquired:
            raise RuntimeError("Project schema is busy. Retry Idle Job writer activation.")

        def verify_identity() -> None:
            path = shared_paths(cfg.shared_root)["project"] / "identity.json"
            identity = read_json_limited(path, max_bytes=65536, record_type="project_identity")
            if identity != {"project": {"project_id": expected_project_id, "shared_root": str(cfg.shared_root)}}:
                raise RuntimeError("Project identity changed before Idle Job writer cutover.")

        verify_identity()
        validate_root_contract(cfg)
        value, capabilities = _idle_job_writer_schema(cfg)
        if IDLE_JOB_ACTIVATION_WRITERS_CAPABILITY not in capabilities:
            value["schema"]["required_capabilities"] = [*capabilities, IDLE_JOB_ACTIVATION_WRITERS_CAPABILITY]
            from .runtime.project_activation import project_activation_transaction

            # Old writers could change eligibility after an idle census cached
            # its checkpoint. Exclude that entire history at the cutover.
            with project_activation_transaction(cfg, "idle_job_writer_cutover", before_write=verify_identity):
                atomic_replace(_schema_path(cfg), value, before_replace=lambda _: verify_identity())


def _require_completed_bridge_journal(path: Path, record_key: str, *, status_command: str) -> None:
    error = (
        f"Cannot verify completed activation in {path.name}. With clients drained, use the released "
        f"qqtools 1.3.35 bridge to run '{status_command}'. Complete the activation before upgrading to 1.4.0."
    )
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return
    except OSError as exc:
        raise RuntimeError(error) from exc
    if not stat.S_ISREG(mode):
        raise RuntimeError(error)
    try:
        record = read_json(path)
        journal = record.get(record_key) if isinstance(record, dict) else None
    except (OSError, ValueError) as exc:
        raise RuntimeError(error) from exc
    if not isinstance(journal, dict) or journal.get("phase") != "completed":
        raise RuntimeError(error)


def _require_bridge_completion(cfg: RootConfig, *, should_verify_attempt_logs: bool) -> None:
    from .runtime.attempt_logs import log_readiness
    from .runtime.upgrade.framework import validate_terminal_bridge_journal
    from .runtime.upgrade.production import upgrade_journal_manifest_ready

    guidance = (
        "Finish the Project migration with the released qqtools 1.3.35 bridge and verify "
        "'qexp admin upgrade status --project PATH' before upgrading to 1.4.0."
    )
    caps = read_json(_schema_path(cfg))["schema"].get("required_capabilities", [])
    if not isinstance(caps, list) or not all(isinstance(item, str) for item in caps):
        raise RuntimeError(f"qexp schema/version.json has malformed required capabilities. {guidance}")
    missing = sorted({TASK_DEPENDENCIES_V2_CAPABILITY, REGISTRATION_REPLACEMENT_CAPABILITY}.difference(caps))
    if missing:
        raise RuntimeError(f"Project is missing required capabilities ({', '.join(missing)}). {guidance}")
    if should_verify_attempt_logs:
        try:
            readiness = log_readiness(cfg.shared_root)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            raise RuntimeError(f"Project Attempt log readiness is unverified ({exc}). {guidance}") from exc
        if readiness["state"] != "ready" and readiness.get("reason") != "current_attempt_log_unavailable":
            raise RuntimeError(f"Project Attempt log readiness is unverified ({readiness['reason']}). {guidance}")
    if not upgrade_journal_manifest_ready(cfg):
        raise RuntimeError(f"Project upgrade protocol manifest is missing, invalid, or incomplete. {guidance}")
    try:
        validate_terminal_bridge_journal(cfg)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise RuntimeError(f"Project upgrade journal could not verify bridge completion ({exc}). {guidance}") from exc


class _OfflineTaskIdConfig(RootConfig):
    """Migration-only context for rebuilding Project truth under the persistent fence."""


def require_offline_cutover(cfg: RootConfig) -> None:
    _require_offline_cutover(read_json(_schema_path(cfg))["schema"].get("required_capabilities", []))


def _require_offline_cutover(caps: list[str]) -> None:
    if not isinstance(caps, list) or not all(isinstance(item, str) for item in caps):
        raise RuntimeError("qexp schema/version.json has malformed required capabilities.")
    for capability, fence in (
        (COMPACT_TASK_ID_CAPABILITY, TASK_ID_MIGRATION_FENCE),
        (DASHBOARD_CAPABILITY, DASHBOARD_MIGRATION_FENCE),
    ):
        if capability not in caps or fence in caps:
            raise RuntimeError(
                f"Project requires offline Task ID migration ({fence if fence in caps else capability}). "
                "Run python -m qqtools.plugins.qexp.task_id_migration --project PATH --dry-run."
            )


def validate_root_contract(
    cfg: RootConfig, *, require_bridge_completion: bool = True, should_verify_attempt_logs: bool = True
) -> None:
    if pending_initialization(cfg) is not None:
        raise RuntimeError("Project initialization is incomplete. Rerun qexp project init.")
    version = read_schema_version(cfg)
    if version != SCHEMA_VERSION:
        if version is None:
            raise RuntimeError("qexp root is uninitialized; run qexp init first.")
        if version == 5:
            raise RuntimeError(_SCHEMA_5_BRIDGE_ERROR)
        raise RuntimeError(f"Unsupported qexp schema {version!r}; expected schema {SCHEMA_VERSION}.")
    schema_dir = shared_paths(cfg.shared_root)["schema"]
    _require_completed_bridge_journal(
        schema_dir / "schema6-upgrade.json",
        "schema6_upgrade",
        status_command="qexp admin migrate schema6 status --project PATH",
    )
    _require_completed_bridge_journal(
        schema_dir / "group-ready-members-upgrade.json",
        "group_ready_members_upgrade",
        status_command="qexp admin migrate schema6 status --project PATH --group-ready-members",
    )
    is_cpu_lane_root(cfg)
    if not is_task_dependencies_root(cfg):
        raise RuntimeError(
            "Project requires task-dependencies-v1. With clients drained, use qqtools 1.3.35 "
            "to complete schema-6 activation before upgrading to 1.4.0."
        )
    if not is_group_ready_members_root(cfg):
        raise RuntimeError(
            "Project requires group-ready-members-v1. With clients drained, use qqtools 1.3.35 "
            "to complete schema-6 activation with --group-ready-members before upgrading to 1.4.0."
        )
    is_submission_group_publication_root(cfg, is_required=True)
    from .runtime.group_discovery.activation import validate_group_service_readiness
    from .runtime.group_working_set_migration import require_active_index

    require_active_index(cfg.shared_root)
    validate_group_service_readiness(cfg.shared_root)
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
    missing = [name for name in required if not (cfg.shared_root / name).exists()]
    groups = group_directory(cfg.shared_root)
    if not groups.exists():
        # Activation can atomically move the canonical directory after it was
        # resolved. Re-resolve with journal identity checks before failing.
        groups = group_directory(cfg.shared_root)
        if not groups.exists():
            missing.append(groups.name)
    missing.sort()
    if missing:
        raise RuntimeError(f"qexp schema-6 root is incomplete; missing {missing}.")
    required_subdirs = [
        shared_paths(cfg.shared_root)["availability"],
        shared_paths(cfg.shared_root)["offer_deadlines"],
    ]
    missing_subdirs = sorted(str(path.relative_to(cfg.shared_root)) for path in required_subdirs if not path.exists())
    if missing_subdirs:
        raise RuntimeError(f"qexp schema-6 root is incomplete; missing {missing_subdirs}.")
    if require_bridge_completion:
        _require_bridge_completion(cfg, should_verify_attempt_logs=should_verify_attempt_logs)
    if not isinstance(cfg, _OfflineTaskIdConfig):
        require_offline_cutover(cfg)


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
    if version == 5:
        raise RuntimeError(_SCHEMA_5_BRIDGE_ERROR)
    if version is not None and version != SCHEMA_VERSION:
        raise RuntimeError(f"Unsupported qexp schema {version!r}; refusing mixed-schema initialization.")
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
    if existing == SCHEMA_VERSION and pending_initialization(cfg) is None:
        validate_root_contract(cfg)
    with schema_lock(cfg.shared_root):
        existing = read_schema_version(cfg)
        _validate_initialization_schema(cfg, existing)
        intent = pending_initialization(cfg)
        if existing == SCHEMA_VERSION and intent is None:
            validate_root_contract(cfg)
        elif intent is None:
            intent = {"version": 1, "shared_root": str(cfg.shared_root), "created_at": utc_now()}
            atomic_replace(_initialization_path(cfg), intent)
        ensure_shared_layout(cfg)
        if intent is not None:
            schema = {
                "schema": {
                    "name": "qexp-runtime",
                    "version": SCHEMA_VERSION,
                    "minimum_reader_version": SCHEMA_VERSION,
                    "created_at": intent["created_at"],
                    "required_capabilities": [
                        COMPACT_TASK_ID_CAPABILITY,
                        DASHBOARD_CAPABILITY,
                        CPU_LANE_CAPABILITY,
                        TASK_DEPENDENCIES_CAPABILITY,
                        TASK_DEPENDENCIES_V2_CAPABILITY,
                        GROUP_READY_MEMBERS_CAPABILITY,
                        LOCAL_RECOVERY_CAPABILITY,
                        GROUP_AUTHORITY_CAPABILITY,
                        GROUP_SERVICE_CAPABILITY,
                        OBSERVATION_CAPABILITY,
                        SUBMISSION_GROUP_PUBLICATION_CAPABILITY,
                        REGISTRATION_REPLACEMENT_CAPABILITY,
                        GROUP_WORKING_SET_CAPABILITY,
                        IDLE_JOB_ACTIVATION_WRITERS_CAPABILITY,
                    ],
                    "writer_capabilities": [READY_WRITER_CAPABILITY, CURRENT_READY_WRITER_CAPABILITY],
                }
            }
            from .runtime.attempt_logs import initialize_empty_log_inventory
            from .runtime.dependency_projection import initialize_empty_projection
            from .runtime.group_discovery.activation import initialize_empty_group_service
            from .runtime.group_working_set_migration import initialize_fresh as initialize_group_working_set

            stable_id = project_id(cfg.shared_root)
            if not initialize_empty_log_inventory(cfg.shared_root, stable_id):
                raise RuntimeError("Fresh qexp Project initialization requires an empty Attempt and machine inventory.")
            schema["schema"]["required_capabilities"].append(STANDARD_ATTEMPT_LOGS_CAPABILITY)
            identity_path = shared_paths(cfg.shared_root)["project"] / "identity.json"
            atomic_replace(identity_path, {"project": {"project_id": stable_id, "shared_root": str(cfg.shared_root)}})
            initialize_empty_projection(cfg)
            initialize_group_authority(cfg.shared_root, stable_id)
            initialize_empty_group_service(cfg)
            initialize_group_working_set(cfg.shared_root)
            atomic_replace(_schema_path(cfg), schema)
            from .runtime.upgrade.production import initialize_upgrade_journal_manifest

            initialize_upgrade_journal_manifest(cfg)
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
    return read_json(path) if path.exists() else None


def save_machine_record(cfg: RootConfig, record: dict[str, Any]) -> None:
    atomic_replace(machine_path(cfg.shared_root, cfg.machine_name), record)


def load_machine_registration(cfg: RootConfig) -> dict[str, Any] | None:
    """Read the project-owned logical-machine registration, when present."""
    from .runtime.registration_protocol import read_registration_document

    return read_registration_document(cfg)


def save_machine_registration(cfg: RootConfig, record: dict[str, Any]) -> None:
    """Publish a current-protocol registration with its required writer fence."""
    registration = record.get("registration")
    if (
        not isinstance(registration, dict)
        or type(registration.get("version")) is not int
        or registration["version"] != TARGET_REGISTRATION_VERSION
        or type(registration.get("protocol_version")) is not int
        or registration["protocol_version"] != TARGET_REGISTRATION_VERSION
        or registration.get("registration_protocol") != REGISTRATION_PROTOCOL
    ):
        raise ValueError(
            "Registration writes require the current replacement protocol. Complete registration on qqtools 1.3.35."
        )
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
    require_bridge_completion: bool = True,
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
        validate_root_contract(cfg, require_bridge_completion=require_bridge_completion)
    elif read_schema_version(cfg) == SCHEMA_VERSION and pending_initialization(cfg) is None:
        require_offline_cutover(cfg)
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
