"""Schema-5 qexp root initialization and configuration."""

from __future__ import annotations

import hashlib
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

from .cli.project_presentation import encode_display_text
from .config_types import RootConfig
from .infrastructure.filesystem import fsync_directory
from .lease import default_lease_policy_document
from .runtime.group_namespace import group_directory
from .runtime.locks import exclusive, schema_lock
from .runtime.paths import local_paths, machine_path, machine_registration_path, shared_log_path, shared_paths
from .runtime.project_activation import _read_regular_json
from .runtime.protocol_compatibility import (
    CPU_LANE_CAPABILITY,
    GROUP_READY_MEMBERS_CAPABILITY,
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
)
from .runtime.protocol_compatibility import LOCAL_RECOVERY_CAPABILITY as LOCAL_RECOVERY_CAPABILITY
from .runtime.records import SCHEMA_VERSION, AttemptRecord, TaskRecord, utc_now
from .runtime.registration_protocol import (
    BRIDGE_REGISTRATION_PROTOCOL,
    REGISTRATION_PROTOCOLS,
    TARGET_REGISTRATION_VERSION,
)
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


_CPU_LANE_REQUIRED_ERROR = "qexp root requires cpu-lane-v1; run 'qexp admin migrate schema6 check --project PATH'."
_SUBMISSION_GROUP_REQUIRED_ERROR = (
    "qexp root requires submission-group-publication-v1; restart the machine agent after upgrading qqtools."
)


def _read_cpu_lane_capability(cfg: RootConfig, *, is_required: bool) -> bool:
    path = _schema_path(cfg)
    if not path.exists():
        return False
    capabilities = read_json(path).get("schema", {}).get("required_capabilities")
    if capabilities is None:
        if is_required:
            raise RuntimeError(_CPU_LANE_REQUIRED_ERROR)
        return False
    if not isinstance(capabilities, list) or not all(isinstance(item, str) for item in capabilities):
        raise RuntimeError("qexp schema/version.json has malformed required capabilities.")
    unknown = sorted(set(capabilities) - SUPPORTED_REQUIRED_CAPABILITIES)
    if unknown:
        raise RuntimeError(f"qexp root requires unsupported capabilities: {', '.join(unknown)}.")
    if is_required and CPU_LANE_CAPABILITY not in capabilities:
        raise RuntimeError(_CPU_LANE_REQUIRED_ERROR)
    return CPU_LANE_CAPABILITY in capabilities


def needs_cpu_lane_activation(cfg: RootConfig) -> bool:
    """Inspect a schema-6 root during an explicit historical handoff."""
    return not _read_cpu_lane_capability(cfg, is_required=False)


def is_cpu_lane_root(cfg: RootConfig) -> bool:
    """Return whether this root uses the canonical CPU-lane record protocol."""
    return _read_cpu_lane_capability(cfg, is_required=True)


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


def is_task_dependencies_v2_root(cfg: RootConfig) -> bool:
    """Return whether Project-wide Task dependency semantics are active."""
    path = _schema_path(cfg)
    if not path.exists():
        return False
    capabilities = read_json(path).get("schema", {}).get("required_capabilities")
    if capabilities is None:
        return False
    if not isinstance(capabilities, list) or not all(isinstance(item, str) for item in capabilities):
        raise RuntimeError("qexp schema/version.json has malformed required capabilities.")
    unknown = sorted(set(capabilities) - SUPPORTED_REQUIRED_CAPABILITIES)
    if unknown:
        raise RuntimeError(f"qexp root requires unsupported capabilities: {', '.join(unknown)}.")
    return TASK_DEPENDENCIES_V2_CAPABILITY in capabilities


def is_group_ready_members_root(cfg: RootConfig) -> bool:
    """Return whether the root requires the Group ready-member projection."""
    capabilities = read_json(_schema_path(cfg)).get("schema", {}).get("required_capabilities")
    if capabilities is None:
        return False
    if not isinstance(capabilities, list) or not all(isinstance(item, str) for item in capabilities):
        raise RuntimeError("qexp schema/version.json has malformed required capabilities.")
    unknown = sorted(set(capabilities) - SUPPORTED_REQUIRED_CAPABILITIES)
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
    capabilities = value["schema"].get("required_capabilities", [])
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
    try:
        _, capabilities = _idle_job_writer_schema(cfg)
    except FileNotFoundError:
        return False
    return IDLE_JOB_ACTIVATION_WRITERS_CAPABILITY in capabilities


def enable_idle_job_activation_writers(cfg: RootConfig, *, expected_project_id: str) -> None:
    """Fence earlier writers after the operator confirms the Project cutover."""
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


def _validate_root_contract(cfg: RootConfig, *, should_require_cpu_lane: bool) -> None:
    version = read_schema_version(cfg)
    if version != SCHEMA_VERSION:
        if version is None:
            raise RuntimeError("qexp root is uninitialized; run qexp init first.")
        raise RuntimeError(f"Unsupported qexp schema {version!r}; expected schema {SCHEMA_VERSION}.")
    _read_cpu_lane_capability(cfg, is_required=should_require_cpu_lane)
    shared_upgrade_journal = shared_paths(cfg.shared_root)["schema"] / "schema6-upgrade.json"
    if shared_upgrade_journal.exists():
        upgrade = read_json(shared_upgrade_journal).get("schema6_upgrade", {})
        if upgrade.get("phase") != "completed":
            raise RuntimeError("schema-6 upgrade is preparing; run 'qexp admin migrate schema6 status'.")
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


def validate_root_contract(cfg: RootConfig) -> None:
    _validate_root_contract(cfg, should_require_cpu_lane=True)


def validate_legacy_agent_import(cfg: RootConfig) -> None:
    """Permit only the ownership handoff needed before participant attestation."""
    _validate_root_contract(cfg, should_require_cpu_lane=False)


def ensure_shared_layout(cfg: RootConfig) -> None:
    paths = shared_paths(cfg.shared_root)
    for name, path in paths.items():
        if name == "groups":
            path = group_directory(cfg.shared_root)
        if name in {
            "lease_policy",
            "notifications",
            "operations_migration",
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


def initialize_shared_root(cfg: RootConfig) -> None:
    observed = read_schema_version(cfg)
    if observed is not None and observed != SCHEMA_VERSION:
        raise RuntimeError(f"Unsupported qexp schema {observed!r}; refusing mixed-schema initialization.")
    with schema_lock(cfg.shared_root):
        existing = read_schema_version(cfg)
        if existing is not None and existing != SCHEMA_VERSION:
            raise RuntimeError(f"Unsupported qexp schema {existing!r}; refusing mixed-schema initialization.")
        if existing == SCHEMA_VERSION:
            validate_root_contract(cfg)
        ensure_shared_layout(cfg)
        if existing is None:
            schema = {
                "schema": {
                    "name": "qexp-runtime",
                    "version": SCHEMA_VERSION,
                    "minimum_reader_version": SCHEMA_VERSION,
                    "created_at": utc_now(),
                    "required_capabilities": [
                        CPU_LANE_CAPABILITY,
                        TASK_DEPENDENCIES_CAPABILITY,
                        TASK_DEPENDENCIES_V2_CAPABILITY,
                        GROUP_READY_MEMBERS_CAPABILITY,
                        OBSERVATION_CAPABILITY,
                        SUBMISSION_GROUP_PUBLICATION_CAPABILITY,
                        REGISTRATION_REPLACEMENT_CAPABILITY,
                        GROUP_WORKING_SET_CAPABILITY,
                        IDLE_JOB_ACTIVATION_WRITERS_CAPABILITY,
                    ],
                    "writer_capabilities": [READY_WRITER_CAPABILITY],
                }
            }
            from .runtime.attempt_logs import initialize_empty_log_inventory
            from .runtime.group_working_set_migration import initialize_fresh as initialize_group_working_set

            if initialize_empty_log_inventory(cfg.shared_root, project_id(cfg.shared_root)):
                schema["schema"]["required_capabilities"].append(STANDARD_ATTEMPT_LOGS_CAPABILITY)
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
    ensure_machine_layout(cfg)
    identity_path = shared_paths(cfg.shared_root)["project"] / "identity.json"
    if not identity_path.exists():
        atomic_replace(
            identity_path, {"project": {"project_id": project_id(cfg.shared_root), "shared_root": str(cfg.shared_root)}}
        )
    policy_path = shared_paths(cfg.shared_root)["lease_policy"]
    if not policy_path.exists():
        atomic_replace(policy_path, default_lease_policy_document())
    if is_task_dependencies_v2_root(cfg):
        from .runtime.dependency_projection import initialize_empty_projection

        initialize_empty_projection(cfg)


def migrate_schema5_to_schema6(cfg: RootConfig) -> None:
    """Hard-cut a drained schema-5 root to schema-6 lease semantics."""
    migration_lock = cfg.shared_root.parent / f".{cfg.shared_root.name}.schema6-migration.lock"
    with exclusive(migration_lock):
        if _recover_parked_schema5_root(cfg):
            return
        with schema_lock(cfg.shared_root, blocking=False) as acquired:
            if not acquired:
                raise RuntimeError("schema migration cannot start while another schema writer is active.")
        _migrate_schema5_to_schema6_locked(cfg)


def _migrate_schema5_to_schema6_locked(cfg: RootConfig) -> None:
    journal = _migration_journal_path(cfg)
    if journal.exists():
        plan = _read_migration_plan(cfg)
        phase = plan["migration"]["phase"]
        if phase == "staging":
            # The source root is untouched. Keep the incomplete stage for forensics, then retry.
            journal.unlink()
            fsync_directory(journal.parent)
        elif phase == "ready_to_promote":
            _promote_staged_root(cfg, plan)
            return
        elif phase == "committed":
            _validate_root_contract(cfg, should_require_cpu_lane=False)
            return
        else:
            raise RuntimeError(f"schema migration cannot resume journal phase {phase!r}.")
    path = _schema_path(cfg)
    if not path.exists():
        raise RuntimeError("qexp root is uninitialized; cannot migrate.")
    version = read_json(path).get("schema", {}).get("version")
    if version == SCHEMA_VERSION:
        _validate_root_contract(cfg, should_require_cpu_lane=False)
        return
    if version != 5:
        raise RuntimeError(f"schema migration supports only schema 5, got {version!r}.")
    blockers = _migration_blockers(cfg)
    if blockers:
        raise RuntimeError(
            "schema-6 migration requires no active claims or runtime evidence; blockers: " + ", ".join(blockers)
        )
    _stage_and_promote_schema6_root(cfg)


def _migration_blockers(cfg: RootConfig) -> list[str]:
    """Return all authority evidence that prevents a destructive protocol cutover."""
    blockers: list[str] = []
    for task_path in shared_paths(cfg.shared_root)["tasks"].glob("*.json"):
        task = read_json(task_path).get("task", {})
        phase = task.get("state", {}).get("projection")
        if task.get("claim_control", {}).get("active_claim") or phase in {"running", "blocked"}:
            blockers.append(f"task:{task_path.stem}:{phase}")
    active_attempt_phases = {"claimed", "starting", "running", "orphaned"}
    for task_dir in shared_paths(cfg.shared_root)["attempts"].glob("*"):
        if not task_dir.is_dir():
            continue
        for attempt_path in task_dir.glob("*.json"):
            phase = read_json(attempt_path).get("attempt", {}).get("phase")
            if phase in active_attempt_phases:
                blockers.append(f"attempt:{task_dir.name}:{attempt_path.stem}:{phase}")
    for operation_path in shared_paths(cfg.shared_root)["submissions"].glob("*.json"):
        state = read_json(operation_path).get("submission", {}).get("state")
        if state not in {"committed", "aborted"}:
            blockers.append(f"submission:{operation_path.stem}:{state}")
    for name in ("group_control", "cleanup", "availability", "claim_pending"):
        directory = shared_paths(cfg.shared_root)[name]
        if directory.exists() and any(path.is_file() for path in directory.iterdir()):
            blockers.append(f"shared_runtime_evidence:{directory.name}")
    for name in ("active", "provisional", "processes", "registrations", "launch_intents", "termination_decisions"):
        directory = local_paths(cfg.runtime_root)[name]
        if name == "processes" and directory.exists():
            from .legacy_runner_evidence import is_drained_runner_manifest

            for manifest in directory.iterdir():
                if not is_drained_runner_manifest(cfg, manifest, cfg.machine_name):
                    blockers.append(f"runtime_evidence:processes:{manifest.stem}")
        elif directory.exists() and any(directory.iterdir()):
            blockers.append(f"runtime_evidence:{directory.name}")
    return blockers


def _migration_journal_path(cfg: RootConfig) -> Path:
    return cfg.shared_root.parent / f".{cfg.shared_root.name}.schema6-migration.json"


def _tree_manifest(root: Path) -> list[dict[str, Any]]:
    """Create a stable content manifest and reject inputs unsafe to clone as authority state."""
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError("schema migration requires a real root directory.")
    entries: list[dict[str, Any]] = []
    for item in sorted(root.rglob("*")):
        relative = item.relative_to(root).as_posix()
        if item.is_symlink():
            raise RuntimeError(f"schema migration rejects symbolic link: {relative}")
        if item.is_dir():
            entries.append({"path": relative, "kind": "directory"})
            continue
        if not item.is_file():
            raise RuntimeError(f"schema migration rejects non-regular entry: {relative}")
        digest = hashlib.sha256()
        with item.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        entries.append({"path": relative, "kind": "file", "sha256": digest.hexdigest(), "size": item.stat().st_size})
    return entries


def _stage_and_promote_schema6_root(cfg: RootConfig) -> None:
    """Build and validate a complete replacement root before the recoverable cutover."""
    token = uuid.uuid4().hex
    stage_parent = cfg.shared_root.parent / f"{cfg.shared_root.name}.schema6-stage-{token}"
    stage = stage_parent / cfg.shared_root.name
    backup = cfg.shared_root.parent / f"{cfg.shared_root.name}.schema5-backup-{token}"
    journal = _migration_journal_path(cfg)
    if journal.exists():
        raise RuntimeError(f"schema migration journal already exists: {journal}; recover it before retrying.")
    source_manifest = _tree_manifest(cfg.shared_root)
    plan = {
        "migration": {
            "from_schema": 5,
            "to_schema": SCHEMA_VERSION,
            "source_root": str(cfg.shared_root),
            "stage_root": str(stage),
            "backup_root": str(backup),
            "source_manifest": source_manifest,
            "phase": "staging",
            "created_at": utc_now(),
        }
    }
    atomic_replace(journal, plan)
    shutil.copytree(cfg.shared_root, stage, symlinks=True)
    if _tree_manifest(stage) != source_manifest:
        raise RuntimeError("schema migration source changed during staging.")
    _rewrite_staged_root(cfg, stage)
    _fsync_tree(stage)
    plan["migration"]["stage_manifest"] = _tree_manifest(stage)
    plan["migration"]["phase"] = "ready_to_promote"
    atomic_replace(journal, plan)

    _promote_staged_root(cfg, plan)


def _read_migration_plan(cfg: RootConfig) -> dict[str, Any]:
    plan = read_json(_migration_journal_path(cfg))
    migration = plan.get("migration")
    if not isinstance(migration, dict):
        raise RuntimeError("schema migration journal is malformed.")
    for field in ("source_root", "stage_root", "backup_root", "phase"):
        if not isinstance(migration.get(field), str):
            raise RuntimeError("schema migration journal is malformed.")
    if Path(migration["source_root"]) != cfg.shared_root:
        raise RuntimeError("schema migration journal targets a different root.")
    stage = Path(migration["stage_root"])
    backup = Path(migration["backup_root"])
    token = backup.name.removeprefix(f"{cfg.shared_root.name}.schema5-backup-")
    if (
        not token.isascii()
        or not token.isalnum()
        or backup != cfg.shared_root.parent / f"{cfg.shared_root.name}.schema5-backup-{token}"
        or stage != cfg.shared_root.parent / f"{cfg.shared_root.name}.schema6-stage-{token}" / cfg.shared_root.name
        or stage.parent.is_symlink()
        or stage.is_symlink()
        or backup.is_symlink()
    ):
        raise RuntimeError("schema migration journal contains an unsafe sibling path.")
    return plan


def _recover_parked_schema5_root(cfg: RootConfig) -> bool:
    """Complete the only crash window where the canonical root is temporarily absent."""
    journal = _migration_journal_path(cfg)
    if not journal.exists():
        return False
    plan = _read_migration_plan(cfg)
    migration = plan["migration"]
    if migration["phase"] not in {"ready_to_promote", "source_parked"}:
        return False
    stage = Path(migration["stage_root"])
    backup = Path(migration["backup_root"])
    if migration["phase"] == "ready_to_promote" and not backup.exists():
        return False
    if not backup.is_dir() or backup.is_symlink() or _tree_manifest(backup) != migration.get("source_manifest"):
        raise RuntimeError("schema migration recovery cannot verify the parked source.")
    # Either rename may already be durable while the journal still records the preceding phase.
    if cfg.shared_root.exists() == stage.exists():
        raise RuntimeError("schema migration recovery found inconsistent parked-root state.")
    candidate = stage if stage.exists() else cfg.shared_root
    if not candidate.is_dir() or candidate.is_symlink() or _tree_manifest(candidate) != migration.get("stage_manifest"):
        raise RuntimeError("schema migration recovery cannot verify the staged root.")
    if candidate == stage:
        os.rename(stage, cfg.shared_root)
    fsync_directory(cfg.shared_root.parent)
    plan["migration"]["phase"] = "committed"
    atomic_replace(journal, plan)
    _validate_root_contract(cfg, should_require_cpu_lane=False)
    return True


def _promote_staged_root(cfg: RootConfig, plan: dict[str, Any]) -> None:
    migration = plan["migration"]
    stage = Path(migration["stage_root"])
    backup = Path(migration["backup_root"])
    if not stage.is_dir() or backup.exists():
        raise RuntimeError("schema migration staging root or backup target is invalid.")
    if _tree_manifest(stage) != migration.get("stage_manifest"):
        raise RuntimeError("schema migration staged root no longer matches its verified manifest.")
    if _tree_manifest(cfg.shared_root) != migration.get("source_manifest"):
        raise RuntimeError("schema migration source changed after staging; preserve both roots for recovery.")
    os.rename(cfg.shared_root, backup)
    fsync_directory(cfg.shared_root.parent)
    migration["phase"] = "source_parked"
    atomic_replace(_migration_journal_path(cfg), plan)
    os.rename(stage, cfg.shared_root)
    fsync_directory(cfg.shared_root.parent)
    migration["phase"] = "committed"
    atomic_replace(_migration_journal_path(cfg), plan)


def _rewrite_staged_root(cfg: RootConfig, stage: Path) -> None:
    """Normalize schema-5 records in an unreachable staging root."""
    for record_path in stage.rglob("*.json"):
        record = read_json(record_path)
        if isinstance(record.get("meta"), dict):
            record["meta"]["schema_version"] = SCHEMA_VERSION
        if "task" in record:
            _normalize_staged_task(record)
        if "attempt" in record:
            from .legacy_standard_logs import convert_staged_standard_log

            convert_staged_standard_log(cfg, stage, record["attempt"])
            _normalize_staged_attempt(record)
        atomic_replace(record_path, record)
    staged_cfg = RootConfig(stage, stage.parent, cfg.machine_name, cfg.runtime_root)
    ensure_shared_layout(staged_cfg)
    policy_path = shared_paths(stage)["lease_policy"]
    if not policy_path.exists():
        atomic_replace(policy_path, default_lease_policy_document())
    atomic_replace(
        _schema_path(staged_cfg),
        {
            "schema": {
                "name": "qexp-runtime",
                "version": SCHEMA_VERSION,
                "minimum_reader_version": SCHEMA_VERSION,
                "created_at": utc_now(),
            }
        },
    )
    _validate_root_contract(staged_cfg, should_require_cpu_lane=False)
    _validate_staged_records(stage)


def _normalize_staged_task(record: dict[str, Any]) -> None:
    task = record["task"]
    control = task.setdefault("control", {})
    control.setdefault("cleanup_operation_id", None)
    control.setdefault("cleanup_state", None)
    runtime = task.setdefault("placement_runtime", {})
    runtime.setdefault("offer_clock_evidence", None)


def _normalize_staged_attempt(record: dict[str, Any]) -> None:
    attempt = record["attempt"]
    attempt.setdefault("authority_mode", "legacy_migrated")
    attempt.setdefault("lease", {}).setdefault("clock_evidence", None)


def _validate_staged_records(stage: Path) -> None:
    for task_path in shared_paths(stage)["tasks"].glob("*.json"):
        TaskRecord.from_dict(read_json(task_path))
    for task_dir in shared_paths(stage)["attempts"].glob("*"):
        if task_dir.is_dir():
            for attempt_path in task_dir.glob("*.json"):
                AttemptRecord.from_dict(read_json(attempt_path))


def _fsync_tree(root: Path) -> None:
    """Make the migration backup durable before the schema commit point."""
    directories = [root]
    for path in sorted(root.rglob("*")):
        if path.is_file():
            with path.open("rb") as handle:
                os.fsync(handle.fileno())
        elif path.is_dir():
            directories.append(path)
    for path in directories:
        fsync_directory(path)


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
    """Publish a current-protocol registration after any source conversion."""
    registration = record.get("registration")
    if (
        not isinstance(registration, dict)
        or type(registration.get("version")) is not int
        or registration["version"] != TARGET_REGISTRATION_VERSION
        or type(registration.get("protocol_version")) is not int
        or registration["protocol_version"] != TARGET_REGISTRATION_VERSION
        or registration.get("registration_protocol") not in REGISTRATION_PROTOCOLS
    ):
        raise ValueError("Registration writes require the current replacement protocol; convert the source first.")
    # Replacement and rollback can construct a new document for the same
    # logical name. Retain its irreversible writer floor, including retirement.
    if registration["registration_protocol"] != BRIDGE_REGISTRATION_PROTOCOL:
        current = load_machine_registration(cfg)
        if current and current["registration"].get("registration_protocol") == BRIDGE_REGISTRATION_PROTOCOL:
            record = {**record, "registration": {**registration, "registration_protocol": BRIDGE_REGISTRATION_PROTOCOL}}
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


def runtime_pid_path(cfg: RootConfig) -> Path:
    return cfg.runtime_root / "agent" / "agent.pid"
