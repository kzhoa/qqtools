"""Offline Task ID and observation migration for one exclusively writable, drained Project."""

from __future__ import annotations

# QQTOOLS-COMPAT-0029
import argparse
import hashlib
import json
import os
import shutil
import stat
from dataclasses import replace
from pathlib import Path

from .agent.context import MachineRuntime
from .config_types import RootConfig
from .infrastructure.filesystem import fsync_directory
from .layout import _schema_path, validate_project_layout
from .runtime.attempt_logs import attempt_may_have_output, require_log_admission, shared_log_blocker
from .runtime.compact_task_records import (
    admission_baseline,
    allocate_rename_map,
    backfill_phase_changed_at,
    rewrite_attempt,
    rewrite_task,
)
from .runtime.group_namespace import group_directory
from .runtime.locks import schema_lock
from .runtime.operation_store import _operation_is_terminal
from .runtime.paths import shared_paths
from .runtime.project_activation import project_activation_transaction
from .runtime.project_format import PROJECT_FORMAT_VERSION, UnsupportedFormatError, validate_project_schema
from .runtime.ready.state import assert_ready_writer_compatible
from .runtime.records import COMPACT_TASK_ID_PATTERN, TASK_PHASES, TaskRecord, validate_identifier
from .runtime.registration_protocol import _read_protocol_record, reservation_path, validate_registration
from .runtime.store import atomic_replace, read_json
from .runtime.submission_control import publish_submission
from .task_observation import decode_task_observation

COMPACT_TASK_ID_CAPABILITY = "compact_task_id_v1"
TASK_ID_MIGRATION_FENCE = "task_id_v140_migrating"
DASHBOARD_CAPABILITY = "task_observation_dashboard_v1"
DASHBOARD_MIGRATION_FENCE = "task_observation_dashboard_migrating"
STANDARD_ATTEMPT_LOGS_CAPABILITY = "standard-attempt-logs-v1"
CPU_LANE_CAPABILITY = "cpu-lane-v1"
TASK_DEPENDENCIES_CAPABILITY = "task-dependencies-v1"
TASK_DEPENDENCIES_V2_CAPABILITY = "task-dependencies-v2"
GROUP_READY_MEMBERS_CAPABILITY = "group-ready-members-v1"
LOCAL_RECOVERY_CAPABILITY = "local-recovery-v1"
GROUP_AUTHORITY_CAPABILITY = "group-authority-v2"
GROUP_SERVICE_CAPABILITY = "group-service-v1"
GROUP_WORKING_SET_CAPABILITY = "group-working-set-v1"
IDLE_JOB_ACTIVATION_WRITERS_CAPABILITY = "idle-job-activation-writers-v1"
OBSERVATION_CAPABILITY = "task-observation-v1"
SUBMISSION_GROUP_PUBLICATION_CAPABILITY = "submission-group-publication-v1"
REGISTRATION_REPLACEMENT_CAPABILITY = "registration-replacement-v1"

SUPPORTED_REQUIRED_CAPABILITIES = frozenset(
    {
        COMPACT_TASK_ID_CAPABILITY,
        DASHBOARD_CAPABILITY,
        CPU_LANE_CAPABILITY,
        STANDARD_ATTEMPT_LOGS_CAPABILITY,
        TASK_DEPENDENCIES_CAPABILITY,
        TASK_DEPENDENCIES_V2_CAPABILITY,
        GROUP_READY_MEMBERS_CAPABILITY,
        LOCAL_RECOVERY_CAPABILITY,
        GROUP_AUTHORITY_CAPABILITY,
        GROUP_SERVICE_CAPABILITY,
        GROUP_WORKING_SET_CAPABILITY,
        IDLE_JOB_ACTIVATION_WRITERS_CAPABILITY,
        OBSERVATION_CAPABILITY,
        SUBMISSION_GROUP_PUBLICATION_CAPABILITY,
        REGISTRATION_REPLACEMENT_CAPABILITY,
    }
)


_SOURCE_DIRECTORIES = ("tasks", "submissions", "cleanup", "availability", "group_control", "idempotency")
_PROGRESS_DIRECTORIES = ("progress", "progress-v2", "progress-v3")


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


def _bridge_upgrade_journal(cfg):
    path = shared_paths(cfg.shared_root)["upgrade_journal"]
    if not path.exists():
        return None
    document = read_json(path)
    upgrade = document["upgrade"]
    stable_id = read_json(cfg.shared_root / "project/identity.json")["project"]["project_id"]
    if (
        upgrade.get("version") != 1
        or upgrade.get("project_id") != stable_id
        or not isinstance(upgrade.get("pause"), dict)
    ):
        raise ValueError("Invalid Project upgrade journal")
    entries = upgrade["migrations"]
    legacy = upgrade.pop("standard_attempt_log_migration", None)
    if legacy is not None:
        if (
            not isinstance(legacy, dict)
            or legacy.get("name") != STANDARD_ATTEMPT_LOGS_CAPABILITY
            or STANDARD_ATTEMPT_LOGS_CAPABILITY in entries
        ):
            raise ValueError("Invalid Attempt log checkpoint")
        entries[STANDARD_ATTEMPT_LOGS_CAPABILITY] = legacy
    for name, item in entries.items():
        if item.get("name") != name or item.get("state") != "completed" or item.get("in_flight"):
            raise ValueError(f"Unfinished bridge upgrade: {name}")
    return document if legacy is not None else None


def _bridge_manifest_ready(cfg):
    path = shared_paths(cfg.shared_root)["upgrade"] / "protocol-manifest.json"
    try:
        manifest = read_json(path)["upgrade_protocol_manifest"]
    except FileNotFoundError:
        return False
    protocol = "metadata:upgrade-journal-v1"
    required = {
        "version": 1,
        "capability": "upgrade-journal-v1",
        "source_protocol": "schema-6",
        "target_protocol": protocol,
        "protocol": protocol,
    }
    if not isinstance(manifest, dict) or any(manifest.get(k) != v for k, v in required.items()):
        return False
    # The released bridge fingerprint predates incremental capability activation.
    base = read_json(_schema_path(cfg))["schema"].copy()
    base["required_capabilities"] = [
        cap
        for cap in base["required_capabilities"]
        if cap in {"cpu-lane-v1", "task-dependencies-v1", "group-ready-members-v1"}
    ]
    if "writer_capabilities" in base:
        base["writer_capabilities"] = [v for v in base["writer_capabilities"] if v != "ready-v2"]

    def digest(schema):
        return hashlib.sha256(
            json.dumps({"schema": schema}, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    if digest(base) == manifest.get("schema_digest"):
        return True
    return base.pop("writer_capabilities", None) == ["ready-v1"] and digest(base) == manifest.get("schema_digest")


def _require_bridge_completion(cfg: RootConfig, *, should_verify_attempt_logs: bool) -> None:
    from .runtime.attempt_logs import log_readiness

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
    if not _bridge_manifest_ready(cfg):
        raise RuntimeError(f"Project upgrade protocol manifest is missing, invalid, or incomplete. {guidance}")
    try:
        _bridge_upgrade_journal(cfg)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise RuntimeError(f"Project upgrade journal could not verify bridge completion ({exc}). {guidance}") from exc


def _validate_bridge(cfg):
    validate_project_layout(cfg)
    required = SUPPORTED_REQUIRED_CAPABILITIES - {
        COMPACT_TASK_ID_CAPABILITY,
        DASHBOARD_CAPABILITY,
        OBSERVATION_CAPABILITY,
        GROUP_SERVICE_CAPABILITY,
        "idle-job-activation-writers-v1",
    }
    caps = read_json(_schema_path(cfg))["schema"]["required_capabilities"]
    if missing := required.difference(caps):
        raise ValueError(f"Incomplete bridge capabilities: {sorted(missing)}")
    from .runtime.group_discovery.activation import validate_group_service_readiness
    from .runtime.group_working_set_migration import require_active_index

    require_active_index(cfg.shared_root)
    if GROUP_SERVICE_CAPABILITY in caps:
        validate_group_service_readiness(cfg.shared_root)
    else:
        from .runtime.group_discovery.activation import _require_empty_group_namespace, activation_path
        from .runtime.group_namespace import is_group_authority_isolated

        if not is_group_authority_isolated(cfg.shared_root) or activation_path(cfg.shared_root).exists():
            raise ValueError("Incomplete bridge Group service activation")
        _require_empty_group_namespace(cfg.shared_root)
    schema_dir = cfg.shared_root / "schema"
    for filename, key in (
        ("schema6-upgrade.json", "schema6_upgrade"),
        ("group-ready-members-upgrade.json", "group_ready_members_upgrade"),
    ):
        _require_completed_bridge_journal(schema_dir / filename, key, status_command="qexp admin upgrade status")
    _require_bridge_completion(cfg, should_verify_attempt_logs=True)


def _check_storage_tree(root: Path, *, untouched: Path | None = None) -> None:
    # Internal file aliases occur in the online operation indexes. Directory
    # links and external aliases cannot be safely rewritten by an offline pass.
    def fail(error: OSError):
        raise error

    for parent, subdirs, files in os.walk(root, onerror=fail):
        directory = Path(parent)
        if untouched is not None and directory == untouched.parent and untouched.name in subdirs:
            subdirs.remove(untouched.name)
        for name in subdirs:
            if (directory / name).is_symlink():
                raise ValueError(f"Unsafe Project directory link {directory / name}")
        for name in files:
            path = directory / name
            if path == untouched:
                continue
            if path.is_symlink() and not path.resolve().is_relative_to(root):
                raise ValueError(f"External Project file link {path}")


def _documents(directory: Path):
    if directory.resolve() != directory:
        raise ValueError(f"Unsafe Project record directory {directory}")
    for path in sorted(directory.glob("*.json")):
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError(f"Expected a regular record at {path}")
        try:
            document = read_json(path)
        except ValueError as exc:
            raise ValueError(f"Invalid JSON record at {path}: {exc}") from exc
        yield path, document


def _is_retired_orphan(task_path: Path, attempt: dict) -> bool:
    try:
        task = read_json(task_path)["task"]
    except FileNotFoundError:
        return False
    control = task["attempt_control"]
    claim = task["claim_control"]
    number = attempt["attempt_number"]
    current = control["current_attempt_number"]
    token = attempt["current_fencing_token"]
    epoch = claim["fencing_epoch"]
    if (
        task["task_id"] != attempt["task_id"]
        or claim["active_claim"] is not None
        or control["current_attempt_id"] == attempt["attempt_id"]
        or type(token) is not int
        or type(epoch) is not int
        or not 0 < token < epoch
        or type(number) is not int
        or type(current) is not int
        or not 0 < number <= current
    ):
        return False
    # A later Attempt owns the slot, or retry detached the last occupant.
    return number < current or (
        control["current_attempt_id"] is None and task["state"]["projection"] in {"queued", "cancelled"}
    )


def _check_attempt_log(root, directory, attempt):
    process = attempt["process"]
    blocker = shared_log_blocker(
        root,
        directory.name,
        attempt["attempt_id"],
        process.get("log_references"),
        was_executed=attempt_may_have_output(attempt["phase"], attempt["timestamps"], process),
    )
    if blocker:
        raise ValueError(f"Attempt {attempt['attempt_id']}: {blocker}")


def _cleanup_witness(path: Path, document: dict, *, apply: bool = False) -> TaskRecord | None:
    cleanup = document["cleanup"]
    outcome = cleanup.get("group_discovery_outcome")
    if outcome is None:
        if cleanup.get("group_name"):
            raise ValueError(f"Missing cleaned Group member witness at {path}")
        return None
    record = outcome["task"]
    changed = backfill_phase_changed_at(record)
    witness = TaskRecord.from_dict(record)
    if witness.task_id != path.stem or witness.group_name != cleanup.get("group_name"):
        raise ValueError(f"Invalid cleaned Group member witness at {path}")
    if apply and changed:
        atomic_replace(path, document)
    return witness


def _inventory(cfg, *, validate_submission_observation: bool = False):
    root = cfg.shared_root
    paths = shared_paths(root)
    members = {}
    group_owners = set()
    for path, document in _documents(paths["tasks"]):
        backfill_phase_changed_at(document)
        task = TaskRecord.from_dict(document)
        if path.stem != task.task_id or task.state["projection"] == "running" or task.claim_control["active_claim"]:
            raise ValueError(f"Invalid identity or active work at {path}")
        members[task.task_id] = (task.submission_operation_id, task.group_name, task.group_membership_sequence)
    task_ids = set(members)
    cleanup_ids = set()
    retained_cleanup = set()
    for kind in ("availability", "group_control", "cleanup"):
        if any(paths[f"{kind}_active"].glob("*.json")):
            raise ValueError(f"Project has active {kind} operations")
        for path, document in _documents(paths[kind]):
            if not _operation_is_terminal(kind, document):
                raise ValueError(f"Unfinished operation at {path}")
            if kind == "cleanup":
                cleanup_ids.add(path.stem)
                witness = _cleanup_witness(path, document)
                if witness is not None and witness.group_name is not None:
                    members[path.stem] = (
                        witness.submission_operation_id,
                        witness.group_name,
                        witness.group_membership_sequence,
                    )
                    retained_cleanup.add(path.stem)
    if cleanup_ids & task_ids:
        raise ValueError("Cleanup has not retired Task truth")
    committed = set()
    witnessed = set()
    for path, document in _documents(paths["submissions"]):
        source = document["submission"]
        validate_identifier(source["operation_id"], "submission operation ID")
        if path.stem != source["operation_id"]:
            raise ValueError(f"Submission identity mismatch at {path}")
        if source["state"] == "committed":
            committed.add(path.stem)
            ids = source["resolved_context"]["task_ids"]
            if validate_submission_observation and "task_observation" in document:
                try:
                    decode_task_observation(document["task_observation"], ids)
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"Invalid task_observation at {path}: {exc}") from exc
            sequences = source["commit_plan"]["group_membership_sequences"]
            if source["target_group"] is not None and len(ids) != len(sequences):
                raise ValueError(f"Incomplete Group sequence plan at {path}")
            for index, key in enumerate(ids):
                expected = (path.stem, source["target_group"], None if sequences is None else sequences[index])
                if key in members:
                    if members[key] != expected or key in witnessed:
                        raise ValueError(f"Submission membership mismatch for {key!r}")
                    witnessed.add(key)
                elif key not in cleanup_ids:
                    raise ValueError(f"Submission references missing Task {key!r}")

        if (
            source["state"] not in {"committed", "aborted"}
            or (source.get("maintenance_cleanup") or {}).get("state") == "pending"
        ):
            raise ValueError(f"Unfinished Submission at {path}")
    for path, document in _documents(group_directory(root)):
        group = document["group"]
        group_owners.update(worker.get("added_by_operation") for worker in group["worker_set"].values())
        group_owners.add(group.get("creation_operation_id"))
        for barrier in group["cancellation_barriers"]:
            operation_id = validate_identifier(barrier["operation_id"], "cancellation operation")
            control = read_json(paths["group_control"] / f"{operation_id}.json")["group_control"]
            if (
                control["state"] != "completed"
                or not control.get("completed_at")
                or control["operation_type"] != "cancel"
                or control["group_name"] != group["name"]
                or any(
                    control[key] != barrier[key]
                    for key in ("operation_id", "membership_high_watermark", "terminate_running")
                )
            ):
                raise ValueError(f"Unresolved cancellation barrier at {path}")
        if group.get("pending_submission_commit"):
            raise ValueError(f"Group has pending finalization at {path}")
    if witnessed != set(members) or group_owners - committed - {None}:
        raise ValueError("Task or Group references an uncommitted Submission")
    for directory in paths["attempts"].iterdir():
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError(f"Invalid Attempt directory {directory}")
        for path, document in _documents(directory):
            attempt = document["attempt"]
            if (
                attempt["task_id"] != directory.name
                or attempt["phase"] in {"starting", "running", "claimed"}
                or (
                    attempt["phase"] == "orphaned"
                    and (
                        path.name != f"{attempt['attempt_number']}.json"
                        or not _is_retired_orphan(paths["tasks"] / f"{directory.name}.json", attempt)
                    )
                )
            ):
                raise ValueError(f"Unresolved Attempt at {path}")
            _check_attempt_log(root, directory, attempt)
    return task_ids, cleanup_ids, retained_cleanup


def _move(source, target):
    if source.resolve() != source or target.resolve() != target:
        raise ValueError(f"Unsafe migration directory {source} or {target}")
    if source.exists():
        if source.is_symlink() or target.exists() or target.is_symlink():
            raise ValueError(f"Conflicting migration destination {target}")
        source.rename(target)
        fsync_directory(target.parent)
        if source.parent != target.parent:
            fsync_directory(source.parent)


def _check_progress_snapshots(directory: Path, old: str, *, rename_to: str | None = None) -> None:
    accepted_ids = (old,) if rename_to is None else (old, rename_to)
    for path, snapshot in _documents(directory):
        if snapshot.get("task_id") not in accepted_ids:
            raise ValueError(f"Invalid progress snapshot identity at {path}")
        if rename_to is not None:
            snapshot["task_id"] = rename_to
            atomic_replace(path, snapshot)


def _rewrite_children(root, mapping):
    paths = shared_paths(root)
    for old, new in mapping.items():
        for kind in ("logs", "attempts", "claim_archive", "claim_pending"):
            directory = paths[kind]
            target = directory / new
            _move(directory / old, target)
            if kind == "logs":
                continue
            for path, document in _documents(target):
                if kind == "attempts":
                    rewrite_attempt(root, document["attempt"], old, new)
                    _check_attempt_log(root, target, document["attempt"])
                else:
                    archive = document["claim_archive"]
                    if archive["task_id"] not in (old, new):
                        raise ValueError(f"Claim archive identity mismatch at {path}")
                    archive["task_id"] = new
                    if archive["claim"].get("task_id") == old:
                        archive["claim"]["task_id"] = new
                atomic_replace(path, document)

        for kind in _PROGRESS_DIRECTORIES:
            target = root / kind / new
            _move(root / kind / old, target)
            _check_progress_snapshots(target, old, rename_to=new)


def _validate_source_map(source: Path, mapping: dict[str, str]) -> set[str]:
    live = {path.stem for path, _ in _documents(source / "tasks")}
    occupied = set(live)
    retained = set(live)
    for path, document in _documents(source / "cleanup"):
        occupied.add(path.stem)
        if document["cleanup"].get("group_name"):
            retained.add(path.stem)
    if set(mapping) != {old for old in retained if not COMPACT_TASK_ID_PATTERN.fullmatch(old)} or occupied.intersection(
        mapping.values()
    ):
        raise ValueError("Persisted rename map conflicts with staged Project truth")
    return {mapping.get(old, old) for old in live}


def _restore_records(cfg, source, mapping):
    paths = shared_paths(cfg.shared_root)
    retained = {p.stem for p in (source / "tasks").glob("*.json")}
    for path, document in _documents(source / "cleanup"):
        old = path.stem
        if old not in mapping and not COMPACT_TASK_ID_PATTERN.fullmatch(old):
            continue
        cleanup = document["cleanup"]
        new = mapping.get(old, old)
        cleanup["task_id"] = new
        outcome = cleanup.get("group_discovery_outcome")
        if outcome:
            rewrite_task(outcome["task"], mapping)
            if outcome.get("attempt"):
                rewrite_attempt(cfg.shared_root, outcome["attempt"]["attempt"], old, new)
        retained.add(old)
        atomic_replace(paths["cleanup"] / f"{new}.json", document)
    group_operations = set()
    for group_file, doc in _documents(group_directory(cfg.shared_root)):
        if doc["group"]["cancellation_barriers"]:
            doc["group"]["cancellation_barriers"] = []
            atomic_replace(group_file, doc)
        group_operations.add(doc["group"].get("creation_operation_id"))
        group_operations.update(w.get("added_by_operation") for w in doc["group"]["worker_set"].values())
    for path, document in _documents(source / "submissions"):
        s = document["submission"]
        if s["state"] == "committed" and (
            path.stem in group_operations or retained.intersection(s["resolved_context"]["task_ids"])
        ):
            baseline = admission_baseline(document, mapping, retained)
            publish_submission(cfg, baseline)
            group = s["target_group"]
            if group:
                from .runtime.group_discovery.discovery import (
                    publish_group_locator_for_transition,
                    publish_submission_debt,
                )

                publish_submission_debt(cfg.shared_root, group, path.stem)
                publish_group_locator_for_transition(cfg, group, "membership", "submission_finalize")


def _rebuild(cfg, source, mapping):
    from .runtime.availability.offer_deadlines import sync_deadline_index
    from .runtime.dependency_projection import initialize_empty_projection, synchronize_task_edges
    from .runtime.ready.group_members import initialize_group_ready_members
    from .runtime.ready.index import commit_ready_publication, prepare_ready_transition, task_should_have_ready_marker
    from .runtime.ready.state import _activate_empty_ready_index, ensure_ready_layout

    root = cfg.shared_root
    paths = shared_paths(root)
    for directory in (
        paths["ready"],
        paths["task_dependencies"],
        paths["offer_deadlines"],
        root / "indexes/submission-control",
        root / "indexes/group-discovery",
        root / "operations/group-discovery",
    ):
        if directory.exists():
            shutil.rmtree(directory)
            fsync_directory(directory.parent)
    for key in ("offer_deadlines_active", "offer_deadline_cursors"):
        paths[key].mkdir(parents=True, exist_ok=True)
    ensure_ready_layout(cfg)
    _activate_empty_ready_index(cfg, "task-id-v140")
    initialize_group_ready_members(cfg)
    initialize_empty_projection(cfg)
    from .runtime.submission_control import initialize_empty as initialize_submission_control

    initialize_submission_control(cfg)
    _restore_records(cfg, source, mapping)
    for _, document in _documents(source / "tasks"):
        rewrite_task(document, mapping)
        task = TaskRecord.from_dict(document)
        if task_should_have_ready_marker(task):
            prepare_ready_transition(cfg, task, "task-id-v140", target_revision=task.meta["revision"])
        document["task"]["ready_generation"] = task.ready_generation
        atomic_replace(paths["tasks"] / f"{task.task_id}.json", document)
        if task_should_have_ready_marker(task) and not commit_ready_publication(cfg, task):
            raise RuntimeError("Ready publication failed")
        synchronize_task_edges(cfg, None, {"task": {"task_id": task.task_id, "depends_on_task_ids": []}})
        sync_deadline_index(cfg, task)
    from .runtime.ready.rebuild import ready_task_projection_issue

    for path, document in _documents(paths["tasks"]):
        synchronize_task_edges(cfg, None, document)
        if issue := ready_task_projection_issue(cfg, path.stem):
            raise ValueError(f"Ready index verification failed for {path.stem}: {issue}")


def _rebuild_observation(cfg: RootConfig) -> None:
    from .runtime.observation import projection as observation

    paths = shared_paths(cfg.shared_root)
    for path, document in _documents(paths["cleanup"]):
        _cleanup_witness(path, document, apply=True)

    root = observation.observation_path(cfg)
    if root.resolve() != root:
        raise ValueError(f"Unsafe observation projection directory {root}")
    if root.exists():
        shutil.rmtree(root)
    state = observation.new_state(cfg, state="building")
    observation.initialize_generation(cfg, state)
    observation.write_state(cfg, state)
    counts = dict.fromkeys(TASK_PHASES, 0)
    for path, document in _documents(paths["tasks"]):
        changed = backfill_phase_changed_at(document)
        task = TaskRecord.from_dict(document)
        if task.task_id != path.stem:
            raise ValueError(f"Task identity mismatch at {path}")
        if changed:
            atomic_replace(path, document)
        observation.sync_task(cfg, state, None, task)
        counts[task.state["projection"]] += 1

    if state["counts"] != counts:
        raise ValueError("Rebuilt observation counts differ from Project truth")
    for directory, _, _ in os.walk(root, topdown=False):
        fsync_directory(Path(directory))
    state["state"] = "active"
    observation.write_state(cfg, state)
    if observation.read_state(cfg) != state:
        raise ValueError("Rebuilt observation projection could not be verified")


def _verify_retained_dashboard(cfg: RootConfig) -> None:
    from .runtime.observation import projection

    state = projection.read_state(cfg)
    if state is None or state["state"] != "active" or state["dirty"]:
        raise ValueError("Dashboard projection is missing or not clean and active")
    expected = {}
    for path, document in _documents(shared_paths(cfg.shared_root)["tasks"]):
        task = TaskRecord.from_dict(document)
        if task.task_id != path.stem:
            raise ValueError(f"Task identity mismatch at {path}")
        expected[task.task_id] = (task.state["projection"], task.state["phase_changed_at"])

    generation = projection.observation_path(cfg) / "generations" / state["generation"]
    for phase in TASK_PHASES:
        tree = projection.recency_tree(generation, phase)
        if not tree.root_path.is_file():
            raise ValueError(f"Missing dashboard partition for {phase}")
        cursor = None
        count = 0
        while True:
            page = tree.candidates(cursor)
            for key in page.keys:
                timestamp, task_id = projection.decode_recency_key(key)
                if expected.pop(task_id, None) != (phase, timestamp):
                    raise ValueError(f"Dashboard entry disagrees with Task truth for {task_id}")
            count += len(page.keys)
            if page.exhausted:
                break
            cursor = page.keys[-1]
        if count != state["counts"][phase]:
            raise ValueError(f"Dashboard count disagrees with the {phase} partition")
    if expected:
        raise ValueError(f"Dashboard is missing Task {next(iter(expected))}")


def _verify_groups(root):
    from .runtime.group_discovery.discovery import GroupDiscoveryService
    from .runtime.group_discovery.maintenance import enqueue_source_cleanup_locked

    for path, _ in _documents(group_directory(root)):
        service = GroupDiscoveryService(
            root, path.stem, locator_generation=1, cleanup_publisher=enqueue_source_cleanup_locked
        )
        try:
            while True:
                step = service.advance()
                if step["state"] == "complete":
                    break
                if step["state"] in {"error", "ambiguous"} or step["reason"] in {"busy", "pending_group_finalization"}:
                    raise ValueError(f"Group membership verification failed for {path.stem}: {step}")
        finally:
            service.request_close()
            while not service.is_closed:
                service.advance()


def _terminal_maintenance(cfg, *, allow_observation_rebuild: bool = False):
    from .runtime.maintenance_outbox import maintenance_root
    from .runtime.maintenance_service import _operation_section, _work_operation_path

    for path, descriptor in _documents(maintenance_root(cfg) / "active"):
        identity = descriptor["identity"]
        kind = identity["kind"]
        if kind == "task_observation" and allow_observation_rebuild:
            continue
        if kind == "deadline_index":
            yield identity
            continue
        if kind not in {"submission", "cleanup", "availability", "group_cancel"}:
            raise ValueError(f"Finish Project maintenance before migration: {path}")
        operation = _work_operation_path(cfg, descriptor)
        if operation is None or operation.resolve() != operation:
            raise ValueError(f"Invalid maintenance operation at {path}")
        section = read_json(operation)[_operation_section(kind)]
        if section.get("operation_id") != identity["target_id"] or section["state"] not in {
            "completed",
            "superseded",
            "committed",
            "aborted",
        }:
            raise ValueError(f"Unfinished maintenance operation at {path}")
        yield identity


def _require_no_registration_reservations(cfg: RootConfig) -> None:
    reservations = reservation_path(cfg).parent
    try:
        pending = next((path for path in reservations.iterdir() if path.name.endswith(".json")), None)
    except FileNotFoundError:
        pending = None
    if pending is not None:
        raise ValueError(f"Finish the pending registration replacement for {pending.stem!r} before migration")


def _local_drain(cfg, runtime):
    project_id = read_json(cfg.shared_root / "project/identity.json")["project"]["project_id"]
    _, bindings = runtime.load_registry_uncached()
    for binding in bindings:
        if binding.project_id == project_id and (binding.enabled or runtime.binding_blockers(binding, read_only=True)):
            raise ValueError(f"Disable and drain Project binding {binding.machine_name!r}")
    for kind in ("active", "provisional", "cpu_active", "cpu_provisional"):
        for _, doc in _documents(runtime.paths[kind]):
            if doc["reservation"]["project_id"] == project_id:
                raise ValueError("Project has a local reservation")


def _registration_checkpoint(cfg, *, verified=None, committed=False):
    root = cfg.shared_root
    stable_id = read_json(root / "project/identity.json")["project"]["project_id"]
    converted = {}
    pending = []
    for path in sorted((root / "machines").iterdir()):
        if not path.is_dir() or path.is_symlink():
            raise ValueError(f"Invalid machine directory: {path}")
        name = path.name
        machine = _read_protocol_record(path / "machine.json")
        metadata = machine.get("machine") if machine else None
        expected = {"agent_runtime": "machine", "machine_name": name, "shared_root": str(root), "project_id": stable_id}
        if not isinstance(metadata, dict) or any(metadata.get(k) != v for k, v in expected.items()):
            raise ValueError(f"machine_not_prepared:{name}")
        document = _read_protocol_record(path / "registration.json")
        if document is None:
            continue
        record = dict(document["registration"])
        if type(record.get("version")) is int and record["version"] == 3 and not committed:
            if (
                type(record.get("protocol_version")) is not int
                or record.pop("protocol_version") != 3
                or record.pop("registration_protocol", None) != "qexp-registration-replacement-v1+standard-logs"
                or record.get("recovery_protocol") not in (None, "qexp-local-responsibility-v1")
            ):
                raise ValueError(f"invalid_registration:{name}")
            prepared = record.pop("recovery_protocol", None) is not None
            record.update(version=1, recovery_prepared=prepared)
            pending.append(path / "registration.json")
        elif verified is None:
            raise ValueError(f"unexpected_registration_format:{name}")
        validate_registration(record, stable_id, replace(cfg, machine_name=name))
        if record["state"] == "eligible" and not record["recovery_prepared"]:
            raise ValueError(f"registration_not_prepared:{name}")
        converted[name] = record
    if verified is not None and converted != verified:
        raise ValueError("Registration identity or generation changed since verified_for_cutover")
    return converted, pending


def _finish_cutover(cfg, schema, journal, *, dry_run=False):
    root = cfg.shared_root
    phase = read_json(journal) if journal.exists() else {}
    committed = schema["schema"]["version"] == PROJECT_FORMAT_VERSION
    verified = (
        phase.get("registrations")
        if phase.get("phase") in {"verified_for_cutover", "cleanup_legacy_artifacts"}
        else None
    )
    if phase.get("phase") in {"verified_for_cutover", "cleanup_legacy_artifacts"} and not isinstance(verified, dict):
        raise ValueError("Invalid registration checkpoint")
    if not committed:
        validate_project_layout(cfg)
        assert_ready_writer_compatible(cfg, require_schema_gate=False)
    records, pending = _registration_checkpoint(cfg, verified=verified, committed=committed)
    if dry_run:
        return {"state": "interrupted" if verified is not None else "ready", "renames": 0}
    if verified is None:
        atomic_replace(journal, {"phase": "verified_for_cutover", "registrations": records})
        fsync_directory(journal.parent.parent)
        fsync_directory(root)
    if not committed:
        if GROUP_SERVICE_CAPABILITY not in schema["schema"]["required_capabilities"]:
            from .runtime.group_discovery.activation import initialize_empty_group_service

            initialize_empty_group_service(cfg)
        if normalized := _bridge_upgrade_journal(cfg):
            atomic_replace(shared_paths(root)["upgrade_journal"], normalized)
        for path in pending:
            atomic_replace(path, {"registration": records[path.parent.name]})
        if "idle-job-activation-writers-v1" not in schema["schema"]["required_capabilities"]:
            with project_activation_transaction(cfg, "idle_job_writer_cutover"):
                pass
        atomic_replace(
            root / "schema/version.json",
            {
                "schema": {
                    "name": "qexp-runtime",
                    "version": PROJECT_FORMAT_VERSION,
                    "minimum_reader_version": PROJECT_FORMAT_VERSION,
                    "created_at": schema["schema"]["created_at"],
                    "required_capabilities": [],
                }
            },
        )
    atomic_replace(journal, {"phase": "cleanup_legacy_artifacts", "registrations": records})
    for path in (
        shared_paths(root)["upgrade"] / "protocol-manifest.json",
        root / "schema/schema6-upgrade.json",
        root / "schema/group-ready-members-upgrade.json",
    ):
        path.unlink(missing_ok=True)
        fsync_directory(path.parent)
    atomic_replace(journal, {"phase": "completed"})
    return {"state": "completed", "renames": 0}


def _require_drained_group_mutations(root: Path) -> None:
    from .runtime.group_activity import has_pending_activity
    from .runtime.group_discovery.rechecks import GroupRechecks

    # Pending Group mutations may compare a fingerprint of the old Task bytes.
    for path in sorted(group_directory(root).glob("*.json")):
        group = path.stem
        if has_pending_activity(root, group):
            raise ValueError(f"Finish pending Group activity before migration: {group!r}")
        journal = GroupRechecks(root, group)
        position = journal.snapshot()
        if position is None:
            continue
        floor = journal.retention(position).floor
        for sequence in range(floor + 1, position.tail + 1):
            if journal.read(position, sequence)["state"] == "in_flight":
                raise ValueError(f"Finish pending Group recheck before migration: {group!r} sequence {sequence}")


def _migrate_observation_only(
    cfg: RootConfig, schema_path: Path, schema: dict, *, dry_run: bool
) -> dict[str, str | int]:
    caps = schema["schema"]["required_capabilities"]
    fenced = DASHBOARD_MIGRATION_FENCE in caps
    if not fenced:
        _validate_bridge(cfg)
    assert_ready_writer_compatible(cfg, require_schema_gate=False)
    require_log_admission(cfg.shared_root)
    list(_terminal_maintenance(cfg, allow_observation_rebuild=True))
    task_ids, _, retained = _inventory(cfg)
    if any(not COMPACT_TASK_ID_PATTERN.fullmatch(task_id) for task_id in task_ids | retained):
        raise ValueError("Project has noncompact Task IDs after the Task ID cutover")
    _require_drained_group_mutations(cfg.shared_root)
    if dry_run:
        if fenced:
            return {"state": "interrupted", "phase": "rebuild_observation"}
        return {"state": "ready", "renames": 0}
    if not fenced:
        caps.append(DASHBOARD_MIGRATION_FENCE)
        atomic_replace(schema_path, schema)
    _rebuild_observation(cfg)
    return _finish_cutover(cfg, schema, cfg.shared_root / "upgrades/task-id-v140/journal.json")


def migrate(
    project: Path,
    *,
    dry_run: bool,
    exclusive_storage: bool = False,
    machines_drained: bool = False,
    machine_runtime_root: Path | None = None,
):
    if not dry_run and not (exclusive_storage and machines_drained):
        raise ValueError("Confirm exclusive Project storage and drained bindings on every machine")
    project = project.expanduser().absolute()
    root = project if project.name == ".qexp" else project / ".qexp"
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected an existing Project control directory")
    root = root.resolve()
    cfg = RootConfig(root, root.parent, "offline-migration", root.parent)
    paths = shared_paths(root)
    work = root / "upgrades/task-id-v140"
    source = work / "source"
    journal = work / "journal.json"
    map_path = work / "rename_map.json"
    schema_path = root / "schema/version.json"
    for path in (schema_path, root / "locks/schema.lock", *paths.values()):
        if path.resolve() != path:
            raise ValueError(f"Unsafe Project migration path {path}")
    if not (root / "locks/schema.lock").is_file():
        raise ValueError("Missing Project schema lock")
    with schema_lock(root, blocking=False) as acquired:
        if not acquired:
            raise RuntimeError("Project schema lock is busy")
        schema = read_json(schema_path)
        if journal.resolve() != journal:
            raise ValueError("Unsafe migration journal")
        version = schema["schema"].get("version")
        phase = read_json(journal)["phase"] if journal.exists() else None
        if journal.exists() and not isinstance(phase, str):
            raise ValueError("Invalid migration journal phase")
        if version == PROJECT_FORMAT_VERSION:
            validate_project_schema(schema["schema"])
            if phase in (None, "completed"):
                return {"state": "current"}
            if phase not in {"verified_for_cutover", "cleanup_legacy_artifacts"}:
                raise ValueError("Unexpected unfinished migration journal on committed Project")
            return _finish_cutover(cfg, schema, journal, dry_run=dry_run)
        if type(version) is not int or version != 6:
            raise UnsupportedFormatError(version)
        if phase == "cleanup_legacy_artifacts":
            raise ValueError("Legacy cleanup requires a committed Project format")
        source_schema = schema["schema"]
        if (
            source_schema.get("name") != "qexp-runtime"
            or source_schema.get("minimum_reader_version") != 6
            or not isinstance(source_schema.get("created_at"), str)
            or source_schema.get("writer_capabilities") not in (["ready-v1", "ready-v2"], ["ready-v2", "ready-v1"])
        ):
            raise ValueError("Invalid bridge schema metadata or ready writer floor")
        validate_project_schema(
            {
                "name": source_schema["name"],
                "version": PROJECT_FORMAT_VERSION,
                "minimum_reader_version": PROJECT_FORMAT_VERSION,
                "created_at": source_schema["created_at"],
            }
        )
        caps = source_schema["required_capabilities"]
        if not isinstance(caps, list) or not all(isinstance(cap, str) for cap in caps) or len(caps) != len(set(caps)):
            raise ValueError("Project schema has malformed required capabilities")
        fences = {TASK_ID_MIGRATION_FENCE, DASHBOARD_MIGRATION_FENCE}.intersection(caps)
        unknown = set(caps) - SUPPORTED_REQUIRED_CAPABILITIES - fences
        if unknown:
            raise ValueError(f"Project schema requires unsupported capabilities: {', '.join(sorted(unknown))}")
        if DASHBOARD_MIGRATION_FENCE in fences and (len(fences) != 1 or COMPACT_TASK_ID_CAPABILITY not in caps):
            raise ValueError("Invalid observation migration fence without a completed Task ID cutover")
        if phase not in {None, "verified_for_cutover"}:
            if TASK_ID_MIGRATION_FENCE in fences:
                valid_phases = {"retire_maintenance", "capture", "rebuild", "verified", "dashboard_verified"}
            elif COMPACT_TASK_ID_CAPABILITY in caps:
                valid_phases = {"verified", "dashboard_verified", "completed"}
            else:
                valid_phases = set()
            if phase not in valid_phases:
                raise ValueError("Unexpected offline migration journal phase")
        if "local-recovery-v1" not in caps:
            raise ValueError("Project requires prepared local recovery admission")
        observation_only = COMPACT_TASK_ID_CAPABILITY in caps and TASK_ID_MIGRATION_FENCE not in fences
        _check_storage_tree(root, untouched=work if observation_only else None)
        _local_drain(cfg, MachineRuntime(machine_runtime_root))
        _require_no_registration_reservations(cfg)
        retains_dashboard = observation_only and DASHBOARD_CAPABILITY in caps and not fences
        if retains_dashboard:
            try:
                _verify_retained_dashboard(cfg)
            except (OSError, KeyError, ValueError, TypeError, RuntimeError) as exc:
                raise ValueError(
                    f"Restore a consistent Project backup before retrying dashboard migration: {exc}"
                ) from exc
        if phase == "verified_for_cutover":
            return _finish_cutover(cfg, schema, journal, dry_run=dry_run)
        _registration_checkpoint(cfg)
        if retains_dashboard:
            _validate_bridge(cfg)
            require_log_admission(root)
            list(_terminal_maintenance(cfg))
            _require_drained_group_mutations(root)
            _inventory(cfg, validate_submission_observation=True)
            return _finish_cutover(cfg, schema, journal, dry_run=dry_run)
        if observation_only:
            return _migrate_observation_only(cfg, schema_path, schema, dry_run=dry_run)

        for path in (work, source, journal, map_path):
            if path.resolve() != path:
                raise ValueError(f"Unsafe Project migration path {path}")
        mapping = None
        if TASK_ID_MIGRATION_FENCE not in caps:
            _validate_bridge(cfg)
            require_log_admission(root)
            _require_drained_group_mutations(root)
            list(_terminal_maintenance(cfg))
            task_ids, cleanup_ids, retained = _inventory(cfg, validate_submission_observation=True)
            mapping = allocate_rename_map(task_ids, cleanup_ids, retained)
            for old in mapping:
                for kind in _PROGRESS_DIRECTORIES:
                    _check_progress_snapshots(root / kind / old, old)
            if dry_run:
                return {"state": "ready", "renames": len(mapping)}
            if work.exists():
                raise ValueError("Unexpected prior migration directory")
            caps.append(TASK_ID_MIGRATION_FENCE)
            atomic_replace(schema_path, schema)
        elif dry_run:
            return {"state": "interrupted", "phase": read_json(journal)["phase"] if journal.exists() else "fenced"}
        if not map_path.exists():
            if journal.exists() or source.exists():
                raise ValueError("Interrupted migration is missing its durable rename map")
            if mapping is None:
                task_ids, cleanup_ids, retained = _inventory(cfg, validate_submission_observation=True)
                mapping = allocate_rename_map(task_ids, cleanup_ids, retained)
            atomic_replace(map_path, mapping)
            fsync_directory(work.parent)
            fsync_directory(root)
        mapping = read_json(map_path)
        for old, new in mapping.items():
            validate_identifier(old, "legacy Task ID")
            if (
                old in {".", ".."}
                or COMPACT_TASK_ID_PATTERN.fullmatch(old)
                or not COMPACT_TASK_ID_PATTERN.fullmatch(new)
            ):
                raise ValueError("Invalid persisted rename map")
        if len(set(mapping.values())) != len(mapping):
            raise ValueError("Rename map contains duplicate destinations")
        if not journal.exists():
            atomic_replace(journal, {"phase": "retire_maintenance"})
        phase = read_json(journal)["phase"]
        if phase == "retire_maintenance":
            from .runtime.maintenance_outbox import retire_work

            for identity in list(_terminal_maintenance(cfg)):
                retire_work(
                    cfg,
                    kind=identity["kind"],
                    target_id=identity["target_id"],
                    work_generation=identity["work_generation"],
                    proof={"source": "task-id-v140"},
                )
            atomic_replace(journal, {"phase": "capture"})
            phase = "capture"
        if phase == "capture":
            source.mkdir(exist_ok=True)
            fsync_directory(work)
            for key in _SOURCE_DIRECTORIES:
                if not (source / key).exists():
                    _move(paths[key], source / key)
                if not (source / key).is_dir():
                    raise ValueError(f"Missing source directory {key}")
            atomic_replace(journal, {"phase": "rebuild"})
            phase = "rebuild"
        if phase == "rebuild":
            for key in _SOURCE_DIRECTORIES:
                original = source / key
                if original.resolve() != original or not original.is_dir():
                    raise ValueError(f"Unsafe or missing staged source {key}")
            expected_tasks = _validate_source_map(source, mapping)
            _rewrite_children(root, mapping)
            for key in _SOURCE_DIRECTORIES:
                if paths[key].exists():
                    shutil.rmtree(paths[key])
                paths[key].mkdir()
                fsync_directory(paths[key].parent)
            for key in ("cleanup_active", "availability_active", "group_control_active"):
                paths[key].mkdir()
            _rebuild(cfg, source, mapping)
            require_log_admission(root)
            actual_tasks, _, _ = _inventory(cfg)
            if actual_tasks != expected_tasks:
                raise ValueError("Rebuilt Task inventory differs from staged Project truth")
            _verify_groups(root)
            # Some index builders create multiple new ancestors for one record.
            # Persist their directory entries before publishing the commit.
            for tree in (root / "indexes", root / "operations", root / "idempotency"):
                for directory, _, _ in os.walk(tree, topdown=False):
                    fsync_directory(Path(directory))
            atomic_replace(journal, {"phase": "verified"})
            phase = "verified"
        if phase == "verified":
            # Milestone 2B can have finished replacing Task IDs and deleted its
            # source before the final schema commit. Live truth is complete.
            _rebuild_observation(cfg)
            if source.exists():
                shutil.rmtree(source)
                fsync_directory(work)
            atomic_replace(journal, {"phase": "dashboard_verified"})
            phase = "dashboard_verified"
        if phase != "dashboard_verified":
            raise ValueError("Invalid offline migration phase")
        _finish_cutover(cfg, schema, journal)
        return {"state": "completed", "renames": len(mapping)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--machine-runtime-root", type=Path, help="Local MachineRuntime containing the target binding")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--exclusive-storage",
        action="store_true",
        help="Confirm storage permits only this migrator to write the Project until completion",
    )
    parser.add_argument(
        "--machines-drained",
        action="store_true",
        help="Confirm the Project is disabled or unregistered and drained on every bound machine",
    )
    args = parser.parse_args()
    try:
        print(json.dumps(migrate(**vars(args)), sort_keys=True))
    except (OSError, KeyError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
