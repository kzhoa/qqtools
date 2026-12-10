"""Initial inventory used by schema 6 maintenance and the target converter."""

# QQTOOLS-COMPAT-0029: initial schema 6 inventory for the offline cutover.
from __future__ import annotations

import hashlib
import json
import shlex
from pathlib import Path

from .config_types import RootConfig
from .layout import _schema_path
from .migration_inspection import MigrationInspection
from .offline_records import (
    _check_regular_file,
    _documents,
    _normalize_terminal_authority,
    _read_advisory_record,
    _require_completed_bridge_journal,
    backfill_phase_changed_at,
    inspect_attempt,
    progress_directories,
    progress_snapshots,
)
from .runtime.group_namespace import group_directory
from .runtime.operation_store import _operation_is_terminal
from .runtime.paths import shared_paths
from .runtime.records import TaskRecord, validate_identifier
from .runtime.registration_protocol import reservation_path
from .runtime.store import atomic_replace, read_json
from .task_observation import decode_task_observation

TASK_ID_MIGRATION_FENCE = "task_id_v140_migrating"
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


def _require_bridge_completion(cfg: RootConfig) -> None:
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
    if not _bridge_manifest_ready(cfg):
        raise RuntimeError(f"Project upgrade protocol manifest is missing, invalid, or incomplete. {guidance}")
    try:
        _bridge_upgrade_journal(cfg)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise RuntimeError(f"Project upgrade journal could not verify bridge completion ({exc}). {guidance}") from exc


def _cleanup_witness(path: Path, document: dict, *, apply: bool = False) -> TaskRecord | None:
    cleanup = document["cleanup"]
    outcome = cleanup.get("group_discovery_outcome")
    if outcome is None:
        if cleanup.get("group_name"):
            raise ValueError(f"Missing cleaned Group member witness at {path}")
        return None
    record = outcome["task"]
    changed = backfill_phase_changed_at(record)
    if outcome.get("attempt"):
        changed = _normalize_terminal_authority(outcome["attempt"]["attempt"]) or changed
    witness = TaskRecord.from_dict(record)
    if witness.task_id != path.stem or witness.group_name != cleanup.get("group_name"):
        raise ValueError(f"Invalid cleaned Group member witness at {path}")
    if apply and changed:
        atomic_replace(path, document)
    return witness


def _inventory(
    cfg,
    *,
    validate_submission_observation: bool = False,
    convert_attempts: bool = False,
    original_ids=None,
    report=None,
):
    root = cfg.shared_root
    paths = shared_paths(root)
    members = {}
    group_owners = set()
    own_report = report is None
    report = report or MigrationInspection()
    for category in ("tasks", "operations", "submissions", "groups", "membership", "attempts"):
        report.check(category)
    for path, document in _documents(paths["tasks"], report=report, category="tasks"):
        with report.inspect("tasks", path):
            backfill_phase_changed_at(document)
            task = TaskRecord.from_dict(document)
            if path.stem != task.task_id or task.state["projection"] == "running" or task.claim_control["active_claim"]:
                raise ValueError(f"Invalid identity or active work at {path}")
            members[task.task_id] = (task.submission_operation_id, task.group_name, task.group_membership_sequence)
    task_ids = set(members)
    cleanup_ids = set()
    retained_cleanup = set()
    for kind in ("availability", "group_control", "cleanup"):
        for active, doc in _documents(paths[f"{kind}_active"], report=report, category="operations"):
            archive = paths[kind] / active.name
            if archive.is_file() and not archive.is_symlink():
                with report.inspect("operations", archive):
                    archived = read_json(archive)
                    if archived == doc and _operation_is_terminal(kind, archived):
                        report.warn(
                            "operations",
                            "Terminal operation index entries will be discarded during migration",
                            active,
                            detail="Matching terminal archive",
                        )
                        continue
            detail = (
                str(doc[kind].get("blocked_reason") or "")
                if isinstance(doc, dict) and isinstance(doc.get(kind), dict)
                else ""
            )
            control = doc.get(kind) if isinstance(doc, dict) else None
            if (
                isinstance(control, dict)
                and control.get("operation_type") == "worker_remove_v2"
                and control.get("state") == "blocked"
                and detail.startswith(("membership_provenance_invalid:", "membership_coverage_invalid"))
                and control.get("operation_id") == active.stem
                and isinstance(control.get("group_name"), str)
            ):
                command = shlex.join(
                    ["qexp", "admin", "abandon-worker-removal", str(root.parent), control["group_name"], active.stem]
                )
                detail += f". On the 1.3.36 maintenance bridge, inspect the removal then run {command} to keep the worker draining."
            report.blocked(
                "operations",
                ValueError(f"Project has active {kind} operations: {active.stem} {detail}".rstrip()),
                active,
            )
        for path, document in _documents(paths[kind], report=report, category="operations"):
            with report.inspect("operations", path):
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
        report.blocked("membership", ValueError("Cleanup has not retired Task truth"))
    join_inputs_ready = all(report.check(k)["status"] != "blocked" for k in ("tasks", "operations"))
    committed = set()
    witnessed = set()
    for path, document in _documents(paths["submissions"], report=report, category="submissions"):
        with report.inspect("submissions", path):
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
                    if not join_inputs_ready:
                        continue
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
    for path, document in _documents(group_directory(root), report=report, category="groups"):
        with report.inspect("groups", path):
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
    if not join_inputs_ready or any(report.check(k)["status"] != "passed" for k in ("submissions", "groups")):
        report.check("membership").update(
            status="not_checked", reason="Task, operation, Submission or Group inventory incomplete"
        )
    elif witnessed != set(members) or group_owners - committed - {None}:
        report.blocked("membership", ValueError("Task or Group references an uncommitted Submission"))
    with report.inspect("attempts", paths["attempts"]):
        for directory in paths["attempts"].iterdir():
            if directory.is_symlink() or not directory.is_dir():
                report.blocked("attempts", ValueError(f"Invalid Attempt directory {directory}"), directory)
                continue
            for path, document in _documents(directory, report=report, category="attempts"):
                with report.inspect("attempts", path):
                    inspect_attempt(root, path, document, original_ids=original_ids, convert_attempts=convert_attempts)
    if own_report:
        report.require_passed()
    return task_ids, cleanup_ids, retained_cleanup


def _terminal_maintenance(cfg, *, report=None):
    from .runtime.maintenance_outbox import _identity, _identity_key, _read_record, _retired_root, maintenance_root
    from .runtime.maintenance_service import _operation_section, _work_operation_path

    own_report = report is None
    report = report or MigrationInspection()
    for path, descriptor in _documents(maintenance_root(cfg) / "active", report=report, category="maintenance"):
        with report.inspect("maintenance", path):
            identity = descriptor["identity"]
            kind = identity["kind"]
            expected = _identity(cfg, kind, identity["target_id"], identity["work_generation"])
            position = descriptor["queue_position"]
            if (
                identity != expected
                or type(position) is not int
                or position < 1
                or path.name != f"{position:020d}-{_identity_key(identity)}.json"
            ):
                raise ValueError(f"Maintenance descriptor identity does not match its path: {path}")
            retired_path = _retired_root(cfg) / f"{_identity_key(identity)}.json"
            try:
                receipt = _read_record(retired_path, identity)
            except FileNotFoundError:
                receipt = None
            if receipt is not None and receipt["queue_position"] != position:
                raise ValueError(f"Maintenance retirement receipt does not match the queue position: {path}")
            if (
                receipt is not None
                and receipt["state"] in {"completed", "superseded"}
                and isinstance(receipt["retirement_proof"], dict)
                and receipt["progress_revision"] >= descriptor["progress_revision"]
            ):
                if not own_report:
                    report.warn(
                        "maintenance",
                        "Settled maintenance descriptors will be retired during migration",
                        path,
                        detail=f"Durable {receipt['state']} receipt for {kind} {identity['target_id']}",
                    )
                yield identity, path
                continue
            if kind != "deadline_index":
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
            if not own_report:
                report.warn(
                    "maintenance",
                    "Settled maintenance descriptors will be retired during migration",
                    path,
                    detail=f"{kind} {identity['target_id']}",
                )
            yield identity, None
    if own_report:
        report.require_passed()


def _require_no_registration_reservations(cfg: RootConfig) -> None:
    reservations = reservation_path(cfg).parent
    try:
        pending = next((path for path in reservations.iterdir() if path.name.endswith(".json")), None)
    except FileNotFoundError:
        pending = None
    if pending is not None:
        raise ValueError(f"Finish the pending registration replacement for {pending.stem!r} before migration")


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


def inspect_claims_and_progress(root, report):
    with report.inspect("claims"):
        pending = shared_paths(root)["claim_pending"]
        for directory in pending.iterdir():
            for path, _ in _documents(directory, report=report, category="claims"):
                report.blocked("claims", ValueError(f"Finish pending claim archive at {path}"), path)
    with report.inspect("claims"):
        for directory in shared_paths(root)["claim_archive"].iterdir():
            for path, document in _documents(directory, report=report, category="claims"):
                with report.inspect("claims", path):
                    archive = document["claim_archive"]
                    if archive["task_id"] != directory.name or not isinstance(archive["claim"], dict):
                        raise ValueError(f"Claim archive identity mismatch at {path}")
    report.check("progress")
    for directory in progress_directories(root, report=report):
        for _ in progress_snapshots(directory, (directory.name,), report=report):
            pass


def inspect_bridge_journals(cfg, report):
    paths = shared_paths(cfg.shared_root)
    schema_journal = cfg.shared_root / "schema/schema6-upgrade.json"
    command = f"qexp --project {shlex.quote(str(cfg.shared_root.parent))} admin migrate schema6 status"
    with report.inspect("schema6_upgrade", schema_journal):
        _require_completed_bridge_journal(schema_journal, "schema6_upgrade", status_command=command)
    with report.inspect("bridge_upgrade", paths["upgrade_journal"]):
        for path in (paths["upgrade_journal"], paths["upgrade"] / "protocol-manifest.json"):
            try:
                metadata = path.lstat()
            except FileNotFoundError:
                continue
            _check_regular_file(path, metadata)
        _require_bridge_completion(cfg)
    category = "group_ready_members_upgrade"
    path = cfg.shared_root / "schema/group-ready-members-upgrade.json"
    with report.inspect(category, path):
        schema = read_json(_schema_path(cfg))["schema"]
        if (
            schema["version"] != 6
            or GROUP_READY_MEMBERS_CAPABILITY not in schema["required_capabilities"]
            or any(report.check(key)["status"] != "passed" for key in ("schema6_upgrade", "bridge_upgrade"))
        ):
            _require_completed_bridge_journal(path, category, status_command=command + " --group-ready-members")
            return
        reason = "Superseded Group ready members journal will be discarded during migration"
        try:
            record = _read_advisory_record(path, missing_ok=True)
        except (ValueError, RecursionError):
            report.warn(category, reason, path, detail="Malformed journal")
        else:
            if record is not None:
                journal = record.get(category)
                if not isinstance(journal, dict) or journal.get("phase") != "completed":
                    report.warn(
                        category, reason, path, detail="Group ready members activation is already authoritative"
                    )
