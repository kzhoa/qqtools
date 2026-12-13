"""Offline Task ID and observation migration for one exclusively writable, drained Project."""

from __future__ import annotations

# QQTOOLS-COMPAT-0029
import argparse
import json
import os
import shutil
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

from .agent.context import MachineRuntime
from .agent.drain_inspection import inspect_local_drain
from .config_types import RootConfig
from .infrastructure.filesystem import fsync_directory
from .layout import _schema_path, validate_project_layout, validate_root_contract
from .migration_inspection import CURRENT, MigrationInspection
from .offline_inventory import (
    GROUP_SERVICE_CAPABILITY,
    OBSERVATION_CAPABILITY,
    SUPPORTED_REQUIRED_CAPABILITIES,
    TASK_ID_MIGRATION_FENCE,
    _cleanup_witness,
    _inventory,
    _require_drained_group_mutations,
    _require_no_registration_reservations,
    _terminal_maintenance,
    inspect_bridge_journals,
    inspect_claims_and_progress,
)
from .offline_records import (
    PROGRESS_DIRECTORIES,
    _check_attempt_log,
    _check_storage_tree,
    _documents,
    progress_directories,
    progress_snapshots,
)
from .runtime.attempt_logs import require_log_admission
from .runtime.compact_task_records import (
    admission_baseline,
    allocate_rename_map,
    backfill_phase_changed_at,
    rewrite_attempt,
    rewrite_task,
)
from .runtime.group_namespace import authority_path, group_authority_identity, group_directory, pinned_group_authority
from .runtime.locks import schema_lock
from .runtime.paths import shared_paths
from .runtime.project_activation import _read_regular_json, project_activation_transaction
from .runtime.project_format import PROJECT_FORMAT_VERSION, UnsupportedFormatError, validate_project_schema
from .runtime.ready.state import assert_ready_writer_compatible
from .runtime.records import COMPACT_TASK_ID_PATTERN, TASK_PHASES, TaskRecord, validate_identifier
from .runtime.registration_protocol import _read_protocol_record, validate_registration
from .runtime.store import atomic_replace, read_json
from .runtime.submission_control import publish_submission

_SOURCE_DIRECTORIES = ("tasks", "submissions", "cleanup", "availability", "group_control", "idempotency")


def milestone(journal: Path, document):
    atomic_replace(journal, document)
    report = CURRENT.get()
    if report is not None:
        report.phase = document["phase"]
        report.start(report.phase)


def _validate_bridge(cfg):
    validate_project_layout(cfg)
    required = SUPPORTED_REQUIRED_CAPABILITIES - {
        OBSERVATION_CAPABILITY,
        GROUP_SERVICE_CAPABILITY,
        "idle-job-activation-writers-v1",
    }
    caps = read_json(_schema_path(cfg))["schema"]["required_capabilities"]
    if missing := required.difference(caps):
        raise ValueError(f"Incomplete bridge capabilities: {sorted(missing)}")
    from .bridge_group_service import activation_path, validate_bridge_group_service

    root = cfg.shared_root
    if read_json(root / "schema/group-working-set-v1.json") != {"version": 1, "root": str(root), "state": "active"}:
        raise ValueError("Bridge Group working-set activation is incomplete")
    if read_json(root / "indexes/group-working-set/initialized-v1.json") != {"version": 1}:
        raise ValueError("Bridge Group working-set index is unverified")
    if GROUP_SERVICE_CAPABILITY in caps:
        validate_bridge_group_service(cfg.shared_root)
    else:
        from .runtime.group_discovery import locator
        from .runtime.group_discovery.activation import _require_empty_group_namespace
        from .runtime.group_namespace import is_group_authority_isolated

        if not is_group_authority_isolated(cfg.shared_root) or activation_path(cfg.shared_root).exists():
            raise ValueError("Incomplete bridge Group service activation")
        _require_empty_group_namespace(root)
        try:
            (locator.group_service_root(root) / "layout.json").lstat()
        except FileNotFoundError:
            pass
        else:
            locator.read_group_service_layout(root)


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


def _check_progress_snapshots(directory: Path, old: str, *, rename_to: str | None = None, report=None) -> None:
    accepted_ids = (old,) if rename_to is None else (old, rename_to)
    for path, snapshot in progress_snapshots(directory, accepted_ids, report=report):
        if snapshot is None:
            path.unlink()
        elif rename_to is not None and snapshot["task_id"] != rename_to:
            snapshot["task_id"] = rename_to
            atomic_replace(path, snapshot)
    try:
        fsync_directory(directory)
    except FileNotFoundError:
        if rename_to is None:
            raise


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

        for kind in PROGRESS_DIRECTORIES:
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
    from .runtime.dependencies import DependencyObservation, load_migration_gate_task
    from .runtime.ready.rebuild import ready_task_projection_issue

    dependency_observation = DependencyObservation(cfg, prerequisite_loader=load_migration_gate_task)
    for path, document in _documents(paths["tasks"]):
        synchronize_task_edges(cfg, None, document)
        if issue := ready_task_projection_issue(cfg, path.stem, scan_dependencies=dependency_observation.gate):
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

    state["counts"] = counts
    for directory, _, _ in os.walk(root, topdown=False):
        fsync_directory(Path(directory))
    state["state"] = "active"
    observation.write_state(cfg, state)
    if observation.read_state(cfg) != state:
        raise ValueError("Rebuilt observation projection could not be verified")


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


def _local_drain(cfg, runtime, report):
    project_id = read_json(cfg.shared_root / "project/identity.json")["project"]["project_id"]
    validate_identifier(project_id, "project_id")
    _, bindings = runtime.load_registry_uncached()
    matches = [item for item in bindings if item.project_id == project_id or item.shared_root == cfg.shared_root]
    if len(matches) > 1 or any(
        item.project_id != project_id or item.shared_root != cfg.shared_root for item in matches
    ):
        raise ValueError("Project binding identity mismatch")
    observation = inspect_local_drain(runtime, project_id, cfg.shared_root, next(iter(matches), None))
    report.check("local_drain")["details"].update(observation=observation)
    if observation["state"] != "drained":
        guidance = (
            "Keep storage exclusive and resolve local evidence before resuming with the target converter."
            if report.phase
            else "On the original bridge machine keep the agent supervising owned work after project disable. "
            "On 1.3.36 use project drain to inspect remaining evidence."
        )
        raise ValueError(
            f"Disable and drain Project binding {observation['machine']!r}: local reservations and recovery "
            f"counts={observation['counts']}, errors={observation['errors']}. {guidance}"
        )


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
        from .runtime.group_working_set import require_active_index

        require_active_index(root)
        validate_project_layout(cfg)
        assert_ready_writer_compatible(cfg, require_schema_gate=False)
    records, pending = _registration_checkpoint(cfg, verified=verified, committed=committed)
    if dry_run:
        return {"state": "interrupted" if verified is not None else "ready", "renames": 0}
    if verified is None:
        milestone(journal, {"phase": "verified_for_cutover", "registrations": records})
        fsync_directory(journal.parent.parent)
        fsync_directory(root)
    if not committed:
        if GROUP_SERVICE_CAPABILITY not in schema["schema"]["required_capabilities"]:
            from .runtime.group_discovery.activation import initialize_empty_group_service

            initialize_empty_group_service(cfg)
        atomic_replace(authority_path(root), {"group_directory": group_authority_identity(root)["directory_identity"]})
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
    milestone(journal, {"phase": "cleanup_legacy_artifacts", "registrations": records})
    for path in (
        root / "schema/attempt-log-enrollment.json",
        shared_paths(root)["upgrade_journal"],
        shared_paths(root)["upgrade_pause_intent"],
        shared_paths(root)["upgrade"] / "protocol-manifest.json",
        root / "schema/group-working-set-v1.json",
        root / "schema/group-service.json",
        root / "schema/group-authority.json",
        root / "schema/schema6-upgrade.json",
        root / "schema/group-ready-members-upgrade.json",
    ):
        path.unlink(missing_ok=True)
        fsync_directory(path.parent)
    milestone(journal, {"phase": "completed"})
    return {"state": "completed", "renames": 0}


def migrate(
    project: Path,
    *,
    dry_run: bool,
    exclusive_storage: bool = False,
    machines_drained: bool = False,
    machine_runtime_root: Path | None = None,
    report=None,
):
    report = report or MigrationInspection()
    if not dry_run and not (exclusive_storage and machines_drained):
        raise ValueError("Confirm exclusive Project storage and drained bindings on every machine")
    project = project.expanduser().absolute()
    root = project if project.name == ".qexp" else project / ".qexp"
    if root.resolve() != root or not root.is_dir():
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
    with schema_lock(root, blocking=False) as acquired, ExitStack() as context:
        if not acquired:
            raise RuntimeError(f"Project schema lock is busy during offline migration: {root / 'locks/schema.lock'}")
        schema = read_json(schema_path)
        if journal.resolve() != journal:
            raise ValueError("Unsafe migration journal")
        version = schema["schema"].get("version")
        phase = read_json(journal)["phase"] if journal.exists() else None
        if journal.exists() and not isinstance(phase, str):
            raise ValueError("Invalid migration journal phase")
        if version == PROJECT_FORMAT_VERSION:
            validate_root_contract(cfg)
            assert_ready_writer_compatible(cfg, require_schema_gate=False)
            if phase in (None, "completed"):
                return {"state": "current"}
            if phase not in {"verified_for_cutover", "cleanup_legacy_artifacts"}:
                raise ValueError("Unexpected unfinished migration journal on committed Project")
            report.phase = phase
            report.start(phase)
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
        unknown = set(caps) - SUPPORTED_REQUIRED_CAPABILITIES - {TASK_ID_MIGRATION_FENCE}
        if unknown:
            raise ValueError(f"Unsupported 1.3.35 bridge capabilities: {', '.join(sorted(unknown))}")
        if phase is not None and (
            TASK_ID_MIGRATION_FENCE not in caps
            or phase
            not in {
                "retire_maintenance",
                "capture",
                "rebuild",
                "verified",
                "dashboard_verified",
                "verified_for_cutover",
            }
        ):
            raise ValueError("Unexpected offline migration journal phase")
        if "local-recovery-v1" not in caps:
            raise ValueError("Project requires prepared local recovery admission")
        report.phase = phase or ("fenced" if TASK_ID_MIGRATION_FENCE in caps else None)
        report.start(report.phase or "storage inspection")
        identity_file = root / "project/identity.json"
        if identity_file.resolve() != identity_file:
            raise ValueError(f"Unsafe Project identity path {identity_file}")
        identity_record = _read_regular_json(identity_file)["project"]
        validate_identifier(identity_record["project_id"], "project_id")
        if identity_record.get("shared_root") != str(root):
            raise ValueError(f"Project identity does not match {root}")
        report.check("admission")
        with report.inspect("storage"):
            _check_storage_tree(root)
        report.require_passed()
        bridge_authority = _read_regular_json(root / "schema/group-authority.json").get("group_authority")
        if not isinstance(bridge_authority, dict):
            raise ValueError("Malformed bridge Group authority")
        identity = bridge_authority.get("source_identity")
        if (
            bridge_authority.get("version") != 1
            or bridge_authority.get("phase") != "completed"
            or bridge_authority.get("source") != "groups"
            or bridge_authority.get("destination") != "groups-v2"
            or bridge_authority.get("shared_root") != str(root)
            or not isinstance(identity, dict)
            or bridge_authority.get("project_id") != identity.get("project_id")
        ):
            raise ValueError("Incomplete bridge Group authority")
        context.enter_context(pinned_group_authority(root, identity))
        group_authority_identity(root)
        if phase != "rebuild":
            assert_ready_writer_compatible(cfg, require_schema_gate=False)
        with report.inspect("local_drain"):
            _local_drain(cfg, MachineRuntime(machine_runtime_root), report)
        with report.inspect("registrations"):
            _require_no_registration_reservations(cfg)
        if report.phase:
            report.require_passed()
        if phase == "verified_for_cutover":
            return _finish_cutover(cfg, schema, journal, dry_run=dry_run)
        with report.inspect("registrations"):
            _registration_checkpoint(cfg)
        if report.phase:
            report.require_passed()
        for path in (work, source, journal, map_path):
            if path.resolve() != path:
                raise ValueError(f"Unsafe Project migration path {path}")
        mapping = None
        is_fresh = TASK_ID_MIGRATION_FENCE not in caps
        if is_fresh:
            report.start("initial inventory")
            with report.inspect("migration_directory", work):
                if work.exists():
                    raise ValueError(f"Unexpected prior migration directory: {work}")
            with report.inspect("bridge_layout"):
                _validate_bridge(cfg)
            inspect_bridge_journals(cfg, report)
            with report.inspect("attempt_logs"):
                require_log_admission(root)
            with report.inspect("group_mutations"):
                _require_drained_group_mutations(root)
            with report.inspect("maintenance"):
                list(_terminal_maintenance(cfg, report=report))
            task_ids, cleanup_ids, retained = _inventory(cfg, report=report)
            inspect_claims_and_progress(root, report)
            report.require_passed()
            mapping = allocate_rename_map(task_ids, cleanup_ids, retained)
            if dry_run:
                return {"state": "ready", "renames": len(mapping)}
            caps.append(TASK_ID_MIGRATION_FENCE)
            atomic_replace(schema_path, schema)
            report.phase = "fenced"
            report.start(report.phase)
        elif dry_run:
            return {"state": "interrupted", "phase": read_json(journal)["phase"] if journal.exists() else "fenced"}
        index_marker = root / "indexes/group-working-set/initialized-v1.json"
        marker = read_json(index_marker)
        if marker == {"version": 1}:
            atomic_replace(index_marker, {"version": 1, "root": str(root)})
        elif marker != {"version": 1, "root": str(root)}:
            raise ValueError("Group working-set index identity changed during cutover")
        if not map_path.exists():
            if journal.exists() or source.exists():
                raise ValueError("Interrupted migration is missing its durable rename map")
            if mapping is None:
                task_ids, cleanup_ids, retained = _inventory(cfg)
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
            milestone(journal, {"phase": "retire_maintenance"})
        phase = read_json(journal)["phase"]
        if phase == "retire_maintenance":
            from .runtime.maintenance_outbox import read_work, retire_work

            # Screen snapshots under their original directory identities before
            # allowing either the old or new ID during resumable child rewrites.
            cleanup_report = None if is_fresh else report
            for directory in progress_directories(root, report=cleanup_report):
                _check_progress_snapshots(directory, directory.name, report=cleanup_report)
            report.require_passed()
            for identity, stale_path in list(_terminal_maintenance(cfg)):
                if stale_path is not None:
                    # Replay the outbox's retirement, then remove a surviving
                    # directory entry if its retirement index already committed.
                    retired = read_work(
                        cfg,
                        kind=identity["kind"],
                        target_id=identity["target_id"],
                        work_generation=identity["work_generation"],
                    )
                    if retired is None or retired["state"] not in {"completed", "superseded"}:
                        raise ValueError(f"Maintenance retirement changed during migration: {stale_path}")
                    stale_path.unlink(missing_ok=True)
                    fsync_directory(stale_path.parent)
                    continue
                retire_work(
                    cfg,
                    kind=identity["kind"],
                    target_id=identity["target_id"],
                    work_generation=identity["work_generation"],
                    proof={"source": "task-id-v140"},
                )
            milestone(journal, {"phase": "capture"})
            phase = "capture"
        if phase == "capture":
            source.mkdir(exist_ok=True)
            fsync_directory(work)
            for key in _SOURCE_DIRECTORIES:
                if not (source / key).exists():
                    _move(paths[key], source / key)
                if not (source / key).is_dir():
                    raise ValueError(f"Missing source directory {key}")
            milestone(journal, {"phase": "rebuild"})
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
            actual_tasks, _, _ = _inventory(
                cfg, convert_attempts=True, original_ids={new: old for old, new in mapping.items()}
            )
            if actual_tasks != expected_tasks:
                raise ValueError("Rebuilt Task inventory differs from staged Project truth")
            _verify_groups(root)
            report.check("rebuild_verification")
            # Some index builders create multiple new ancestors for one record.
            # Persist their directory entries before publishing the commit.
            for tree in (root / "indexes", root / "operations", root / "idempotency"):
                for directory, _, _ in os.walk(tree, topdown=False):
                    fsync_directory(Path(directory))
            milestone(journal, {"phase": "verified"})
            phase = "verified"
        if phase == "verified":
            # Milestone 2B can have finished replacing Task IDs and deleted its
            # source before the final schema commit. Live truth is complete.
            _rebuild_observation(cfg)
            if source.exists():
                shutil.rmtree(source)
                fsync_directory(work)
            milestone(journal, {"phase": "dashboard_verified"})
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
