import json
import subprocess
import sys

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp import task_id_migration as migration
from qqtools.plugins.qexp.layout import load_root_config
from qqtools.plugins.qexp.migration_inspection import MigrationInspection
from qqtools.plugins.qexp.runtime import submission_plan
from qqtools.plugins.qexp.runtime.dependencies import is_committed_submission_task
from qqtools.plugins.qexp.runtime.dependency_projection import projected_dependents
from qqtools.plugins.qexp.runtime.paths import ready_state_path, submission_path, task_path
from qqtools.plugins.qexp.runtime.records import COMPACT_TASK_ID_PATTERN
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.submission import submit_specs
from qqtools.plugins.qexp.runtime.tasks import load_task
from qqtools.plugins.qexp.task_live_progress import disabled_live_progress_selection, read_task_live_progress

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _bridge_schema(cfg):
    import hashlib

    from qqtools.plugins.qexp.runtime.group_namespace import authority_path
    from qqtools.plugins.qexp.task_id_migration import SUPPORTED_REQUIRED_CAPABILITIES

    root = cfg.shared_root
    pin = authority_path(root)
    identity = read_json(pin)["group_directory"]
    atomic_replace(
        root / "schema/group-authority.json",
        {
            "group_authority": {
                "version": 1,
                "source": "groups",
                "destination": "groups-v2",
                "phase": "completed",
                "project_id": identity["project_id"],
                "shared_root": str(root),
                "source_identity": identity,
            }
        },
    )
    from qqtools.plugins.qexp.runtime.group_discovery import locator

    layout = locator.read_group_service_layout_marker(root)
    atomic_replace(
        root / "schema/group-service.json",
        {
            "version": 1,
            "revision": 1,
            "protocol": "group-service-v1",
            "identity": layout["identity"],
            "state": "active",
            "writer_floor": "1.3.22",
            "activation_epoch": "1" * 32,
            "layout": {"revision": 1, "manifest_digest": layout["manifest_digest"]},
            "bootstrap": {
                "generation": "2" * 32,
                "phase": "complete",
                "stable_pass": 1,
                "post_fence": True,
                "completed_at": layout["created_at"],
                "cursors": {
                    key: {"directory_revision": None, "cookie": 0, "complete": True}
                    for key in (
                        "groups",
                        "submissions",
                        "submission_control",
                        "group_control",
                        "cleanup",
                        "discovery_debt",
                    )
                },
            },
            "diagnostic": None,
            "updated_at": layout["created_at"],
        },
    )
    atomic_replace(root / "schema/group-working-set-v1.json", {"version": 1, "root": str(root), "state": "active"})
    atomic_replace(root / "indexes/group-working-set/initialized-v1.json", {"version": 1})
    atomic_replace(root / "schema/attempt-log-enrollment.json", {"project_id": identity["project_id"]})
    pin.unlink()
    path = cfg.shared_root / "schema/version.json"
    schema = read_json(path)
    schema["schema"].update(
        version=6,
        minimum_reader_version=6,
        required_capabilities=sorted(SUPPORTED_REQUIRED_CAPABILITIES),
        writer_capabilities=["ready-v1", "ready-v2"],
    )
    atomic_replace(path, schema)
    base = dict(
        schema["schema"],
        writer_capabilities=["ready-v1"],
        required_capabilities=["cpu-lane-v1", "group-ready-members-v1", "task-dependencies-v1"],
    )
    digest = hashlib.sha256(json.dumps({"schema": base}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    from qqtools.plugins.qexp.runtime.paths import shared_paths

    atomic_replace(
        shared_paths(cfg.shared_root)["upgrade"] / "protocol-manifest.json",
        {
            "upgrade_protocol_manifest": {
                "version": 1,
                "capability": "upgrade-journal-v1",
                "source_protocol": "schema-6",
                "protocol": "metadata:upgrade-journal-v1",
                "target_protocol": "metadata:upgrade-journal-v1",
                "schema_digest": digest,
            }
        },
    )

    return schema


def _legacy(tmp_path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "host", runtime_root=tmp_path / "rt")
    with monkeypatch.context() as patch:
        patch.setattr(submission_plan, "new_task_id", lambda: "preview-0")
        first = submit_specs(cfg, [{"command": ["true"], "live_progress": True}], idempotency_key="old")[0]
    second = submit(cfg, ["true"], depends_on_task_ids=[first.task_id])
    schema = cfg.shared_root / "schema/version.json"
    doc = _bridge_schema(cfg)
    atomic_replace(schema, doc)
    return cfg, first, second


def _apply(cfg):
    return migration.migrate(
        cfg.project_root,
        dry_run=False,
        exclusive_storage=True,
        machines_drained=True,
        machine_runtime_root=cfg.project_root / "local-machine",
    )


@pytest.mark.parametrize("damage", ["missing_claims", "old_writer"])
def test_cutover_checks_layout_and_retained_writer_before_mutation(tmp_path, damage):
    cfg = init_shared_root(tmp_path / ".qexp", "host", runtime_root=tmp_path / "rt")
    root = cfg.shared_root
    _bridge_schema(cfg)

    if damage == "missing_claims":
        (root / "claims").rename(tmp_path / "saved-claims")
        expected = "claims"
    else:
        path = ready_state_path(root)
        original = read_json(path)
        stale = read_json(path)
        stale["ready_index"]["writer_capability"] = "ready-v1"
        atomic_replace(path, stale)
        expected = str(path)

    def contents():
        return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}

    before = contents()
    for dry_run in (True, False):
        with pytest.raises(RuntimeError) as failure:
            migration.migrate(
                root,
                dry_run=dry_run,
                exclusive_storage=True,
                machines_drained=True,
                machine_runtime_root=tmp_path / "local-machine",
            )
        assert expected in str(failure.value)
        assert contents() == before

    if damage == "missing_claims":
        (tmp_path / "saved-claims").rename(root / "claims")
    else:
        atomic_replace(path, original)
    assert _apply(cfg)["state"] == "completed"
    reopened = load_root_config(root, "host", cfg.runtime_root, require_initialized=True)
    assert load_task(reopened, submit(reopened, ["true"]).task_id).state["projection"] == "queued"


def test_missing_bridge_group_shard_blocks_before_fence(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.runtime.group_discovery.locator import group_service_root

    cfg, _, _ = _legacy(tmp_path, monkeypatch)
    (group_service_root(cfg.shared_root) / "membership/ab").rmdir()
    schema = cfg.shared_root / "schema/version.json"
    before = schema.read_bytes()
    with pytest.raises(RuntimeError, match="shard"):
        _apply(cfg)
    assert schema.read_bytes() == before
    assert not (cfg.shared_root / "upgrades/task-id-v140").exists()


def test_resume_after_ready_index_removed_before_rebuild(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.runtime.ready import state

    cfg, first, _ = _legacy(tmp_path, monkeypatch)
    with monkeypatch.context() as patch:

        def interrupt(*args):
            raise InterruptedError

        patch.setattr(state, "ensure_ready_layout", interrupt)
        with pytest.raises(InterruptedError):
            _apply(cfg)
    assert not ready_state_path(cfg.shared_root).exists()
    assert _apply(cfg)["state"] == "completed"
    renamed = read_json(cfg.shared_root / "upgrades/task-id-v140/rename_map.json")[first.task_id]
    assert load_task(cfg, renamed).task_id == renamed


def test_interrupted_cutover_preserves_edges_and_retires_replay_keys(tmp_path, monkeypatch):
    cfg, first, second = _legacy(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="expected schema 7"):
        load_root_config(cfg.shared_root, "host", require_initialized=True)
    with monkeypatch.context() as patch:

        def stop(*_args):
            raise InterruptedError

        patch.setattr(migration, "_restore_records", stop)
        with pytest.raises(InterruptedError):
            _apply(cfg)
    work = cfg.shared_root / "upgrades/task-id-v140"
    mapping = read_json(work / "rename_map.json")
    with pytest.raises(RuntimeError, match="expected schema 7"):
        submit(cfg, ["true"])
    assert _apply(cfg)["state"] == "completed"
    new_id = mapping[first.task_id]
    assert COMPACT_TASK_ID_PATTERN.fullmatch(new_id)
    migrated = load_task(cfg, new_id)
    assert migrated.name == first.task_id
    assert migrated.state["phase_changed_at"] == first.meta["updated_at"]
    assert is_committed_submission_task(cfg, migrated)
    assert read_task_live_progress(cfg, new_id)
    assert load_task(cfg, second.task_id).depends_on_task_ids == [new_id]
    assert projected_dependents(cfg, new_id) == [second.task_id]
    assert not task_path(cfg.shared_root, first.task_id).exists()
    assert _apply(cfg)["state"] == "current"
    assert submit(cfg, ["true"], idempotency_key="old").task_id != new_id
    with pytest.raises(ValueError, match="12-character"):
        submit(cfg, ["true"], task_id="preview-0")


@pytest.mark.parametrize("damage", ["digest", "missing_tasks"])
def test_resume_rebuild_keeps_invalid_live_progress_disabled(tmp_path, monkeypatch, damage):
    cfg, first, _ = _legacy(tmp_path, monkeypatch)
    path = submission_path(cfg.shared_root, first.submission_operation_id)
    operation = read_json(path)
    selection = operation["live_progress_selection"]
    if damage == "digest":
        selection["selection_digest"] = "0" * 64
    else:
        del selection["tasks"]
    atomic_replace(path, operation)
    with pytest.warns(RuntimeWarning, match="live progress is disabled"):
        assert not read_task_live_progress(cfg, first.task_id)

    def stop(*_args):
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(migration, "admission_baseline", stop)
        with pytest.raises(InterruptedError):
            _apply(cfg)
    with pytest.raises(RuntimeError, match="expected schema 7"):
        submit(cfg, ["true"])

    with pytest.warns(RuntimeWarning, match="Submission live-progress selection is disabled"):
        assert _apply(cfg)["state"] == "completed"
    new_id = read_json(cfg.shared_root / "upgrades/task-id-v140/rename_map.json")[first.task_id]
    assert read_json(path)["live_progress_selection"] == disabled_live_progress_selection([new_id])
    assert not read_task_live_progress(cfg, new_id)
    assert submit(cfg, ["true"]).task_id != new_id


@pytest.mark.parametrize("blocker", ["running", "claim", "reservation", "submission"])
def test_active_work_refuses_cutover_before_writing(tmp_path, monkeypatch, blocker):
    cfg, first, _ = _legacy(tmp_path, monkeypatch)
    path = task_path(cfg.shared_root, first.task_id)
    doc = read_json(path)
    if blocker == "running":
        doc["task"]["state"]["projection"] = "running"
        atomic_replace(path, doc)
    elif blocker == "claim":
        doc["task"]["claim_control"]["active_claim"] = {"authority_mode": "holder_bound"}
        atomic_replace(path, doc)
    elif blocker == "reservation":
        project_id = read_json(cfg.shared_root / "project/identity.json")["project"]["project_id"]
        atomic_replace(
            cfg.project_root / "local-machine/cpu-reservations/active/r.json",
            {"reservation": {"reservation_id": "r", "project_id": project_id}},
        )
    else:
        source = cfg.shared_root / "operations/submissions" / f"{first.submission_operation_id}.json"
        operation = read_json(source)
        operation["submission"]["state"] = "aborted"
        atomic_replace(source, operation)
    schema = cfg.shared_root / "schema/version.json"
    original = schema.read_bytes()
    with pytest.raises(ValueError, match="active work|reservation|uncommitted Submission"):
        _apply(cfg)
    assert schema.read_bytes() == original
    assert not (cfg.shared_root / "upgrades/task-id-v140").exists()


def test_resume_after_log_move_preserves_attempt_bytes_and_group_membership(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.commands.group import create_group
    from qqtools.plugins.qexp.commands.logs import read_log_bytes
    from qqtools.plugins.qexp.runtime.group_namespace import read_group
    from qqtools.plugins.qexp.runtime.paths import attempt_path, shared_log_path
    from qqtools.plugins.qexp.runtime.records import AttemptRecord
    from tests.helpers.qexp_discovery import discover_group

    cfg = init_shared_root(tmp_path / ".qexp", "host", runtime_root=tmp_path / "rt")
    create_group(cfg, "group")
    with monkeypatch.context() as patch:
        patch.setattr(submission_plan, "new_task_id", lambda: "legacy-group-task")
        task = submit(cfg, ["true"], group="group")
    attempt = AttemptRecord.claimed(
        task, "host", [], "reservation", 1, authority_mode="holder_bound", clock_evidence=None
    )
    attempt.phase = "succeeded"
    attempt.authority_mode = "legacy_migrated"
    path = shared_log_path(cfg.shared_root, task.task_id, attempt.attempt_id)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(b"original log\x00\xff")
    attempt.process.update({"log_references": [str(path)], "log_path": str(path)})
    atomic_replace(attempt_path(cfg.shared_root, task.task_id, 1), attempt.to_dict())
    schema = cfg.shared_root / "schema/version.json"
    doc = _bridge_schema(cfg)
    atomic_replace(schema, doc)
    with monkeypatch.context() as patch:

        def stop(*args):
            raise InterruptedError

        patch.setattr(migration, "rewrite_attempt", stop)
        with pytest.raises(InterruptedError):
            _apply(cfg)
    assert not path.exists()
    new = read_json(cfg.shared_root / "upgrades/task-id-v140/rename_map.json")[task.task_id]
    assert _apply(cfg)["state"] == "completed"
    converted_attempt = next((cfg.shared_root / "attempts").glob("*/*.json"))
    assert AttemptRecord.from_dict(read_json(converted_attempt)).authority_mode is None
    moved = shared_log_path(cfg.shared_root, new, attempt.attempt_id)
    assert read_log_bytes(cfg, new, confine_reference=True) == b"original log\x00\xff"
    attempt_doc = read_json(attempt_path(cfg.shared_root, new, 1))["attempt"]
    assert attempt_doc["task_id"] == new
    assert attempt_doc["process"]["log_references"] == [str(moved)]
    assert attempt_doc["process"]["log_path"] == str(moved)
    assert read_group(cfg.shared_root, "group")["group"]["next_membership_sequence"] == 2
    assert load_task(cfg, new).group_membership_sequence == 1
    discover_group(cfg, "group")


def test_completed_group_cancellation_and_cleanup_keep_membership_slots(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.commands.cleanup import clean
    from qqtools.plugins.qexp.commands.group import group_control
    from qqtools.plugins.qexp.runtime.group_discovery.coverage import GroupCoverage
    from qqtools.plugins.qexp.runtime.group_namespace import read_group
    from tests.helpers.qexp_discovery import discover_group, finish_group_cancel

    cfg = init_shared_root(tmp_path / ".qexp", "host", runtime_root=tmp_path / "rt")
    with monkeypatch.context() as patch:
        patch.setattr(submission_plan, "new_task_id", lambda: "old-slot")
        first = submit(cfg, ["true"], group="work")
    second = submit(cfg, ["true"], group="work")
    op = group_control(cfg, "work", "cancel")["cancellation_operation"]["operation_id"]
    discover_group(cfg, "work")
    finish_group_cancel(cfg, "work", op)
    assert clean(cfg, task_id=first.task_id)["outcome"] == "completed"
    schema = cfg.shared_root / "schema/version.json"
    doc = _bridge_schema(cfg)
    atomic_replace(schema, doc)
    assert _apply(cfg)["state"] == "completed"
    mapping = read_json(cfg.shared_root / "upgrades/task-id-v140/rename_map.json")
    assert GroupCoverage(cfg.shared_root, "work").read_member(1).task_id == mapping[first.task_id]
    assert GroupCoverage(cfg.shared_root, "work").read_member(2).task_id == second.task_id
    assert not (cfg.shared_root / "operations/cleanup/old-slot.json").exists()
    assert read_group(cfg.shared_root, "work")["group"]["cancellation_barriers"] == []


def test_dry_run_and_live_admission_fail_closed(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.agent.context import MachineRuntime
    from qqtools.plugins.qexp.agent.setup import initialize_machine, register_projects

    cfg, first, _ = _legacy(tmp_path, monkeypatch)
    schema_path = cfg.shared_root / "schema/version.json"
    schema_bytes = schema_path.read_bytes()
    original = task_path(cfg.shared_root, first.task_id).read_bytes()
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "host")
    preview = subprocess.run(
        [
            sys.executable,
            "-m",
            "qqtools.plugins.qexp.task_id_migration",
            "--project",
            str(cfg.project_root),
            "--machine-runtime-root",
            str(runtime.root),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(preview.stdout) == {"state": "ready", "renames": 1}
    with pytest.raises(RuntimeError, match="expected schema 7"):
        load_root_config(cfg.shared_root, "host")
    with pytest.raises(ValueError, match="exclusive"):
        migration.migrate(cfg.project_root, dry_run=False, machine_runtime_root=runtime.root)
    registered = register_projects(runtime, [cfg.project_root])["projects"][0]
    assert registered["status"] != "registered"
    assert "expected schema 7" in str(registered)
    assert schema_path.read_bytes() == schema_bytes
    assert task_path(cfg.shared_root, first.task_id).read_bytes() == original
    assert not (cfg.shared_root / "upgrades/task-id-v140").exists()


@pytest.mark.parametrize("damage", ["missing", "collision"])
def test_resume_refuses_a_map_that_disagrees_with_staged_truth(tmp_path, monkeypatch, damage):
    cfg, first, second = _legacy(tmp_path, monkeypatch)
    with monkeypatch.context() as patch:

        def stop(*args):
            raise InterruptedError

        patch.setattr(migration, "_rewrite_children", stop)
        with pytest.raises(InterruptedError):
            _apply(cfg)
    work = cfg.shared_root / "upgrades/task-id-v140"
    original = (work / "source/tasks" / f"{first.task_id}.json").read_bytes()
    atomic_replace(work / "rename_map.json", {} if damage == "missing" else {first.task_id: second.task_id})
    with pytest.raises(ValueError, match="rename map"):
        _apply(cfg)
    assert (work / "source/tasks" / f"{first.task_id}.json").read_bytes() == original
    with pytest.raises(RuntimeError, match="expected schema 7"):
        load_root_config(cfg.shared_root, "host")


def test_tombstones_reserve_compact_ids_and_retire_legacy_keys(tmp_path, monkeypatch):
    from qqtools.plugins.qexp import cancel
    from qqtools.plugins.qexp.commands.cleanup import clean
    from qqtools.plugins.qexp.runtime import compact_task_records

    cfg = init_shared_root(tmp_path / "target/.qexp", "host", runtime_root=tmp_path / "rt")
    sibling = init_shared_root(tmp_path / "sibling/.qexp", "host", runtime_root=tmp_path / "rt2")
    sibling_task = submit(sibling, ["true"])
    sibling_path = task_path(sibling.shared_root, sibling_task.task_id)
    before = sibling_path.read_bytes()
    with monkeypatch.context() as patch:
        ids = iter(["kept-task", "old-tombstone", "000000000001"])
        patch.setattr(submission_plan, "new_task_id", lambda: next(ids))
        live, *removed = [submit(cfg, ["true"]) for _ in range(3)]
    for task in removed:
        cancel(cfg, task.task_id)
        clean(cfg, task_id=task.task_id)
    schema_path = cfg.shared_root / "schema/version.json"
    schema = _bridge_schema(cfg)
    atomic_replace(schema_path, schema)
    ids = iter(["000000000001", "000000000002"])
    monkeypatch.setattr(compact_task_records, "new_task_id", lambda: next(ids))
    assert _apply(cfg)["renames"] == 1
    assert load_task(cfg, "000000000002").name == live.task_id
    tombstones = cfg.shared_root / "operations/cleanup"
    assert (tombstones / "000000000001.json").exists()
    assert not (tombstones / "old-tombstone.json").exists()
    assert sibling_path.read_bytes() == before
    assert not (sibling.shared_root / "upgrades/task-id-v140").exists()


@pytest.mark.parametrize(
    "extra", ["compact_task_id_v1", "task_observation_dashboard_v1", "task_observation_dashboard_migrating"]
)
def test_unreleased_schema_rejected_before_mutation(tmp_path, extra):
    cfg = init_shared_root(tmp_path / ".qexp", "host", runtime_root=tmp_path / "rt")
    root = cfg.shared_root
    schema = _bridge_schema(cfg)
    schema["schema"]["required_capabilities"].append(extra)
    atomic_replace(root / "schema/version.json", schema)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    for dry_run in (True, False):
        with pytest.raises(ValueError, match=extra):
            migration.migrate(root, dry_run=dry_run, exclusive_storage=True, machines_drained=True)
        assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_migration_requires_pending_group_activity_to_drain(tmp_path):
    from qqtools.plugins.qexp.runtime.group_activity import record_group_task_activity

    cfg = init_shared_root(tmp_path / ".qexp", "host", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["true"], group="work")
    with pytest.raises(InterruptedError), record_group_task_activity(cfg, task):
        raise InterruptedError
    schema_path = cfg.shared_root / "schema/version.json"
    schema = _bridge_schema(cfg)
    for dry_run in (True, False):
        with pytest.raises(ValueError, match="pending Group activity"):
            migration.migrate(
                cfg.project_root,
                dry_run=dry_run,
                exclusive_storage=True,
                machines_drained=True,
                machine_runtime_root=tmp_path / "rt",
            )
        assert read_json(schema_path) == schema


@pytest.mark.parametrize("has_successor", [False, True])
def test_retry_retires_orphan_for_cutover(tmp_path, monkeypatch, has_successor):
    from qqtools.plugins.qexp.commands.task import cancel, retry
    from qqtools.plugins.qexp.runtime.paths import attempt_path, shared_log_path
    from qqtools.plugins.qexp.runtime.resources.reservations import release
    from tests.fixtures.qexp_legacy_ownership import persist_legacy_orphan
    from tests.helpers.qexp.scheduling import authorize_launch, claim_task

    cfg = init_shared_root(tmp_path / ".qexp", "host", runtime_root=tmp_path / "local-machine")
    with monkeypatch.context() as patch:
        patch.setattr(submission_plan, "new_task_id", lambda: "old-orphan")
        task = submit(cfg, ["true"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    persist_legacy_orphan(cfg, task.task_id)
    release(cfg.runtime_root, attempt.reservation_id)
    log = shared_log_path(cfg.shared_root, task.task_id, attempt.attempt_id)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_bytes(b"old output")

    path = cfg.shared_root / "schema/version.json"
    original = read_json(path)
    legacy = _bridge_schema(cfg)
    atomic_replace(path, legacy)
    with pytest.raises(ValueError, match="Unresolved Attempt"):
        _apply(cfg)
    assert read_json(path) == legacy
    atomic_replace(path, original)
    queued = retry(cfg, task.task_id)
    assert queued.claim_control["fencing_epoch"] > attempt.current_fencing_token
    if has_successor:
        successor = claim_task(cfg, task.task_id, [0])
        assert successor is not None and successor.attempt_number > attempt.attempt_number
        cancel(cfg, task.task_id, reservation_runtime_root=cfg.runtime_root)
    atomic_replace(path, legacy)

    assert (
        migration.migrate(cfg.project_root, dry_run=True, machine_runtime_root=tmp_path / "local-machine")["state"]
        == "ready"
    )
    assert _apply(cfg)["state"] == "completed"
    new = read_json(cfg.shared_root / "upgrades/task-id-v140/rename_map.json")[task.task_id]
    historical = read_json(attempt_path(cfg.shared_root, new, attempt.attempt_number))["attempt"]
    assert (historical["task_id"], historical["attempt_id"], historical["phase"]) == (
        new,
        attempt.attempt_id,
        "orphaned",
    )
    assert load_task(cfg, new).state["projection"] == ("cancelled" if has_successor else "queued")
    assert shared_log_path(cfg.shared_root, new, attempt.attempt_id).read_bytes() == b"old output"


@pytest.mark.parametrize(
    ("channel", "content"),
    [("progress", "{"), ("progress-v2", "{}"), ("progress-v3", '{"task_id":"other"}'), ("progress-v3", " " * 16385)],
)
def test_invalid_advisory_progress_is_preserved_until_apply(tmp_path, monkeypatch, channel, content):
    cfg, first, _ = _legacy(tmp_path, monkeypatch)
    root = cfg.shared_root
    path = root / channel / first.task_id / "malformed.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    valid = path.with_name("attempt.json")
    version = {"progress": 1, "progress-v2": 2, "progress-v3": 3}[channel]
    payload = {"stage": "train", "current": 1, "total": 2, "unit": "step", "message": None}
    details = {"metrics": {}, "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []}}
    if version == 2:
        payload.update(details)
    elif version == 3:
        payload = {"activity": payload, "overall": None, **details}
    snapshot = {
        "protocol_version": version,
        "task_id": first.task_id,
        "attempt_id": valid.stem,
        "attempt_number": 1,
        "machine_name": "host",
        "launch_id": "launch",
        "wrapper_pid": 123,
        "wrapper_start_time_ticks": 1,
        "registration_generation": "generation",
        "fencing_token": 1,
        "source_update_id": "update",
        "sequence": 1,
        "reported_at": "2026-12-08T00:00:00Z",
        "advanced_at": "2026-12-08T00:00:00Z",
        "progress": payload,
    }
    atomic_replace(valid, snapshot)
    schema = (root / "schema/version.json").read_bytes()
    report = MigrationInspection()
    ready = migration.migrate(
        cfg.project_root, dry_run=True, machine_runtime_root=tmp_path / "local-machine", report=report
    )
    assert ready["state"] == "ready"
    assert report.checks["progress"]["details"]["warnings"]["examples"][0]["path"] == str(path)
    assert path.read_text() == content
    assert (root / "schema/version.json").read_bytes() == schema
    assert not (root / "upgrades/task-id-v140").exists()

    assert _apply(cfg)["state"] == "completed"
    new = read_json(root / "upgrades/task-id-v140/rename_map.json")[first.task_id]
    assert not path.exists()
    assert not (root / channel / new / path.name).exists()
    assert read_json(root / channel / new / valid.name) == dict(snapshot, task_id=new)


def test_stale_group_ready_journal_and_active_claim_are_reported_together(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.layout import project_id
    from qqtools.plugins.qexp.scheduling.offline_authority import cancel_task
    from tests.helpers.qexp.scheduling import claim_task

    cfg, task, _ = _legacy(tmp_path, monkeypatch)
    root = cfg.shared_root
    schema_path = root / "schema/version.json"
    schema = read_json(schema_path)
    # Claim before switching to the bridge format, as an active outgoing agent would.
    current = init_shared_root(tmp_path / "current" / ".qexp", "host", runtime_root=tmp_path / "unused")
    format7 = read_json(current.shared_root / "schema/version.json")
    atomic_replace(schema_path, format7)
    attempt = claim_task(cfg, task.task_id, [0], reservation_runtime_root=cfg.runtime_root, project_id=project_id(root))
    assert attempt is not None
    atomic_replace(schema_path, schema)
    journal = root / "schema/group-ready-members-upgrade.json"
    atomic_replace(journal, {"group_ready_members_upgrade": {"phase": "building"}})
    report = MigrationInspection()

    with pytest.raises(ValueError, match="Disable and drain"):
        migration.migrate(cfg.project_root, dry_run=True, machine_runtime_root=cfg.runtime_root, report=report)
    assert report.checks["tasks"]["status"] == "blocked"
    local = report.checks["local_drain"]["details"]["observation"]
    assert local["examples"]["active"][0]["reservation_id"] == attempt.reservation_id
    assert report.checks["group_ready_members_upgrade"]["status"] == "warning"
    assert read_json(journal)["group_ready_members_upgrade"]["phase"] == "building"
    assert read_json(schema_path) == schema

    atomic_replace(schema_path, format7)
    cancel_task(cfg, task.task_id, reservation_runtime_root=cfg.runtime_root)
    atomic_replace(schema_path, schema)
    assert _apply(cfg)["state"] == "completed"
    assert not journal.exists()


@pytest.mark.parametrize("matches_archive", [True, False])
def test_migration_requires_exact_terminal_archive_to_discard_active_index(tmp_path, monkeypatch, matches_archive):
    cfg, _, _ = _legacy(tmp_path, monkeypatch)
    archived = cfg.shared_root / "operations/group-control/old-op.json"
    active = archived.parent / "active" / archived.name
    record = {"group_control": {"operation_id": "old-op", "operation_type": "cancel", "state": "completed"}}
    atomic_replace(archived, record)
    if not matches_archive:
        record["group_control"]["state"] = "blocked"
    atomic_replace(active, record)
    report = MigrationInspection()
    options = {"dry_run": True, "machine_runtime_root": cfg.runtime_root, "report": report}
    if not matches_archive:
        with pytest.raises(ValueError, match="active group_control operations"):
            migration.migrate(cfg.project_root, **options)
        assert report.checks["operations"]["status"] == "blocked"
        return
    assert migration.migrate(cfg.project_root, **options)["state"] == "ready"
    assert report.checks["operations"]["status"] == "warning"
    assert active.exists()
    assert _apply(cfg)["state"] == "completed"
    assert not active.exists()


@pytest.mark.parametrize("placement", ["exact", "wrong_identity", "wrong_position"])
def test_retired_maintenance_receipt_clears_stale_descriptor_with_missing_operation(tmp_path, monkeypatch, placement):
    from qqtools.plugins.qexp.runtime.maintenance_outbox import _active_root, _identity_key, prepare_work, retire_work

    cfg, _, _ = _legacy(tmp_path, monkeypatch)
    key = {"kind": "submission", "target_id": "historical", "work_generation": "g1"}
    descriptor = prepare_work(cfg, **key)
    path = _active_root(cfg) / f"{descriptor['queue_position']:020d}-{_identity_key(descriptor['identity'])}.json"
    retire_work(cfg, **key, proof={"operation_state": "completed", "operation_id": key["target_id"]})
    if placement == "wrong_identity":
        other = prepare_work(cfg, **dict(key, target_id="other"))
        path = _active_root(cfg) / f"{other['queue_position']:020d}-{_identity_key(other['identity'])}.json"
    elif placement == "wrong_position":
        descriptor["queue_position"] += 1
        path = path.with_name(f"{descriptor['queue_position']:020d}-{_identity_key(descriptor['identity'])}.json")
    atomic_replace(path, descriptor)

    if placement != "exact":
        reason = "does not match its path" if placement == "wrong_identity" else "does not match the queue position"
        with pytest.raises(ValueError, match=reason):
            migration.migrate(cfg.project_root, dry_run=True, machine_runtime_root=cfg.runtime_root)
        with pytest.raises(ValueError, match=reason):
            _apply(cfg)
        assert read_json(path) == descriptor
        return

    report = MigrationInspection()
    ready = migration.migrate(cfg.project_root, dry_run=True, machine_runtime_root=cfg.runtime_root, report=report)
    assert ready["state"] == "ready"
    assert path.exists()
    assert report.checks["maintenance"]["status"] == "warning"
    assert _apply(cfg)["state"] == "completed"
    assert not path.exists()


def _registered_bridge(tmp_path):
    from qqtools.plugins.qexp.layout import project_id
    from qqtools.plugins.qexp.runtime.records import utc_now

    cfg = init_shared_root(tmp_path / ".qexp", "host", runtime_root=tmp_path / "rt")
    schema = _bridge_schema(cfg)
    schema["schema"]["required_capabilities"].remove("idle-job-activation-writers-v1")
    atomic_replace(cfg.shared_root / "schema/version.json", schema)
    for name, state in (("host", "eligible"), ("peer", "retired")):
        directory = cfg.shared_root / "machines" / name
        metadata = read_json(cfg.shared_root / "machines/host/machine.json")
        metadata["machine"]["machine_name"] = name
        atomic_replace(directory / "machine.json", metadata)
        record = {
            "generation": name,
            "project_id": project_id(cfg.shared_root),
            "shared_root": str(cfg.shared_root),
            "machine_name": name,
            "runtime_instance_id": name,
            "runtime_root": str(tmp_path / name),
            "state": state,
            "eligibility_expires_at": utc_now(),
            "version": 3,
            "protocol_version": 3,
            "registration_protocol": "qexp-registration-replacement-v1+standard-logs",
        }
        if state == "eligible":
            record["recovery_protocol"] = "qexp-local-responsibility-v1"
        else:
            record.update(
                retired_at=utc_now(), retired_by_machine="host", retired_reason="offline", retired_generation=name
            )
        atomic_replace(directory / "registration.json", {"registration": record})
    return cfg


@pytest.mark.parametrize("interrupt_at", ["peer", "schema", "cleanup"])
def test_registration_cutover_resumes_from_durable_checkpoint(tmp_path, monkeypatch, interrupt_at):
    cfg = _registered_bridge(tmp_path)
    root = cfg.shared_root
    journal = root / "upgrades/task-id-v140/journal.json"
    schema = root / "schema/version.json"
    peer = root / "machines/peer/registration.json"
    original = read_json(peer)["registration"]
    replace = migration.atomic_replace

    def interrupt(path, doc):
        if interrupt_at == "peer" and path == peer:
            raise InterruptedError
        replace(path, doc)
        if (interrupt_at == "schema" and path == schema and doc["schema"]["version"] == 7) or (
            interrupt_at == "cleanup" and path == journal and doc["phase"] == "cleanup_legacy_artifacts"
        ):
            raise InterruptedError

    with monkeypatch.context() as fault:
        fault.setattr(migration, "atomic_replace", interrupt)
        with pytest.raises(InterruptedError):
            _apply(cfg)
    assert read_json(journal)["phase"] == (
        "cleanup_legacy_artifacts" if interrupt_at == "cleanup" else "verified_for_cutover"
    )
    if interrupt_at != "peer":

        def unexpected(*args):
            pytest.fail("committed Project advanced the idle checkpoint again")

        monkeypatch.setattr(migration, "project_activation_transaction", unexpected)
        peer_inode = peer.stat().st_ino
    assert _apply(cfg)["state"] == "completed"
    if interrupt_at != "peer":
        assert peer.stat().st_ino == peer_inode
    after = read_json(peer)["registration"]
    assert after["recovery_prepared"] is False
    assert all(after[key] == original[key] for key in original if key.startswith("retired_"))
    assert after["version"] == 1
    with monkeypatch.context() as fault:
        fault.setattr(migration, "atomic_replace", lambda *_: pytest.fail("current Project was rewritten"))
        assert _apply(cfg) == {"state": "current"}


def test_unprepared_eligible_peer_blocks_before_first_write(tmp_path):
    cfg = _registered_bridge(tmp_path)
    path = cfg.shared_root / "machines/host/registration.json"
    document = read_json(path)
    del document["registration"]["recovery_protocol"]
    atomic_replace(path, document)

    def contents():
        return {p: p.read_bytes() for p in cfg.shared_root.rglob("*") if p.is_file()}

    before = contents()
    with pytest.raises(ValueError, match="registration_not_prepared:host"):
        _apply(cfg)
    assert contents() == before


@pytest.mark.parametrize("machine", ["host", "peer"])
def test_registration_drift_stops_cutover_before_any_more_writes(tmp_path, monkeypatch, machine):
    cfg = _registered_bridge(tmp_path)
    root = cfg.shared_root
    write = migration.atomic_replace

    def interrupt(path, value):
        if path == root / "machines/peer/registration.json":
            raise InterruptedError
        write(path, value)

    with monkeypatch.context() as fault:
        fault.setattr(migration, "atomic_replace", interrupt)
        with pytest.raises(InterruptedError):
            _apply(cfg)
    path = root / "machines" / machine / "registration.json"
    value = read_json(path)
    value["registration"]["runtime_instance_id"] = "changed"
    atomic_replace(path, value)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="changed since verified"):
        _apply(cfg)
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_empty_bridge_without_first_group_service_enrollment(tmp_path):
    from shutil import rmtree

    from qqtools.plugins.qexp.layout import validate_root_contract
    from qqtools.plugins.qexp.runtime.group_discovery import activation, locator

    cfg = _registered_bridge(tmp_path)
    root = cfg.shared_root
    path = root / "schema/version.json"
    doc = read_json(path)
    doc["schema"]["required_capabilities"].remove("group-service-v1")
    atomic_replace(path, doc)
    (root / "schema/group-service.json").unlink()
    (locator.group_service_root(root) / "membership/ab").rmdir()
    with pytest.raises(RuntimeError, match="shard"):
        migration.migrate(root, dry_run=True, machine_runtime_root=tmp_path / "admin")
    shard = locator.group_service_root(root) / "membership/ab"
    shard.mkdir()
    marker = locator.group_service_root(root) / "layout.json"
    marker.unlink()
    marker.symlink_to("missing.json")
    with pytest.raises(OSError, match="Too many levels of symbolic links"):
        migration.migrate(root, dry_run=True, machine_runtime_root=tmp_path / "admin")
    rmtree(locator.group_service_root(root))
    assert migration.migrate(root, dry_run=True, machine_runtime_root=tmp_path / "admin")["state"] == "ready"
    assert not (root / "schema/group-service.json").exists()
    assert _apply(cfg)["state"] == "completed"
    validate_root_contract(cfg)
    assert activation.is_group_service_active(root)


def _registration_reservation(fields):
    """Shape a shared-format reservation, as a qexp 1.4.0 machine left it during a rename."""
    return {"registration_reservation": {"version": 1, **fields}}


def test_registration_reservation_for_another_name_blocks_cutover(tmp_path):
    cfg = _registered_bridge(tmp_path)
    root = cfg.shared_root
    reservation = root / "project/registration-reservations/requested-peer.json"
    host = read_json(root / "machines/host/registration.json")["registration"]
    atomic_replace(
        reservation,
        _registration_reservation(
            {
                "transaction_id": "pending-replacement",
                "project_id": host["project_id"],
                "shared_root": str(root),
                "runtime_id": host["runtime_instance_id"],
                "runtime_root": host["runtime_root"],
                "old_machine_name": "host",
                "old_generation": host["generation"],
                "requested_machine_name": "requested-peer",
                "target_generation": "new-generation",
            }
        ),
    )
    before = (root / "schema/version.json").read_bytes()
    for dry_run in (True, False):
        with pytest.raises(ValueError, match="registration replacement for 'requested-peer'"):
            migration.migrate(
                root,
                dry_run=dry_run,
                exclusive_storage=True,
                machines_drained=True,
                machine_runtime_root=tmp_path / "local-machine",
            )
        assert (root / "schema/version.json").read_bytes() == before
        assert not (root / "upgrades/task-id-v140/journal.json").exists()
        assert reservation.is_file()
    reservation.unlink()
    assert _apply(cfg)["state"] == "completed"


def test_resume_released_group_verification_failure(tmp_path, monkeypatch, capsys):
    from qqtools.plugins.qexp.cli.entrypoint import main
    from qqtools.plugins.qexp.commands.group import create_group
    from qqtools.plugins.qexp.runtime.group_discovery.coverage import GroupCoverage
    from qqtools.plugins.qexp.runtime.group_discovery.discovery import GroupDiscoveryService
    from qqtools.plugins.qexp.runtime.paths import attempt_path, shared_log_path
    from qqtools.plugins.qexp.scheduling.offline_authority import fail_attempt
    from tests.helpers.qexp.scheduling import claim_task

    cfg = init_shared_root(tmp_path / ".qexp", "host", runtime_root=tmp_path / "rt")
    root = cfg.shared_root
    create_group(cfg, "batch")
    ids = ["legacy-group-member", *[f"{i:012d}" for i in range(1, 130)]]
    with monkeypatch.context() as patch:
        patch.setattr(submission_plan, "new_task_id", iter(ids).__next__)
        tasks = submit_specs(cfg, [{"command": ["true"]} for _ in ids], kind="bulk", group_name="batch")
    first = tasks[0].task_id
    attempt = claim_task(cfg, first, [0])
    assert attempt is not None
    log = shared_log_path(root, first, attempt.attempt_id)
    log.parent.mkdir(exist_ok=True)
    log.write_bytes(b"original output\n")
    assert fail_attempt(cfg, first, attempt.attempt_id, attempt.current_fencing_token, "test")
    _bridge_schema(cfg)
    argv = [
        "--machine-runtime-root",
        str(tmp_path / "machine"),
        "admin",
        "migrate",
        str(root),
        "--exclusive-storage",
        "--machines-drained",
        "--json",
    ]

    def released_coverage_step(service):
        status = service._coverage.advance(max_members=64)
        if status.is_complete:
            return service._remember_status("complete", None, status)
        return service._remember_status("error", "membership_coverage_incomplete_without_source_debt", status)

    with monkeypatch.context() as patch:
        patch.setattr(GroupDiscoveryService, "_advance_locator_coverage", released_coverage_step)
        assert main(argv) == 1
        blocker = json.loads(capsys.readouterr().out)["blocker"]
        assert "verification failed for batch" in blocker and "'prefix': 64" in blocker and "'tail': 130" in blocker
    work = root / "upgrades/task-id-v140"
    assert (
        migration.TASK_ID_MIGRATION_FENCE in read_json(root / "schema/version.json")["schema"]["required_capabilities"]
    )
    assert read_json(work / "journal.json")["phase"] == "rebuild"
    assert (work / "source/tasks" / f"{first}.json").is_file()
    (state_path,) = (root / "indexes/group-discovery").glob("*/state.json")
    assert read_json(state_path)["prefix"] == 64
    map_path = work / "rename_map.json"
    map_bytes = map_path.read_bytes()
    renamed = read_json(map_path)[first]
    assert attempt_path(root, renamed, attempt.attempt_number).is_file()
    moved_log = shared_log_path(root, renamed, attempt.attempt_id)
    assert moved_log.read_bytes() == b"original output\n"
    assert main(argv) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "completed"
    assert read_json(root / "schema/version.json")["schema"]["version"] == 7
    coverage = GroupCoverage(root, "batch")
    assert [coverage.read_member(i).task_id for i in range(1, 131)] == [renamed, *ids[1:]]
    assert map_path.read_bytes() == map_bytes and moved_log.read_bytes() == b"original output\n"
    assert main(argv) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "current"


def _superseded_history(tmp_path, monkeypatch, *, count=1):
    from qqtools.plugins.qexp.commands.task import retry
    from qqtools.plugins.qexp.lifecycle import TerminalTransition, commit_terminal_transition_locked
    from qqtools.plugins.qexp.runtime.authority_lock import authority_locks
    from qqtools.plugins.qexp.runtime.paths import shared_log_path
    from qqtools.plugins.qexp.runtime.resources.reservations import release
    from tests.helpers.qexp.scheduling import authorize_launch, claim_task

    cfg = init_shared_root(tmp_path / ".qexp", "host", runtime_root=tmp_path / "local-machine")
    with monkeypatch.context() as patch:
        patch.setattr(submission_plan, "new_task_id", lambda: "old-training")
        task = submit(cfg, ["true"])
    history = []
    for i in range(count):
        attempt = claim_task(cfg, task.task_id, [i])
        assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
        log = shared_log_path(cfg.shared_root, task.task_id, attempt.attempt_id)
        log.parent.mkdir(exist_ok=True)
        log.write_bytes(b"historical output\n")
        retry(cfg, task.task_id, supersede_attempt=attempt.attempt_id)
        history.append(attempt)

    successor = claim_task(cfg, task.task_id, [count])
    log = shared_log_path(cfg.shared_root, task.task_id, successor.attempt_id)
    log.write_bytes(b"success\n")
    transition = TerminalTransition(
        task.task_id,
        successor.attempt_id,
        successor.attempt_number,
        successor.current_fencing_token,
        "succeeded",
        "process_exited",
        0,
        frozenset({"running"}),
        frozenset({"claimed"}),
        "active",
    )
    with authority_locks(cfg, task):
        assert commit_terminal_transition_locked(cfg, load_task(cfg, task.task_id), transition).outcome == "committed"
    release(cfg.runtime_root, successor.reservation_id)
    return cfg, history, successor


@pytest.mark.parametrize("historical_phase", ["starting", "failed"])
def test_replay_renamed_supersession_from_task_and_older_attempt(tmp_path, monkeypatch, capsys, historical_phase):
    from qqtools.plugins.qexp.agent.context import MachineRuntime
    from qqtools.plugins.qexp.cli.entrypoint import main
    from qqtools.plugins.qexp.runtime.paths import attempt_path, shared_log_path, shared_paths
    from qqtools.plugins.qexp.runtime.resources.reservations import release

    cfg, history, successor = _superseded_history(tmp_path, monkeypatch, count=2)
    root = cfg.shared_root
    old = successor.task_id
    historical_evidence = {}
    for attempt in history:
        release(cfg.runtime_root, attempt.reservation_id)
        path = attempt_path(root, old, attempt.attempt_number)
        record = read_json(path)
        historical_evidence[attempt.attempt_id] = record["attempt"]["authorization"]
        # A historical exit can settle independently of the successor.
        record["attempt"].update(phase=historical_phase)
        atomic_replace(path, record)
    _bridge_schema(cfg)
    events = shared_paths(root)["events"]
    audit = {
        p: p.read_bytes()
        for p in events.glob("*/*.json")
        if read_json(p).get("event_type") == "attempt_superseded_by_retry"
    }
    assert len(audit) == len(history)
    original = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert migration.migrate(root, dry_run=True, machine_runtime_root=cfg.runtime_root)["state"] == "ready"
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == original
    assert _apply(cfg)["state"] == "completed"
    new = read_json(root / "upgrades/task-id-v140/rename_map.json")[old]
    task = load_task(cfg, new)
    assert task.state["projection"] == "succeeded" and task.attempt_control["current_attempt_id"] is None
    current = attempt_path(root, new, successor.attempt_number)
    assert read_json(current)["attempt"]["phase"] == "succeeded"
    before = current.read_bytes()
    machine_root = tmp_path / "replay-machine"
    MachineRuntime(machine_root).ensure_binding(root, cfg.machine_name)
    monkeypatch.setattr("qqtools.plugins.qexp.cli.porcelain_handlers.ensure_local_agent_active", lambda *a, **kw: True)
    for attempt in reversed(history):
        path = attempt_path(root, new, attempt.attempt_number)
        assert read_json(path)["attempt"]["phase"] == historical_phase
        assert read_json(path)["attempt"]["authorization"] == historical_evidence[attempt.attempt_id]
        assert shared_log_path(root, new, attempt.attempt_id).read_bytes() == b"historical output\n"
        if historical_phase == "starting":
            from qqtools.plugins.qexp.agent.project_io.supervision.terminal_convergence import (
                observe_project_io_terminal_state,
            )

            observation = observe_project_io_terminal_state(
                cfg,
                machine_name=attempt.machine_name,
                task_id=new,
                attempt_id=attempt.attempt_id,
                attempt_number=attempt.attempt_number,
                fencing_token=attempt.current_fencing_token,
                reservation_id=attempt.reservation_id,
                process_identity={},
                mode="active",
            )
            assert observation["outcome"] == "historical_current"
        argv = [
            "--project",
            str(root),
            "--runtime-root",
            str(cfg.runtime_root),
            "--machine-runtime-root",
            str(machine_root),
            "retry",
            new,
            "--supersede-attempt",
            attempt.attempt_id,
            "--format=json",
        ]
        assert main(argv) == 0
        assert json.loads(capsys.readouterr().out)["superseded_attempt_id"] == attempt.attempt_id
        assert load_task(cfg, new).to_dict() == task.to_dict()
        assert current.read_bytes() == before
    assert {
        p: p.read_bytes()
        for p in events.glob("*/*.json")
        if read_json(p).get("event_type") == "attempt_superseded_by_retry"
    } == audit

    from qqtools.plugins.qexp.commands.task import retry

    atomic_replace(root / "upgrades/task-id-v140/rename_map.json", {old: "another-task"})
    with pytest.raises(ValueError, match="belongs to another Task"):
        retry(cfg, new, supersede_attempt=history[0].attempt_id)
    assert load_task(cfg, new).to_dict() == task.to_dict()


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        ("reservation", "local reservation"),
        ("missing_annotation", "missing supersession"),
        ("missing_receipt", "missing supersession"),
        ("annotation", "conflicting ownership annotation"),
        ("receipt", "conflicting supersession receipt"),
        ("operation", "supersession operation ID"),
        ("audit", "audit event conflicts"),
        ("epoch", "conflicting Task ownership"),
        ("active_claim", "active work"),
        ("stale_pointer", "conflicting successor"),
        ("missing_successor", "2.json"),
        ("successor_id", "conflicting successor"),
        ("successor_task", "conflicting successor"),
        ("successor_number", "conflicting successor"),
    ],
)
def test_supersession_proof_and_drain_before_fence(tmp_path, monkeypatch, damage, reason):
    from qqtools.plugins.qexp.agent.project_io.supervision.terminal_convergence import observe_project_io_terminal_state
    from qqtools.plugins.qexp.runtime.paths import attempt_path
    from qqtools.plugins.qexp.runtime.resources.reservations import release

    cfg, (old,), successor = _superseded_history(tmp_path, monkeypatch)
    root = cfg.shared_root
    task_file = task_path(root, old.task_id)
    historical_file = attempt_path(root, old.task_id, old.attempt_number)
    successor_file = attempt_path(root, old.task_id, successor.attempt_number)
    task_record = read_json(task_file)
    old_record = read_json(historical_file)
    new_record = read_json(successor_file)
    task = task_record["task"]
    auth = old_record["attempt"]["authorization"]

    def observed():
        return observe_project_io_terminal_state(
            cfg,
            machine_name=old.machine_name,
            task_id=old.task_id,
            attempt_id=old.attempt_id,
            attempt_number=old.attempt_number,
            fencing_token=old.current_fencing_token,
            reservation_id=old.reservation_id,
            process_identity={},
            mode="active",
        )["outcome"]

    assert observed() == "historical_current"
    if damage != "reservation":
        release(cfg.runtime_root, old.reservation_id)
    if damage.startswith("missing_") and damage != "missing_successor":
        del auth["ownership_superseded" if damage == "missing_annotation" else "supersession_receipt"]
    elif damage == "annotation":
        auth["ownership_superseded"]["reservation_id"] = "other"
    elif damage == "receipt":
        auth["supersession_receipt"]["old_machine"] = "other"
    elif damage == "audit":
        from qqtools.plugins.qexp.runtime.paths import shared_paths

        receipt = auth["supersession_receipt"]
        event_path = shared_paths(root)["events"] / receipt["timestamp"][:10] / f"{receipt['operation_id']}.json"
        event = read_json(event_path)
        event["task_id"] = "different-task"
        atomic_replace(event_path, event)
    elif damage == "operation":
        task["attempt_control"]["last_supersession"]["operation_id"] = "wrong"
    elif damage == "epoch":
        task["claim_control"]["fencing_epoch"] = old.current_fencing_token
    elif damage == "active_claim":
        from qqtools.plugins.qexp.runtime.paths import shared_paths

        archive = shared_paths(root)["claim_archive"] / old.task_id / f"{old.current_fencing_token}.json"
        task["claim_control"]["active_claim"] = read_json(archive)["claim_archive"]["claim"]
    elif damage == "stale_pointer":
        task["attempt_control"]["current_attempt_id"] = old.attempt_id
    elif damage == "successor_id":
        new_record["attempt"]["attempt_id"] = old.attempt_id
    elif damage == "successor_task":
        new_record["attempt"]["task_id"] = "other"
    elif damage == "successor_number":
        new_record["attempt"]["attempt_number"] = 1
    atomic_replace(task_file, task_record)
    atomic_replace(historical_file, old_record)
    # Write damaged bridge bytes directly to bypass current writer validation.
    if damage == "missing_successor":
        successor_file.unlink()
    else:
        successor_file.write_text(json.dumps(new_record))
    if damage in {"receipt", "operation", "annotation"}:
        assert observed() != "historical_current"
    if damage == "missing_annotation":
        assert observed() == "historical_current"
    _bridge_schema(cfg)
    schema = (root / "schema/version.json").read_bytes()
    for dry_run in (True, False):
        with pytest.raises(ValueError, match=reason) as failure:
            migration.migrate(
                root,
                dry_run=dry_run,
                exclusive_storage=True,
                machines_drained=True,
                machine_runtime_root=cfg.runtime_root,
            )
        if damage != "reservation":
            assert str(root) in str(failure.value)
        assert (root / "schema/version.json").read_bytes() == schema
        assert not (root / "upgrades/task-id-v140").exists()


def test_migration_rebuild_audits_dependencies_before_schema_publication_while_ordinary_reads_reject_schema_6(
    tmp_path, monkeypatch
):
    from qqtools.plugins.qexp.runtime.dependencies import dependency_gate
    from qqtools.plugins.qexp.runtime.project_format import UnsupportedFormatError
    from qqtools.plugins.qexp.runtime.ready import rebuild as ready_rebuild

    cfg, first, second = _legacy(tmp_path, monkeypatch)
    schema_file = cfg.shared_root / "schema/version.json"
    assert read_json(schema_file)["schema"]["version"] == 6
    with pytest.raises(UnsupportedFormatError, match="expected schema 7"):
        load_task(cfg, first.task_id)
    with pytest.raises(UnsupportedFormatError, match="expected schema 7"):
        dependency_gate(cfg, second)

    original_issue = ready_rebuild.ready_task_projection_issue
    audited_tasks = []

    def spy_issue(target_cfg, task_id, *, scan_dependencies=None):
        assert read_json(schema_file)["schema"]["version"] == 6
        assert scan_dependencies is not None
        with pytest.raises(UnsupportedFormatError, match="expected schema 7"):
            load_task(target_cfg, task_id)
        if task_id == second.task_id:
            with pytest.raises(UnsupportedFormatError, match="expected schema 7"):
                original_issue(target_cfg, task_id)
        issue = original_issue(target_cfg, task_id, scan_dependencies=scan_dependencies)
        assert issue is None
        audited_tasks.append(task_id)
        return issue

    with monkeypatch.context() as patch:
        patch.setattr(ready_rebuild, "ready_task_projection_issue", spy_issue)
        assert _apply(cfg)["state"] == "completed"

    new_first_id = read_json(cfg.shared_root / "upgrades/task-id-v140/rename_map.json")[first.task_id]
    assert second.task_id in audited_tasks
    assert new_first_id in audited_tasks
    assert read_json(schema_file)["schema"]["version"] == 7
    migrated_second = load_task(cfg, second.task_id)
    assert migrated_second.depends_on_task_ids == [new_first_id]
    assert dependency_gate(cfg, migrated_second).state == "waiting"


def test_migration_prerequisite_loader_preserves_cursor_identity_and_shape_validation(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.runtime.dependencies import DependencyObservation, load_migration_gate_task
    from qqtools.plugins.qexp.runtime.project_format import UnsupportedFormatError
    from qqtools.plugins.qexp.runtime.ready.rebuild import ready_task_projection_issue
    from qqtools.plugins.qexp.runtime.records import TaskRecord

    cfg, first, second = _legacy(tmp_path, monkeypatch)
    with pytest.raises(UnsupportedFormatError, match="expected schema 7"):
        load_task(cfg, first.task_id)

    loaded = load_migration_gate_task(cfg, first.task_id)
    assert loaded is not None
    assert loaded.task_id == first.task_id
    assert DependencyObservation(cfg, prerequisite_loader=load_migration_gate_task).gate(second).state == "waiting"

    first_path = task_path(cfg.shared_root, first.task_id)
    mismatched_doc = read_json(first_path)
    mismatched_doc["task"]["task_id"] = "other0000001"
    atomic_replace(first_path, mismatched_doc)
    assert load_migration_gate_task(cfg, first.task_id) is None
    mismatched_observation = DependencyObservation(cfg, prerequisite_loader=load_migration_gate_task)
    assert mismatched_observation.gate(second).state == "invalid"

    ranked = TaskRecord.new_ranked(
        task_id=first.task_id,
        machine="host",
        spec=first.spec,
        queue_rank=1,
        operation_id=first.submission_operation_id,
    )
    ranked.state["projection"] = "succeeded"
    atomic_replace(first_path, ranked.to_dict())
    assert load_migration_gate_task(cfg, first.task_id) is None
    ranked_observation = DependencyObservation(cfg, prerequisite_loader=load_migration_gate_task)
    assert ranked_observation.gate(second).state == "invalid"
    assert ready_task_projection_issue(cfg, second.task_id, scan_dependencies=ranked_observation.gate) is not None

    with pytest.raises(ValueError, match="Ready index verification failed"):
        _apply(cfg)
    assert read_json(cfg.shared_root / "schema/version.json")["schema"]["version"] == 6
