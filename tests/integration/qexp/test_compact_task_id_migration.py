import json
import subprocess
import sys

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp import task_id_migration as migration
from qqtools.plugins.qexp.layout import load_root_config
from qqtools.plugins.qexp.runtime import submission_plan
from qqtools.plugins.qexp.runtime.dependencies import is_committed_submission_task
from qqtools.plugins.qexp.runtime.dependency_projection import projected_dependents
from qqtools.plugins.qexp.runtime.paths import submission_path, task_path
from qqtools.plugins.qexp.runtime.protocol_compatibility import COMPACT_TASK_ID_CAPABILITY
from qqtools.plugins.qexp.runtime.records import COMPACT_TASK_ID_PATTERN
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.submission import submit_specs
from qqtools.plugins.qexp.runtime.tasks import load_task
from qqtools.plugins.qexp.task_live_progress import disabled_live_progress_selection, read_task_live_progress

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _legacy(tmp_path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "host", runtime_root=tmp_path / "rt")
    with monkeypatch.context() as patch:
        patch.setattr(submission_plan, "new_task_id", lambda: "preview-0")
        first = submit_specs(cfg, [{"command": ["true"], "live_progress": True}], idempotency_key="old")[0]
    second = submit(cfg, ["true"], depends_on_task_ids=[first.task_id])
    schema = cfg.shared_root / "schema/version.json"
    doc = read_json(schema)
    doc["schema"]["required_capabilities"].remove(COMPACT_TASK_ID_CAPABILITY)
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


def test_interrupted_cutover_preserves_edges_and_retires_replay_keys(tmp_path, monkeypatch):
    cfg, first, second = _legacy(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="offline Task ID migration"):
        load_root_config(cfg.shared_root, "host", require_initialized=True)
    with monkeypatch.context() as patch:

        def stop(*_args):
            raise InterruptedError

        patch.setattr(migration, "_restore_records", stop)
        with pytest.raises(InterruptedError):
            _apply(cfg)
    work = cfg.shared_root / "upgrades/task-id-v140"
    mapping = read_json(work / "rename_map.json")
    with pytest.raises(RuntimeError, match="task_id_v140_migrating"):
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


@pytest.mark.parametrize("damage", ["missing_tasks", "wrong_task_id"])
def test_invalid_submission_observation_rejected_before_capture(tmp_path, monkeypatch, damage):
    cfg, task, _ = _legacy(tmp_path, monkeypatch)
    path = submission_path(cfg.shared_root, task.submission_operation_id)
    operation = read_json(path)
    metadata = operation["task_observation"]
    if damage == "missing_tasks":
        del metadata["tasks"]
    else:
        metadata["tasks"][0]["task_id"] = "other"
    atomic_replace(path, operation)
    schema = cfg.shared_root / "schema/version.json"
    original_schema = schema.read_bytes()
    for dry_run in (True, False):
        with pytest.raises(ValueError, match="Invalid task_observation") as failure:
            migration.migrate(
                cfg.project_root,
                dry_run=dry_run,
                exclusive_storage=True,
                machines_drained=True,
                machine_runtime_root=cfg.project_root / "local-machine",
            )
        assert str(path) in str(failure.value)
        assert schema.read_bytes() == original_schema
        assert not (cfg.shared_root / "upgrades/task-id-v140").exists()
        assert read_json(path) == operation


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
    with pytest.raises(RuntimeError, match="task_id_v140_migrating"):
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
    path = shared_log_path(cfg.shared_root, task.task_id, attempt.attempt_id)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(b"original log\x00\xff")
    attempt.process.update({"log_references": [str(path)], "log_path": str(path)})
    atomic_replace(attempt_path(cfg.shared_root, task.task_id, 1), attempt.to_dict())
    schema = cfg.shared_root / "schema/version.json"
    doc = read_json(schema)
    doc["schema"]["required_capabilities"].remove(COMPACT_TASK_ID_CAPABILITY)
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
    doc = read_json(schema)
    doc["schema"]["required_capabilities"].remove(COMPACT_TASK_ID_CAPABILITY)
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
    with pytest.raises(RuntimeError, match="offline Task ID migration"):
        load_root_config(cfg.shared_root, "host")
    with pytest.raises(ValueError, match="exclusive"):
        migration.migrate(cfg.project_root, dry_run=False, machine_runtime_root=runtime.root)
    registered = register_projects(runtime, [cfg.project_root])["projects"][0]
    assert registered["status"] != "registered"
    assert "offline Task ID migration" in str(registered)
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
    with pytest.raises(RuntimeError, match="task_id_v140_migrating"):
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
    schema = read_json(schema_path)
    schema["schema"]["required_capabilities"].remove(COMPACT_TASK_ID_CAPABILITY)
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


def test_dashboard_only_upgrade_preserves_post_cutover_replay(tmp_path, monkeypatch):
    from qqtools.plugins.qexp import observer
    from qqtools.plugins.qexp.runtime.observation import projection
    from qqtools.plugins.qexp.runtime.protocol_compatibility import DASHBOARD_CAPABILITY

    cfg, first, _ = _legacy(tmp_path, monkeypatch)
    assert _apply(cfg)["state"] == "completed"
    root = cfg.shared_root
    rename_path = root / "upgrades/task-id-v140/rename_map.json"
    mapping = rename_path.read_bytes()
    task = submit(cfg, ["echo", "post-cutover"], idempotency_key="preserve")
    operation = submission_path(root, task.submission_operation_id)
    before = operation.read_bytes()
    schema_path = root / "schema/version.json"
    schema = read_json(schema_path)
    schema["schema"]["required_capabilities"].remove(DASHBOARD_CAPABILITY)
    atomic_replace(schema_path, schema)
    path = task_path(root, task.task_id)
    doc = read_json(path)
    del doc["task"]["state"]["phase_changed_at"]
    atomic_replace(path, doc)
    state_path = projection.observation_path(cfg) / "state.json"
    v1 = read_json(state_path)
    v1.pop("counts")
    v1["version"] = 1
    atomic_replace(state_path, v1)
    assert migration.migrate(cfg.project_root, dry_run=True, machine_runtime_root=tmp_path / "rt")["state"] == "ready"
    assert "phase_changed_at" not in read_json(path)["task"]["state"]

    def interrupt(*args):
        raise InterruptedError("before capability publication")

    with monkeypatch.context() as patch:
        patch.setattr(migration, "_publish_cutover", interrupt)
        with pytest.raises(InterruptedError):
            _apply(cfg)
    with pytest.raises(RuntimeError, match="task_observation_dashboard_migrating"):
        submit(cfg, ["true"])
    assert (
        migration.migrate(cfg.project_root, dry_run=True, machine_runtime_root=tmp_path / "rt")["state"]
        == "interrupted"
    )
    assert _apply(cfg)["state"] == "completed"
    assert _apply(cfg)["state"] == "current"
    assert {COMPACT_TASK_ID_CAPABILITY, DASHBOARD_CAPABILITY} <= set(
        read_json(schema_path)["schema"]["required_capabilities"]
    )
    assert rename_path.read_bytes() == mapping
    assert operation.read_bytes() == before
    assert load_task(cfg, task.task_id).state["phase_changed_at"] == doc["meta"]["updated_at"]
    assert submit(cfg, ["echo", "post-cutover"], idempotency_key="preserve").task_id == task.task_id
    summary = observer.read_dashboard_summary(cfg)
    assert summary["counts_exact"] and sum(summary["phase_counts"].values()) == 3
    assert {row["task_id"] for row in summary["active_samples"]} >= {task.task_id, json.loads(mapping)[first.task_id]}


@pytest.mark.parametrize("already_compact", [False, True])
def test_migration_requires_pending_group_activity_to_drain(tmp_path, already_compact):
    from qqtools.plugins.qexp.runtime.group_activity import record_group_task_activity
    from qqtools.plugins.qexp.runtime.protocol_compatibility import DASHBOARD_CAPABILITY

    cfg = init_shared_root(tmp_path / ".qexp", "host", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["true"], group="work")
    with pytest.raises(InterruptedError), record_group_task_activity(cfg, task):
        raise InterruptedError
    schema_path = cfg.shared_root / "schema/version.json"
    schema = read_json(schema_path)
    caps = schema["schema"]["required_capabilities"]
    caps.remove(DASHBOARD_CAPABILITY)
    if not already_compact:
        caps.remove(COMPACT_TASK_ID_CAPABILITY)
    atomic_replace(schema_path, schema)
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
    from qqtools.plugins.qexp.scheduler import authorize_launch, claim_task
    from tests.fixtures.qexp_legacy_ownership import persist_legacy_orphan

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
    legacy = read_json(path)
    legacy["schema"]["required_capabilities"].remove(COMPACT_TASK_ID_CAPABILITY)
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
    ("channel", "content"), [("progress", "{"), ("progress-v2", "{}"), ("progress-v3", '{"task_id":"other"}')]
)
def test_progress_errors_precede_migration_fence(tmp_path, monkeypatch, channel, content):
    cfg, first, _ = _legacy(tmp_path, monkeypatch)
    root = cfg.shared_root
    path = root / channel / first.task_id / "attempt.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    schema = (root / "schema/version.json").read_bytes()
    for dry_run in (True, False):
        with pytest.raises(ValueError) as exc:
            migration.migrate(
                cfg.project_root,
                dry_run=dry_run,
                exclusive_storage=True,
                machines_drained=True,
                machine_runtime_root=tmp_path / "local-machine",
            )
        assert str(path) in str(exc.value)
        assert (root / "schema/version.json").read_bytes() == schema
        assert not (root / "upgrades/task-id-v140").exists()
        assert path.read_text() == content
    atomic_replace(path, {"task_id": first.task_id, "update_id": 42})
    assert _apply(cfg)["state"] == "completed"
    new = read_json(root / "upgrades/task-id-v140/rename_map.json")[first.task_id]
    assert read_json(root / channel / new / path.name) == {"task_id": new, "update_id": 42}
