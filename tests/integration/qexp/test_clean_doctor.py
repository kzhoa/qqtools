import multiprocessing
import time
from pathlib import Path

import pytest

from qqtools.plugins.qexp import batch_submit, init_shared_root, submit
from qqtools.plugins.qexp.commands import task as task_commands
from qqtools.plugins.qexp.commands.cleanup import clean, reconcile_cleanup_operations
from qqtools.plugins.qexp.commands.group import create_group, group_control, reconcile_group_cancel_operations
from qqtools.plugins.qexp.commands.task import offer, retry
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.doctor import repair_metadata, repair_orphans, verify_integrity
from qqtools.plugins.qexp.infrastructure.clock import ClockCapability
from qqtools.plugins.qexp.runtime import submission as submission_runtime
from qqtools.plugins.qexp.runtime.claims import reconcile_claim_archives
from qqtools.plugins.qexp.runtime.cleanup_maintenance import _advance_cleanup_local_step
from qqtools.plugins.qexp.runtime.locks import group_lock, task_lock
from qqtools.plugins.qexp.runtime.operation_store import locate_operation_path
from qqtools.plugins.qexp.runtime.paths import attempt_path, group_path, shared_paths, task_path
from qqtools.plugins.qexp.runtime.process_evidence import ProcessEvidence
from qqtools.plugins.qexp.runtime.records import SCHEMA_VERSION, new_id, utc_now
from qqtools.plugins.qexp.runtime.resources.reservations import attach, reserve, reserved_gpu_ids
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.submission import SubmissionFinalizationError
from qqtools.plugins.qexp.runtime.tasks import load_task
from qqtools.plugins.qexp.scheduling.offline_authority import (
    cancel_task,
    expire_claim,
    fail_attempt,
    reconcile_running_tasks,
)
from tests.fixtures.qexp_legacy_ownership import persist_legacy_orphan
from tests.helpers.qexp.scheduling import authorize_launch, claim_task
from tests.helpers.qexp_discovery import discover_group, finish_group_cancel

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _run_cleanup_reconcile(
    shared_root: str, project_root: str, runtime_root: str, machine_name: str, connection
) -> None:
    cfg = RootConfig(Path(shared_root), Path(project_root), machine_name, Path(runtime_root))
    try:
        connection.send({"ok": True, "result": reconcile_cleanup_operations(cfg)})
    except BaseException as exc:
        connection.send({"ok": False, "type": type(exc).__name__, "message": str(exc)})
    finally:
        connection.close()


def _recv_cleanup_reconcile_result(process, parent_connection, *, timeout: float = 20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if parent_connection.poll(0.1):
            payload = parent_connection.recv()
            process.join(5)
            return payload
        if process.exitcode is not None:
            break
    if process.is_alive():
        process.terminate()
        process.join(5)
    raise AssertionError("cleanup reconciliation subprocess did not report before timeout")


def _failed_task(cfg, command: str = "failed", group: str | None = None):
    if group is not None:
        create_group(cfg, group)
    task = submit(cfg, ["echo", command], group=group)
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert fail_attempt(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token, "test_failure")
    return task


def _finish_repair(cfg) -> dict:
    """Drive the public bounded repair contract to completion/intervention."""
    for _ in range(512):
        result = repair_metadata(cfg)
        if result["complete"] or result["outcome"] == "blocked":
            return result
    raise AssertionError("bounded repair did not converge within 512 slices")


def test_verify_integrity_accepts_valid_holder_bound_claim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    monkeypatch.setattr(
        "tests.helpers.qexp.scheduling.clock_capability",
        lambda *_args: ClockCapability("unavailable", "no_qualified_provider"),
    )

    attempt = claim_task(cfg, task.task_id, [0])

    assert attempt is not None
    assert attempt.authority_mode == "holder_bound"
    result = verify_integrity(cfg)
    while not result["complete"]:
        result = verify_integrity(cfg)
    codes = {issue["code"] for issue in result["issues"]}
    assert result["healthy"] is True
    assert not {"task_invalid", "claim_lease_invalid", "active_claim_lease_expired"} & codes


def test_verify_integrity_ignores_deadline_layout_marker(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    marker = shared_paths(cfg.shared_root)["offer_deadlines_migration"]
    atomic_replace(marker, {"offer_deadline_layout": {"version": 1}})

    result = verify_integrity(cfg)
    while not result["complete"]:
        result = verify_integrity(cfg)

    assert read_json(marker) == {"offer_deadline_layout": {"version": 1}}
    assert result["healthy"] is True


def test_clean_exact_terminal_task_supports_dry_run_and_audit(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = _failed_task(cfg)
    preview = clean(cfg, task_id=task.task_id, dry_run=True)
    assert preview["candidates"] == [task.task_id]
    assert preview["removed"] == []
    assert preview["outcome"] == "preview"
    assert preview["deletion_performed"] is False
    assert task_path(cfg.shared_root, task.task_id).exists()
    result = clean(cfg, task_id=task.task_id)
    assert result["removed"]
    assert result["outcome"] == "completed"
    assert result["removed_task_ids"] == [task.task_id]
    assert result["pending_task_ids"] == []
    assert result["removed_count"] == 1
    assert not task_path(cfg.shared_root, task.task_id).exists()
    assert not (cfg.shared_root / "attempts" / task.task_id).exists()
    cleanup_operation = read_json(cfg.shared_root / "operations" / "cleanup" / f"{task.task_id}.json")["cleanup"]
    assert cleanup_operation["state"] == "completed"
    events = [read_json(path) for path in (cfg.shared_root / "events").glob("*/*.json")]
    assert any(event.get("event_type") == "task_cleaned" for event in events)
    verification = verify_integrity(cfg)
    while not verification["complete"]:
        verification = verify_integrity(cfg)
    assert verification["healthy"] is True


def test_clean_removes_timed_offer_deadline_index(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    create_group(cfg, "exp")
    task = submit(cfg, ["echo", "ok"], group="exp")
    task_commands.share(cfg, task.task_id, after_seconds=3600)
    index_path = shared_paths(cfg.shared_root)["offer_deadlines"] / f"{task.task_id}.json"
    assert index_path.exists()
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert fail_attempt(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token, "test_failure")

    clean(cfg, task_id=task.task_id)

    assert not task_path(cfg.shared_root, task.task_id).exists()
    assert not index_path.exists()


@pytest.mark.parametrize("attempt_id", ["absolute", ".", ".."])
def test_cleanup_rejects_untrusted_progress_attempt_path_on_resume(tmp_path: Path, attempt_id: str):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    outside = tmp_path / "outside-progress"
    outside.mkdir()
    if attempt_id == "absolute":
        progress_attempt_id = str(outside)
        victim = outside / "keep.json"
    elif attempt_id == ".":
        progress_attempt_id = attempt_id
        victim = cfg.runtime_root / "progress" / "keep.json"
    else:
        progress_attempt_id = attempt_id
        victim = cfg.runtime_root / "keep.json"
    victim.parent.mkdir(parents=True, exist_ok=True)
    victim.write_text("keep", encoding="utf-8")
    cursor = {
        "stage": "local_progress_artifacts",
        "progress_version": 1,
        "progress_attempt_id": progress_attempt_id,
        "progress_artifact": 0,
        "progress_mailbox_offset": 0,
    }

    result = _advance_cleanup_local_step(cfg, {"task_id": "task"}, cursor, reservation_runtime_root=cfg.runtime_root)

    assert result == {"state": "intervention", "reason": "local_progress_identity_invalid"}
    assert victim.read_text(encoding="utf-8") == "keep"


def test_submission_finalizer_failure_preserves_task_and_deadline_index(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    create_group(cfg, "exp")
    task_id = "000000000001"
    original_atomic_replace = submission_runtime.atomic_replace
    has_failed = False

    def fail_after_task_and_index_are_staged(path, value):
        nonlocal has_failed
        task_file = task_path(cfg.shared_root, task_id)
        if (
            not has_failed
            and path == group_path(cfg.shared_root, "exp")
            and task_file.exists()
            and value.get("group", {}).get("pending_submission_commit") is None
        ):
            has_failed = True
            raise OSError("injected final group commit failure")
        return original_atomic_replace(path, value)

    monkeypatch.setattr(submission_runtime, "atomic_replace", fail_after_task_and_index_are_staged)

    with pytest.raises(SubmissionFinalizationError, match="injected final group commit failure"):
        submit(cfg, ["echo", "ok"], task_id=task_id, group="exp", sharing_mode="spillover", offer_after_seconds=3600)

    assert task_path(cfg.shared_root, task_id).exists()
    assert (shared_paths(cfg.shared_root)["offer_deadlines"] / f"{task_id}.json").exists()
    group = read_json(group_path(cfg.shared_root, "exp"))
    assert group["group"]["pending_submission_commit"]


def test_doctor_finalizes_committed_submission_group(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    create_group(cfg, "exp", workers=["gpu-1"])
    manifest = tmp_path / "runs.yaml"
    manifest.write_text("tasks:\n  - key: repair-task\n    command: [echo, ok]\n", encoding="utf-8")
    original_atomic_replace = submission_runtime.atomic_replace

    def fail_group_finalizer(path, value):
        if path == group_path(cfg.shared_root, "exp") and value["group"].get("pending_submission_commit") is None:
            raise OSError("simulated Group finalizer failure")
        original_atomic_replace(path, value)

    monkeypatch.setattr(submission_runtime, "atomic_replace", fail_group_finalizer)
    with pytest.raises(SubmissionFinalizationError, match="simulated Group finalizer failure") as failure:
        batch_submit(cfg, manifest, group="exp", idempotency_key="repair-finalizer")

    monkeypatch.setattr(submission_runtime, "atomic_replace", original_atomic_replace)
    for _ in range(512):
        repaired = repair_metadata(cfg)
        if failure.value.operation_id in repaired["repaired"]:
            break
        assert repaired["outcome"] != "blocked", repaired
    else:
        raise AssertionError(f"Submission finalizer did not replay: {repaired}")
    group = read_json(group_path(cfg.shared_root, "exp"))
    assert group["group"]["pending_submission_commit"] is None
    assert group["group"]["next_membership_sequence"] == 2


def test_doctor_blocks_aborted_submission_until_bounded_cleanup_is_available(
    tmp_path: Path,
) -> None:
    """A legacy aborted operation must not be skipped or certified complete."""
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    create_group(cfg, "exp")
    operation_id = "aborted-submission"
    operation_path = shared_paths(cfg.shared_root)["submissions"] / f"{operation_id}.json"
    atomic_replace(
        operation_path,
        {
            "meta": {"revision": 1},
            "submission": {
                "operation_id": operation_id,
                "target_group": "exp",
                "state": "aborted",
                "committed_at": None,
            },
        },
    )
    path = group_path(cfg.shared_root, "exp")
    group = read_json(path)
    group["group"]["pending_submission_commit"] = {"operation_id": operation_id}
    atomic_replace(path, group)

    repaired = _finish_repair(cfg)

    assert operation_id not in repaired["repaired"]
    assert repaired["outcome"] == "blocked"
    assert repaired["intervention"]["code"] == "submission_cleanup_invalid"
    assert read_json(path)["group"]["pending_submission_commit"] == {"operation_id": operation_id}


def test_clean_bulk_is_bounded_by_retention_and_limit(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    tasks = [_failed_task(cfg, str(index)) for index in range(2)]
    for task in tasks:
        path = task_path(cfg.shared_root, task.task_id)
        data = read_json(path)
        data["meta"]["updated_at"] = "2000-01-01T00:00:00Z"
        atomic_replace(path, data)
    preview = clean(cfg, older_than_days=30, limit=1, dry_run=True)
    assert len(preview["candidates"]) == 1
    assert preview["removed"] == []


def test_clean_bulk_filters_candidates_by_group(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    selected = _failed_task(cfg, "selected", group="selected-group")
    selected_data = read_json(task_path(cfg.shared_root, selected.task_id))
    selected_data["meta"]["updated_at"] = "2000-01-01T00:00:00Z"
    atomic_replace(task_path(cfg.shared_root, selected.task_id), selected_data)
    excluded = _failed_task(cfg, "excluded", group="other-group")
    excluded_data = read_json(task_path(cfg.shared_root, excluded.task_id))
    excluded_data["meta"]["updated_at"] = "2000-01-01T00:00:00Z"
    atomic_replace(task_path(cfg.shared_root, excluded.task_id), excluded_data)

    preview = clean(cfg, group="selected-group", older_than_days=30, dry_run=True)

    assert preview["candidates"] == [selected.task_id]


def test_clean_releases_proven_local_reservation_before_deleting_truth(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = _failed_task(cfg)
    reservation = reserve(cfg.runtime_root, task.task_id, [3])
    reservation_id = reservation["reservation"]["reservation_id"]
    attach(cfg.runtime_root, reservation_id, "stale-attempt", 99)

    result = clean(cfg, task_id=task.task_id)

    assert result["operations"][task.task_id]["state"] == "completed"
    assert reserved_gpu_ids(cfg.runtime_root) == set()
    assert not task_path(cfg.shared_root, task.task_id).exists()


def test_clean_waits_for_remote_machine_local_cleanup(tmp_path: Path):
    from qqtools.plugins.qexp.runner import _publish_exit_observation

    shared_root = tmp_path / ".qexp"
    cfg1 = init_shared_root(shared_root, "gpu-1", runtime_root=tmp_path / "rt-1")
    cfg2 = init_shared_root(shared_root, "gpu-2", runtime_root=tmp_path / "rt-2")
    task = _failed_task(cfg1)
    manifest = cfg1.runtime_root / "processes" / "old-attempt.json"
    atomic_replace(
        manifest,
        {
            "process": {
                "protocol_version": 1,
                "task_id": task.task_id,
                "attempt_id": "old-attempt",
                "observed_state": "exited",
                "process_group_id": 99999992,
            }
        },
    )
    log = shared_root / "logs" / task.task_id / "old-attempt.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("finished", encoding="utf-8")

    result = clean(cfg2, task_id=task.task_id)

    assert result["operations"][task.task_id]["state"] == "waiting_ack"
    assert result["operations"][task.task_id]["pending_machines"] == ["gpu-1"]
    assert task_path(shared_root, task.task_id).exists()
    assert manifest.exists()
    reconcile_cleanup_operations(cfg1)
    # An exited label alone cannot prove that a delayed wrapper has finished.
    assert task_path(shared_root, task.task_id).exists()
    assert manifest.exists()
    assert log.exists()
    operation = read_json(shared_root / "operations" / "cleanup" / f"{task.task_id}.json")["cleanup"]
    assert "gpu-1" not in operation["acknowledgements"]
    _publish_exit_observation(cfg1, "old-attempt", 1, task_id=task.task_id)
    reconcile_cleanup_operations(cfg1)
    assert not task_path(shared_root, task.task_id).exists()
    assert not manifest.exists()
    assert not log.exists()


def test_cleanup_waiting_ack_blocks_retry_and_late_attempt_deletion(tmp_path: Path):
    shared_root = tmp_path / ".qexp"
    cfg1 = init_shared_root(shared_root, "gpu-1", runtime_root=tmp_path / "rt-1")
    cfg2 = init_shared_root(shared_root, "gpu-2", runtime_root=tmp_path / "rt-2")
    task = _failed_task(cfg1)
    result = clean(cfg2, task_id=task.task_id)
    assert result["operations"][task.task_id]["state"] == "waiting_ack"
    blocked_task = load_task(cfg2, task.task_id)
    assert blocked_task.control["cleanup_operation_id"]
    assert blocked_task.control["cleanup_state"] == "waiting_ack"

    with pytest.raises(ValueError, match="being cleaned"):
        retry(cfg2, task.task_id)
    assert claim_task(cfg1, task.task_id, [0]) is None

    reconcile_cleanup_operations(cfg1)

    assert not task_path(shared_root, task.task_id).exists()
    assert not (shared_root / "attempts" / task.task_id).exists()


def test_cleanup_waiting_ack_blocks_cancel_offer_and_claim_even_if_task_is_queued(tmp_path: Path):
    shared_root = tmp_path / ".qexp"
    cfg1 = init_shared_root(shared_root, "gpu-1", runtime_root=tmp_path / "rt-1")
    cfg2 = init_shared_root(shared_root, "gpu-2", runtime_root=tmp_path / "rt-2")
    create_group(cfg1, "exp")
    task = submit(cfg1, ["echo", "ok"], group="exp", sharing_mode="spillover")
    attempt = claim_task(cfg1, task.task_id, [0])
    assert attempt is not None
    assert fail_attempt(cfg1, task.task_id, attempt.attempt_id, attempt.current_fencing_token, "test_failure")
    clean(cfg2, task_id=task.task_id)
    task_data = read_json(task_path(shared_root, task.task_id))
    task_data["task"]["state"].update({"projection": "queued", "reason": None})
    task_data["task"]["placement_runtime"]["queue_scope"] = "home"
    atomic_replace(task_path(shared_root, task.task_id), task_data)

    with pytest.raises(ValueError, match="being cleaned"):
        cancel_task(cfg1, task.task_id)
    with pytest.raises(ValueError, match="being cleaned"):
        offer(cfg1, task.task_id)
    assert claim_task(cfg1, task.task_id, [0]) is None


def test_cleaned_task_id_cannot_be_submitted_again(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = _failed_task(cfg)
    clean(cfg, task_id=task.task_id)

    with pytest.raises(ValueError, match="cannot be reused"):
        submit(cfg, ["echo", "new"], task_id=task.task_id)


def test_submission_rechecks_cleanup_tombstone_before_task_creation(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task_id = "000000000002"
    original = submission_runtime._reject_cleanup_tombstones
    calls = 0

    def inject_tombstone(cfg_value, resolved):
        nonlocal calls
        calls += 1
        if calls == 2:
            now = utc_now()
            atomic_replace(
                cfg.shared_root / "operations" / "cleanup" / f"{task_id}.json",
                {
                    "meta": {
                        "schema_version": SCHEMA_VERSION,
                        "revision": 1,
                        "created_at": now,
                        "updated_at": now,
                        "updated_by": {"actor_type": "test", "machine_name": cfg.machine_name, "process_id": "0"},
                    },
                    "cleanup": {
                        "operation_id": new_id(),
                        "task_id": task_id,
                        "state": "completed",
                        "group_name": None,
                        "submission_operation_id": None,
                        "terminal_state": "failed",
                        "created_at": now,
                        "required_machines": [cfg.machine_name],
                        "acknowledgements": {cfg.machine_name: {"acknowledged_at": now, "removed": []}},
                        "pending_machines": [],
                        "completed_at": now,
                    },
                },
            )
        original(cfg_value, resolved)

    monkeypatch.setattr(submission_runtime, "_reject_cleanup_tombstones", inject_tombstone)

    with pytest.raises(ValueError, match="cannot be reused"):
        submit(cfg, ["echo", "new"], task_id=task_id)

    assert not task_path(cfg.shared_root, task_id).exists()
    tombstone = read_json(cfg.shared_root / "operations" / "cleanup" / f"{task_id}.json")["cleanup"]
    assert tombstone["state"] == "completed"


def test_cleanup_required_machines_excludes_unrelated_registered_workers(tmp_path: Path):
    shared_root = tmp_path / ".qexp"
    cfg1 = init_shared_root(shared_root, "gpu-1", runtime_root=tmp_path / "rt-1")
    cfg2 = init_shared_root(shared_root, "gpu-2", runtime_root=tmp_path / "rt-2")
    init_shared_root(shared_root, "gpu-3", runtime_root=tmp_path / "rt-3")
    task = _failed_task(cfg1)

    result = clean(cfg2, task_id=task.task_id)

    cleanup = result["operations"][task.task_id]
    assert cleanup["state"] == "waiting_ack"
    assert cleanup["pending_machines"] == ["gpu-1"]
    operation = read_json(shared_root / "operations" / "cleanup" / f"{task.task_id}.json")
    assert operation["cleanup"]["required_machines"] == ["gpu-1", "gpu-2"]


def test_public_cleanup_finalization_does_not_block_on_group_lock(tmp_path: Path):
    shared_root = tmp_path / ".qexp"
    cfg1 = init_shared_root(shared_root, "gpu-1", runtime_root=tmp_path / "rt-1")
    cfg2 = init_shared_root(shared_root, "gpu-2", runtime_root=tmp_path / "rt-2")
    create_group(cfg1, "exp")
    task = submit(cfg1, ["echo", "ok"], group="exp")
    attempt = claim_task(cfg1, task.task_id, [0])
    assert attempt is not None
    assert fail_attempt(cfg1, task.task_id, attempt.attempt_id, attempt.current_fencing_token, "test_failure")
    clean(cfg2, task_id=task.task_id)
    cleanup_path = shared_root / "operations" / "cleanup" / f"{task.task_id}.json"
    assert read_json(cleanup_path)["cleanup"]["state"] == "waiting_ack"
    context = multiprocessing.get_context("spawn")
    parent_connection, child_connection = context.Pipe(duplex=False)

    with group_lock(shared_root, "exp"):
        process = context.Process(
            target=_run_cleanup_reconcile,
            args=(
                str(cfg1.shared_root),
                str(cfg1.project_root),
                str(cfg1.runtime_root),
                cfg1.machine_name,
                child_connection,
            ),
        )
        process.start()
        child_connection.close()
        assert _recv_cleanup_reconcile_result(process, parent_connection)["ok"] is True
        assert read_json(cleanup_path)["cleanup"]["state"] == "waiting_ack"
        assert task_path(shared_root, task.task_id).exists()

    try:
        assert reconcile_cleanup_operations(cfg1)[0]["state"] == "completed"
    finally:
        parent_connection.close()
        if process.is_alive():
            process.terminate()
            process.join(5)

    assert process.exitcode == 0
    assert read_json(cleanup_path)["cleanup"]["state"] == "completed"
    assert not task_path(shared_root, task.task_id).exists()


def test_public_cleanup_ack_does_not_block_on_task_lock(tmp_path: Path):
    shared_root = tmp_path / ".qexp"
    cfg1 = init_shared_root(shared_root, "gpu-1", runtime_root=tmp_path / "rt-1")
    cfg2 = init_shared_root(shared_root, "gpu-2", runtime_root=tmp_path / "rt-2")
    task = _failed_task(cfg1)
    clean(cfg2, task_id=task.task_id)
    cleanup_path = shared_root / "operations" / "cleanup" / f"{task.task_id}.json"
    assert read_json(cleanup_path)["cleanup"]["state"] == "waiting_ack"
    context = multiprocessing.get_context("spawn")
    parent_connection, child_connection = context.Pipe(duplex=False)

    with task_lock(shared_root, task.task_id):
        process = context.Process(
            target=_run_cleanup_reconcile,
            args=(
                str(cfg1.shared_root),
                str(cfg1.project_root),
                str(cfg1.runtime_root),
                cfg1.machine_name,
                child_connection,
            ),
        )
        process.start()
        child_connection.close()
        payload = _recv_cleanup_reconcile_result(process, parent_connection)
        assert payload["ok"] is True
        assert payload["result"][0]["blockers"] == ["task_lock_busy"]

    parent_connection.close()
    assert reconcile_cleanup_operations(cfg1)[0]["state"] == "completed"


def test_cleaned_event_is_written_only_after_shared_deletion_succeeds(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = _failed_task(cfg)
    target = task_path(cfg.shared_root, task.task_id)
    original_unlink = Path.unlink

    def fail_task_unlink(path: Path, *args, **kwargs):
        if path == target:
            raise OSError("injected deletion failure")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_task_unlink)
    with pytest.raises(OSError, match="injected deletion failure"):
        clean(cfg, task_id=task.task_id)

    events = [read_json(path) for path in (cfg.shared_root / "events").glob("*/*.json")]
    assert any(event.get("event_type") == "task_cleanup_started" for event in events)
    assert not any(event.get("event_type") == "task_cleaned" for event in events)


def test_doctor_finishes_interrupted_cleanup_operation(tmp_path: Path, monkeypatch):
    from qqtools.plugins.qexp.runtime import cleanup_maintenance

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = _failed_task(cfg)
    number = load_task(cfg, task.task_id).attempt_control["current_attempt_number"]
    attempt_file = attempt_path(cfg.shared_root, task.task_id, number)
    original_rmtree = cleanup_maintenance.shutil.rmtree

    def interrupt_attempt_removal(path, *args, **kwargs):
        if path == attempt_file.parent:
            raise OSError("interrupted cleanup")
        return original_rmtree(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(cleanup_maintenance.shutil, "rmtree", interrupt_attempt_removal)
        with pytest.raises(OSError, match="interrupted cleanup"):
            clean(cfg, task_id=task.task_id)
    cleanup_path = cfg.shared_root / "operations" / "cleanup" / f"{task.task_id}.json"
    codes = {issue["code"] for issue in verify_integrity(cfg)["issues"]}
    assert "cleanup_operation_incomplete" in codes
    assert "cleaned_task_attempt_residual" in codes
    _finish_repair(cfg)
    assert not attempt_file.exists()
    assert read_json(cleanup_path)["cleanup"]["state"] == "completed"


def test_clean_rejects_nonterminal_task(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "queued"])
    with pytest.raises(ValueError, match="task_state:queued"):
        clean(cfg, task_id=task.task_id)


def test_group_prelaunch_cancellation_archives_claim(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    create_group(cfg, "exp")
    task = submit(cfg, ["echo", "ok"], group="exp")
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None

    discover_group(cfg, "exp")
    operation = group_control(cfg, "exp", "cancel")["cancellation_operation"]
    finish_group_cancel(cfg, "exp", operation["operation_id"])

    archive = read_json(
        cfg.shared_root / "claims" / "archive" / task.task_id / f"{attempt.current_fencing_token}.json"
    )["claim_archive"]
    assert archive["reason"] == "group_cancelled_before_launch"
    assert archive["claim"]["attempt_id"] == attempt.attempt_id


def test_claim_archive_io_failure_does_not_block_terminal_task(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    from qqtools.plugins.qexp.runtime import claims

    original_create_if_absent = claims.create_if_absent

    def fail_archive_once(path, value):
        if path.parent.parent.name == "archive":
            raise OSError("archive unavailable")
        original_create_if_absent(path, value)

    monkeypatch.setattr(claims, "create_if_absent", fail_archive_once)

    assert fail_attempt(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token, "test_failure")
    stored = load_task(cfg, task.task_id)
    assert stored.state["projection"] == "failed"
    assert stored.claim_control["active_claim"] is None
    pending = cfg.shared_root / "claims" / "pending" / task.task_id / "1.json"
    assert pending.exists()

    monkeypatch.setattr(claims, "create_if_absent", original_create_if_absent)
    assert reconcile_claim_archives(cfg, task.task_id)
    assert not pending.exists()
    assert (cfg.shared_root / "claims" / "archive" / task.task_id / "1.json").exists()


def test_missing_group_barrier_remains_blocked_during_reconciliation(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = _failed_task(cfg, group="exp")
    group = group_control(cfg, "exp", "cancel")
    operation_id = group["cancellation_operation"]["operation_id"]
    path = group_path(cfg.shared_root, "exp")
    data = read_json(path)
    data["group"]["cancellation_barriers"] = []
    atomic_replace(path, data)
    reconcile_group_cancel_operations(cfg)
    operation_path = locate_operation_path(cfg, "group_control", operation_id)
    control = read_json(operation_path)["group_control"]
    assert control["state"] == "blocked"
    assert control["blocked_reason"] == "cancellation_barrier_mismatch"
    assert "cancellation_operation_barrier_missing" in {issue["code"] for issue in verify_integrity(cfg)["issues"]}
    preview = clean(cfg, task_id=task.task_id, dry_run=True)
    assert preview["skipped"][task.task_id] == [f"group_control_barrier_missing:{operation_id}"]


def test_doctor_detects_claim_attempt_token_mismatch(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    path = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    data = read_json(path)
    data["attempt"]["current_fencing_token"] += 1
    atomic_replace(path, data)
    codes = {issue["code"] for issue in verify_integrity(cfg)["issues"]}
    assert "claim_attempt_token_mismatch" in codes


def test_doctor_reports_corrupt_cross_truth_without_crashing(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    create_group(cfg, "broken")
    group_path(cfg.shared_root, "broken").write_text("{", encoding="utf-8")
    codes = {issue["code"] for issue in verify_integrity(cfg)["issues"]}
    assert "group_invalid" in codes


def test_doctor_does_not_probe_process_for_mismatched_attempt_identity(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    attempt_file = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    attempt_data = read_json(attempt_file)
    attempt_data["attempt"]["process"].update({"process_group_id": 4321, "process_group_start_time_ticks": 111})
    atomic_replace(attempt_file, attempt_data)
    atomic_replace(
        cfg.runtime_root / "processes" / f"{attempt.attempt_id}.json",
        {
            "process": {
                "task_id": task.task_id,
                "attempt_id": "other-attempt",
                "fencing_token": attempt.current_fencing_token,
                "process_group_id": 4321,
                "process_group_start_time_ticks": 111,
            }
        },
    )
    monkeypatch.setattr(
        "qqtools.plugins.qexp.doctor.inspect_group_identity",
        lambda *_args: pytest.fail("mismatched Attempt identity must stop before process inspection"),
    )

    codes = {issue["code"] for issue in verify_integrity(cfg)["issues"]}

    assert "process_manifest_attempt_mismatch" in codes


@pytest.mark.parametrize(
    ("evidence_reason", "diagnostic"),
    [("identity_mismatch", "process_identity_mismatch"), ("read_failed", "process_identity_unverifiable")],
)
def test_repair_orphan_keeps_blocked_on_unknown_identity(tmp_path: Path, monkeypatch, evidence_reason, diagnostic):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    path = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    attempt_data = read_json(path)
    attempt_data["attempt"]["process"].update({"process_group_id": 111, "process_group_start_time_ticks": 10})
    atomic_replace(path, attempt_data)
    manifest_path = cfg.runtime_root / "processes" / f"{attempt.attempt_id}.json"
    atomic_replace(
        manifest_path,
        {
            "process": {
                "task_id": task.task_id,
                "attempt_id": attempt.attempt_id,
                "fencing_token": attempt.current_fencing_token,
                "process_group_id": 222 if evidence_reason == "identity_mismatch" else 111,
                "process_group_start_time_ticks": 20 if evidence_reason == "identity_mismatch" else 10,
            }
        },
    )
    persist_legacy_orphan(cfg, task.task_id)
    if evidence_reason != "identity_mismatch":
        evidence = ProcessEvidence(state="unknown", reason=evidence_reason)
        monkeypatch.setattr(
            "qqtools.plugins.qexp.scheduling.offline_authority.inspect_group_identity", lambda *_args: evidence
        )
        monkeypatch.setattr("qqtools.plugins.qexp.doctor.inspect_group_identity", lambda *_args: evidence)
    reconcile_running_tasks(cfg)
    assert load_task(cfg, task.task_id).state["projection"] == "blocked"
    assert reserved_gpu_ids(cfg.runtime_root) == {0}
    assert diagnostic in {issue["code"] for issue in verify_integrity(cfg)["issues"]}
    result = repair_orphans(cfg)
    assert result["blocked"] == [{"task_id": task.task_id, "reason": diagnostic}]
    assert load_task(cfg, task.task_id).state["projection"] == "blocked"
    assert reserved_gpu_ids(cfg.runtime_root) == {0}


def test_repair_orphan_finalizes_identity_matched_absent_process(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    path = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    attempt_data = read_json(path)
    attempt_data["attempt"]["process"].update({"process_group_id": 111, "process_group_start_time_ticks": 10})
    atomic_replace(path, attempt_data)
    manifest_path = cfg.runtime_root / "processes" / f"{attempt.attempt_id}.json"
    atomic_replace(
        manifest_path,
        {
            "process": {
                "task_id": task.task_id,
                "attempt_id": attempt.attempt_id,
                "fencing_token": attempt.current_fencing_token,
                "process_group_id": 111,
                "process_group_start_time_ticks": 10,
                "exit_code": None,
            }
        },
    )
    persist_legacy_orphan(cfg, task.task_id)
    monkeypatch.setattr(
        "qqtools.plugins.qexp.doctor.inspect_group_identity",
        lambda *_args: ProcessEvidence(state="absent"),
    )
    result = repair_orphans(cfg)
    assert result["repaired"] == [task.task_id]
    assert load_task(cfg, task.task_id).state["projection"] == "failed"
    assert reserved_gpu_ids(cfg.runtime_root) == set()


def test_admin_repair_progresses_pending_managed_cleanup_with_distinct_reservation_root(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    import json

    from qqtools.plugins.qexp.agent.context import MachineRuntime, resolve_execution_context
    from qqtools.plugins.qexp.cli.entrypoint import main
    from qqtools.plugins.qexp.runtime import cleanup_maintenance

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    machine_root = tmp_path / "machine-runtime"
    MachineRuntime(machine_root).ensure_binding(cfg.shared_root, cfg.machine_name)
    context = resolve_execution_context(cfg, machine_root)
    assert context.local_cfg.runtime_root != context.reservation_root

    task = _failed_task(context.local_cfg)
    number = load_task(context.local_cfg, task.task_id).attempt_control["current_attempt_number"]
    attempt_file = attempt_path(cfg.shared_root, task.task_id, number)
    original_rmtree = cleanup_maintenance.shutil.rmtree

    def interrupt_attempt_removal(path, *args, **kwargs):
        if path == attempt_file.parent:
            raise OSError("interrupted cleanup")
        return original_rmtree(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(cleanup_maintenance.shutil, "rmtree", interrupt_attempt_removal)
        with pytest.raises(OSError, match="interrupted cleanup"):
            clean(
                context.local_cfg,
                task_id=task.task_id,
                reservation_runtime_root=context.reservation_root,
            )

    cleanup_path = cfg.shared_root / "operations" / "cleanup" / f"{task.task_id}.json"
    assert read_json(cleanup_path)["cleanup"]["state"] == "waiting_ack"

    payload: dict = {}
    for _ in range(32):
        exit_code = main(
            [
                "--project",
                str(cfg.shared_root),
                "--machine-runtime-root",
                str(machine_root),
                "admin",
                "repair",
                "--format=json",
            ]
        )
        assert exit_code == 0
        payload = json.loads(capsys.readouterr().out)
        if payload["complete"]:
            break
    else:
        pytest.fail(f"managed admin repair did not complete: {payload}")

    assert payload["outcome"] == "repaired"
    assert not attempt_file.exists()
    assert not task_path(cfg.shared_root, task.task_id).exists()
    assert read_json(cleanup_path)["cleanup"]["state"] == "completed"


def test_repair_metadata_finalizing_absent_orphan_fires_lifecycle_hook(tmp_path: Path, monkeypatch) -> None:
    from qqtools.plugins.qexp import lifecycle
    from qqtools.plugins.qexp.runtime import maintenance_steps

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    path = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    attempt_data = read_json(path)
    attempt_data["attempt"]["process"].update({"process_group_id": 111, "process_group_start_time_ticks": 10})
    atomic_replace(path, attempt_data)
    manifest_path = cfg.runtime_root / "processes" / f"{attempt.attempt_id}.json"
    atomic_replace(
        manifest_path,
        {
            "process": {
                "task_id": task.task_id,
                "attempt_id": attempt.attempt_id,
                "fencing_token": attempt.current_fencing_token,
                "process_group_id": 111,
                "process_group_start_time_ticks": 10,
                "exit_code": None,
            }
        },
    )
    persist_legacy_orphan(cfg, task.task_id)
    monkeypatch.setattr(
        maintenance_steps,
        "inspect_group_identity",
        lambda *_args: ProcessEvidence(state="absent"),
    )
    events = []
    monkeypatch.setattr(
        lifecycle,
        "dispatch_task_lifecycle_hooks_noexcept",
        lambda _cfg, event: events.append(event),
    )

    repaired_ids: list[str] = []
    result: dict = {}
    for _ in range(512):
        result = repair_metadata(cfg)
        repaired_ids.extend(result["repaired"])
        assert result["outcome"] != "blocked", result
        if result["complete"]:
            break
    else:
        raise AssertionError("bounded repair did not converge within 512 slices")

    assert result["complete"] is True
    assert task.task_id in repaired_ids
    assert load_task(cfg, task.task_id).state["projection"] == "failed"
    assert reserved_gpu_ids(cfg.runtime_root) == set()
    assert len(events) == 1
    assert events[0].task_id == task.task_id
    assert events[0].attempt_id == attempt.attempt_id
    assert events[0].phase == "failed"


def test_reconcile_running_tasks_group_cancel_fires_lifecycle_hook(tmp_path: Path, monkeypatch) -> None:
    from qqtools.plugins.qexp.scheduling import offline_authority

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    create_group(cfg, "exp")
    running_task = submit(cfg, ["echo", "run"], group="exp")
    claimed_task = submit(cfg, ["echo", "claimed"], group="exp")
    attempt = claim_task(cfg, running_task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, running_task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    claimed_attempt = claim_task(cfg, claimed_task.task_id, [1])
    assert claimed_attempt is not None

    discover_group(cfg, "exp")
    operation = group_control(cfg, "exp", "cancel", terminate_running=True)["cancellation_operation"]

    manifest_path = cfg.runtime_root / "processes" / f"{attempt.attempt_id}.json"
    atomic_replace(
        manifest_path,
        {
            "process": {
                "task_id": running_task.task_id,
                "attempt_id": attempt.attempt_id,
                "fencing_token": attempt.current_fencing_token,
                "process_group_id": 9876,
                "observed_state": "running",
                "supervisor": "agent",
            }
        },
    )
    monkeypatch.setattr(
        offline_authority,
        "inspect_wrapper_identity",
        lambda *_args: ProcessEvidence(state="absent"),
    )
    monkeypatch.setattr(
        offline_authority,
        "inspect_group_identity",
        lambda *_args: ProcessEvidence(state="absent"),
    )
    events = []
    monkeypatch.setattr(
        offline_authority,
        "dispatch_task_lifecycle_hooks_noexcept",
        lambda _cfg, event: events.append(event),
    )

    reconciled = reconcile_running_tasks(cfg)

    assert running_task.task_id in reconciled
    assert load_task(cfg, running_task.task_id).state["projection"] == "cancelled"
    assert load_task(cfg, claimed_task.task_id).state["projection"] == "cancelled"
    assert reserved_gpu_ids(cfg.runtime_root) == set()
    op_state = read_json(locate_operation_path(cfg, "group_control", operation["operation_id"]))["group_control"]
    assert op_state["state"] in {"converging", "waiting_ack", "completed"}
    assert {event.task_id for event in events} == {running_task.task_id, claimed_task.task_id}
    assert all(event.phase == "cancelled" for event in events)


def test_doctor_variants_and_fix_isolate_idle_job_capability(tmp_path, monkeypatch, capsys):
    import json
    import os
    import uuid
    from datetime import datetime, timezone

    from qqtools.plugins.qexp.agent.config import load_agent_config
    from qqtools.plugins.qexp.agent.context import MachineRuntime
    from qqtools.plugins.qexp.agent.control_plane_health import HEALTH_FILENAME, HEALTH_SCHEMA_VERSION
    from qqtools.plugins.qexp.agent.diagnostic_recovery import _pid_start_time_ticks
    from qqtools.plugins.qexp.agent.idle_job_config import set_idle_job_config
    from qqtools.plugins.qexp.agent.idle_job_process import current_boot_id
    from qqtools.plugins.qexp.agent.inventory import load_inventory
    from qqtools.plugins.qexp.agent.scheduler_diagnostics import SchedulerDiagnosticStore
    from qqtools.plugins.qexp.agent.setup import initialize_machine, initialize_project, register_projects
    from qqtools.plugins.qexp.cli.entrypoint import main
    from qqtools.plugins.qexp.runtime.resources.idle_job import idle_job_guard, write_idle_job_ownership

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "g1", agent_mode="daemon")
    project = tmp_path / "proj"
    initialize_project(project)
    register_projects(runtime, [project])

    now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    runtime_id = runtime.observe_instance_id()
    inv_rev, _ = load_inventory(runtime)
    _, bindings = runtime.load_registry()
    pid = os.getpid()
    ticks = _pid_start_time_ticks(pid)
    cfg_rev = load_agent_config(runtime).revision
    runtime.paths["agent"].mkdir(parents=True, exist_ok=True)
    runtime.paths["pid"].write_text(f"{pid}\n", encoding="utf-8")
    atomic_replace(
        runtime.paths["agent"] / "status.json",
        {
            "machine_agent": {
                "state": "active",
                "pid": pid,
                "instance_id": "inst-doc",
                "pid_start_time_ticks": ticks,
                "runtime_id": runtime_id,
                "inventory_revision": inv_rev,
                "observed_agent_mode": "daemon",
                "policy_revision_requested": cfg_rev,
                "policy_revision_acknowledged": cfg_rev,
                "reconciled_project_ids": [b.project_id for b in bindings],
                "ready": True,
                "heartbeat_at": now_iso,
            }
        },
    )
    lane = {
        "state": "healthy",
        "thread_alive": True,
        "last_cycle_started_at": now_iso,
        "last_cycle_completed_at": now_iso,
        "last_success_at": now_iso,
        "last_failure_at": None,
        "consecutive_failures": 0,
        "last_failure": None,
        "cycle_sequence": 1,
        "cycle_duration_seconds": 0.01,
        "missed_deadlines": 0,
        "effective_stale_after_seconds": 60,
        "diagnostic_coverage_loss_count": 0,
        "diagnostic_coverage_degraded": False,
        "last_liveness_failure": None,
    }
    atomic_replace(
        runtime.root / HEALTH_FILENAME,
        {
            "schema_version": HEALTH_SCHEMA_VERSION,
            "instance_id": "inst-doc",
            "persisted_at": now_iso,
            "state": "healthy",
            "heartbeat": lane,
            "authority": {**lane, "thread_alive": None},
            "project_snapshot_publications": {"total": 0, "omitted_count": 0, "items": []},
        },
    )
    atomic_replace(
        runtime.paths["gpu_policy_observation"],
        {
            "gpu_policy_observation": {
                "instance_id": "inst-doc",
                "pid": pid,
                "revision": 1,
                "fingerprint": "fp-1",
                "discovery": {"gpu_ids": [0], "status": "available", "reason": None},
                "view": {"visible_gpu_ids": [0], "reserved_gpu_ids": [], "draining_gpu_ids": []},
                "observed_at": now_iso,
            }
        },
    )
    atomic_replace(
        runtime.project_paths(bindings[0].project_id)["root"] / "snapshot-observation.json",
        {
            "snapshot_observation": {
                "runtime_id": runtime_id,
                "agent_instance_id": "inst-doc",
                "project_id": bindings[0].project_id,
                "registration_generation": bindings[0].registration_generation,
                "snapshot_at": now_iso,
                "heartbeat_interval_seconds": 5.0,
            }
        },
    )
    SchedulerDiagnosticStore(runtime).record_decision(
        identity={
            "producer": "primary_probe",
            "scope_type": "machine",
            "runtime_id": runtime_id,
            "reason_code": "healthy",
        },
        outcome="allowed",
    )

    set_idle_job_config(runtime, enabled=True, command="python -c pass")
    with idle_job_guard(runtime.root):
        write_idle_job_ownership(
            runtime.root,
            {
                "version": 2,
                "runtime_id": "foreign-runtime",
                "boot_id": current_boot_id(),
                "instance_id": uuid.uuid4().hex,
                "phase": "running",
                "config_revision": 1,
                "gpu_ids": [0],
                "parent_pid": pid,
                "parent_start_ticks": ticks,
                "created_at": now_iso,
            },
        )

    # 1. machine_doctor: exit 0, healthy machine status, separate blocked capability + admission warning
    monkeypatch.chdir(tmp_path)
    assert main(["--machine-runtime-root", str(runtime.root), "doctor", "--json"]) == 0
    md = json.loads(capsys.readouterr().out)
    assert md["kind"] == "machine_doctor" and md["status"] == "healthy"
    assert md["issues"] == []
    assert md["capabilities"]["idle_job"]["status"] == "blocked"
    assert md["capabilities"]["idle_job"]["detail"]["training_admission_impact"] == "may_block"
    assert main(["--machine-runtime-root", str(runtime.root), "doctor"]) == 0
    md_human = capsys.readouterr().out
    assert "Idle job Blocked" in md_human and "training admission may be blocked" in md_human

    # 2. project_doctor & --fix: exit 0, findings empty, repair not_requested, human shows Machine idle job
    assert main(["--machine-runtime-root", str(runtime.root), "doctor", "-p", str(project), "--json"]) == 0
    pd = json.loads(capsys.readouterr().out)
    assert pd["kind"] == "project_doctor" and pd["status"] == "healthy"
    assert pd["findings"] == []
    assert pd["capabilities"]["idle_job"]["status"] == "blocked"
    assert main(["--machine-runtime-root", str(runtime.root), "doctor", "-p", str(project), "--fix", "--json"]) == 0
    pd_fix = json.loads(capsys.readouterr().out)
    assert pd_fix["repair"]["status"] == "not_needed"
    assert pd_fix["findings"] == []
    assert main(["--machine-runtime-root", str(runtime.root), "doctor", "-p", str(project)]) == 0
    pd_human = capsys.readouterr().out
    assert "Machine idle job Blocked" in pd_human and "training admission may be blocked" in pd_human

    # 3. Real machine_doctor --fix and project_doctor --fix repair candidates remain isolated from capability faults
    from qqtools.plugins.qexp.agent.scheduler_diagnostics import SchedulerDiagnosticStore
    from qqtools.plugins.qexp.cli import lifecycle_doctor as doc_cli
    from tests.helpers.qexp.scheduler_recovery import overdue_identity

    store = SchedulerDiagnosticStore(runtime)
    store.observe_finding(
        identity=overdue_identity(runtime, "selected", "generation", 1),
        severity="fault",
        source_revision={"registry_revision": 1},
        details={},
    )

    # Machine doctor --fix with real scheduler repair candidate (confirmation_required non-interactively)
    assert main(["--machine-runtime-root", str(runtime.root), "doctor", "--fix", "--json"]) == 1
    md_fix = json.loads(capsys.readouterr().out)
    assert md_fix["kind"] == "machine_doctor" and md_fix["repair"]["status"] == "confirmation_required"
    assert md_fix["capabilities"]["idle_job"]["status"] == "blocked"

    # Project doctor --fix with real project repair candidate selects only project repair
    from tests.fixtures.qexp_fault_worlds import expire_registration

    expire_registration(project, "g1")
    with monkeypatch.context() as patch:
        patch.setattr(doc_cli, "_is_interactive_repair", lambda _args: False)
        assert main(["--machine-runtime-root", str(runtime.root), "doctor", "-p", str(project), "--fix", "--json"]) == 1
        pd_real_fix = json.loads(capsys.readouterr().out)
        assert pd_real_fix["repair"]["status"] == "confirmation_required"
        assert [item["code"] for item in pd_real_fix["findings"]] == ["registration_expired"]
        assert pd_real_fix["capabilities"]["idle_job"]["status"] == "blocked"
