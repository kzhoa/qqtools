"""Regression tests for pruning non-queued and orphaned offer-deadline entries."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from qqtools.plugins.qexp import init_shared_root, project_maintenance, submit
from qqtools.plugins.qexp.commands import task as task_commands
from qqtools.plugins.qexp.commands.group import change_worker, create_group
from qqtools.plugins.qexp.doctor import verify_integrity
from qqtools.plugins.qexp.layout import shared_attempt_log_path
from qqtools.plugins.qexp.runtime.authority_lock import authority_locks
from qqtools.plugins.qexp.runtime.availability import (
    offer_deadlines,
    rebuild_deadline_indexes,
    remove_orphan_active_deadline,
    sync_deadline_index,
)
from qqtools.plugins.qexp.runtime.availability.offer_deadlines import earliest_active_offer_deadline
from qqtools.plugins.qexp.runtime.paths import shared_paths, task_path
from qqtools.plugins.qexp.runtime.resources.reservations import release as release_gpu_reservation
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.runtime.terminal_commit import TerminalTransition, commit_terminal_transition_locked
from qqtools.plugins.qexp.scheduling.offline_authority import cancel_task, fail_attempt
from tests.helpers.qexp.clock import set_offer_evaluation_time
from tests.helpers.qexp.scheduling import authorize_launch, claim_task

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _setup_project(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    create_group(cfg, "exp")
    change_worker(cfg, "exp", "g2", "add")
    return cfg


def _transition_task(cfg, task_id: str, state: str) -> None:
    if state == "failed":
        attempt = claim_task(cfg, task_id, [0])
        assert attempt is not None
        assert fail_attempt(cfg, task_id, attempt.attempt_id, attempt.current_fencing_token, "test_failure")
        return
    if state == "cancelled":
        assert cancel_task(cfg, task_id) is not None
        return
    if state == "running":
        attempt = claim_task(cfg, task_id, [0])
        assert attempt is not None
        return
    if state == "succeeded":
        attempt = claim_task(cfg, task_id, [0])
        assert attempt is not None
        assert authorize_launch(cfg, task_id, attempt.attempt_id, attempt.current_fencing_token)
        log = shared_attempt_log_path(cfg, task_id, attempt.attempt_id)
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_bytes(b"ok\n")
        task = load_task(cfg, task_id)
        with authority_locks(cfg, task):
            task = load_task(cfg, task_id)
            result = commit_terminal_transition_locked(
                cfg,
                task,
                TerminalTransition(
                    task_id=task_id,
                    attempt_id=attempt.attempt_id,
                    attempt_number=attempt.attempt_number,
                    fencing_token=attempt.current_fencing_token,
                    phase="succeeded",
                    reason="completed",
                    exit_code=0,
                    allowed_task_phases=frozenset({"running"}),
                    allowed_attempt_phases=frozenset({"claimed", "starting", "running"}),
                    claim_mode="active",
                ),
            )
            assert result.outcome == "committed"
        if result.reservation_id:
            release_gpu_reservation(cfg.runtime_root, result.reservation_id, "completed")
        return
    if state == "blocked":
        stored = load_task(cfg, task_id)
        stored.state["projection"] = "blocked"
        stored.state["reason"] = "test_blocked"
        save_task(cfg, stored)
        return
    raise AssertionError(f"unsupported state: {state}")


@pytest.mark.parametrize("state", ["succeeded", "failed", "cancelled", "running", "blocked"])
def test_sync_deadline_index_prunes_non_queued_spillover_tasks(tmp_path: Path, state: str) -> None:
    cfg = _setup_project(tmp_path)
    task = submit(
        cfg,
        ["echo", "ok"],
        group="exp",
        sharing_mode="spillover",
        offer_after_seconds=60,
    )
    index_path = shared_paths(cfg.shared_root)["offer_deadlines"] / f"{task.task_id}.json"
    active_path = index_path.resolve()
    assert index_path.is_symlink()
    assert active_path.is_file()
    assert earliest_active_offer_deadline(cfg) is not None

    _transition_task(cfg, task.task_id, state)
    stored = load_task(cfg, task.task_id)
    assert stored.state["projection"] == state
    assert stored.placement_runtime["queue_scope"] == "home"
    assert stored.placement_runtime["offer_eligible_at"]
    assert stored.placement_runtime["offer_clock_evidence"]

    sync_deadline_index(cfg, stored)

    assert not index_path.exists() and not index_path.is_symlink()
    assert not active_path.exists()
    assert earliest_active_offer_deadline(cfg) is None
    issues = {issue["code"] for issue in verify_integrity(cfg)["issues"]}
    assert "offer_deadline_index_missing" not in issues


@pytest.mark.parametrize("terminal_state", ["succeeded", "failed", "cancelled"])
def test_advance_due_offer_prunes_terminal_task_and_advances_to_queued_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    terminal_state: str,
) -> None:
    cfg = _setup_project(tmp_path)
    terminal_task = submit(
        cfg,
        ["echo", "terminal"],
        group="exp",
        sharing_mode="spillover",
        offer_after_seconds=0,
    )
    queued_task = submit(
        cfg,
        ["echo", "queued"],
        group="exp",
        sharing_mode="spillover",
        offer_after_seconds=0,
    )
    terminal_index = shared_paths(cfg.shared_root)["offer_deadlines"] / f"{terminal_task.task_id}.json"
    terminal_active = terminal_index.resolve()

    _transition_task(cfg, terminal_task.task_id, terminal_state)
    # Keep the stale deadline index intact before advance_due_offer runs.
    assert terminal_index.is_symlink()
    assert terminal_active.is_file()

    set_offer_evaluation_time(monkeypatch, cfg, queued_task.task_id)

    outcomes = [project_maintenance.advance_due_offer(cfg) for _ in range(3)]

    assert not terminal_index.exists() and not terminal_index.is_symlink()
    assert not terminal_active.exists()
    assert any(
        item.outcome == "noop" and item.reason == "task_not_queued" and item.task_id == terminal_task.task_id
        for item in outcomes
    )
    assert any(
        item.outcome == "offered" and item.reason == "offered" and item.task_id == queued_task.task_id
        for item in outcomes
    )
    assert load_task(cfg, queued_task.task_id).placement_runtime["queue_scope"] == "shared"
    assert project_maintenance.advance_due_offer(cfg) == project_maintenance.DueOfferProgress(
        "noop", "no_due_deadline", None
    )
    assert earliest_active_offer_deadline(cfg) is None


@pytest.mark.parametrize("scenario", ["missing", "terminal", "reindexed_future"])
def test_advance_due_offer_prunes_orphaned_active_deadline_without_flat_locator(
    tmp_path: Path,
    scenario: str,
) -> None:
    cfg = _setup_project(tmp_path)
    task = submit(
        cfg,
        ["echo", "orphan"],
        group="exp",
        sharing_mode="spillover",
        offer_after_seconds=0,
    )
    index_path = shared_paths(cfg.shared_root)["offer_deadlines"] / f"{task.task_id}.json"
    active_path = index_path.resolve()

    if scenario == "missing":
        index_path.unlink()
        task_path(cfg.shared_root, task.task_id).unlink()
        expected_reason = "task_missing"
    elif scenario == "terminal":
        _transition_task(cfg, task.task_id, "failed")
        index_path.unlink()
        expected_reason = "task_not_queued"
    else:
        # Move the task's real deadline far into the future and plant a stale
        # orphaned active file in an already-due past bucket.
        task_commands.share(cfg, task.task_id, after_seconds=3600 * 24 * 365)
        future_active = index_path.resolve()
        orphan_path = (
            shared_paths(cfg.shared_root)["offer_deadlines_active"]
            / cfg.machine_name
            / "2000010100"
            / f"{task.task_id}.json"
        )
        atomic_replace(orphan_path, {"offer_deadline": {"task_id": task.task_id}})
        active_path = orphan_path
        expected_reason = "elapsed_offer_unproven"

    progress = project_maintenance.advance_due_offer(cfg)
    assert progress.outcome == "noop"
    assert progress.task_id == task.task_id
    assert progress.reason == expected_reason
    assert not active_path.exists()
    assert project_maintenance.advance_due_offer(cfg) == project_maintenance.DueOfferProgress(
        "noop", "no_due_deadline", None
    )
    if scenario == "reindexed_future":
        assert index_path.is_symlink()
        assert future_active.is_file()


def test_reconcile_active_deadline_entry_serializes_concurrent_reschedule_in_same_bucket(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent reschedule into the same hour bucket cannot be unlinked as an orphan."""
    cfg = _setup_project(tmp_path)
    task = submit(
        cfg,
        ["echo", "race"],
        group="exp",
        sharing_mode="spillover",
        offer_after_seconds=0,
    )
    index_path = shared_paths(cfg.shared_root)["offer_deadlines"] / f"{task.task_id}.json"
    same_bucket_active = index_path.resolve()

    # Transition task to private (clearing index), then plant an orphaned active
    # record at the exact same hour-bucket pathname.
    task_commands.keep_local(cfg, task.task_id)
    assert not index_path.exists() and not index_path.is_symlink()
    atomic_replace(same_bucket_active, {"offer_deadline": {"task_id": task.task_id}})

    entered_sync = Event()
    release_sync = Event()
    reschedule_started = Event()
    reschedule_finished = Event()
    original_sync = offer_deadlines.sync_deadline_index

    def pause_inside_locked_reconcile(project_cfg, record):
        original_sync(project_cfg, record)
        if record.task_id == task.task_id and not entered_sync.is_set():
            entered_sync.set()
            assert release_sync.wait(timeout=5)

    monkeypatch.setattr(offer_deadlines, "sync_deadline_index", pause_inside_locked_reconcile)

    def run_reschedule() -> None:
        assert entered_sync.wait(timeout=5)
        reschedule_started.set()
        task_commands.share(cfg, task.task_id, after_seconds=0)
        reschedule_finished.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        advance_future = pool.submit(project_maintenance.advance_due_offer, cfg)
        reschedule_future = pool.submit(run_reschedule)
        assert reschedule_started.wait(timeout=5)
        # While reconcile_active_deadline_entry holds task_lock, reschedule must wait.
        assert not reschedule_finished.wait(timeout=0.1)
        release_sync.set()
        progress = advance_future.result(timeout=5)
        reschedule_future.result(timeout=5)

    assert progress.outcome == "noop"
    assert progress.task_id == task.task_id
    # After both serialized operations complete, the newly published deadline at
    # the same bucket path must remain intact with a valid flat locator.
    assert index_path.is_symlink()
    assert index_path.resolve() == same_bucket_active
    assert same_bucket_active.is_file()
    assert read_json(index_path)["offer_deadline"]["task_id"] == task.task_id


def test_remove_orphan_active_deadline_refuses_referenced_record_and_handles_missing_ancestors(
    tmp_path: Path,
) -> None:
    cfg = _setup_project(tmp_path)
    task = submit(
        cfg,
        ["echo", "live"],
        group="exp",
        sharing_mode="spillover",
        offer_after_seconds=60,
    )
    index_path = shared_paths(cfg.shared_root)["offer_deadlines"] / f"{task.task_id}.json"
    active_path = index_path.resolve()

    # Live task + live flat locator: must refuse deletion.
    assert remove_orphan_active_deadline(cfg, active_path) is False
    assert index_path.is_symlink()
    assert active_path.is_file()

    # Even if task truth is missing, a still-referenced flat locator must not be
    # left dangling by remove_orphan_active_deadline.
    task_path(cfg.shared_root, task.task_id).unlink()
    assert remove_orphan_active_deadline(cfg, active_path) is False
    assert active_path.is_file()

    # Removing the flat locator now allows orphan cleanup to succeed.
    index_path.unlink()
    assert remove_orphan_active_deadline(cfg, active_path) is True
    assert not active_path.exists()

    # Disappeared ancestor directories (offer_deadlines_active removed) must be
    # treated as an idempotent no-op rather than raising FileNotFoundError.
    active_root = shared_paths(cfg.shared_root)["offer_deadlines_active"]
    if active_root.exists():
        active_root.rmdir()
    assert offer_deadlines._unlink_active_deadline_path(cfg, active_path) is False


def test_rebuild_deadline_indexes_prunes_terminal_spillover_task_and_passes_doctor(tmp_path: Path) -> None:
    cfg = _setup_project(tmp_path)
    task = submit(
        cfg,
        ["echo", "done"],
        group="exp",
        sharing_mode="spillover",
        offer_after_seconds=3600,
    )
    index_path = shared_paths(cfg.shared_root)["offer_deadlines"] / f"{task.task_id}.json"
    active_path = index_path.resolve()
    _transition_task(cfg, task.task_id, "succeeded")

    rebuilt = rebuild_deadline_indexes(cfg)
    assert rebuilt >= 1
    assert not index_path.exists() and not index_path.is_symlink()
    assert not active_path.exists()

    verification = verify_integrity(cfg)
    while not verification["complete"]:
        verification = verify_integrity(cfg)
    assert verification["healthy"] is True, verification
    assert "offer_deadline_index_missing" not in {issue["code"] for issue in verification["issues"]}
