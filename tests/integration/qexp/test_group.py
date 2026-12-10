import json
import os
from contextlib import contextmanager
from pathlib import Path

import pytest

from qqtools.plugins.qexp import batch_submit, init_shared_root, submit
from qqtools.plugins.qexp.commands import group as group_commands
from qqtools.plugins.qexp.commands.group import change_worker, create_group, group_control, group_retry_failed
from qqtools.plugins.qexp.observer import list_group_machines, list_groups
from qqtools.plugins.qexp.runtime.paths import group_path
from qqtools.plugins.qexp.runtime.resources.reservations import reserve_admitted
from qqtools.plugins.qexp.runtime.store import read_json
from qqtools.plugins.qexp.scheduling.offline_authority import fail_attempt
from tests.helpers.qexp.scheduling import claim_task

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def test_group_membership_sequences_and_workers_are_authoritative(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    create_group(cfg, "exp")
    first = submit(cfg, ["echo", "one"], group="exp", sharing_mode="spillover")
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text("tasks:\n  - command: [echo, two]\n", encoding="utf-8")
    second = batch_submit(cfg, manifest, group="exp")[0]
    assert first.group_membership_sequence == 1
    assert second.group_membership_sequence == 2
    group = list_groups(cfg)[0]["group"]
    assert set(group["worker_set"]) == {"g1"}


def test_paused_group_accepts_new_queued_tasks(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    assert "admission_state" not in create_group(cfg, "exp")["group"]
    group_control(cfg, "exp", "pause")
    task = submit(cfg, ["echo", "two"], group="exp")
    assert task.state["projection"] == "queued"
    assert list_groups(cfg)[0]["group"]["dispatch_state"] == "paused"


def test_pause_and_resume_change_dispatch_epoch(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    create_group(cfg, "exp")
    submit(cfg, ["echo", "one"], group="exp")
    group_control(cfg, "exp", "pause")
    paused = list_groups(cfg)[0]["group"]
    assert paused["dispatch_state"] == "paused"
    assert paused["dispatch_epoch"] == 1
    from qqtools.plugins.qexp.runtime.project_activation import read_project_activation

    previous = read_project_activation(cfg.shared_root)
    group_control(cfg, "exp", "resume")
    assert previous != read_project_activation(cfg.shared_root)
    assert list_groups(cfg)[0]["group"]["dispatch_state"] == "active"


def test_group_worker_role_and_limit_change_is_epoch_linearized(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    create_group(cfg, "exp")

    added = change_worker(cfg, "exp", "g2", "add", role="borrow", gpu_limit_gpus=2, has_gpu_limit=True)
    worker = added["group"]["worker_set"]["g2"]
    assert worker["state"] == "active"
    assert worker["scheduling_role"] == "borrow"
    assert worker["gpu_limit_gpus"] == 2
    epoch = added["group"]["worker_set_epoch"]

    updated = change_worker(cfg, "exp", "g2", "set", gpu_limit_gpus=1, has_gpu_limit=True)
    assert updated["group"]["worker_set"]["g2"]["gpu_limit_gpus"] == 1
    assert updated["group"]["worker_set_epoch"] == epoch + 1

    primary = change_worker(cfg, "exp", "g2", "set", role="primary")
    assert primary["group"]["worker_set"]["g2"]["state"] == "active"
    assert primary["group"]["worker_set"]["g2"]["gpu_limit_gpus"] == 1


def test_group_worker_set_accepts_primary_gpu_limit(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    create_group(cfg, "exp")

    group = change_worker(cfg, "exp", "g2", "add", role="primary", gpu_limit_gpus=1, has_gpu_limit=True)
    assert group["group"]["worker_set"]["g2"]["gpu_limit_gpus"] == 1


def test_group_retry_missing_group_is_an_error(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")

    with pytest.raises(FileNotFoundError):
        group_retry_failed(cfg, "missing")


def test_group_retry_does_not_expand_to_members_added_after_selection(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    create_group(cfg, "exp")
    first = submit(cfg, ["echo", "first"], group="exp")
    first_attempt = claim_task(cfg, first.task_id, [0])
    assert first_attempt is not None
    assert fail_attempt(cfg, first.task_id, first_attempt.attempt_id, first_attempt.current_fencing_token, "failed")

    real_group_writer_lock = group_commands.group_record_writer_lock
    lock_calls = 0

    @contextmanager
    def racing_group_writer_lock(*args, **kwargs):
        nonlocal lock_calls
        lock_calls += 1
        with real_group_writer_lock(*args, **kwargs) as acquired:
            yield acquired
        if lock_calls == 2:
            late = submit(cfg, ["echo", "late"], group="exp")
            late_attempt = claim_task(cfg, late.task_id, [0])
            assert late_attempt is not None
            assert fail_attempt(
                cfg, late.task_id, late_attempt.attempt_id, late_attempt.current_fencing_token, "late_failure"
            )

    monkeypatch.setattr(group_commands, "group_record_writer_lock", racing_group_writer_lock)

    result = group_retry_failed(cfg, "exp")

    assert result["retried_task_ids"] == [first.task_id]
    assert result["retried_count"] == 1
    assert result["skipped"] == {"blocked": [], "orphaned": [], "other": []}


def test_group_retry_classifies_selected_failure_changed_before_application(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    create_group(cfg, "exp")
    task = submit(cfg, ["echo", "failure"], group="exp")
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert fail_attempt(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token, "failed")

    real_group_writer_lock = group_commands.group_record_writer_lock
    real_task_retry = group_commands.retry
    lock_calls = 0

    @contextmanager
    def racing_group_writer_lock(*args, **kwargs):
        nonlocal lock_calls
        lock_calls += 1
        with real_group_writer_lock(*args, **kwargs) as acquired:
            yield acquired
        if lock_calls == 2:
            real_task_retry(cfg, task.task_id)

    monkeypatch.setattr(group_commands, "group_record_writer_lock", racing_group_writer_lock)

    result = group_retry_failed(cfg, "exp")

    assert result["retried_task_ids"] == []
    assert result["retried_count"] == 0
    assert result["skipped"] == {"blocked": [], "orphaned": [], "other": [task.task_id]}


def test_group_machine_usage_includes_unexpired_provisional_reservation(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    create_group(cfg, "exp")
    change_worker(cfg, "exp", "g1", "set", role="borrow", gpu_limit_gpus=1, has_gpu_limit=True)
    reserve_admitted(
        cfg.runtime_root,
        "task-1",
        [0],
        project_id="project",
        group_name="exp",
        machine_name="g1",
        gpu_limit_gpus=1,
        worker_scheduling_role="borrow",
        shared_root=str(cfg.shared_root),
        group_worker_set_epoch=1,
        worker_state_epoch=1,
    )

    machine = list_group_machines(cfg, "exp", reservation_runtime_root=cfg.runtime_root)

    assert machine["machines"][0]["gpu_usage"] == 1
    assert machine["machines"][0]["state"] == "full"


@pytest.mark.parametrize("damage", [None, "locator", "symlink", "fifo"])
def test_group_retry_uses_complete_coverage_or_falls_back_without_duplicate_selection(tmp_path, monkeypatch, damage):
    from qqtools.plugins.qexp.runtime.group_discovery.coverage import GroupCoverage
    from qqtools.plugins.qexp.runtime.paths import attempt_path, shared_paths
    from tests.helpers.qexp_discovery import discover_group, isolated_group

    cfg = isolated_group(tmp_path, tail=0)
    failed = submit(cfg, ["false"], task_id="faed5d280000", group="experiment")
    running = submit(cfg, ["true"], task_id="rnnngc071000", group="experiment")
    for t, gpu in ((failed, 0), (running, 1)):
        att = claim_task(cfg, t.task_id, [gpu])
        assert att is not None
        if t is failed:
            assert fail_attempt(cfg, t.task_id, att.attempt_id, att.current_fencing_token, "failure")
    unrelated = submit(cfg, ["true"], task_id="nreatedc2700")
    # Populate unrelated Task files so the sparse Group takes the indexed path.
    for num in range(160):
        unrelated.task_id = f"unrelated-{num}"
        path = shared_paths(cfg.shared_root)["tasks"] / f"{unrelated.task_id}.json"
        path.write_text(json.dumps(unrelated.to_dict()), encoding="utf-8")
    discover_group(cfg)
    coverage = GroupCoverage(cfg.shared_root, "experiment")
    assert coverage.status().is_complete
    if damage == "locator":
        (coverage.directory / "members" / "2.json").unlink()
    elif damage in ("symlink", "fifo"):
        path = shared_paths(cfg.shared_root)["tasks"] / "faed5d280000.json"
        target = path.rename(tmp_path / "parked-task.json")
        if damage == "symlink":
            path.symlink_to(target)
        else:
            os.mkfifo(path)
    scans = []
    original_iter = group_commands.iter_json

    def counted(path):
        if path == shared_paths(cfg.shared_root)["tasks"]:
            scans.append(path)
        return original_iter(path)

    original_read = group_commands.read_json
    forbidden_attempt = attempt_path(cfg.shared_root, running.task_id, 1)

    def read(path):
        assert path != forbidden_attempt
        return original_read(path)

    monkeypatch.setattr(group_commands, "iter_json", counted)
    monkeypatch.setattr(group_commands, "read_json", read)
    result = group_retry_failed(cfg, "experiment")
    assert result["retried_task_ids"] == ([] if damage in ("symlink", "fifo") else ["faed5d280000"])
    assert result["skipped"] == {"blocked": [], "orphaned": [], "other": ["rnnngc071000"]}
    assert len(scans) == int(damage == "locator")


def test_group_retry_rejects_new_failed_attempt_at_retry_boundary(tmp_path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    create_group(cfg, "exp")
    task = submit(cfg, ["false"], group="exp")

    def fail_current():
        att = claim_task(cfg, task.task_id, [0])
        assert att is not None
        assert fail_attempt(cfg, task.task_id, att.attempt_id, att.current_fencing_token, "failure")

    fail_current()
    from qqtools.plugins.qexp.commands import task as task_commands

    reserve_generation = task_commands.reserve_ready_generation

    def racing_reserve(*args, **kwargs):
        monkeypatch.setattr(task_commands, "reserve_ready_generation", reserve_generation)
        group_commands.retry(cfg, task.task_id)
        fail_current()
        return reserve_generation(*args, **kwargs)

    monkeypatch.setattr(task_commands, "reserve_ready_generation", racing_reserve)
    result = group_retry_failed(cfg, "exp")
    assert result["retried_count"] == 0
    assert result["skipped"]["other"] == [task.task_id]
