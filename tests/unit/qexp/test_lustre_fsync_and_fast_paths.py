"""Unit tests for Lustre metadata I/O reduction fast paths and fsync hygiene."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp import layout, machine_state, observer
from qqtools.plugins.qexp.infrastructure import filesystem
from qqtools.plugins.qexp.machine_config import init_shared_root
from qqtools.plugins.qexp.runtime import project_activation, project_format, store
from qqtools.plugins.qexp.runtime.observation import projection
from qqtools.plugins.qexp.runtime.paths import machine_path
from qqtools.plugins.qexp.runtime.records import TaskRecord, TaskSpec
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task


def _make_task(task_id: str = "task-001", *, phase: str = "queued", group_name: str | None = None) -> TaskRecord:
    task = TaskRecord.new_ranked(
        task_id=task_id,
        machine="gpu-1",
        spec=TaskSpec(command=["echo", "hi"], working_directory="/tmp", requested_gpus=1),
        queue_rank=1,
        group_name=group_name,
    )
    task.state["projection"] = phase
    return task


def test_directory_sync_batch_deduplicates_and_enforces_mutation_fence(tmp_path: Path, monkeypatch):
    synced: list[Path] = []
    fence_checks: list[str] = []

    def fake_fsync_directory(path: Path, *, before_fsync=None) -> None:
        if before_fsync is not None:
            before_fsync()
        synced.append(path)

    monkeypatch.setattr(store, "fsync_directory", fake_fsync_directory)
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()

    with store.fenced_mutations(tmp_path, lambda: fence_checks.append("checked")):
        with store.DirectorySyncBatch() as batch:
            batch.add(dir_b)
            batch.add(dir_a)
            batch.add(dir_b)

    assert synced == [dir_a, dir_b]
    # Checked before open and before fsync for each unique directory.
    assert len(fence_checks) == 4


def test_atomic_replace_advisory_skips_fsync_and_checks_fence(tmp_path: Path, monkeypatch):
    fsync_calls = 0

    def fail_fsync(_fd: int) -> None:
        nonlocal fsync_calls
        fsync_calls += 1
        raise AssertionError("advisory replace must not call os.fsync")

    monkeypatch.setattr(os, "fsync", fail_fsync)
    fence_checks: list[str] = []
    target = tmp_path / "advisory.json"

    with store.fenced_mutations(tmp_path, lambda: fence_checks.append("fenced")):
        store.atomic_replace_advisory(target, {"ok": True})

    assert fsync_calls == 0
    assert len(fence_checks) == 2
    assert store.read_json(target) == {"ok": True}


def test_project_format_exports_match_layout(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    assert project_format.project_id(cfg.shared_root) == layout.project_id(cfg.shared_root)
    assert project_format.read_schema_version(cfg) == layout.read_schema_version(cfg)
    project_format.validate_project_format(cfg)


def test_save_task_unchanged_phase_and_group_short_circuits_observation_and_outbox(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = _make_task("task-fast-1", phase="queued")
    save_task(cfg, task)
    original_phase_changed_at = task.state["phase_changed_at"]

    # Mark observation state dirty=True before the unchanged-phase save and ensure it stays dirty=True.
    state = projection.read_state(cfg)
    assert state is not None
    state["dirty"] = True
    projection.write_state(cfg, state)

    def fail_publish(*_args, **_kwargs):
        raise AssertionError("publish_task must be short-circuited when (phase, group_name) is unchanged")

    monkeypatch.setattr(projection, "publish_task", fail_publish)

    fence_hits = 0

    def fence() -> None:
        nonlocal fence_hits
        fence_hits += 1

    task.meta["revision"] += 1
    task.state["reason"] = "lease_renewed"
    save_task(cfg, task, mutation_fence=fence)

    reloaded = load_task(cfg, task.task_id)
    assert reloaded.meta["revision"] == task.meta["revision"]
    assert reloaded.state["reason"] == "lease_renewed"
    assert reloaded.state["phase_changed_at"] == original_phase_changed_at
    assert fence_hits > 0
    state_after = projection.read_state(cfg)
    assert state_after is not None and state_after["dirty"] is True


def test_save_task_unchanged_phase_still_publishes_task_ready_activation(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = _make_task("task-ready-1", phase="queued")
    task.ready_generation = 1
    save_task(cfg, task)

    checkpoint_before = project_activation.read_project_activation(cfg.shared_root)
    assert checkpoint_before is not None
    seq_before = checkpoint_before["project_activation"]["sequence"]

    monkeypatch.setattr(
        projection,
        "publish_task",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should short-circuit")),
    )
    task.meta["revision"] += 1
    save_task(cfg, task)

    checkpoint_after = project_activation.read_project_activation(cfg.shared_root)
    assert checkpoint_after is not None
    assert checkpoint_after["project_activation"]["sequence"] == seq_before + 1
    assert checkpoint_after["project_activation"]["reason"] == "task_ready"


def test_save_task_phase_change_invokes_publish_task(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = _make_task("task-phase-1", phase="queued")
    save_task(cfg, task)

    called: list[str] = []
    original_publish = projection.publish_task

    def spy_publish(c, t, write_truth, *, stage_truth=None):
        assert stage_truth is None
        called.append(t.task_id)
        return original_publish(c, t, write_truth, stage_truth=stage_truth)

    monkeypatch.setattr(projection, "publish_task", spy_publish)
    task.state["projection"] = "claimed"
    task.meta["revision"] += 1
    save_task(cfg, task)

    assert called == ["task-phase-1"]


def test_project_activation_skips_ancestor_fsync_when_directories_exist(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    with project_activation.project_activation_transaction(cfg, "seed"):
        pass

    synced_dirs: list[Path] = []
    original_fsync_directory = filesystem.fsync_directory

    def spy_fsync_directory(path: Path, *, before_fsync=None) -> None:
        synced_dirs.append(path)
        original_fsync_directory(path, before_fsync=before_fsync)

    monkeypatch.setattr(store, "fsync_directory", spy_fsync_directory)

    with project_activation.project_activation_transaction(cfg, "second"):
        pass

    # Existing ancestor directories (operations/ and shared_root) must not be re-fsynced.
    assert cfg.shared_root not in synced_dirs
    assert (cfg.shared_root / "operations") not in synced_dirs


def test_machine_snapshots_idle_cadence_stays_fresh_and_never_fsyncs(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    start = datetime(2026, 9, 18, 10, 0, 0, tzinfo=timezone.utc)
    current_now = [start]

    class _FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return current_now[0] if tz is None else current_now[0].astimezone(tz)

    monkeypatch.setattr(observer, "datetime", _FrozenDateTime)

    writes: list[str] = []
    original_advisory = store.atomic_replace_advisory

    def spy_advisory(path: Path, value: dict) -> None:
        writes.append(path.name)
        original_advisory(path, value)

    monkeypatch.setattr(store, "atomic_replace_advisory", spy_advisory)

    kwargs = dict(
        instance_id="agent-idle",
        pid=1001,
        agent_mode="daemon",
        observed_state="active",
        active_attempt_ids=[],
        visible_gpu_ids=[0, 1],
        reserved_gpu_ids=[],
        heartbeat_interval_seconds=5.0,
        started_at=start.isoformat().replace("+00:00", "Z"),
        idle_since_at=start.isoformat().replace("+00:00", "Z"),
    )

    machine_record_path = machine_path(cfg.shared_root, "gpu-1")
    for seconds in range(0, 65, 5):
        current_now[0] = start + timedelta(seconds=seconds)
        iso_now = current_now[0].isoformat().replace("+00:00", "Z")
        machine_state.publish_machine_snapshots(cfg, observed_at=iso_now, **kwargs)
        view = observer._machine_view(cfg, machine_record_path)
        assert view["state"]["freshness"] == "fresh", f"stale at t={seconds}s"

    # gpu.json and summary.json are written only once across all 13 ticks (t=0..60s).
    assert writes.count("gpu.json") == 1
    assert writes.count("summary.json") == 1
    # agent.json refreshes at 0, 10, 20, 30, 40, 50, 60 (7 writes instead of 13).
    assert writes.count("agent.json") == 7


def test_shared_machine_stop_snapshot_holds_write_guard_continuously(tmp_path: Path):
    from contextlib import contextmanager

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    guard_entries = 0

    @contextmanager
    def guard():
        nonlocal guard_entries
        guard_entries += 1
        yield True

    assert (
        machine_state.publish_shared_machine_snapshots(
            cfg,
            shared_write_guard=guard,
            instance_id="agent-1",
            pid=123,
            agent_mode="daemon",
            observed_state="active",
            active_attempt_ids=[],
            visible_gpu_ids=[0],
            reserved_gpu_ids=[],
            heartbeat_interval_seconds=5.0,
            started_at="2026-09-18T10:00:00Z",
            idle_since_at=None,
            observed_at="2026-09-18T10:00:00Z",
        )
        is True
    )
    assert guard_entries == 1

    guard_entries = 0
    assert (
        machine_state.publish_shared_machine_stop_snapshot(
            cfg,
            shared_write_guard=guard,
            instance_id="agent-1",
            pid=123,
            agent_mode="daemon",
            visible_gpu_ids=[0],
            reserved_gpu_ids=[],
            heartbeat_interval_seconds=5.0,
            started_at="2026-09-18T10:00:00Z",
            idle_since_at=None,
            stop_reason="shutdown",
        )
        is True
    )
    assert guard_entries == 1


def test_subsecond_heartbeat_interval_never_flaps_stale_under_whole_second_truncation(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    base = datetime(2026, 9, 18, 10, 0, 0, 100_000, tzinfo=timezone.utc)
    current_now = [base]

    class _FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return current_now[0] if tz is None else current_now[0].astimezone(tz)

    monkeypatch.setattr(observer, "datetime", _FrozenDateTime)
    machine_record_path = machine_path(cfg.shared_root, "gpu-1")
    kwargs = dict(
        instance_id="agent-fast",
        pid=2002,
        agent_mode="daemon",
        observed_state="active",
        active_attempt_ids=[],
        visible_gpu_ids=[0],
        reserved_gpu_ids=[],
        heartbeat_interval_seconds=0.4,
        started_at="2026-09-18T10:00:00Z",
        idle_since_at="2026-09-18T10:00:00Z",
    )

    for step in range(6):
        current_now[0] = base + timedelta(milliseconds=400 * step)
        truncated_iso = current_now[0].replace(microsecond=0).isoformat().replace("+00:00", "Z")
        machine_state.publish_machine_snapshots(cfg, observed_at=truncated_iso, **kwargs)
        view = observer._machine_view(cfg, machine_record_path)
        assert view["state"]["freshness"] == "fresh", f"stale at step={step}"
