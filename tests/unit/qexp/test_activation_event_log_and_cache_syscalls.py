"""Unit and syscall-count tests for project activation, event log, and local cache."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest

from qqtools.plugins.qexp.machine_config import init_shared_root
from qqtools.plugins.qexp.runtime import project_activation
from qqtools.plugins.qexp.runtime.observation import event_log, local_cache, projection
from qqtools.plugins.qexp.runtime.records import TaskRecord, TaskSpec
from qqtools.plugins.qexp.runtime.tasks import save_task


def _make_event(task_id: str, *, phase: str = "queued", rev: int = 1) -> dict:
    return {
        "op": "upsert",
        "task_id": task_id,
        "submission_operation_id": f"sub-{task_id}",
        "created_at": "2026-12-11T00:00:00Z",
        "task_revision": rev,
        "permanent": False,
        "group_name": None,
        "name": task_id,
        "phase": phase,
        "phase_changed_at": "2026-12-11T00:00:00Z",
    }


def test_project_activation_clean_commit_and_crash_recovery_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    # Seed initial transaction so directories and checkpoint exist.
    with project_activation.project_activation_transaction(cfg, "seed"):
        pass

    read_calls: list[tuple[Path, bool]] = []
    real_read_regular = project_activation._read_regular_json

    def spy_read(path: Path):
        try:
            res = real_read_regular(path)
        except FileNotFoundError:
            read_calls.append((path, False))
            raise
        read_calls.append((path, True))
        return res

    with monkeypatch.context() as patch:
        patch.setattr(project_activation, "_read_regular_json", spy_read)
        with project_activation.project_activation_transaction(cfg, "steady"):
            pass

    # Clean commit only reads checkpoint + checkpoint event + pending(absent) on entry:
    # zero write-then-readback on the new event and zero post-body re-reads.
    current_state = project_activation.read_project_activation(cfg.shared_root)["project_activation"]
    steady_seq = current_state["sequence"]
    steady_event = project_activation.activation_event_path(cfg.shared_root, current_state["epoch"], steady_seq)
    assert (steady_event, True) not in read_calls
    assert (project_activation.activation_checkpoint_path(cfg.shared_root), True) in read_calls
    assert (
        sum(1 for p, ok in read_calls if ok and p == project_activation.activation_checkpoint_path(cfg.shared_root))
        == 1
    )

    # Verify crash between checkpoint.json replace and unlink(pending.json) preserves recovery & never trips _assert_no_orphan_event.

    def crash_before_unlink(root: Path, *, before_write=None):
        raise RuntimeError("simulated crash after checkpoint replace before unlink(pending)")

    with monkeypatch.context() as patch:
        patch.setattr(project_activation, "_remove_pending", crash_before_unlink)
        with pytest.raises(RuntimeError, match="simulated crash after checkpoint replace"):
            with project_activation.project_activation_transaction(cfg, "crash_unlink"):
                pass

    # Pending still exists alongside updated checkpoint; recovery cleans it up safely without orphan error.
    assert project_activation.activation_pending_path(cfg.shared_root).exists()

    def reject_rewrite(path, value):
        pytest.fail(f"Recovery rewrote an already committed journal record at {path}")

    with monkeypatch.context() as patch:
        patch.setattr(project_activation, "atomic_replace", reject_rewrite)
        recovered = project_activation.recover_project_activation(cfg.shared_root)
    assert recovered is not None
    assert recovered["project_activation"]["sequence"] == steady_seq + 1
    assert not project_activation.activation_pending_path(cfg.shared_root).exists()

    # An exception requires fresh durable evidence, even after a successful prepare.
    read_calls.clear()
    with monkeypatch.context() as patch:
        patch.setattr(project_activation, "_read_regular_json", spy_read)
        with pytest.raises(ValueError, match="body boom"):
            with project_activation.project_activation_transaction(cfg, "body_fail"):
                raise ValueError("body boom")
    assert read_calls.count((project_activation.activation_checkpoint_path(cfg.shared_root), True)) == 2
    assert (project_activation.activation_pending_path(cfg.shared_root), True) in read_calls
    assert (
        project_activation.read_project_activation(cfg.shared_root)["project_activation"]["sequence"] == steady_seq + 2
    )


def test_project_activation_compaction_skips_triple_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    monkeypatch.setattr(project_activation, "_COMPACTION_BATCH", 10)
    for idx in range(3):
        with project_activation.project_activation_transaction(cfg, f"step_{idx}"):
            pass
    monkeypatch.setattr(project_activation, "_COMPACTION_BATCH", 4)

    checkpoint = project_activation.read_project_activation(cfg.shared_root)
    assert checkpoint is not None
    assert checkpoint["project_activation"]["sequence"] == 4
    project_id = project_activation.read_project_id(cfg.shared_root)

    # Trigger compaction on sequence 4 with a spy counting event reads and ensuring _finish_compaction_deletion_locked is not called.
    read_events = 0
    real_read_regular = project_activation._read_regular_json

    def spy_read(path: Path):
        nonlocal read_events
        if path.parent.name != "project-activation-v1":
            read_events += 1
        return real_read_regular(path)

    monkeypatch.setattr(project_activation, "_read_regular_json", spy_read)
    monkeypatch.setattr(
        project_activation,
        "_finish_compaction_deletion_locked",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("clean compaction must not re-scan deleted prefix")),
    )
    result = project_activation._compact_activation_locked(cfg.shared_root, project_id, checkpoint)
    assert result is not None
    assert result["project_activation_snapshot"]["previous_floor_sequence"] == 4
    assert result["project_activation_snapshot"]["floor_sequence"] == 4
    # Only 1 validation pass (4 event reads), not 2 or 3 passes.
    assert read_events == 4


def test_event_log_append_fast_path_rotation_partial_write_and_missing_epoch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    event_log._LAST_WRITTEN_SEGMENT.clear()
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    state = projection.read_state(cfg)
    assert state is not None
    epoch = state["generation"]

    # First append populates _LAST_WRITTEN_SEGMENT; second append skips scandir, _repair_torn_eof_locked, stream_dir.mkdir, and stream_dir.lstat.
    seq1, off1 = event_log.append_events(cfg, epoch, [_make_event("t1")])
    assert seq1 == 1 and off1 > 0

    stream_dir = event_log.machine_stream_dir(cfg, epoch, cfg.machine_name)
    stream_dir_mkdir_calls = 0
    stream_dir_lstat_calls = 0
    real_path_mkdir = Path.mkdir
    real_path_lstat = Path.lstat

    def spy_path_mkdir(self: Path, *args, **kwargs):
        nonlocal stream_dir_mkdir_calls
        if self == stream_dir:
            stream_dir_mkdir_calls += 1
        return real_path_mkdir(self, *args, **kwargs)

    def spy_path_lstat(self: Path, *args, **kwargs):
        nonlocal stream_dir_lstat_calls
        if self == stream_dir:
            stream_dir_lstat_calls += 1
        return real_path_lstat(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "mkdir", spy_path_mkdir)
        patch.setattr(Path, "lstat", spy_path_lstat)
        patch.setattr(
            event_log,
            "_list_segment_seqs",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("warm append must skip scandir")),
        )
        patch.setattr(
            event_log,
            "_repair_torn_eof_locked",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("warm append must skip tail repair")),
        )
        seq2, off2 = event_log.append_events(cfg, epoch, [_make_event("t2")])
    assert seq2 == 1 and off2 > off1
    assert stream_dir_mkdir_calls == 0
    assert stream_dir_lstat_calls == 0

    # Simulated compact_epoch rotating 1 -> 2 AND unlinking 1 between two appends from same worker process.
    event_log.compact_epoch(cfg, epoch, retain_segments=0)
    seg1_path = event_log.segment_path(cfg, epoch, cfg.machine_name, 1)
    assert not seg1_path.exists()
    seq3, off3 = event_log.append_events(cfg, epoch, [_make_event("t3")])
    assert seq3 == 2 and off3 > 0
    assert not seg1_path.exists()

    # Simulated partial write / OSError invalidates _LAST_WRITTEN_SEGMENT so next append runs _repair_torn_eof_locked.
    seg2_path = event_log.segment_path(cfg, epoch, cfg.machine_name, 2)

    def partial_write_crash(fd: int, data: bytes) -> None:
        os.write(fd, data[:5])
        raise OSError("simulated partial write")

    with monkeypatch.context() as patch:
        patch.setattr(event_log, "_write_all", partial_write_crash)
        with pytest.raises(OSError, match="simulated partial write"):
            event_log.append_events(cfg, epoch, [_make_event("t4")])

    assert (cfg.shared_root, epoch, cfg.machine_name) not in event_log._LAST_WRITTEN_SEGMENT
    repair_calls = 0
    real_repair = event_log._repair_torn_eof_locked

    def spy_repair(path: Path) -> int:
        nonlocal repair_calls
        repair_calls += 1
        return real_repair(path)

    with monkeypatch.context() as patch:
        patch.setattr(event_log, "_repair_torn_eof_locked", spy_repair)
        seq4, off4 = event_log.append_events(cfg, epoch, [_make_event("t5")])
    assert repair_calls == 1
    assert seq4 == 2
    frames, _end, truncated = event_log.read_segment_frames(seg2_path, 0)
    assert not truncated
    assert [ev["task_id"] for _off, ev in frames] == ["t3", "t5"]

    # Bounded LRU eviction at 256 entries.
    event_log._LAST_WRITTEN_SEGMENT.clear()
    for i in range(260):
        event_log._set_cached_segment((cfg.shared_root, epoch, f"m-{i}"), (1, 1, i, 10, 10))
    assert len(event_log._LAST_WRITTEN_SEGMENT) == 256
    assert (cfg.shared_root, epoch, "m-0") not in event_log._LAST_WRITTEN_SEGMENT

    # Simulated missing/retired streams_dir(epoch) must raise FileNotFoundError and degrade via projection without recreating epoch dir.
    retired_streams = event_log.streams_dir(cfg, epoch)
    for child in retired_streams.rglob("*"):
        if child.is_file():
            child.unlink()
    for child in sorted(retired_streams.rglob("*"), reverse=True):
        if child.is_dir():
            child.rmdir()
    retired_streams.rmdir()
    task = TaskRecord.new_ranked(
        task_id="t-retired",
        machine="gpu-1",
        spec=TaskSpec(command=["echo", "x"], working_directory="/tmp", requested_gpus=1),
        queue_rank=1,
    )
    save_task(cfg, task)
    assert not retired_streams.exists()
    obs_state = projection.read_state(cfg)
    assert obs_state is not None and obs_state["state"] == "degraded" and obs_state["dirty"] is True


def test_local_cache_lock_free_warm_sync_closed_segments_and_torn_eof_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    event_log._LAST_WRITTEN_SEGMENT.clear()
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    state = projection.read_state(cfg)
    assert state is not None
    epoch = state["generation"]

    # Create segment 1, compact with retain_segments=2 so segment 1 stays as a closed segment (< max_seq=2),
    # and append to segment 2.
    event_log.append_events(cfg, epoch, [_make_event("t1")])
    event_log.compact_epoch(cfg, epoch, retain_segments=2)
    event_log.append_events(cfg, epoch, [_make_event("t2")])

    with local_cache.LocalObservationCache(cfg) as cache:
        wm1 = cache.sync(epoch)
        closed_rows = cache._conn.execute(
            "SELECT epoch, machine_name, segment_seq, byte_size FROM closed_segment_sizes"
        ).fetchall()
        # Only closed segment 1 (< max_seq=2) is cached; active segment 2 is never cached.
        assert len(closed_rows) == 1
        assert closed_rows[0][:3] == (epoch, cfg.machine_name, 1)

        # Warm unchanged sync must acquire 0 compaction_lock flocks and never lstat closed segment 1.
        seg1_path = event_log.segment_path(cfg, epoch, cfg.machine_name, 1)
        real_lstat = Path.lstat
        lstat_paths: list[Path] = []

        def spy_lstat(self: Path):
            lstat_paths.append(self)
            return real_lstat(self)

        with monkeypatch.context() as patch:
            patch.setattr(
                local_cache,
                "shared",
                lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("warm sync must not acquire compaction_lock")),
            )
            patch.setattr(Path, "lstat", spy_lstat)
            wm2 = cache.sync(epoch)
        assert wm2 == wm1
        assert seg1_path not in lstat_paths

    # Reopening warm cache skips DDL statements via PRAGMA user_version.
    executescript_calls = 0
    real_connect = sqlite3.connect

    class _SpyConn:
        def __init__(self, inner):
            self._inner = inner

        def executescript(self, sql: str):
            nonlocal executescript_calls
            executescript_calls += 1
            return self._inner.executescript(sql)

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

    with monkeypatch.context() as patch:
        patch.setattr(local_cache.sqlite3, "connect", lambda *a, **kw: _SpyConn(real_connect(*a, **kw)))
        with local_cache.LocalObservationCache(cfg) as cache2:
            assert executescript_calls == 0
            assert cache2._conn.execute("PRAGMA user_version").fetchone()[0] == local_cache._CACHE_SCHEMA_VERSION

    # Append a torn EOF tail to active segment 2: must NOT cache segment 2 and must keep syncing safely.
    seg2_path = event_log.segment_path(cfg, epoch, cfg.machine_name, 2)
    with seg2_path.open("ab") as handle:
        handle.write(b"10 deadbeef ")
    with local_cache.LocalObservationCache(cfg) as cache:
        cache.sync(epoch)
        cached_seqs = {
            row[0]
            for row in cache._conn.execute(
                "SELECT segment_seq FROM closed_segment_sizes WHERE epoch = ?",
                (epoch,),
            )
        }
        assert 2 not in cached_seqs

    # Concurrent compact_epoch unlinking old segments during lock-free probe falls back cleanly to shared lock.
    with local_cache.LocalObservationCache(cfg) as cache:
        shared_lock_calls = 0
        real_shared = local_cache.shared

        def spy_shared(*args, **kwargs):
            nonlocal shared_lock_calls
            shared_lock_calls += 1
            return real_shared(*args, **kwargs)

        def race_compute(*args, **kwargs):
            if shared_lock_calls == 0:
                raise FileNotFoundError("simulated concurrent segment unlink")
            return event_log.compute_stream_watermark(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(local_cache, "shared", spy_shared)
            patch.setattr(local_cache, "compute_stream_watermark", race_compute)
            wm_fallback = cache.sync(epoch)
        assert shared_lock_calls == 1
        assert wm_fallback > 0

        # Epoch change prunes old epoch rows from closed_segment_sizes.
        new_epoch = "b" * 32
        event_log.initialize_epoch(cfg, new_epoch)
        event_log.append_events(cfg, new_epoch, [_make_event("t-new")])
        event_log.compact_epoch(cfg, new_epoch, retain_segments=2)
        event_log.append_events(cfg, new_epoch, [_make_event("t-new-2")])
        cache.sync(new_epoch)
        epochs_in_table = {
            row[0] for row in cache._conn.execute("SELECT DISTINCT epoch FROM closed_segment_sizes").fetchall()
        }
        assert epochs_in_table == {new_epoch}


def test_current_stream_watermark_scans_streams_before_snapshots_and_raises_enoent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    state = projection.read_state(cfg)
    assert state is not None
    epoch = state["generation"]
    event_log.append_events(cfg, epoch, [_make_event("t1")])

    order: list[str] = []
    real_list_streams = event_log.list_machine_streams
    real_list_snaps = event_log._list_snapshot_seqs

    def spy_streams(*a, **kw):
        order.append("streams")
        return real_list_streams(*a, **kw)

    def spy_snaps(*a, **kw):
        order.append("snapshots")
        return real_list_snaps(*a, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(event_log, "list_machine_streams", spy_streams)
        patch.setattr(event_log, "_list_snapshot_seqs", spy_snaps)
        event_log.current_stream_watermark(cfg, epoch)
    assert order == ["streams", "snapshots"]

    # Must propagate FileNotFoundError instead of swallowing it when a segment disappears mid-scan.
    monkeypatch.setattr(event_log, "list_machine_streams", lambda *_a, **_kw: [(cfg.machine_name, [99])])
    with pytest.raises(FileNotFoundError):
        event_log.current_stream_watermark(cfg, epoch)


def test_end_to_end_syscall_counting_harness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Measure os.replace, os.fsync, os.lstat, os.scandir, fcntl.flock, and store.read_json counts."""
    import fcntl

    from qqtools.plugins.qexp.runtime import locks, store

    event_log._LAST_WRITTEN_SEGMENT.clear()
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    state = projection.read_state(cfg)
    assert state is not None
    epoch = state["generation"]

    counts: dict[str, int] = {"replace": 0, "fsync": 0, "lstat": 0, "scandir": 0, "flock": 0, "read_json": 0}
    real_replace = os.replace
    real_fsync = os.fsync
    real_os_lstat = os.lstat
    real_path_lstat = Path.lstat
    real_scandir = os.scandir
    real_flock = fcntl.flock
    real_read_json = store.read_json

    def spy_replace(src, dst, *args, **kwargs):
        counts["replace"] += 1
        return real_replace(src, dst, *args, **kwargs)

    def spy_fsync(fd):
        counts["fsync"] += 1
        return real_fsync(fd)

    def spy_os_lstat(path, *args, **kwargs):
        counts["lstat"] += 1
        return real_os_lstat(path, *args, **kwargs)

    def spy_path_lstat(self: Path):
        counts["lstat"] += 1
        return real_path_lstat(self)

    def spy_scandir(path="."):
        counts["scandir"] += 1
        return real_scandir(path)

    def spy_flock(fd, op):
        if op & fcntl.LOCK_UN == 0:
            counts["flock"] += 1
        return real_flock(fd, op)

    def spy_read_json(path: Path):
        counts["read_json"] += 1
        return real_read_json(path)

    # Warm up task & observation stream & cache.
    task = TaskRecord.new_ranked(
        task_id="task-harness-1",
        machine="gpu-1",
        spec=TaskSpec(command=["echo", "ok"], working_directory="/tmp", requested_gpus=1),
        queue_rank=1,
    )
    with locks.schema_writer_lock(cfg, require_narrow=True):
        save_task(cfg, task)
    event_log.compact_epoch(cfg, epoch, retain_segments=2)
    event_log.append_events(cfg, epoch, [_make_event("t-warm-1")])

    with local_cache.LocalObservationCache(cfg) as cache:
        cache.sync(epoch)

        with monkeypatch.context() as patch:
            patch.setattr(os, "replace", spy_replace)
            patch.setattr(os, "fsync", spy_fsync)
            patch.setattr(os, "lstat", spy_os_lstat)
            patch.setattr(Path, "lstat", spy_path_lstat)
            patch.setattr(os, "scandir", spy_scandir)
            patch.setattr(fcntl, "flock", spy_flock)
            patch.setattr(store, "read_json", spy_read_json)

            # 1. Locked unchanged-phase save_task.
            counts = dict.fromkeys(counts, 0)
            task.meta["revision"] += 1
            with locks.schema_writer_lock(cfg, require_narrow=True):
                save_task(cfg, task)
            assert counts["replace"] == 1
            assert counts["lstat"] == 0

            # 2. Warm append_events (no scandir).
            counts = dict.fromkeys(counts, 0)
            event_log.append_events(cfg, epoch, [_make_event("t-warm-2")])
            assert counts["scandir"] == 0
            assert counts["fsync"] == 1

            # 3. Sync once after new append, then measure warm unchanged sync (0 flocks, only 1 active lstat).
            cache.sync(epoch)
            counts = dict.fromkeys(counts, 0)
            cache.sync(epoch)
            assert counts["flock"] == 0
            assert counts["lstat"] == 1
