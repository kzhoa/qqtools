"""Unit tests for task-events-v1 append-log and local SQLite WAL cache."""

from __future__ import annotations

import os
import threading
from dataclasses import replace
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, observer, submit
from qqtools.plugins.qexp.runtime.locks import task_writer_lock
from qqtools.plugins.qexp.runtime.observation import event_log, local_cache, projection
from qqtools.plugins.qexp.runtime.project_format import (
    TASK_EVENTS_CAPABILITY,
    UnsupportedFormatError,
    schema_version_path,
    validate_project_schema,
)
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import delete_task, load_task, save_task


def _make_cfg(tmp_path: Path, machine: str = "host-a"):
    return init_shared_root(tmp_path / ".qexp", machine, runtime_root=tmp_path / f"rt-{machine}")


def test_framed_crc32_torn_eof_and_midstream_corruption(tmp_path: Path):
    cfg = _make_cfg(tmp_path)
    state = projection.read_state(cfg)
    assert state is not None
    epoch = state["generation"]

    ev1 = {
        "op": "upsert",
        "task_id": "task00000001",
        "submission_operation_id": "sub-1",
        "created_at": "2026-12-09T10:00:00Z",
        "task_revision": 1,
        "permanent": False,
        "group_name": "grp",
        "name": "t1",
        "phase": "queued",
        "phase_changed_at": "2026-12-09T10:00:00Z",
    }
    ev2 = {**ev1, "task_id": "task00000002", "name": "t2"}
    seq, offset = event_log.append_events(cfg, epoch, [ev1])
    seg_path = event_log.segment_path(cfg, epoch, cfg.machine_name, seq)

    # Append a torn/truncated trailing frame at EOF.
    frame2 = event_log.encode_frame(ev2)
    with seg_path.open("ab") as fh:
        fh.write(frame2[: len(frame2) // 2])

    frames, end_off, truncated = event_log.read_segment_frames(seg_path, 0)
    assert truncated is True
    assert len(frames) == 1
    assert end_off == offset

    # Next append repairs the torn EOF under the stream lock without losing ev1 or ev2.
    event_log.append_events(cfg, epoch, [ev2])
    frames, _end_off, truncated = event_log.read_segment_frames(seg_path, 0)
    assert truncated is False
    assert [ev["task_id"] for _off, ev in frames] == ["task00000001", "task00000002"]

    # Mid-stream CRC bit-flip raises EventLogCorruptionError.
    raw = bytearray(seg_path.read_bytes())
    raw[20] ^= 0x01
    seg_path.write_bytes(bytes(raw))
    with pytest.raises(event_log.EventLogCorruptionError):
        event_log.read_segment_frames(seg_path, 0)


def test_deletion_tombstones_permanent_vs_rollback_resubmission(tmp_path: Path):
    cfg = _make_cfg(tmp_path)
    state = projection.read_state(cfg)
    assert state is not None
    epoch = state["generation"]

    # 1. Aborted-submission rollback (permanent=False) + explicit-ID resubmission with new submission_operation_id.
    first_upsert = {
        "op": "upsert",
        "task_id": "reuse0000001",
        "submission_operation_id": "sub-1",
        "created_at": "2026-12-09T10:00:00Z",
        "task_revision": 1,
        "permanent": False,
        "group_name": "g1",
        "name": "v1",
        "phase": "queued",
        "phase_changed_at": "2026-12-09T10:00:00Z",
    }
    rollback_delete = {
        **first_upsert,
        "op": "delete",
        "permanent": False,
    }
    resubmitted_upsert = {
        "op": "upsert",
        "task_id": "reuse0000001",
        "submission_operation_id": "sub-2",
        "created_at": "2026-12-09T10:01:00Z",
        "task_revision": 1,
        "permanent": False,
        "group_name": "g1",
        "name": "v2",
        "phase": "queued",
        "phase_changed_at": "2026-12-09T10:01:00Z",
    }
    # Write across different machine streams in reverse order to prove cross-stream determinism.
    event_log.append_events(cfg, epoch, [resubmitted_upsert], machine_name="host-b")
    event_log.append_events(cfg, epoch, [rollback_delete], machine_name="host-c")
    event_log.append_events(cfg, epoch, [first_upsert], machine_name="host-a")

    with local_cache.LocalObservationCache(cfg) as cache:
        cache.sync(epoch)
        counts = cache.phase_counts()
        assert counts["queued"] == 1
        keys, exhausted = cache.query_candidates(name="v2")
        assert keys == ("reuse0000001",)
        assert exhausted is True

    # 2. Permanent cleanup delete dominates everything, even a later-timestamp upsert.
    perm_delete = {
        **resubmitted_upsert,
        "op": "delete",
        "permanent": True,
    }
    event_log.append_events(cfg, epoch, [perm_delete], machine_name="host-a")
    with local_cache.LocalObservationCache(cfg) as cache:
        cache.sync(epoch)
        assert cache.phase_counts()["queued"] == 0
        keys, _ = cache.query_candidates()
        assert keys == ()


def test_out_of_order_multi_stream_replay_converges(tmp_path: Path):
    cfg = _make_cfg(tmp_path)
    epoch = projection.read_state(cfg)["generation"]

    rev1 = {
        "op": "upsert",
        "task_id": "multi0000001",
        "submission_operation_id": "sub-1",
        "created_at": "2026-12-09T10:00:00Z",
        "task_revision": 1,
        "permanent": False,
        "group_name": "g1",
        "name": "job",
        "phase": "queued",
        "phase_changed_at": "2026-12-09T10:00:00Z",
    }
    rev2 = {**rev1, "task_revision": 2, "phase": "running", "phase_changed_at": "2026-12-09T10:00:05Z"}
    rev3 = {**rev1, "task_revision": 3, "phase": "succeeded", "phase_changed_at": "2026-12-09T10:00:10Z"}

    # Machine names sorted alphabetically read host-a, host-b, host-c.
    # Put highest revision on host-a and oldest on host-c.
    event_log.append_events(cfg, epoch, [rev3], machine_name="host-a")
    event_log.append_events(cfg, epoch, [rev2], machine_name="host-b")
    event_log.append_events(cfg, epoch, [rev1], machine_name="host-c")

    with local_cache.LocalObservationCache(cfg) as cache:
        cache.sync(epoch)
        assert cache.phase_counts()["succeeded"] == 1
        assert cache.phase_counts()["queued"] == 0
        assert cache.query_candidates(phase="succeeded")[0] == ("multi0000001",)


def test_hydration_reflects_unchanged_phase_updates_immediately(tmp_path: Path):
    cfg = _make_cfg(tmp_path)
    task = submit(cfg, ["true"], task_id="hydr00000001", name="alpha", group="g1")

    # Mutate reason without changing (phase, group_name, name) -> Phase 1.2 fast path.
    with task_writer_lock(cfg, task.task_id, "g1"):
        loaded = load_task(cfg, task.task_id)
        loaded.state["reason"] = "updated_by_operator"
        loaded.meta["revision"] += 1
        save_task(cfg, loaded)

    page = observer.list_tasks_page(cfg, name="alpha")
    assert len(page["items"]) == 1
    assert page["items"][0]["reason"] == "updated_by_operator"

    # Delete task permanently and verify phase counts drop to 0.
    with task_writer_lock(cfg, task.task_id, "g1"):
        delete_task(cfg, task.task_id, permanent=True)
    summary = observer.read_dashboard_summary(cfg)
    assert summary["counts_exact"] is True
    assert summary["phase_counts"]["queued"] == 0


def test_concurrent_same_host_appends_and_compaction_lose_zero_events(tmp_path: Path):
    cfg = _make_cfg(tmp_path)
    epoch = projection.read_state(cfg)["generation"]
    errors: list[BaseException] = []

    def writer(worker_idx: int) -> None:
        try:
            for item_idx in range(25):
                tid = f"w{worker_idx:02d}t{item_idx:06d}"
                event_log.append_events(
                    cfg,
                    epoch,
                    [
                        {
                            "op": "upsert",
                            "task_id": tid,
                            "submission_operation_id": f"sub-{tid}",
                            "created_at": "2026-12-09T10:00:00Z",
                            "task_revision": 1,
                            "permanent": False,
                            "group_name": "conc",
                            "name": tid,
                            "phase": "queued",
                            "phase_changed_at": "2026-12-09T10:00:00Z",
                        }
                    ],
                )
        except BaseException as exc:
            errors.append(exc)

    def compactor() -> None:
        try:
            for _ in range(3):
                event_log.compact_epoch(cfg, epoch, retain_segments=0)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(idx,)) for idx in range(4)]
    threads.append(threading.Thread(target=compactor))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    with local_cache.LocalObservationCache(cfg) as cache:
        cache.sync(epoch)
        assert cache.phase_counts()["queued"] == 100
        keys, exhausted = cache.query_candidates(limit=200)
        assert len(keys) == 100
        assert exhausted is True


def test_tmp_fallback_rejects_symlink_attack(tmp_path: Path):
    target = tmp_path / "real_dir"
    target.mkdir()
    symlink = tmp_path / "symlink_cache"
    symlink.symlink_to(target)
    with pytest.raises((OSError, PermissionError)):
        local_cache._ensure_secure_dir(symlink, enforce_private_mode=True)


def test_l2_upgrade_rebuilds_legacy_generations_and_gates_old_writers(tmp_path: Path):
    cfg = _make_cfg(tmp_path)
    submit(cfg, ["true"], task_id="a1b2c3d4e5f1", group="g1", name="n1")
    submit(cfg, ["true"], task_id="a1b2c3d4e5f2", group="g1", name="n2")

    # Simulate a project missing task-events-v1 with legacy generations/ present.
    schema_file = schema_version_path(cfg)
    doc = read_json(schema_file)
    doc["schema"]["required_capabilities"] = ["ranked-queue-v1"]
    atomic_replace(schema_file, doc)
    legacy_dir = projection.observation_path(cfg) / "generations" / "deadbeef"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    (legacy_dir / "root.json").write_text("{}")

    from qqtools.plugins.qexp.agent.task_events_upgrade import _upgrade_project
    from qqtools.plugins.qexp.runtime.observation.maintenance import ObservationMaintenance
    from qqtools.plugins.qexp.runtime.project_activation import read_project_id

    assert _upgrade_project(cfg, expected_project_id=read_project_id(cfg.shared_root))
    assert projection.read_state(cfg)["dirty"]
    owner = ObservationMaintenance(cfg)
    try:
        for _ in range(100):
            if owner.advance().get("reason") == "idle":
                break
        else:
            pytest.fail("background repair failed to converge")
    finally:
        owner.close()
    assert not legacy_dir.exists()
    assert not any(legacy_dir.parent.iterdir())

    upgraded_schema = read_json(schema_file)["schema"]
    assert TASK_EVENTS_CAPABILITY in upgraded_schema["required_capabilities"]
    # Current reader accepts the new fence.
    validate_project_schema(upgraded_schema)
    # Simulated unupgraded 1.4.1 writer check (`required_capabilities != []`) fails closed.
    assert upgraded_schema.get("required_capabilities", []) != []
    # Unknown capability still fails closed.
    with pytest.raises(UnsupportedFormatError):
        validate_project_schema(
            {**upgraded_schema, "required_capabilities": [TASK_EVENTS_CAPABILITY, "ranked-queue-v1", "future-v9"]}
        )

    # Queries see both tasks from the fresh snapshot.
    page = observer.list_tasks_page(cfg)
    assert [item["task_id"] for item in page["items"]] == ["a1b2c3d4e5f1", "a1b2c3d4e5f2"]


def test_same_second_resubmission_with_smaller_sub_id_beats_rollback_tombstone(tmp_path: Path):
    import itertools

    # Test all 6 cross-stream replay permutations with identical created_at and new_sub_id < old_sub_id.
    old_upsert = {
        "op": "upsert",
        "task_id": "samesec00001",
        "submission_operation_id": "sub-ffff",
        "created_at": "2026-12-09T10:00:00Z",
        "task_revision": 1,
        "permanent": False,
        "group_name": "g1",
        "name": "old",
        "phase": "queued",
        "phase_changed_at": "2026-12-09T10:00:00Z",
    }
    old_delete = {**old_upsert, "op": "delete", "permanent": False}
    new_upsert = {
        **old_upsert,
        "submission_operation_id": "sub-0001",
        "name": "fresh",
    }
    for perm_idx, perm in enumerate(itertools.permutations([old_upsert, old_delete, new_upsert])):
        sub_tmp = tmp_path / f"perm-{perm_idx}"
        cfg = _make_cfg(sub_tmp)
        epoch = projection.read_state(cfg)["generation"]
        for machine, event in zip(("host-a", "host-b", "host-c"), perm, strict=True):
            event_log.append_events(cfg, epoch, [event], machine_name=machine)
        with local_cache.LocalObservationCache(cfg) as cache:
            cache.sync(epoch)
            assert cache.phase_counts()["queued"] == 1
            assert cache.query_candidates(name="fresh")[0] == ("samesec00001",)
        compacted = event_log.compact_epoch(cfg, epoch, retain_segments=0)
        assert compacted["task_count"] == 1
        with local_cache.LocalObservationCache(cfg) as cache:
            cache.sync(epoch)
            assert cache.phase_counts()["queued"] == 1
            assert cache.query_candidates(name="fresh")[0] == ("samesec00001",)


def test_cache_reloads_snapshot_when_untracked_machine_retired_segments(tmp_path: Path):
    cfg = _make_cfg(tmp_path)
    epoch = projection.read_state(cfg)["generation"]
    # First sync while only host-a exists.
    with local_cache.LocalObservationCache(cfg) as cache:
        cache.sync(epoch)
        assert cache.phase_counts()["queued"] == 0

    # New machine host-b writes an event and compaction retires segment 1 immediately.
    event_log.append_events(
        cfg,
        epoch,
        [
            {
                "op": "upsert",
                "task_id": "newmach00001",
                "submission_operation_id": "sub-new",
                "created_at": "2026-12-09T10:00:00Z",
                "task_revision": 1,
                "permanent": False,
                "group_name": "g1",
                "name": "from-b",
                "phase": "queued",
                "phase_changed_at": "2026-12-09T10:00:00Z",
            }
        ],
        machine_name="host-b",
    )
    event_log.compact_epoch(cfg, epoch, retain_segments=0)

    # Next sync on the existing cache must detect the retired segment and reload from snapshot.
    with local_cache.LocalObservationCache(cfg) as cache:
        cache.sync(epoch)
        assert cache.phase_counts()["queued"] == 1
        assert cache.query_candidates(name="from-b")[0] == ("newmach00001",)


def _fake_stat_with(real_stat: os.stat_result, **overrides: int):
    from types import SimpleNamespace

    return SimpleNamespace(
        st_mode=overrides.get("st_mode", real_stat.st_mode),
        st_dev=overrides.get("st_dev", real_stat.st_dev),
        st_ino=overrides.get("st_ino", real_stat.st_ino),
        st_mtime_ns=overrides.get("st_mtime_ns", real_stat.st_mtime_ns),
        st_ctime_ns=overrides.get("st_ctime_ns", real_stat.st_ctime_ns),
    )


def test_observation_rebuild_converges_across_clients_with_different_st_dev(tmp_path: Path, monkeypatch):
    from qqtools.plugins.qexp.runtime.observation import maintenance
    from qqtools.plugins.qexp.runtime.paths import shared_paths

    cfg_g1 = _make_cfg(tmp_path, machine="host-a")
    cfg_g2 = replace(cfg_g1, machine_name="host-b", runtime_root=tmp_path / "rt-host-b")
    tasks = [submit(cfg_g1, ["true"], working_dir=tmp_path, name=f"t{i}") for i in range(4)]
    tasks_dir = shared_paths(cfg_g1.shared_root)["tasks"]
    maintenance.request_rebuild(cfg_g1)

    real_path_stat = Path.stat
    current_dev = {"value": 101}

    def _stat_with_client_dev(self: Path, *, follow_symlinks: bool = True):
        real_stat = real_path_stat(self, follow_symlinks=follow_symlinks)
        if self == tasks_dir and not follow_symlinks:
            return _fake_stat_with(real_stat, st_dev=current_dev["value"])
        return real_stat

    monkeypatch.setattr(Path, "stat", _stat_with_client_dev)

    clients = ((cfg_g1, 101), (cfg_g2, 202))
    seen_reasons: list[str | None] = []
    seen_processed: list[int] = []
    seen_slot0: list[int] = []

    for turn in range(40):
        cfg, dev_id = clients[turn % 2]
        current_dev["value"] = dev_id
        owner = maintenance.ObservationMaintenance(cfg)
        try:
            result = owner.advance()
        finally:
            owner.close()
        seen_reasons.append(result.get("reason"))
        state = projection.read_state(cfg_g1)
        assert state is not None
        build = state.get("build")
        if isinstance(build, dict) and "directory" in build:
            seen_slot0.append(build["directory"][0])
            seen_processed.append(build["processed"])
        if result.get("state") == "active" and result.get("reason") == "observation_build_complete":
            break
    else:
        pytest.fail(f"alternating-st_dev rebuild failed to converge; reasons={seen_reasons}")

    assert "task_source_changed" not in seen_reasons
    assert seen_slot0 and all(slot == 0 for slot in seen_slot0)
    assert seen_processed == sorted(seen_processed)
    assert max(seen_processed) >= len(tasks)

    final_state = projection.read_state(cfg_g1)
    assert final_state is not None
    assert final_state["state"] == "active"
    assert final_state["dirty"] is False
    assert final_state["build"] is None
    page = observer.list_tasks_page(cfg_g1, page_size=100)
    assert {item["task_id"] for item in page["items"]} == {task.task_id for task in tasks}


def test_observation_rebuild_resets_on_legacy_st_dev_cursor_and_real_directory_mutation(tmp_path: Path, monkeypatch):
    from qqtools.plugins.qexp.runtime.observation import maintenance
    from qqtools.plugins.qexp.runtime.paths import shared_paths

    cfg_g1 = _make_cfg(tmp_path, machine="host-a")
    cfg_g2 = replace(cfg_g1, machine_name="host-b", runtime_root=tmp_path / "rt-host-b")
    tasks = [submit(cfg_g1, ["true"], working_dir=tmp_path, name=f"t{i}") for i in range(3)]
    tasks_dir = shared_paths(cfg_g1.shared_root)["tasks"]
    maintenance.request_rebuild(cfg_g1)

    # Advance past GC into the fresh building generation, then inject a pre-upgrade
    # cursor whose slot 0 holds a non-zero raw st_dev (e.g. 42 from v1.4.10).
    for _ in range(20):
        owner = maintenance.ObservationMaintenance(cfg_g1)
        try:
            owner.advance()
        finally:
            owner.close()
        state = projection.read_state(cfg_g1)
        if state is not None and state["state"] == "building" and state["dirty"] is False:
            break
    else:
        pytest.fail("rebuild did not reach building state")

    real_stat = tasks_dir.stat(follow_symlinks=False)
    legacy_state = dict(state)
    legacy_state["revision"] = state["revision"] + 1
    legacy_state["build"] = {
        "directory": [42, int(real_stat.st_ino), int(real_stat.st_mtime_ns), int(real_stat.st_ctime_ns)],
        "offset": 123,
        "processed": 2,
    }
    projection.write_state(cfg_g1, legacy_state)

    real_path_stat = Path.stat
    stat_overrides: dict[str, int] = {"st_dev": 101}

    def _stat_override(self: Path, *, follow_symlinks: bool = True):
        st = real_path_stat(self, follow_symlinks=follow_symlinks)
        if self == tasks_dir and not follow_symlinks:
            return _fake_stat_with(st, **stat_overrides)
        return st

    monkeypatch.setattr(Path, "stat", _stat_override)

    # 1. Legacy cursor with non-zero st_dev triggers one clean reset to slot 0 == 0.
    owner = maintenance.ObservationMaintenance(cfg_g2)
    try:
        reset_result = owner.advance()
    finally:
        owner.close()
    assert reset_result == {"state": "building", "reason": "task_source_changed"}
    after_legacy_reset = projection.read_state(cfg_g1)
    assert after_legacy_reset is not None
    assert after_legacy_reset["build"] == {
        "directory": [0, int(real_stat.st_ino), int(real_stat.st_mtime_ns), int(real_stat.st_ctime_ns)],
        "offset": 0,
        "processed": 0,
    }

    # 2. Advance one real entry, then mutate a real directory field (st_mtime_ns)
    # and confirm task_source_changed resets (offset=0, processed=0).
    stat_overrides["st_dev"] = 202
    owner = maintenance.ObservationMaintenance(cfg_g1)
    try:
        step = owner.advance()
    finally:
        owner.close()
    assert step["state"] == "building"
    assert step["reason"] != "task_source_changed"
    mid_state = projection.read_state(cfg_g1)
    assert mid_state is not None and mid_state["build"]["processed"] == 1

    stat_overrides["st_mtime_ns"] = int(real_stat.st_mtime_ns) + 1_000_000
    owner = maintenance.ObservationMaintenance(cfg_g2)
    try:
        mutation_result = owner.advance()
    finally:
        owner.close()
    assert mutation_result == {"state": "building", "reason": "task_source_changed"}
    after_mutation = projection.read_state(cfg_g1)
    assert after_mutation is not None
    assert after_mutation["build"]["offset"] == 0
    assert after_mutation["build"]["processed"] == 0
    assert after_mutation["build"]["directory"][0] == 0
    assert after_mutation["build"]["directory"][2] == int(real_stat.st_mtime_ns) + 1_000_000

    # 3. With stable real fields and alternating st_dev, rebuild finishes cleanly.
    for turn in range(30):
        cfg = cfg_g1 if turn % 2 == 0 else cfg_g2
        stat_overrides["st_dev"] = 101 if turn % 2 == 0 else 202
        owner = maintenance.ObservationMaintenance(cfg)
        try:
            res = owner.advance()
        finally:
            owner.close()
        if res.get("state") == "active" and res.get("reason") == "observation_build_complete":
            break
    else:
        pytest.fail("rebuild did not complete after directory mutation reset")

    page = observer.list_tasks_page(cfg_g1, page_size=100)
    assert {item["task_id"] for item in page["items"]} == {task.task_id for task in tasks}


@pytest.mark.parametrize(
    "bad_directory",
    [
        [0, 1, 2],
        [0, 1, 2, 3, 4],
        [-1, 1, 2, 3],
        ["0", 1, 2, 3],
        [True, 1, 2, 3],
    ],
)
def test_observation_directory_stamp_rejects_symlink_and_malformed_cursor_degrades(
    tmp_path: Path, bad_directory: list[object]
):
    from qqtools.plugins.qexp.runtime.observation import maintenance

    # Symlink and regular file must be rejected by _directory_stamp.
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    link_dir = tmp_path / "link_dir"
    link_dir.symlink_to(real_dir)
    regular_file = tmp_path / "file.txt"
    regular_file.write_text("x", encoding="utf-8")

    with pytest.raises(RuntimeError, match="Task source directory is not a real directory"):
        maintenance._directory_stamp(link_dir)
    with pytest.raises(RuntimeError, match="Task source directory is not a real directory"):
        maintenance._directory_stamp(regular_file)

    # Malformed build["directory"] degrades cleanly via _build_cursor().
    cfg = _make_cfg(tmp_path / "proj", machine="host-a")
    state = projection.read_state(cfg)
    assert state is not None
    bad_state = dict(state)
    bad_state["state"] = "building"
    bad_state["dirty"] = False
    bad_state["revision"] = state["revision"] + 1
    bad_state["build"] = {"directory": bad_directory, "offset": 0, "processed": 0}
    projection.write_state(cfg, bad_state)

    owner = maintenance.ObservationMaintenance(cfg)
    try:
        result = owner.advance()
    finally:
        owner.close()
    assert result["state"] == "degraded"
    assert result["reason"] == "observation build cursor is invalid"
