"""Publication cuts, committed visibility and file-backed SQLite interleavings."""

import multiprocessing
import os

import pytest

from qqtools.plugins.qexp import observer, submit
from qqtools.plugins.qexp.cli.errors import CliOperationalError
from qqtools.plugins.qexp.cli.target_resolver import resolve_target
from qqtools.plugins.qexp.commands import plumbing
from qqtools.plugins.qexp.runtime import maintenance_outbox, project_activation, submission
from qqtools.plugins.qexp.runtime.locks import exclusive, task_writer_lock
from qqtools.plugins.qexp.runtime.observation import event_log, projection
from qqtools.plugins.qexp.runtime.observation.api import ObservationError, list_history_page
from qqtools.plugins.qexp.runtime.observation.local_cache import LocalObservationCache
from qqtools.plugins.qexp.runtime.observation.maintenance import ObservationMaintenance, request_rebuild
from qqtools.plugins.qexp.runtime.paths import submission_path
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import delete_task, load_task
from qqtools.plugins.qexp.scheduling.project_io_transitions import is_task_claim_eligible
from tests.helpers.qexp_discovery import isolated_group
from tests.integration.qexp.test_task_observation import change, finish_build, seed

pytestmark = pytest.mark.integration
KEY = "task00000001"


@pytest.fixture
def cfg(tmp_path):
    return isolated_group(tmp_path, tail=0)


def crash(action, *args):
    child = multiprocessing.get_context("spawn").Process(target=action, args=args)
    child.start()
    try:
        child.join(20)
        assert child.exitcode == 77
    finally:
        if child.is_alive():
            child.kill()
            child.join()
        child.close()


def assert_unavailable(cfg):
    for read in (
        observer.list_tasks_page,
        list_history_page,
        lambda c: projection.read_prefix_candidates(c, "task"),
    ):
        with pytest.raises(ObservationError) as error:
            read(cfg)
        assert error.value.code == "index_unavailable"
    assert not observer.read_dashboard_summary(cfg)["counts_exact"]


def mutate(cfg, after_append, delete):
    append = event_log.append_events

    def cut(*args, **kwargs):
        if after_append:
            append(*args, **kwargs)
        os._exit(77)

    event_log.append_events = cut
    if delete:
        with task_writer_lock(cfg, KEY, "experiment"):
            delete_task(cfg, KEY)
    else:
        change(cfg, KEY, "failed")


@pytest.mark.parametrize("after_append", [False, True])
@pytest.mark.parametrize("delete", [False, True])
def test_interruption_survives_later_writer_and_restart(cfg, after_append, delete):
    seed(cfg, [KEY])
    initial = projection.read_state(cfg)

    crash(mutate, cfg, after_append, delete)
    assert_unavailable(cfg)
    submit(cfg, ["true"], task_id="task00000002")
    assert_unavailable(cfg)
    worker = ObservationMaintenance(cfg)
    try:
        worker.advance()
    finally:
        worker.close()
    assert finish_build(cfg)["generation"] != initial["generation"]
    for read in (observer.list_tasks_page, list_history_page):
        assert [r["task_id"] for r in read(cfg, phase="failed")["items"]] == ([] if delete else [KEY])
    assert observer.read_dashboard_summary(cfg)["phase_counts"]["queued"] == 1


def test_failed_invalidation_prevents_truth_change(cfg, monkeypatch):
    seed(cfg, [KEY])

    def reject(*args):
        raise OSError("invalidation failed")

    monkeypatch.setattr(projection, "write_state", reject)
    with pytest.raises(OSError, match="invalidation failed"):
        change(cfg, KEY, "failed")
    assert load_task(cfg, KEY).state["projection"] == "queued"


def test_activation_finalization_cannot_lose_terminal_transition(cfg, monkeypatch):
    seed(cfg, [KEY])

    def fail(root, project_id, committed):
        if committed["project_activation"]["reason"] == "dependency_satisfied":
            raise OSError("after replacement")

    with monkeypatch.context() as patch:
        patch.setattr(project_activation, "_maybe_compact_activation_locked", fail)
        with pytest.raises(OSError, match="after replacement"):
            change(cfg, KEY, "succeeded")
    change(cfg, KEY, "succeeded")
    assert_unavailable(cfg)
    finish_build(cfg)
    assert list_history_page(cfg, phase="succeeded")["items"][0]["task_id"] == KEY


def batch(cfg, group):
    return submission.submit_specs(
        cfg,
        [
            {
                "name": f"example member {i}",
                "command": ["echo", str(i)],
                "working_directory": str(cfg.project_root),
                "requested_gpus": 1,
            }
            for i in range(2)
        ],
        group_name=group,
        kind="batch",
        idempotency_key="batch-cut",
    )


def stage(cfg, group):
    save = submission.save_task

    def cut(c, task):
        save(c, task)
        os._exit(77)

    submission.save_task = cut
    batch(cfg, group)


def activation_reasons(cfg, before):
    events = project_activation.read_project_activation_events(
        cfg.shared_root, epoch=before["epoch"], after_sequence=before["sequence"], limit=256
    )
    return [event["project_activation_event"]["reason"] for event in events]


def interrupt_cleanup(cfg, operation):
    submission.advance_submission_cleanup_step(cfg, operation)
    os._exit(77)


def test_maintenance_can_abort_interrupted_staging_without_a_ready_wake(cfg):
    before = project_activation.read_project_activation(cfg.shared_root)["project_activation"]
    crash(stage, cfg, None)
    (source,) = (cfg.shared_root / "tasks").glob("*.json")
    task = load_task(cfg, source.stem)
    operation = task.submission_operation_id
    work = maintenance_outbox.read_work(cfg, kind="submission", target_id=operation, work_generation=operation)
    assert work["state"] == "pending"
    assert "task_ready" not in activation_reasons(cfg, before)
    assert not is_task_claim_eligible(cfg, task)
    # An already loaded Task writer can still supply just its zero-argument callback.
    writes = []
    projection.publish_task(cfg, task, lambda: writes.append(task.task_id))
    assert writes == [task.task_id]

    crash(interrupt_cleanup, cfg, operation)
    assert read_json(submission_path(cfg.shared_root, operation))["submission"]["state"] == "aborted"
    assert not is_task_claim_eligible(cfg, task)
    assert_hidden(cfg, task)
    for _ in range(12):
        if submission.advance_submission_cleanup_step(cfg, operation)["state"] == "completed":
            break
    else:
        pytest.fail("interrupted Submission cleanup did not finish")
    assert not source.exists()
    with pytest.raises(submission.SubmissionRejected, match="aborted"):
        batch(cfg, None)
    assert observer.list_tasks_page(cfg)["items"] == []


@pytest.mark.parametrize("group", ["experiment", None])
def test_rebuild_excludes_staging_and_replay_publishes_whole_batch(cfg, group):
    before = project_activation.read_project_activation(cfg.shared_root)["project_activation"]
    crash(stage, cfg, group)
    assert "task_ready" not in activation_reasons(cfg, before)
    (source,) = (cfg.shared_root / "tasks").glob("*.json")
    task = load_task(cfg, source.stem)
    assert not is_task_claim_eligible(cfg, task)
    if group is None:
        from qqtools.plugins.qexp.scheduling.offline_authority import cancel_task

        original = source.read_bytes()
        with pytest.raises(ValueError, match="not committed"):
            cancel_task(cfg, task.task_id)
        assert source.read_bytes() == original
    for state in ("active", "building", "rebuilt"):
        if state == "building":
            request_rebuild(cfg)
            worker = ObservationMaintenance(cfg)
            try:
                for _ in range(100):
                    if worker.advance()["state"] == "building":
                        break
                assert projection.read_state(cfg)["state"] == "building"
            finally:
                worker.close()
        elif state == "rebuilt":
            finish_build(cfg)
        assert_hidden(cfg, task)
        if state == "building":
            continue
        assert observer.list_tasks_page(cfg)["items"] == []
        summary = observer.read_dashboard_summary(cfg)
        assert summary["counts_exact"] and summary["phase_counts"]["queued"] == 0
    batch(cfg, group)
    reasons = activation_reasons(cfg, before)
    assert "task_ready" not in reasons
    assert reasons.count("submission_commit") == 1
    assert is_task_claim_eligible(cfg, load_task(cfg, task.task_id))
    assert len(observer.list_tasks(cfg, fields=())) == 2
    assert resolve_target(cfg, cfg.runtime_root, task.name, mode="read") == task.task_id
    assert len(observer.list_tasks_page(cfg)["items"]) == 2
    assert observer.read_dashboard_summary(cfg)["phase_counts"]["queued"] == 2


def test_committed_ready_transition_still_wakes_after_batch_staging(cfg):
    batch(cfg, "experiment")
    key = observer.list_tasks_page(cfg)["items"][0]["task_id"]
    change(cfg, key, "failed")
    before = project_activation.read_project_activation(cfg.shared_root)["project_activation"]
    change(cfg, key, "queued")
    assert activation_reasons(cfg, before) == ["observation_publication", "task_ready"]
    assert is_task_claim_eligible(cfg, load_task(cfg, key))


def test_fallback_fences_inventory_through_submission_checks(cfg, monkeypatch):
    batch(cfg, None)
    request_rebuild(cfg)
    lock = projection.observation_lock_path(cfg)
    with exclusive(lock):
        assert observer.fallback_task_ids(cfg, "", prefix=True, limit=21) == ([], False)
    calls = []

    def guarded(read):
        def check(*args):
            with exclusive(lock, blocking=False) as acquired:
                assert not acquired
            calls.append(read.__name__)
            return read(*args)

        return check

    monkeypatch.setattr(observer, "bounded_json_files", guarded(observer.bounded_json_files))
    monkeypatch.setattr(observer, "is_committed", guarded(observer.is_committed))
    ids, complete = observer.fallback_task_ids(cfg, "", prefix=True, limit=21)
    assert complete and len(ids) == 2
    assert calls == ["bounded_json_files", "is_committed", "is_committed"]


def test_dashboard_selects_remain_in_one_view(cfg, monkeypatch):
    seed(cfg, [KEY])
    counts = LocalObservationCache.phase_counts

    def race(cache, **kwargs):
        result = counts(cache, **kwargs)
        assert cache.db_path is not None
        change(cfg, KEY, "failed")
        with LocalObservationCache(cfg, db_path=cache.db_path) as peer:
            peer.sync(projection.read_state(cfg)["generation"])
            assert counts(peer)["failed"] == 1
        return result

    monkeypatch.setattr(LocalObservationCache, "phase_counts", race)
    summary = observer.read_dashboard_summary(cfg, total_limit=1)
    assert summary["counts_exact"] and summary["phase_counts"]["queued"] == 1
    assert summary["reads_consumed"] == 1
    assert summary["active_samples"][0]["task_id"] == KEY


def test_replaced_cache_epoch_after_sync_rejects_empty_result(cfg, monkeypatch):
    seed(cfg, [KEY])
    epoch = projection.new_state(cfg)
    projection.initialize_generation(cfg, epoch)
    sync = LocalObservationCache.sync

    def race(cache, generation):
        watermark = sync(cache, generation)
        assert cache.db_path is not None
        with LocalObservationCache(cfg, db_path=cache.db_path) as peer:
            sync(peer, epoch["generation"])
        return watermark

    monkeypatch.setattr(LocalObservationCache, "sync", race)
    assert_unavailable(cfg)


def test_second_writer_cannot_clear_interrupted_publication(cfg, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    seed(cfg, [KEY])
    other = submit(cfg, ["true"], task_id="task00000002")
    entered, release = Event(), Event()

    def fail(*args, publish):
        assert publish
        entered.set()
        assert release.wait(10)
        raise OSError("append interrupted")

    def concurrent_change():
        with task_writer_lock(cfg, other.task_id, None):
            other.state["projection"] = "failed"
            other.meta["revision"] += 1
            from qqtools.plugins.qexp.runtime.tasks import save_task

            save_task(cfg, other)

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=2) as pool:
        patch.setattr(event_log, "append_events", fail)
        first = pool.submit(change, cfg, KEY, "failed")
        try:
            assert entered.wait(10)
            with exclusive(projection.observation_lock_path(cfg), blocking=False) as acquired:
                assert not acquired
            second = pool.submit(concurrent_change)
            assert_unavailable(cfg)
            assert ObservationMaintenance(cfg).advance()["reason"] == "observation_busy"
        finally:
            release.set()
        first.result(timeout=10)
        second.result(timeout=10)
    assert_unavailable(cfg)
    finish_build(cfg)
    assert {row["task_id"] for row in list_history_page(cfg)["items"]} == {KEY, other.task_id}


def test_batch_commit_cut_repairs_all_members(cfg, monkeypatch):
    def fail(*args, publish):
        assert publish
        raise OSError("batch append failed")

    with monkeypatch.context() as patch:
        patch.setattr(event_log, "append_events", fail)
        batch(cfg, "experiment")
    assert_unavailable(cfg)
    finish_build(cfg)
    assert len(observer.list_tasks_page(cfg)["items"]) == 2
    batch(cfg, "experiment")
    assert observer.read_dashboard_summary(cfg)["phase_counts"]["queued"] == 2


def assert_hidden(cfg, task):
    assert observer.list_tasks(cfg, fields=()) == []
    for inspect in (observer.inspect_task, observer.inspect_current_task):
        with pytest.raises(FileNotFoundError):
            inspect(cfg, task.task_id)
    for selector in (task.task_id, task.task_id[:7], task.name):
        with pytest.raises(CliOperationalError, match="not found"):
            resolve_target(cfg, cfg.runtime_root, selector, mode="read")
        result, code = plumbing._resolve_target_selector(cfg, selector)
        assert code == 1 and result["status"] == "not_found"
        assert result["candidates"] == []


def test_aborted_member_stays_hidden_before_cleanup(cfg):
    crash(stage, cfg, None)
    (source,) = (cfg.shared_root / "tasks").glob("*.json")
    task = load_task(cfg, source.stem)
    path = submission_path(cfg.shared_root, task.submission_operation_id)
    operation = read_json(path)
    operation["submission"]["state"] = "aborted"
    atomic_replace(path, operation)
    request_rebuild(cfg)
    finish_build(cfg)
    assert_hidden(cfg, task)
    assert observer.list_tasks_page(cfg)["items"] == []


def test_unknown_submission_does_not_block_truth_or_certify_membership(cfg):
    seed(cfg, [KEY])
    task = load_task(cfg, KEY)
    path = submission_path(cfg.shared_root, task.submission_operation_id)
    source = read_json(path)
    path.unlink()
    change(cfg, KEY, "failed")
    assert load_task(cfg, KEY).state["projection"] == "failed"
    assert_unavailable(cfg)
    assert observer.bounded_task_scan(cfg) == ([], False, True)
    atomic_replace(path, source)
    finish_build(cfg)
    assert list_history_page(cfg)["items"][0]["task_id"] == KEY


@pytest.mark.parametrize("read", [list_history_page, observer.list_tasks_page, observer.read_dashboard_summary])
@pytest.mark.parametrize("peer", [False, True])
def test_new_clean_revision_before_view_is_retried_once(cfg, monkeypatch, read, peer):
    seed(cfg, [KEY])
    sync = LocalObservationCache.sync
    attempts = []

    def advance(cache, generation):
        watermark = sync(cache, generation)
        attempts.append(generation)
        if len(attempts) == 1:
            change(cfg, KEY, "failed")
            if peer:
                with LocalObservationCache(cfg, db_path=cache.db_path) as other:
                    sync(other, generation)
        return watermark

    monkeypatch.setattr(LocalObservationCache, "sync", advance)
    if read is observer.read_dashboard_summary:
        summary = read(cfg, total_limit=1)
        assert summary["counts_exact"] and summary["phase_counts"]["failed"] == 1
        assert summary["reads_consumed"] == 1
    else:
        assert [item["task_id"] for item in read(cfg, phase="failed", candidate_limit=1)["items"]] == [KEY]
    assert attempts == [projection.read_state(cfg)["generation"]] * 2


@pytest.mark.parametrize("read", [list_history_page, observer.list_tasks_page, observer.read_dashboard_summary])
@pytest.mark.parametrize("fault", ["contention", "dirty", "corrupt", "io", "replaced"])
def test_sync_retry_is_bounded_and_requires_clean_same_generation_progress(cfg, monkeypatch, read, fault):
    seed(cfg, [KEY])
    sync = LocalObservationCache.sync
    attempts = []

    def fail(cache, generation):
        attempts.append(generation)
        if fault == "io":
            raise OSError("test cache failure")
        watermark = sync(cache, generation)
        if fault == "contention":
            change(cfg, KEY, "failed" if len(attempts) == 1 else "queued")
        elif fault == "dirty":
            state = projection.read_state(cfg)
            projection.write_state(
                cfg, {**state, "state": "degraded", "dirty": True, "revision": state["revision"] + 1}
            )
        elif fault == "replaced":
            request_rebuild(cfg)
            finish_build(cfg)
        return watermark

    if fault == "corrupt":
        segment = event_log.segment_path(cfg, projection.read_state(cfg)["generation"], cfg.machine_name, 1)
        data = bytearray(segment.read_bytes())
        data[-20] ^= 1
        segment.write_bytes(data)
    monkeypatch.setattr(LocalObservationCache, "sync", fail)
    if read is observer.read_dashboard_summary:
        result = read(cfg)
        assert not result["counts_exact"] and result["reads_consumed"] == 0
    else:
        with pytest.raises(ObservationError) as error:
            read(cfg)
        assert error.value.code == "index_unavailable"
        if fault == "contention":
            assert "changed during synchronization" in error.value.message
        if fault in {"corrupt", "io"}:
            assert "could not be read" in error.value.message
    assert len(attempts) == (2 if fault == "contention" else 1)


def test_dashboard_shares_one_retry_between_sync_and_hydration(cfg, monkeypatch):
    from qqtools.plugins.qexp.runtime.observation import dashboard

    seed(cfg, [KEY])
    sync = LocalObservationCache.sync
    attempts = []

    def advance(cache, generation):
        watermark = sync(cache, generation)
        attempts.append(generation)
        if len(attempts) == 1:
            change(cfg, KEY, "failed")
        return watermark

    def change_on_load(cfg, task_id):
        change(cfg, task_id, "queued")
        return load_task(cfg, task_id)

    monkeypatch.setattr(LocalObservationCache, "sync", advance)
    monkeypatch.setattr(dashboard, "load_task", change_on_load)
    result = observer.read_dashboard_summary(cfg, total_limit=2)
    assert len(attempts) == 2
    assert result["reads_consumed"] == 1
    assert result["phase_counts"]["failed"] == 1
    assert result["completeness"]["stop_reason"] == "budget_exhausted"


def _stream(cfg):
    epoch = projection.read_state(cfg)["generation"]
    return event_log.segment_path(cfg, epoch, cfg.machine_name, 1)


@pytest.mark.parametrize("cut", ["newline", "frame", "missing", "first"])
@pytest.mark.parametrize("cache", ["cold", "prior", "warm"])
def test_published_suffix_loss_rejects_all_readers_without_read_side_repair(cfg, cut, cache):
    seed(cfg, [KEY])
    stream = _stream(cfg)
    prefix = stream.read_bytes()
    if cache == "prior":
        assert not list_history_page(cfg)["items"]
    change(cfg, KEY, "failed")
    if cache == "warm":
        assert list_history_page(cfg)["items"][0]["task_id"] == KEY
    state = projection.read_state(cfg)
    if cut == "missing":
        stream.unlink()
    else:
        stream.write_bytes({"newline": stream.read_bytes()[:-1], "frame": prefix, "first": b""}[cut])
    assert_unavailable(cfg)
    summary = observer.read_dashboard_summary(cfg)
    assert summary["phase_counts"] == {} and summary["reads_consumed"] == 0
    assert projection.read_state(cfg) == state
    assert projection.inspect_observation(cfg, verify_streams=True)["state"] == "degraded"
    assert load_task(cfg, KEY).state["projection"] == "failed"


def test_lost_published_tail_cannot_be_overwritten_or_compacted(cfg):
    seed(cfg, [KEY])
    change(cfg, KEY, "failed")
    epoch = projection.read_state(cfg)["generation"]
    stream = _stream(cfg)
    damaged = stream.read_bytes()[:-1]
    stream.write_bytes(damaged)
    with pytest.raises(event_log.CommittedTailError):
        event_log.compact_epoch(cfg, epoch, retain_segments=0)
    assert event_log.read_latest_snapshot(cfg, epoch)["snapshot_seq"] == 1
    submit(cfg, ["true"], task_id="task00000002")
    assert stream.read_bytes() == damaged
    assert projection.read_state(cfg)["dirty"]
    assert_unavailable(cfg)
    assert finish_build(cfg)["generation"] != epoch
    counts = observer.read_dashboard_summary(cfg)["phase_counts"]
    assert counts["queued"] == counts["failed"] == 1


def test_build_cannot_activate_a_truncated_capture(cfg):
    seed(cfg, [KEY])
    change(cfg, KEY, "failed")
    request_rebuild(cfg)
    owner = ObservationMaintenance(cfg)
    try:
        for _ in range(100):
            if owner.advance()["reason"] == "task_captured":
                break
        else:
            pytest.fail("no capture")
        generation = projection.read_state(cfg)["generation"]
        stream = _stream(cfg)
        stream.write_bytes(stream.read_bytes()[:-1])
        for _ in range(100):
            result = owner.advance()
            assert result["state"] != "active"
            if result["state"] == "degraded":
                assert "observation_compaction" in result["reason"]
                break
        else:
            pytest.fail("damaged capture was not rejected")
    finally:
        owner.close()
    assert finish_build(cfg)["generation"] != generation
    assert list_history_page(cfg)["items"][0]["task_id"] == KEY


@pytest.mark.parametrize("after", [False, True])
def test_publication_boundary_write_failure_leaves_truth_recoverable(cfg, monkeypatch, after):
    seed(cfg, [KEY])
    replace = event_log.atomic_replace
    calls = []

    def fail(path, value):
        if path.name != "committed.json":
            return replace(path, value)
        calls.append(value)
        if after:
            replace(path, value)
        raise OSError("boundary persistence failed")

    with monkeypatch.context() as patch:
        patch.setattr(event_log, "atomic_replace", fail)
        change(cfg, KEY, "failed")
    assert len(calls) == 1
    assert projection.read_state(cfg)["dirty"]
    assert_unavailable(cfg)
    finish_build(cfg)
    assert list_history_page(cfg)["items"][0]["phase"] == "failed"


@pytest.mark.parametrize("repair", ["agent", "admin"])
def test_stable_shortfall_rebuilds_from_truth_and_expires_cursor(cfg, repair, monkeypatch):
    from qqtools.plugins.qexp.doctor import repair_metadata, verify_integrity

    seed(cfg, [KEY])
    submit(cfg, ["true"], task_id="task00000002")
    cursor = observer.list_tasks_page(cfg, page_size=1)["next_cursor"]
    before = projection.read_state(cfg)
    change(cfg, KEY, "failed")
    stream = _stream(cfg)
    stream.write_bytes(stream.read_bytes()[:-1])
    assert any(issue["code"] == "task_observation_unavailable" for issue in verify_integrity(cfg)["issues"])
    if repair == "admin":
        from qqtools.plugins.qexp.runtime import maintenance_full_audit

        # Run each resumable slice at its next due time.
        monkeypatch.setattr(maintenance_full_audit, "_retry_due", lambda record: True)
        for _ in range(128):
            result = repair_metadata(cfg, reservation_runtime_root=cfg.runtime_root, max_work_items=4)
            if result["complete"]:
                break
        assert result["complete"]
    else:
        owner = ObservationMaintenance(cfg)
        try:
            assert owner.advance()["reason"] == "rebuild_requested"
        finally:
            owner.close()
        finish_build(cfg)
    assert projection.read_state(cfg)["generation"] != before["generation"]
    assert list_history_page(cfg)["items"][0]["task_id"] == KEY
    with pytest.raises(ObservationError) as error:
        observer.list_tasks_page(cfg, cursor=cursor)
    assert error.value.code == "cursor_expired"


def test_repair_revalidates_shortfall_after_lock_contention(cfg):
    seed(cfg, [KEY])
    before = projection.read_state(cfg)
    stream = _stream(cfg)
    full = stream.read_bytes()
    stream.write_bytes(full[:-1])
    with exclusive(projection.observation_lock_path(cfg)):
        assert (
            request_rebuild(cfg, damaged_tail=(before["generation"], cfg.machine_name))["reason"] == "observation_busy"
        )
    stream.write_bytes(full)
    assert (
        request_rebuild(cfg, damaged_tail=(before["generation"], cfg.machine_name))["reason"]
        == "observation_tail_recovered"
    )
    assert projection.read_state(cfg) == before


@pytest.mark.parametrize("mutation", ["batch", "delete"])
def test_published_boundary_covers_entire_membership_change(cfg, mutation):
    if mutation == "batch":
        batch(cfg, "experiment")
    else:
        seed(cfg, [KEY])
        with task_writer_lock(cfg, KEY, "experiment"):
            delete_task(cfg, KEY)
    stream = _stream(cfg)
    frames, end, partial = event_log.read_segment_frames(stream)
    assert len(frames) == 2 and not partial
    marker = read_json(stream.with_name("committed.json"))
    assert marker["byte_offset"] == end
    stream.write_bytes(stream.read_bytes()[: frames[0][0]])
    assert_unavailable(cfg)


def test_rotation_preserves_newer_publication_during_snapshot_install(cfg, monkeypatch):
    seed(cfg, [KEY])
    epoch = projection.read_state(cfg)["generation"]
    write = event_log.write_snapshot

    def publish_after_rotation(*args, **kwargs):
        change(cfg, KEY, "failed")
        return write(*args, **kwargs)

    monkeypatch.setattr(event_log, "write_snapshot", publish_after_rotation)
    event_log.compact_epoch(cfg, epoch, retain_segments=0)
    marker = _stream(cfg).with_name("committed.json")
    assert read_json(marker)["segment_seq"] == 2
    assert list_history_page(cfg)["items"][0]["task_id"] == KEY
    event_log.segment_path(cfg, epoch, cfg.machine_name, 2).write_bytes(b"")
    assert_unavailable(cfg)


def test_legacy_snapshot_must_cover_retired_segment(cfg):
    seed(cfg, [KEY])
    epoch = projection.read_state(cfg)["generation"]
    marker = _stream(cfg).with_name("committed.json")
    saved = read_json(marker)
    event_log.compact_epoch(cfg, epoch, retain_segments=0)
    assert not marker.exists()
    # A compactor that predates markers would leave this file untouched.
    atomic_replace(marker, saved)
    assert observer.read_dashboard_summary(cfg)["phase_counts"]["queued"] == 1
    atomic_replace(marker, {**saved, "byte_offset": saved["byte_offset"] + 1})
    assert_unavailable(cfg)


def test_missing_legacy_boundary_and_extra_suffix_are_distinct_from_loss(cfg):
    seed(cfg, [KEY])
    stream = _stream(cfg)
    marker = stream.with_name("committed.json")
    marker.unlink()
    assert observer.read_dashboard_summary(cfg)["phase_counts"]["queued"] == 1
    change(cfg, KEY, "failed")
    assert marker.is_file()
    data = stream.read_bytes()
    first_end = event_log.read_segment_frames(stream)[0][0][0]
    stream.write_bytes(data + data[first_end:-1])
    assert list_history_page(cfg)["items"][0]["task_id"] == KEY
    submit(cfg, ["true"], task_id="task00000002")
    counts = observer.read_dashboard_summary(cfg)["phase_counts"]
    assert counts["queued"] == counts["failed"] == 1


def test_another_machine_cannot_hide_suffix_loss_from_a_warm_cache_or_audit(cfg):
    from qqtools.plugins.qexp.runtime.maintenance_steps import advance_task_observation_step

    seed(cfg, [KEY])
    epoch = projection.read_state(cfg)["generation"]
    event = event_log.task_to_upsert_event(load_task(cfg, KEY))
    event_log.append_events(cfg, epoch, [event], machine_name="peer", publish=True)
    assert observer.read_dashboard_summary(cfg)["counts_exact"]
    peer = event_log.segment_path(cfg, epoch, "peer", 1)
    peer.write_bytes(b"")
    # The sum of stream sizes is unchanged, so checking only that sum would accept stale rows.
    event_log.append_events(cfg, epoch, [event], publish=True)
    assert_unavailable(cfg)
    cursor = {}
    for _ in range(2):
        result = advance_task_observation_step(cfg, cursor=cursor)
        assert not result.completed
        cursor = result.cursor
        if cursor.get("requested"):
            break
    assert cursor["requested"]
    assert finish_build(cfg)["generation"] != epoch
    assert observer.read_dashboard_summary(cfg)["phase_counts"]["queued"] == 1


@pytest.mark.parametrize("fault", ["identity", "offset", "symlink", "oversized"])
def test_untrusted_stream_boundary_never_authorizes_a_page(cfg, fault):
    seed(cfg, [KEY])
    marker = _stream(cfg).with_name("committed.json")
    value = read_json(marker)
    if fault == "symlink":
        marker.unlink()
        marker.symlink_to("absent")
    elif fault == "oversized":
        marker.write_bytes(b" " * 4097)
    else:
        value.update({"machine": "other"} if fault == "identity" else {"byte_offset": True})
        atomic_replace(marker, value)
    assert_unavailable(cfg)
    assert projection.inspect_observation(cfg, verify_streams=True)["reason"] == "committed_tail_lost"


@pytest.mark.parametrize("case", ["unrelated", "interrupted", "collision"])
def test_prefix_refuses_an_unpublished_peer(cfg, tmp_path, monkeypatch, case):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from qqtools.plugins.qexp.cli.errors import CliUsageError

    target = KEY
    peer = "task00000002" if case == "collision" else "beta00000002"

    def create(key):
        return submit(cfg, ["true"], task_id=key, name=key, group="experiment", requested_gpus=0, requested_cpus=3)

    create(target)
    if case != "collision":
        create(peer)

    def resolve(key, mode="read"):
        return resolve_target(cfg, tmp_path / "runtime", key, mode=mode, allow_interactive=False)

    prefix = target[:8]
    assert resolve(prefix) == target
    append = event_log.append_events
    entered, resume = Event(), Event()

    def pause(*args, **kwargs):
        entered.set()
        assert resume.wait(10)
        if case == "interrupted":
            raise OSError("append interrupted")
        return append(*args, **kwargs)

    with monkeypatch.context() as mp, ThreadPoolExecutor(max_workers=1) as pool:
        mp.setattr(event_log, "append_events", pause)
        future = pool.submit(create, peer) if case == "collision" else pool.submit(change, cfg, peer, "failed")
        try:
            assert entered.wait(10)
            before = projection.read_state(cfg)
            for mode in ("read", "write", "plumbing"):
                assert resolve(target, mode) == target
                with pytest.raises(ObservationError) as exc:
                    resolve(prefix, mode)
                assert exc.value.code == "index_unavailable"
            assert projection.read_state(cfg) == before
        finally:
            resume.set()
        future.result(timeout=10)
    if case == "collision":
        with pytest.raises(CliUsageError, match="ambiguous"):
            resolve(prefix)
    else:
        if case == "interrupted":
            with pytest.raises(ObservationError) as exc:
                resolve(prefix)
            assert exc.value.code == "index_unavailable"
            finish_build(cfg)
        assert resolve(prefix) == target
