"""Publication cuts, committed visibility and file-backed SQLite interleavings."""

import multiprocessing
import os

import pytest

from qqtools.plugins.qexp import observer, submit
from qqtools.plugins.qexp.cli.errors import CliOperationalError
from qqtools.plugins.qexp.cli.target_resolver import resolve_target
from qqtools.plugins.qexp.commands import plumbing
from qqtools.plugins.qexp.runtime import project_activation, submission
from qqtools.plugins.qexp.runtime.locks import exclusive, task_writer_lock
from qqtools.plugins.qexp.runtime.observation import event_log, projection
from qqtools.plugins.qexp.runtime.observation.api import ObservationError, list_history_page
from qqtools.plugins.qexp.runtime.observation.local_cache import LocalObservationCache
from qqtools.plugins.qexp.runtime.observation.maintenance import ObservationMaintenance, request_rebuild
from qqtools.plugins.qexp.runtime.paths import submission_path
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import delete_task, load_task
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


@pytest.mark.parametrize("group", ["experiment", None])
def test_rebuild_excludes_staging_and_replay_publishes_whole_batch(cfg, group):
    crash(stage, cfg, group)
    (source,) = (cfg.shared_root / "tasks").glob("*.json")
    task = load_task(cfg, source.stem)
    if group is None:
        from qqtools.plugins.qexp.scheduling.offline_authority import cancel_task

        before = source.read_bytes()
        with pytest.raises(ValueError, match="not committed"):
            cancel_task(cfg, task.task_id)
        assert source.read_bytes() == before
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
    assert len(observer.list_tasks(cfg, fields=())) == 2
    assert resolve_target(cfg, cfg.runtime_root, task.name, mode="read") == task.task_id
    assert len(observer.list_tasks_page(cfg)["items"]) == 2
    assert observer.read_dashboard_summary(cfg)["phase_counts"]["queued"] == 2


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

    def fail(*args):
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
    def fail(*args):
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
