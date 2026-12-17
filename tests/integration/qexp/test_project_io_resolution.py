"""Cross-entry recovery with real directory syncs except at the injected fault."""

import os
import time
from dataclasses import replace
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_io import executor as module
from qqtools.plugins.qexp.agent.project_io.controller import ProjectIOController
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor, ProjectIOProtocolError
from qqtools.plugins.qexp.agent.project_io.protocol import ProjectIOProcess, ProjectIOResult
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.runtime.locks import exclusive
from qqtools.plugins.qexp.runtime.records import utc_now
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.submission_control_continuation import submission_control_continuation
from tests.helpers.qexp.resources import track_and_shutdown_project_io_executors
from tests.integration.qexp.test_project_io_controller import _advance_until_validated
from tests.integration.qexp.test_project_io_executor import _registered

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _cleanup(monkeypatch):
    yield from track_and_shutdown_project_io_executors(monkeypatch)


@pytest.fixture
def case(tmp_path):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _, binding, revision = _registered(tmp_path, "project", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    return executor, binding, revision


@pytest.fixture
def barriers(case, monkeypatch):
    executor, _, _ = case
    sync = os.fsync
    failed = set()
    events = []

    def inject(fd):
        path = Path(os.readlink(f"/proc/self/fd/{fd}"))
        if path.parent == executor.paths["project_io_root"] and path.is_dir():
            events.append(path.name)
            if path.name in failed:
                raise OSError(5, f"injected failure {path.name}")
        return sync(fd)

    monkeypatch.setattr(os, "fsync", inject)
    return events, failed


def _completed(executor, binding, revision):
    request = executor.prepare_validate_binding(binding, revision)
    result = ProjectIOResult(request, "retryable_error", "project_io_binding_validation_failed", utc_now(), {})
    atomic_replace(executor._record_path("results", request.request_id), result.to_dict())
    return request, result


def _exit_prewarmed_worker(executor):
    # A worker from the old epoch holds a physical slot until it exits.
    idle = executor._pool.idle()
    assert idle is not None
    idle.channel.close()
    idle.child.wait(timeout=5)


@pytest.mark.parametrize(
    ("cut", "entry"),
    [
        ("results", "poll"),
        ("results", "restart"),
        ("results", "consume"),
        ("resolved", "poll"),
        ("resolved", "consume"),
        ("processes", "restart"),
    ],
)
def test_replay_retries_failed_barrier_before_request_removal(case, barriers, cut, entry):
    executor, binding, revision = case
    events, failed = barriers
    request, result = _completed(*case)
    key = request.request_id
    if cut == "processes":
        process = ProjectIOProcess(request, 2_000_000_000, 1, request.prepared_at, "running")
        atomic_replace(executor._record_path("processes", key), process.to_dict())
    failed.add(cut)
    with pytest.raises(OSError):
        executor.resolve_stale_request(key, request)
    events.clear()
    if entry == "restart":
        _exit_prewarmed_worker(executor)
        executor = ProjectIOExecutor(executor.runtime)
        executor.begin_epoch()
    elif entry == "consume":
        with pytest.raises(OSError):
            executor.consume(key, request)
    else:
        assert executor.poll()["envelope"] == "unknown"
    assert cut in events and "requests" not in events
    assert executor._load_request(key) == request
    failed.clear()
    assert executor.poll()["free_slot_count"] == 4
    assert executor._find_resolution(key, request) == ("stale", result)
    assert events.index(cut) < events.index("requests")


def test_consumed_worker_result_survives_interrupted_cleanup_without_redispatch(case, barriers, monkeypatch):
    executor, binding, revision = case
    _, failed = barriers
    runtime = executor.runtime
    controller = ProjectIOController(runtime, executor)
    runtime.working_set.reconcile([binding], revision=revision)
    _advance_until_validated(controller, [binding], revision, binding.project_id)
    controller.advance_observation_maintenance([binding], revision)
    (request,) = executor.unresolved_requests()
    assert request.operation_kind == "observation_service"
    key = request.request_id
    deadline = time.monotonic() + 7
    while time.monotonic() < deadline:
        executor.poll()
        result = executor.load_result(key)
        if result is not None and not executor._record_path("processes", key).exists():
            break
        time.sleep(0.01)
    else:
        pytest.fail(str(executor.status_view()))
    assert result.status == "completed"
    failed.add("results")
    with pytest.raises(OSError, match="injected"):
        controller.advance_observation_maintenance([binding], revision)
    assert executor._find_resolution(key, request) == ("consumed", result)
    assert executor.load_result(key) is None
    failed.clear()
    delivered = []
    consume = executor.consume

    def observe(*args, **kwargs):
        value = consume(*args, **kwargs)
        delivered.append(value)
        return value

    monkeypatch.setattr(executor, "consume", observe)
    controller.advance_observation_maintenance([binding], revision)
    assert not executor._record_path("processes", key).exists()
    assert delivered == [result]
    assert consume(key, request) is None
    assert executor.poll()["free_slot_count"] == 4


def test_consumed_receipt_blocks_start_and_is_pinned_until_epoch_change(case, barriers):
    executor, _, _ = case
    _, failed = barriers
    request, result = _completed(*case)
    key = request.request_id
    failed.add("results")
    with pytest.raises(OSError):
        executor.consume(key, request)
    failed.clear()
    assert executor.start(key) is None
    assert executor.load_result(key) == result
    assert not executor.resolve_stale_request(key, request)
    assert executor.consume(key, replace(request, registry_revision=request.registry_revision + 1)) is None
    assert executor._load_request(key) == request
    assert executor.poll()["free_slot_count"] == 3
    _exit_prewarmed_worker(executor)
    executor.begin_epoch()
    assert executor.poll()["free_slot_count"] == 4
    assert executor.consume(key, request) is None


def test_eviction_requires_durable_request_absence(case, barriers, tmp_path, monkeypatch):
    executor, binding, _ = case
    events, failed = barriers
    _, second, revision = _registered(tmp_path, "second", executor.runtime)
    request, result = _completed(executor, binding, revision)
    other, other_result = _completed(executor, second, revision)
    monkeypatch.setattr(module, "PROJECT_IO_MAX_RESOLVED_RECORDS", 1)
    failed.add("requests")
    with pytest.raises(OSError):
        executor.consume(request.request_id, request)
    events.clear()
    with pytest.raises(OSError):
        executor.consume(other.request_id, other)
    assert "requests" in events and "resolved" not in events
    assert executor._find_resolution(request.request_id, request) == ("consumed", result)
    assert executor._find_resolution(other.request_id, other) is None
    failed.clear()
    assert executor.consume(other.request_id, other) == other_result


@pytest.mark.parametrize("kind", ["stale", "consumed"])
def test_conflict_preserves_both_records(case, kind):
    executor, _, _ = case
    request, result = _completed(*case)
    key = request.request_id
    archived = replace(result, evidence={"exception_type": "Different"})
    with exclusive(executor.paths["project_io_lock"]):
        executor._commit_resolution(key, kind, request, archived)
    assert executor.poll()["envelope"] == "unknown"
    with pytest.raises(ProjectIOProtocolError):
        executor.consume(key, request)
    assert executor.load_result(key) == result
    assert executor._find_resolution(key, request) == (kind, archived)


def test_interrupted_reset_requires_result_barrier_before_stale_cleanup(case, barriers):
    executor, binding, revision = case
    _, failed = barriers
    request = executor.prepare_submission_control_service(
        binding, revision, continuation=submission_control_continuation()
    )
    key = request.request_id
    process = ProjectIOProcess(request, 2_000_000_000, 1, request.prepared_at, "running")
    atomic_replace(executor._record_path("processes", key), process.to_dict())
    assert executor.poll()["envelope"] == "healthy"
    assert executor.load_result(key).status == "outcome_unknown"
    failed.add("results")
    with pytest.raises(OSError):
        executor.reset_ambiguous_service_for_retry(key, request, expected_kind=request.operation_kind)
    assert executor.load_result(key) is None
    with pytest.raises(OSError):
        executor.resolve_stale_request(key, request)
    assert executor._load_request(key) == request
    failed.clear()
    assert executor.resolve_stale_request(key, request)


def test_turn_exit_does_not_release_capacity_after_failed_directory_sync(case, barriers):
    executor, binding, revision = case
    events, failed = barriers
    controller = ProjectIOController(executor.runtime, executor)
    snapshot = dict(
        instance_id="agent-1",
        pid=123,
        visible_gpu_ids=[0],
        heartbeat_interval_seconds=5.0,
        started_at=utc_now(),
        gpu_policy={"mode": "all", "warnings": []},
    )
    request = executor.prepare_machine_snapshot_publish(
        binding, revision, reserved_gpu_ids=[], reservation_summaries=[], **snapshot
    )
    executor.runtime.publish_machine_snapshot_intent(
        bindings=[], registry_revision=revision, reservations=[], **snapshot
    )
    key = request.request_id
    result = ProjectIOResult(request, "retryable_error", "project_io_machine_snapshot_publish_failed", utc_now(), {})
    atomic_replace(executor._record_path("results", key), result.to_dict())
    with controller.admission_turn():
        assert controller.turn_tracker.poll()[1] == (request,)
        failed.add("results")
        assert controller.advance_binding_validation([], revision) == {}
        assert not controller.turn_tracker.active
        assert executor.load_result(key) is None
        assert controller.turn_tracker.poll()[1] == (request,)
        events.clear()
    assert "results" in events and "requests" not in events
    assert executor._load_request(key) == request
    assert executor.status_view()["envelope"] == "unknown"
    failed.clear()
    assert executor.poll()["free_slot_count"] == 4
    assert executor._find_resolution(key, request) == ("stale", result)


def test_authority_retry_flag_cannot_restart_consumed_error(case, barriers):
    executor, binding, revision = case
    _, failed = barriers
    request = executor.prepare_authority_termination_commit(
        binding,
        revision,
        task_id="running-task",
        attempt_id="running-task-attempt-1",
        attempt_number=1,
        fencing_token=1,
        reservation_id=None,
        process_identity=dict(
            wrapper_pid=None, wrapper_start_time_ticks=None, process_group_id=None, process_group_start_time_ticks=None
        ),
        decision_id="synthetic-decision",
        decision_token=1,
        authority_outcome="terminal",
        reason="completed",
        source_revisions={"task": 0, "attempt_digest": "a" * 64},
    )
    key = request.request_id
    result = ProjectIOResult(
        request, "retryable_error", "project_io_authority_termination_commit_failed", utc_now(), {}
    )
    atomic_replace(executor._record_path("results", key), result.to_dict())
    failed.add("results")
    with pytest.raises(OSError):
        executor.consume(key, request)
    failed.clear()
    assert executor.start(key, reconcile_authority_termination_commit=True) is None
    assert not executor._record_path("processes", key).exists()
    assert executor.consume(key, request) == result
    assert executor.consume(key, request) is None


@pytest.mark.parametrize("count", [1, 4])
@pytest.mark.parametrize("change_registry", [False, True])
def test_interrupted_snapshot_consumer_releases_all_owners(
    tmp_path, case, barriers, count, change_registry, monkeypatch
):
    from qqtools.plugins.qexp.agent.dispatch_loop import dispatch_machine_cycle_locked

    executor, _, _ = case
    runtime = executor.runtime
    for index in range(1, count):
        _registered(tmp_path, f"project-{index}", runtime)
    revision, bindings = runtime.load_registry()
    controller = ProjectIOController(runtime, executor)
    runtime.project_io_executor = executor
    runtime.project_io_controller = controller
    driver = controller._heartbeat_driver
    events, failed = barriers
    snapshot = dict(
        instance_id="agent-a",
        pid=os.getpid(),
        visible_gpu_ids=[0],
        heartbeat_interval_seconds=5,
        started_at=utc_now(),
        gpu_policy={"mode": "all", "warnings": []},
    )
    try:
        for binding in bindings:
            _advance_until_validated(controller, bindings, revision, binding.project_id)
        requests = []
        for binding in bindings:
            deadline = time.monotonic() + 5
            while not executor.poll()["free_slot_count"]:
                if time.monotonic() >= deadline:
                    pytest.fail(str(executor.status_view()))
                time.sleep(0.01)
            request = executor.prepare_machine_snapshot_publish(
                binding, revision, reserved_gpu_ids=[], reservation_summaries=[], **snapshot
            )
            key = request.request_id
            assert executor.start(key) is not None
            deadline = time.monotonic() + 6
            while time.monotonic() < deadline:
                executor.poll()
                result = executor.load_result(key)
                if result and not executor._record_path("processes", key).exists():
                    break
                time.sleep(0.01)
            assert result and result.status == "completed"
            identity = controller._services.request_identity(request)
            failed.add("results")
            with pytest.raises(OSError, match="injected failure results"):
                driver._advance_machine_snapshot_request(identity, request, "agent-a", revision)
            failed.clear()
            assert executor._find_resolution(key, request) == ("consumed", result)
            assert executor.start(key) is None
            requests.append(request)
        status = executor.poll()
        assert status["free_slot_count"] == 4 - count
        assert status["active_worker_count"] == 0
        events.clear()
        assert len(executor._snapshot_claims) == count
        delivered = []
        record = driver.snapshots.record_consumed_result

        def track_delivery(identity, consumed, **kwargs):
            delivered.append(consumed.request)
            return record(identity, consumed, **kwargs)

        monkeypatch.setattr(driver.snapshots, "record_consumed_result", track_delivery)
        if change_registry:
            _registered(tmp_path, "peer", runtime)
            revision, bindings = runtime.load_registry()
        runtime.publish_machine_snapshot_intent(
            bindings=bindings, registry_revision=revision, reservations=[], **snapshot
        )
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            dispatch_machine_cycle_locked(runtime, available_gpus=[])
            pending = executor.unresolved_requests()
            assert len(pending) <= 4 and len(executor._pool.workers) <= 4
            validated = set(runtime.last_cycle_validated_project_ids)
            if len(validated) == len(bindings) and not any(r in pending for r in requests):
                break
            time.sleep(0.02)
        assert validated == {binding.project_id for binding in bindings}
        assert all(delivered.count(request) == (0 if change_registry else 1) for request in requests)
        assert not any(r in pending for r in requests)
        for request in requests:
            assert executor._find_resolution(request.request_id, request)[0] == "consumed"
        assert events.index("resolved") < events.index("results") < events.index("requests")
    finally:
        failed.clear()
        if getattr(runtime, "attempt_supervision_coordinator", None) is not None:
            runtime.attempt_supervision_coordinator.close()
        executor.shutdown()


def _snapshot_result(case):
    executor, binding, revision = case
    request = executor.prepare_machine_snapshot_publish(
        binding,
        revision,
        instance_id="agent-a",
        pid=os.getpid(),
        visible_gpu_ids=[0],
        reserved_gpu_ids=[],
        reservation_summaries=[],
        heartbeat_interval_seconds=5,
        started_at=utc_now(),
        gpu_policy={"mode": "all", "warnings": []},
    )
    result = ProjectIOResult(request, "retryable_error", "project_io_machine_snapshot_publish_failed", utc_now(), {})
    atomic_replace(executor._record_path("results", request.request_id), result.to_dict())
    return request, result


@pytest.mark.parametrize("cut", ["before_archive", "resolved", "results"])
def test_snapshot_replay_excludes_other_consumers_even_after_failure(case, barriers, monkeypatch, cut):
    executor, _, _ = case
    request, result = _snapshot_result(case)
    key = request.request_id
    owner, other = object(), object()
    _, failed = barriers

    def fail_write(*args, **kwargs):
        raise OSError("injected before archive publication")

    with monkeypatch.context() as patch:
        if cut == "before_archive":
            patch.setattr(executor, "_write_record", fail_write)
        else:
            failed.add(cut)
        with pytest.raises(OSError, match="injected"):
            executor.consume(key, request, snapshot_consumer=owner)
        assert executor.consume(key, request, snapshot_consumer=other) is None
    failed.clear()
    assert executor.consume(key, request) is None
    assert executor.consume(key, request, snapshot_consumer=other) is None
    assert executor.consume(key, request, snapshot_consumer=owner) == result
    assert not executor.unresolved_requests()
    assert not executor._snapshot_claims


def test_obsolete_snapshot_replay_requires_original_receipt_and_newer_registry(case, barriers, tmp_path, monkeypatch):
    executor, _, _ = case
    request, result = _snapshot_result(case)
    key = request.request_id
    owner = object()
    events, failed = barriers
    failed.add("results")
    with pytest.raises(OSError):
        executor.consume(key, request, snapshot_consumer=owner)
    failed.clear()

    def resolve(token):
        return executor.resolve_stale_machine_snapshot(key, request, snapshot_consumer=token)

    assert not resolve(owner)
    _registered(tmp_path, "peer", executor.runtime)
    assert not resolve(object())
    assert not executor.resolve_stale_machine_snapshot(key, request)
    with monkeypatch.context() as patch:
        patch.setattr(executor, "_settle_request_process_locked", lambda _: False)
        assert not resolve(owner)
    (path,) = executor.paths["project_io_resolved"].glob(f"*-{key}.json")
    original = module.read_json_limited(path, max_bytes=65536, record_type="project_io_resolution")
    other = original["project_io_resolution"].copy()
    other["sequence"] += 1
    other_path = path.with_name(f"{other['sequence']:020d}-{key}.json")
    path.unlink()
    atomic_replace(other_path, {"project_io_resolution": other})
    assert not resolve(owner)
    other_path.unlink()
    atomic_replace(path, original)
    conflict = replace(result, completed_at="2026-01-01T00:00:00+00:00")
    atomic_replace(executor._record_path("results", key), conflict.to_dict())
    with pytest.raises(ProjectIOProtocolError, match="conflicts"):
        resolve(owner)
    atomic_replace(executor._record_path("results", key), result.to_dict())
    failed.add("results")
    with pytest.raises(OSError):
        resolve(owner)
    failed.clear()
    events.clear()
    assert resolve(owner)
    assert events == ["resolved", "processes", "results", "requests"]
    assert not executor._snapshot_claims
    assert executor._find_resolution(key, request) == ("consumed", result)


def test_snapshot_claim_does_not_cross_epoch_or_operation(case, barriers):
    executor, binding, revision = case
    request, _ = _completed(executor, binding, revision)
    with pytest.raises(ValueError):
        executor.consume(request.request_id, request, snapshot_consumer=object())
    executor.consume(request.request_id, request)
    snapshot, _ = _snapshot_result(case)
    _, failed = barriers
    failed.add("results")
    with pytest.raises(OSError):
        executor.consume(snapshot.request_id, snapshot, snapshot_consumer=object())
    failed.clear()
    executor.begin_epoch()
    assert not executor._snapshot_claims
    assert not executor.unresolved_requests()
