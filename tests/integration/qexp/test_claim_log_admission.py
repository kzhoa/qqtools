"""Claim must recheck Attempt log readiness after waiting for Task authority."""

import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
from qqtools.plugins.qexp.agent.project_io.fence import MutationFence
from qqtools.plugins.qexp.agent.project_io.handlers import scheduler_ops
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.runtime import submission
from qqtools.plugins.qexp.runtime.attempt_logs import log_admission_status, log_readiness, new_generation
from qqtools.plugins.qexp.runtime.authority_lock import authority_locks as _authority_locks
from qqtools.plugins.qexp.runtime.locks import exclusive, task_lock
from qqtools.plugins.qexp.runtime.paths import attempt_path, task_path
from qqtools.plugins.qexp.runtime.resources.reservations import (
    ReservationIdentity,
    classify_executor_offer,
    reserve,
    reserved_gpu_ids,
)
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.scheduling import project_io_transitions
from tests.helpers.qexp import scheduling as test_scheduling

pytestmark = pytest.mark.integration


def _invalidate_while_claim_waits(monkeypatch, cfg, task, claim):
    entered = Event()
    start_acquisition = Event()
    acquiring = Event()
    authority_locks = _authority_locks

    @contextmanager
    def observe_authority_wait(cfg, task, **kwargs):
        entered.set()
        assert start_acquisition.wait(5), "test did not permit authority acquisition"
        acquiring.set()
        with authority_locks(cfg, task, **kwargs):
            yield

    before = task_path(cfg.shared_root, task.task_id).read_bytes()
    readiness = log_admission_status(cfg.shared_root)
    assert readiness["state"] == "ready"
    monkeypatch.setattr(test_scheduling, "authority_locks", observe_authority_wait)
    monkeypatch.setattr(project_io_transitions, "authority_locks", observe_authority_wait)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(claim)
        try:
            if not entered.wait(5):
                outcome = pending.result() if pending.done() else "still running"
                pytest.fail(f"claim did not reach the Task authority lock: {outcome!r}")
            with task_lock(cfg.shared_root, task.task_id) as holds_task:
                assert holds_task
                start_acquisition.set()
                assert acquiring.wait(5), "claim did not attempt to acquire authority"
                # Invalidate the receipt under the same generation fence as its writers.
                with exclusive(cfg.shared_root / "locks/attempt-log-generation.lock", blocking=False) as acquired:
                    assert acquired
                    generation = new_generation()
                    generation["attempt_log_generation"]["previously_verified_generation"] = readiness["generation"]
                    atomic_replace(cfg.shared_root / "schema/attempt-log-generation.json", generation)
                assert log_admission_status(cfg.shared_root)["reason"] == "current_attempt_log_unavailable"
        finally:
            start_acquisition.set()
        outcome = pending.result(timeout=5)

    assert task_path(cfg.shared_root, task.task_id).read_bytes() == before
    assert not attempt_path(cfg.shared_root, task.task_id, task.attempt_control["next_attempt_number"]).exists()
    return outcome


def _consume(executor, request):
    executor.start(request.request_id)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        executor.poll()
        result = executor.consume(request.request_id, request)
        if result is not None:
            return result.evidence
        time.sleep(0.01)
    raise AssertionError("Project I/O request did not complete")


def test_direct_claim_rechecks_log_admission_after_task_authority_wait(tmp_path, monkeypatch):
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    task = submit(cfg, ["true"])

    outcome = _invalidate_while_claim_waits(
        monkeypatch, cfg, task, lambda: test_scheduling.claim_task(cfg, task.task_id, [0])
    )

    assert outcome is None
    assert not reserved_gpu_ids(cfg.runtime_root)


def test_project_io_claim_rechecks_log_admission_after_task_authority_wait(tmp_path, monkeypatch):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    revision, _ = runtime.load_registry()
    task = submit(cfg, ["true"])
    executor = ProjectIOExecutor(runtime)
    try:
        epoch = executor.begin_epoch()
        observe = executor.prepare_scheduler_observe(
            binding, revision, lane="gpu", admission_role="primary", cursor_namespace="scheduler-primary-gpu"
        )
        observed = _consume(executor, observe)
        candidate = dict(observed["candidate"])
        assert candidate["task_id"] == task.task_id
        request_id = uuid.uuid4().hex
        reservation = reserve(
            runtime.root,
            task.task_id,
            [0],
            attempt_id=candidate["attempt_id"],
            fencing_token=candidate["fencing_token"],
            project_id=binding.project_id,
            shared_root=str(binding.shared_root),
            machine_name=binding.machine_name,
            executor_epoch=epoch,
            executor_request_id=request_id,
            registration_generation=binding.registration_generation,
        )["reservation"]
        offer = {
            "offer_id": reservation["reservation_id"],
            "acquisition_id": reservation["acquisition_id"],
            "reservation_id": reservation["reservation_id"],
            "executor_epoch": epoch,
            "request_id": request_id,
            "project_id": binding.project_id,
            "shared_root": str(binding.shared_root),
            "registration_generation": binding.registration_generation,
            "gpu_ids": [0],
            "cpu_slots": 0,
            "admitted_as_borrow": False,
            **{
                field: candidate.get(field)
                for field in (
                    "task_id",
                    "attempt_id",
                    "attempt_number",
                    "fencing_token",
                    "lane",
                    "group_name",
                    "group_dispatch_epoch",
                    "group_worker_set_epoch",
                    "worker_state_epoch",
                    "worker_scheduling_role",
                    "gpu_limit_gpus",
                )
            },
        }
        claim = executor.prepare_scheduler_claim(
            binding,
            revision,
            lane="gpu",
            admission_role="primary",
            candidate=candidate,
            offer=offer,
            cursor=observed["cursor"],
            request_id=request_id,
            source_revisions=observed["source_revisions"],
        )

        outcome = _invalidate_while_claim_waits(
            monkeypatch,
            cfg,
            task,
            lambda: scheduler_ops._scheduler_claim(
                claim, runtime.root, MutationFence(claim, runtime.root, executor.paths)
            ),
        )

        assert outcome == {"outcome": "no_claim", "reason": "attempt_logs_unverified"}
        assert (
            classify_executor_offer(runtime.root, ReservationIdentity.from_record(reservation))
            == "matching_provisional"
        )
    finally:
        executor.shutdown()


def test_submission_rechecks_log_readiness_after_waiting_for_protocol_lock(tmp_path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    protocol_lock = submission._submission_protocol_lock

    @contextmanager
    def invalidate_before_acquisition(*args, **kwargs):
        with exclusive(cfg.shared_root / "locks/attempt-log-generation.lock"):
            atomic_replace(cfg.shared_root / "schema/attempt-log-generation.json", new_generation())
        with protocol_lock(*args, **kwargs):
            yield

    monkeypatch.setattr(submission, "_submission_protocol_lock", invalidate_before_acquisition)
    with pytest.raises(RuntimeError, match="Attempt log readiness"):
        submit(cfg, ["true"], idempotency_key="blocked")
    for directory in ("tasks", "operations/submissions", "idempotency/submissions"):
        assert not any((cfg.shared_root / directory).iterdir())


def test_submission_pins_log_generation_through_idempotency_publication(tmp_path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    create = submission.create_if_absent
    published = []

    def observe_create(path, value):
        with exclusive(cfg.shared_root / "locks/attempt-log-generation.lock", blocking=False) as acquired:
            assert not acquired
        create(path, value)
        published.append(path.parent.relative_to(cfg.shared_root).as_posix())

    monkeypatch.setattr(submission, "create_if_absent", observe_create)
    submit(cfg, ["true"], idempotency_key="accepted")
    assert published == ["operations/submissions", "idempotency/submissions"]


def test_committed_submission_replay_remains_available_during_log_incident(tmp_path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    first = submit(cfg, ["true"], task_id="stabef379000", idempotency_key="accepted")
    readiness = log_readiness(cfg.shared_root)
    generation = new_generation()
    generation["attempt_log_generation"]["previously_verified_generation"] = readiness["generation"]
    atomic_replace(cfg.shared_root / "schema/attempt-log-generation.json", generation)
    assert log_admission_status(cfg.shared_root)["reason"] == "current_attempt_log_unavailable"

    replay = submit(cfg, ["true"], task_id="stabef379000", idempotency_key="accepted")
    assert replay.task_id == first.task_id
    with pytest.raises(RuntimeError, match="Attempt log readiness"):
        submit(cfg, ["true"], task_id="new115000000", idempotency_key="new")
