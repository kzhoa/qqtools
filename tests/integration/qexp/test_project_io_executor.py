from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.lifecycle import get_machine_agent_status
from qqtools.plugins.qexp.agent.project_io import executor as project_io_executor_module
from qqtools.plugins.qexp.agent.project_io import worker as project_io_worker_module
from qqtools.plugins.qexp.agent.project_io.controller import ProjectIOController
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor, ProjectIOProtocolError
from qqtools.plugins.qexp.agent.project_io.handlers import activation_ops as project_io_activation_ops
from qqtools.plugins.qexp.agent.project_io.handlers import machine_ops as project_io_machine_ops
from qqtools.plugins.qexp.agent.project_io.handlers import scheduler_ops as project_io_scheduler_ops
from qqtools.plugins.qexp.agent.project_io.protocol import (
    PROJECT_IO_MAX_RECORD_BYTES,
    PROJECT_IO_MAX_RESOLVED_BYTES,
    PROJECT_IO_MAX_RESOLVED_RECORDS,
    PROJECT_IO_OVERDUE_SECONDS,
    ProjectIOProcess,
    ProjectIOResult,
)
from qqtools.plugins.qexp.agent.project_io.scheduling import execution as scheduler_execution
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render
from qqtools.plugins.qexp.layout import shared_attempt_log_path
from qqtools.plugins.qexp.runtime import project_activation as project_activation_module
from qqtools.plugins.qexp.runtime.locks import exclusive, shared
from qqtools.plugins.qexp.runtime.paths import attempt_path, local_paths, shared_paths
from qqtools.plugins.qexp.runtime.project_activation import compact_project_activation, publish_project_activation
from qqtools.plugins.qexp.runtime.project_activation_consumers import read_consumer_progress
from qqtools.plugins.qexp.runtime.records import utc_now
from qqtools.plugins.qexp.runtime.resources.cpu_lane import initialize_cpu_lane_capacity, reserve_cpu
from qqtools.plugins.qexp.runtime.resources.reservations import (
    ReservationIdentity,
    attach_executor_offer,
    classify_executor_offer,
    reserve,
)
from qqtools.plugins.qexp.runtime.running_publication import publish_running_registration
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from tests.helpers.qexp.resources import track_and_shutdown_project_io_executors


@pytest.fixture(autouse=True)
def _cleanup_direct_project_io_executors(monkeypatch: pytest.MonkeyPatch):
    yield from track_and_shutdown_project_io_executors(monkeypatch)


def test_fresh_worker_import_does_not_load_executor_or_group_commands() -> None:
    source_root = Path(project_io_worker_module.__file__).parents[5]
    script = f"""
import importlib.abc
import sys

sys.path.insert(0, {str(source_root)!r})

class RejectExecutor(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "qqtools.plugins.qexp.agent.project_io.executor":
            raise RuntimeError("worker imported executor orchestration")
        return None

sys.meta_path.insert(0, RejectExecutor())
import qqtools.plugins.qexp.agent.project_io.worker
assert "qqtools.plugins.qexp.agent.project_io.executor" not in sys.modules
assert "qqtools.plugins.qexp.commands.group" not in sys.modules
"""

    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=10, check=False)

    assert result.returncode == 0, result.stderr


from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.version import __version__
from tests.helpers.qexp.scheduling import authorize_launch, claim_task
from tests.helpers.qexp.worker_diagnostics import describe_project_io_workers

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _registered(tmp_path: Path, name: str, runtime: MachineRuntime):
    cfg = init_shared_root(tmp_path / name / ".qexp", "gpu-1")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    revision, _bindings = runtime.load_registry()
    return cfg, binding, revision


def test_executor_rereads_live_evidence_after_same_path_replacement(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _, binding, revision = _registered(tmp_path, "project", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_validate_binding(binding, revision)
    assert executor.unresolved_requests() == (request,)

    path = executor.paths["project_io_requests"] / f"{request.request_id}.json"
    changed = request.to_dict()
    changed["project_io_request"]["protocol_version"] = True
    atomic_replace(path, changed)
    with pytest.raises(ValueError):
        executor.unresolved_requests()
    atomic_replace(path, request.to_dict())
    assert executor.unresolved_requests() == (request,)


def test_prepare_start_and_poll_scan_live_records_once(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _, binding, revision = _registered(tmp_path, "project", runtime)
    executor = ProjectIOExecutor(runtime)
    epoch = executor.begin_epoch()
    try:
        with patch.object(executor, "_scan_records", wraps=executor._scan_records) as scan:
            request = executor.prepare_validate_binding(binding, revision)
            assert scan.call_count == 1
            scan.reset_mock()
            with exclusive(executor.paths["project_io_lock"]):
                busy = executor.poll()
            assert busy["envelope"] == "unknown" and busy["free_slot_count"] == 0
            assert scan.call_count == 0
            status = executor.poll()
            assert status["executor_epoch"] == epoch
            assert status["free_slot_count"] == status["capacity"] - 1
            assert scan.call_count == 1
            scan.reset_mock()
            process = executor.start(request.request_id)
            assert process is not None and process.request == request
            assert scan.call_count == 1
    finally:
        executor.shutdown()


def test_poll_reports_capacity_reclaimed_by_archive_replay(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _, binding, revision = _registered(tmp_path, "project", runtime)
    executor = ProjectIOExecutor(runtime)
    epoch = executor.begin_epoch()
    request = executor.prepare_validate_binding(binding, revision)
    with exclusive(executor.paths["project_io_lock"]):
        # A crash after the archive commit can leave the live request on disk.
        executor._commit_resolution(request.request_id, "stale", request, None)

    before = executor.status_view()
    assert before["free_slot_count"] == before["capacity"] - 1
    polled = executor.poll()

    assert not executor._record_path("requests", request.request_id).exists()
    assert polled["executor_epoch"] == epoch
    assert polled["free_slot_count"] == before["capacity"]
    assert polled == executor.status_view()


def test_poll_projection_failure_allows_immediate_status_read(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    executor = ProjectIOExecutor(runtime)
    epoch = executor.begin_epoch()

    with patch.object(executor, "_status_from_records", side_effect=OSError("status unavailable")):
        failed = executor.poll()
    assert failed["envelope"] == "unknown"
    assert failed["free_slot_count"] == 0

    status = executor.status_view()
    assert status["executor_epoch"] == epoch
    assert status["envelope"] == "healthy"
    assert status["free_slot_count"] == status["capacity"]


def _wait_for_result(executor: ProjectIOExecutor, request_id: str, timeout: float = 5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        executor.poll()
        result = executor.load_result(request_id)
        if result is not None:
            return result
        time.sleep(0.02)
    raise AssertionError(f"executor request {request_id} did not publish a result")


def _wait_for_consumed(executor: ProjectIOExecutor, request, timeout: float = 5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = executor.consume(request.request_id, request)
        if result is not None:
            return result
        time.sleep(0.02)
    raise AssertionError(
        f"executor request {request.request_id} was not consumed: {describe_project_io_workers(executor)}"
    )


def _project_snapshot(root: Path) -> dict[str, tuple[int, int]]:
    return {
        str(path.relative_to(root)): (path.stat().st_mtime_ns, path.stat().st_size)
        for path in root.rglob("*")
        if path.is_file()
    }


def test_group_worker_handler_has_no_worker_entrypoint_dependency():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from qqtools.plugins.qexp.agent import group_service_worker; "
            "assert 'qqtools.plugins.qexp.agent.project_io.worker' not in sys.modules",
        ],
        check=True,
        timeout=10,
    )


def test_group_service_probe_and_advance_run_in_fresh_workers(tmp_path: Path, monkeypatch) -> None:
    from qqtools.plugins.qexp.agent.group_service_transport import (
        build_group_service_advance_request,
        build_group_service_probe_request,
        initial_group_service_continuation,
    )
    from qqtools.plugins.qexp.runtime.group_discovery.coverage import GroupCoverage
    from qqtools.plugins.qexp.runtime.group_discovery.probe import initial_group_service_probe_state
    from qqtools.plugins.qexp.runtime.paths import submission_path
    from tests.helpers.qexp_discovery import isolated_group, source_file

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg = isolated_group(tmp_path / "project", tail=1)
    from qqtools.plugins.qexp.runtime.group_discovery.discovery import publish_submission_debt
    from qqtools.plugins.qexp.runtime.group_discovery.locator import publish_group_locator_locked
    from qqtools.plugins.qexp.runtime.locks import group_writer_lock

    source_file(submission_path(cfg.shared_root, "batch"), operation="batch")
    with group_writer_lock(cfg, "experiment"):
        publish_submission_debt(cfg.shared_root, "experiment", "batch")
        publish_group_locator_locked(cfg, "experiment", "membership", "submission_commit")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    revision, _bindings = runtime.load_registry()
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    try:
        probe = executor.prepare_closed_request(
            binding,
            revision,
            build_group_service_probe_request(binding.machine_name, initial_group_service_probe_state()),
        )
        executor.start(probe.request_id)
        observed = _wait_for_consumed(executor, probe)
        assert observed.status == "completed"
        assert observed.evidence["state"] == "active"
        candidate = observed.evidence["candidate"]
        continuation = initial_group_service_continuation(candidate)

        # A killed worker may have committed part of the fenced Group
        # transaction before result publication. Preserve the exact intent,
        # clear only the proven-dead execution image, and replay it.
        interrupted = executor.prepare_closed_request(
            binding,
            revision,
            build_group_service_advance_request(
                binding.machine_name,
                candidate,
                continuation,
                observed.evidence["probe_state"],
            ),
        )
        dead_process = ProjectIOProcess(interrupted, 2_000_000_000, 1, interrupted.prepared_at, "running")
        atomic_replace(
            executor.paths["project_io_processes"] / f"{interrupted.request_id}.json",
            dead_process.to_dict(),
        )
        with pytest.raises(ValueError, match="replay"):
            executor.reset_ambiguous_replayable_request_for_retry(probe.request_id, probe)
        inspect_process_identity = project_io_executor_module.inspect_process_identity
        for process_state in ("same_live_process", "unverified"):
            monkeypatch.setattr(
                project_io_executor_module,
                "inspect_process_identity",
                lambda *_args, process_state=process_state: process_state,
            )
            assert not executor.reset_ambiguous_replayable_request_for_retry(interrupted.request_id, interrupted)
        monkeypatch.setattr(project_io_executor_module, "inspect_process_identity", inspect_process_identity)
        executor.poll()
        ambiguous = executor.load_result(interrupted.request_id)
        assert ambiguous is not None and ambiguous.status == "outcome_unknown"
        mismatched = replace(interrupted, registry_revision=interrupted.registry_revision + 1)
        assert not executor.reset_ambiguous_replayable_request_for_retry(interrupted.request_id, mismatched)
        assert executor.reset_ambiguous_replayable_request_for_retry(interrupted.request_id, interrupted)
        assert executor.start(interrupted.request_id) is not None
        replayed = _wait_for_consumed(executor, interrupted)
        assert replayed.status == "completed"
        continuation = replayed.evidence["continuation"]
        if replayed.evidence["state"] == "quiescent":
            assert GroupCoverage(cfg.shared_root, "experiment").status().is_complete
            return

        for _ in range(100):
            request = executor.prepare_closed_request(
                binding,
                revision,
                build_group_service_advance_request(
                    binding.machine_name,
                    candidate,
                    continuation,
                    observed.evidence["probe_state"],
                ),
            )
            executor.start(request.request_id)
            result = _wait_for_consumed(executor, request)
            assert result.status == "completed"
            continuation = result.evidence["continuation"]
            if result.evidence["state"] == "quiescent":
                break
        else:
            raise AssertionError("isolated Group discovery did not converge")
        assert GroupCoverage(cfg.shared_root, "experiment").status().is_complete
    finally:
        executor.shutdown()


def test_idle_requires_consumption_of_returning_executor_work(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _cfg, binding, revision = _registered(tmp_path, "project", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    try:
        assert not executor.has_unfinished_work()
        request = executor.prepare_validate_binding(binding, revision)
        assert executor.has_unfinished_work()
        assert executor.status_view()["envelope"] == "healthy"

        executor.start(request.request_id)
        assert executor.status_view()["envelope"] == "healthy"
        assert executor.has_unfinished_work()
        result = _wait_for_result(executor, request.request_id)
        assert result.status == "completed"
        assert executor.status_view()["envelope"] == "healthy"
        assert executor.has_unfinished_work()

        assert _wait_for_consumed(executor, request).status == "completed"
        assert not executor.has_unfinished_work()
    finally:
        executor.shutdown()


@pytest.mark.parametrize("evidence", ["none", "requests", "processes", "results", "symlink"])
def test_release_unprepared_offer_requires_absent_transport(tmp_path: Path, evidence: str) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, _revision = _registered(tmp_path, "project", runtime)
    executor = ProjectIOExecutor(runtime)
    epoch = executor.begin_epoch()
    request_id = uuid.uuid4().hex
    record = reserve(
        runtime.root,
        "task",
        [0],
        attempt_id="attempt",
        fencing_token=1,
        project_id=binding.project_id,
        shared_root=str(binding.shared_root),
        machine_name=binding.machine_name,
        executor_epoch=epoch,
        executor_request_id=request_id,
        registration_generation=binding.registration_generation,
    )["reservation"]
    identity = ReservationIdentity.from_record(record)
    before = _project_snapshot(cfg.shared_root)
    try:
        if evidence == "symlink":
            executor._record_path("requests", request_id).symlink_to(tmp_path / "missing")
            with pytest.raises(ProjectIOProtocolError):
                executor.release_unprepared_offer(identity)
            assert classify_executor_offer(runtime.root, identity) == "matching_provisional"
        elif evidence != "none":
            # Even malformed evidence prevents treating a transport as absent.
            atomic_replace(executor._record_path(evidence, request_id), {"invalid": True})
            assert executor.release_unprepared_offer(identity) is False
            assert classify_executor_offer(runtime.root, identity) == "matching_provisional"
        else:
            executor.begin_epoch()
            assert executor.release_unprepared_offer(identity) is True
            assert executor.release_unprepared_offer(identity) is True
            assert classify_executor_offer(runtime.root, identity) == "matching_released"
        assert _project_snapshot(cfg.shared_root) == before
    finally:
        executor.shutdown()


@pytest.mark.parametrize("resource", ["gpu", "cpu"])
def test_release_unprepared_offer_replays_exact_release_crash_pair(tmp_path: Path, resource: str) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _cfg, binding, _revision = _registered(tmp_path, "project", runtime)
    executor = ProjectIOExecutor(runtime)
    epoch = executor.begin_epoch()
    request_id = uuid.uuid4().hex
    owner = {
        "attempt_id": "attempt",
        "fencing_token": 1,
        "project_id": binding.project_id,
        "shared_root": str(binding.shared_root),
        "machine_name": binding.machine_name,
        "executor_epoch": epoch,
        "executor_request_id": request_id,
        "registration_generation": binding.registration_generation,
    }
    if resource == "gpu":
        record = reserve(runtime.root, "task", [0], **owner)["reservation"]
        released_dir = local_paths(runtime.root)["released"]
        provisional_dir = local_paths(runtime.root)["provisional"]
    else:
        initialize_cpu_lane_capacity(runtime.root, capacity=1)
        record = reserve_cpu(runtime.root, "task", 1, **owner)["reservation"]
        released_dir = local_paths(runtime.root)["cpu_released"]
        provisional_dir = local_paths(runtime.root)["cpu_provisional"]
    identity = ReservationIdentity.from_record(record)
    released = {
        "reservation": {
            **record,
            "state": "released",
            "released_at": "2026-10-02T00:00:00Z",
            "release_reason": "claim_offer_not_prepared",
        }
    }
    atomic_replace(released_dir / f"{identity.reservation_id}.json", released)
    try:
        assert classify_executor_offer(runtime.root, identity) == "conflict"
        assert executor.release_unprepared_offer(identity) is True
        assert classify_executor_offer(runtime.root, identity) == "matching_released"
        assert not (provisional_dir / f"{identity.reservation_id}.json").exists()
    finally:
        executor.shutdown()


def test_submission_control_service_resumes_shared_proofs_in_fresh_workers(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.runtime import submission_control as control
    from qqtools.plugins.qexp.runtime.paths import submission_path
    from qqtools.plugins.qexp.runtime.submission_control_continuation import submission_control_continuation

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project", runtime)
    task = submit(cfg, ["true"], working_dir=tmp_path)
    source = submission_path(cfg.shared_root, task.submission_operation_id)
    value = read_json(source)
    value["submission"]["resolved_context"]["retained_payload"] = "x" * 180_000
    atomic_replace(source, value)
    control.request_repair(cfg, task.submission_operation_id)
    control.request_control_rebuild(cfg)
    before_local = _project_snapshot(runtime.project_paths(binding.project_id)["root"])
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    continuation = submission_control_continuation()
    try:
        for _ in range(80):
            request = executor.prepare_submission_control_service(binding, revision, continuation=continuation)
            executor.start(request.request_id)
            result = _wait_for_consumed(executor, request)
            assert result.status == "completed"
            continuation = result.evidence["continuation"]
            if result.evidence["quiescent"]:
                break
        else:
            raise AssertionError("isolated Submission-control repair did not converge")
        assert control.read_control_state(cfg)["state"] == "active"
        assert control.read_submission_state(cfg, task.submission_operation_id) == "committed"
        assert not control.pending_path(cfg, task.submission_operation_id).exists()
        assert _project_snapshot(runtime.project_paths(binding.project_id)["root"]) == before_local
        assert not executor.unresolved_requests()
    finally:
        executor.shutdown()


def test_submission_control_service_preserves_possible_write_ambiguity(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.runtime.submission_control_continuation import submission_control_continuation

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _cfg, binding, revision = _registered(tmp_path, "project", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    try:
        cursor = submission_control_continuation()
        request = executor.prepare_submission_control_service(binding, revision, continuation=cursor)
        process = ProjectIOProcess(request, 2_000_000_000, 1, request.prepared_at, "running")
        atomic_replace(executor.paths["project_io_processes"] / f"{request.request_id}.json", process.to_dict())
        executor.poll()
        result = executor.load_result(request.request_id)
        assert result is not None and result.status == "outcome_unknown"
        assert executor.consume(request.request_id, request) is None
        assert executor.reset_ambiguous_service_for_retry(
            request.request_id, request, expected_kind="submission_control_service"
        )
        assert executor.start(request.request_id) is not None
        assert _wait_for_consumed(executor, request).status == "completed"
    finally:
        executor.shutdown()


def test_upgrade_service_requires_current_schema_in_fresh_worker(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    manifest = shared_paths(cfg.shared_root)["schema"] / "version.json"
    completed = manifest.read_bytes()
    manifest.unlink()
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    try:
        request = executor.prepare_upgrade_service(binding, revision)
        executor.start(request.request_id)
        assert _wait_for_consumed(executor, request).status == "retryable_error"
        assert not manifest.exists()
        manifest.write_bytes(completed)
        request = executor.prepare_upgrade_service(binding, revision)
        executor.start(request.request_id)
        result = _wait_for_consumed(executor, request)
        assert result.status == "completed"
        assert not result.evidence["pending"]
        assert not executor.has_unfinished_work()
    finally:
        executor.shutdown()


def test_upgrade_worker_absence_preserves_ambiguous_journal_recovery(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    try:
        request = executor.prepare_upgrade_service(binding, revision)
        process = ProjectIOProcess(request, 2_000_000_000, 1, request.prepared_at, "running")
        atomic_replace(executor.paths["project_io_processes"] / f"{request.request_id}.json", process.to_dict())
        executor.poll()
        result = executor.load_result(request.request_id)
        assert result is not None and result.status == "outcome_unknown"
        assert executor.consume(request.request_id, request) is None
        assert executor.reset_ambiguous_upgrade_service_for_retry(request.request_id, request)
        assert executor.start(request.request_id) is not None
        assert _wait_for_consumed(executor, request).status == "completed"
    finally:
        executor.shutdown()


@pytest.mark.parametrize("prepare_name", ["prepare_scheduler_ready_index_build"])
@pytest.mark.parametrize(
    ("cross_write_boundary", "late_epoch_fence"),
    [(False, False), (False, True), (True, True)],
    ids=["before_write-error", "before_write-fenced", "after_write-fenced"],
)
def test_scheduler_worker_error_preserves_write_boundary(
    tmp_path, monkeypatch, prepare_name, cross_write_boundary, late_epoch_fence
):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = getattr(executor, prepare_name)(binding, revision)
    pid = os.getpid()
    ticks = project_io_worker_module._process_start_time_ticks(pid)
    assert ticks is not None
    process = ProjectIOProcess(request, pid, ticks, request.prepared_at, "running")
    atomic_replace(executor.paths["project_io_processes"] / f"{request.request_id}.json", process.to_dict())

    def fail_slice(kind, cfg, before_shared_mutation):
        if cross_write_boundary:
            before_shared_mutation()
        if late_epoch_fence:
            executor.fence_epoch()
            return {"state": "active", "revision": 1, "phase": None, "build_id": None}
        raise OSError("injected scheduler I/O failure")

    monkeypatch.setattr(scheduler_execution, "run", fail_slice)
    assert project_io_worker_module._run(runtime.root, request.request_id) == 0
    result = executor.load_result(request.request_id)
    assert result is not None and result.request == request
    if cross_write_boundary:
        assert (result.status, result.reason_code, result.evidence) == (
            "outcome_unknown",
            "project_io_outcome_unknown",
            {},
        )
    elif late_epoch_fence:
        assert (result.status, result.reason_code, result.evidence) == (
            "fenced",
            "project_io_executor_epoch_fenced",
            {},
        )
    else:
        assert result.status == "retryable_error"
        assert result.reason_code == f"project_io_{request.operation_kind}_failed"
        assert result.evidence == {"exception_type": "OSError"}


@pytest.mark.parametrize("prepare_name", ["prepare_scheduler_ready_index_build"])
def test_scheduler_mutation_worker_absence_replays_exact_request(
    tmp_path: Path,
    prepare_name: str,
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    try:
        request = getattr(executor, prepare_name)(binding, revision)
        process = ProjectIOProcess(request, 2_000_000_000, 1, request.prepared_at, "running")
        atomic_replace(executor.paths["project_io_processes"] / f"{request.request_id}.json", process.to_dict())

        executor.poll()

        result = executor.load_result(request.request_id)
        assert result is not None and result.status == "outcome_unknown"
        assert not (executor.paths["project_io_processes"] / f"{request.request_id}.json").exists()
        assert executor.reset_ambiguous_scheduler_work(request)
        assert executor.start(request.request_id) is not None
        assert _wait_for_consumed(executor, request).status == "completed"
    finally:
        executor.shutdown()


def test_terminal_observation_worker_absence_is_retryable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_authority_terminal_observe(
        binding,
        revision,
        task_id="task-a",
        attempt_id="task-a-attempt-1",
        attempt_number=1,
        fencing_token=1,
        reservation_id=None,
        process_identity={
            "wrapper_pid": None,
            "wrapper_start_time_ticks": None,
            "process_group_id": None,
            "process_group_start_time_ticks": None,
        },
        mode="active",
    )
    before = _project_snapshot(cfg.shared_root)
    # Persist a started worker whose PID/start identity is positively absent.
    # Missing output from this read-only operation cannot pin its slot forever.
    process = ProjectIOProcess(request, 2_000_000_000, 1, request.prepared_at, "running")
    atomic_replace(executor.paths["project_io_processes"] / f"{request.request_id}.json", process.to_dict())
    with monkeypatch.context() as patch:
        patch.setattr(project_io_executor_module, "inspect_process_identity", lambda *_args: "unverified")
        status = executor.poll()
        assert status["exit_unverified_worker_count"] == 1
        assert executor.load_result(request.request_id) is None
        assert executor.consume(request.request_id, request) is None
        assert (executor.paths["project_io_processes"] / f"{request.request_id}.json").exists()
    executor.poll()
    result = executor.load_result(request.request_id)
    assert result is not None
    assert result.status == "retryable_error"
    assert result.reason_code == "project_io_worker_exited_without_result"
    assert not (executor.paths["project_io_processes"] / f"{request.request_id}.json").exists()
    assert executor.consume(request.request_id, request) == result
    assert not executor.has_unfinished_work()
    assert _project_snapshot(cfg.shared_root) == before


def test_validate_binding_runs_in_fresh_worker_and_consumes_exact_result(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()

    request = executor.prepare_validate_binding(binding, revision, {"inventory_revision": 1})
    executor.start(request.request_id)
    result = _wait_for_result(executor, request.request_id)

    assert result.status == "completed"
    assert result.request == request
    assert result.evidence["project_id"] == binding.project_id
    consumed = _wait_for_consumed(executor, request)
    assert consumed == result
    assert executor.status_view()["active_worker_count"] == 0
    assert not executor.has_unfinished_work()


@pytest.mark.parametrize("protocol", ["qexp-registration-replacement-v1", "unknown"])
def test_validate_binding_rejects_unexpired_registration_without_current_writer_fence(tmp_path, protocol):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    try:
        request = executor.prepare_validate_binding(binding, revision)
        path = cfg.shared_root / "machines" / cfg.machine_name / "registration.json"
        value = read_json(path)
        value["registration"]["registration_protocol"] = protocol
        atomic_replace(path, value)
        before = path.read_bytes()
        executor.start(request.request_id)
        result = _wait_for_result(executor, request.request_id)
        assert result.status != "completed"
        assert path.read_bytes() == before
    finally:
        executor.shutdown()


def test_resolved_history_evicts_to_record_and_byte_bounds(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_validate_binding(binding, revision)
    result = ProjectIOResult(
        request=request,
        status="retryable_error",
        reason_code="project_io_worker_exited_without_result",
        completed_at=request.prepared_at,
        evidence={},
    )

    # Only settled history is eligible for eviction.
    atomic_replace(executor._record_path("results", request.request_id), result.to_dict())
    assert executor.consume(request.request_id, request) == result
    for _ in range(PROJECT_IO_MAX_RESOLVED_RECORDS + 32):
        executor._commit_resolution(request.request_id, "consumed", request, result)

    entries = list(executor.paths["project_io_resolved"].iterdir())
    sizes = [path.stat().st_size for path in entries]
    assert len(entries) == PROJECT_IO_MAX_RESOLVED_RECORDS
    assert all(0 < size <= PROJECT_IO_MAX_RECORD_BYTES for size in sizes)
    assert sum(sizes) <= PROJECT_IO_MAX_RESOLVED_BYTES


@pytest.mark.parametrize(
    "requested,free,demand",
    [
        (1, 1, "runnable_now"),
        (2, 1, "waiting_for_aggregation"),
        (3, 2, "no_primary_demand"),
    ],
)
def test_primary_probe_reuses_capacity_policy_in_fresh_worker(tmp_path, requested, free, demand):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "primary", runtime)
    task = submit(cfg, ["echo", "primary"], requested_gpus=requested, working_dir=tmp_path)
    if demand == "waiting_for_aggregation":
        task_rec = load_task(cfg, task.task_id)
        task_rec.scheduling["gather"] = {"gather_id": "g-probe", "target_machine": "gpu-1", "generation": 1}
        save_task(cfg, task_rec)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    try:
        before = _project_snapshot(cfg.shared_root)
        request = executor.prepare_scheduler_primary_probe(
            binding,
            revision,
            lane="gpu",
            round_id="a" * 32,
            phase="scan",
            capacity_digest="b" * 64,
            visible_capacity=2,
            free_capacity=free,
            group_gpu_usage={},
            probe_state={"scheduling_model": "ranked_queue_v1", "continuation": None},
        )
        executor.start(request.request_id)
        result = _wait_for_result(executor, request.request_id)
        assert result.status == "completed"
        assert result.evidence["scheduling_model"] == "ranked_queue_v1"
        assert result.evidence["demand"] == demand
        assert "route_revisions" not in result.evidence
        assert ("emptiness_witness" in result.evidence) == (demand == "no_primary_demand")
        assert _project_snapshot(cfg.shared_root) == before
        assert _wait_for_consumed(executor, request) == result
    finally:
        executor.shutdown()


@pytest.mark.parametrize("lane,role", [("gpu", "primary"), ("cpu", "primary"), ("gpu", "borrow"), ("cpu", "borrow")])
def test_scheduler_quiescence_probe_sees_both_lanes_and_roles_without_shared_mutation(tmp_path, lane, role):
    from qqtools.plugins.qexp.commands.group import change_worker, create_group

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project", runtime)
    kwargs = {}
    if role == "borrow":
        create_group(cfg, "borrow-group")
        change_worker(cfg, "borrow-group", "gpu-1", "set", role="borrow")
        kwargs["group"] = "borrow-group"
    submit(
        cfg,
        ["echo", "work"],
        requested_gpus=1 if lane == "gpu" else 0,
        requested_cpus=1 if lane == "cpu" else None,
        working_dir=tmp_path,
        **kwargs,
    )
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    try:
        before = _project_snapshot(cfg.shared_root)
        request = executor.prepare_scheduler_quiescence_probe(
            binding,
            revision,
            probe_state={"scheduling_model": "ranked_queue_v1", "continuation": None},
        )
        assert executor.start(request.request_id) is not None
        result = _wait_for_consumed(executor, request)
        assert result.status == "completed"
        assert result.evidence["scheduling_model"] == "ranked_queue_v1"
        assert result.evidence["state"] == "active"
        assert _project_snapshot(cfg.shared_root) == before
        assert executor.unresolved_requests() == ()
    finally:
        executor.shutdown()


def test_primary_verification_rejects_changed_completed_route(tmp_path):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "primary", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    try:

        def run_probe(state, phase="scan"):
            request = executor.prepare_scheduler_primary_probe(
                binding,
                revision,
                lane="gpu",
                round_id="a" * 32,
                phase=phase,
                capacity_digest="b" * 64,
                visible_capacity=1,
                free_capacity=1,
                group_gpu_usage={},
                probe_state=state,
            )
            executor.start(request.request_id)
            result = _wait_for_result(executor, request.request_id)
            assert result.status == "completed"
            _wait_for_consumed(executor, request)
            return result

        def verify_witness(witness):
            target = {
                "scheduling_model": "ranked_queue_v1",
                "project_id": binding.project_id,
                "shared_root": str(cfg.shared_root),
                "machine_name": binding.machine_name,
                "index_revision": witness["index_revision"],
                "rebuild_generation": witness["rebuild_generation"],
                "owners_revision": witness["owners_revision"],
                "owners_digest": witness["owners_digest"],
                "groups_digest": witness["groups_digest"],
                "activation_epoch": witness["activation_epoch"],
                "activation_sequence": witness["activation_sequence"],
            }
            request = executor.prepare_scheduler_verify_primary_emptiness(
                binding,
                revision,
                lane="gpu",
                round_id="a" * 32,
                targets=[target],
            )
            executor.start(request.request_id)
            result = _wait_for_result(executor, request.request_id)
            assert result.status == "completed"
            _wait_for_consumed(executor, request)
            return result

        scanned = run_probe({"scheduling_model": "ranked_queue_v1", "continuation": None}, "scan")
        assert scanned.evidence["demand"] == "no_primary_demand"
        witness = scanned.evidence["emptiness_witness"]
        assert verify_witness(witness).evidence == {
            "verified_project_ids": (binding.project_id,),
            "stale_project_ids": (),
        }

        submit(cfg, ["echo", "new-primary"], working_dir=tmp_path)
        verified = verify_witness(witness)
        assert verified.evidence == {
            "verified_project_ids": (),
            "stale_project_ids": (binding.project_id,),
        }
        rescanned = run_probe({"scheduling_model": "ranked_queue_v1", "continuation": None}, "scan")
        assert rescanned.evidence["demand"] == "runnable_now"
    finally:
        executor.shutdown()


def test_scheduler_quiescence_restarts_a_completed_route_after_new_work(tmp_path):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    try:
        state = {"scheduling_model": "ranked_queue_v1", "continuation": None}
        request = executor.prepare_scheduler_quiescence_probe(binding, revision, probe_state=state)
        assert executor.start(request.request_id) is not None
        empty = _wait_for_consumed(executor, request)
        assert empty.status == "completed"
        assert empty.evidence["state"] == "quiescent"

        submit(cfg, ["echo", "new-cpu-work"], requested_gpus=0, requested_cpus=1, working_dir=tmp_path)
        before = _project_snapshot(cfg.shared_root)
        request = executor.prepare_scheduler_quiescence_probe(
            binding, revision, probe_state=empty.evidence["probe_state"]
        )
        assert executor.start(request.request_id) is not None
        changed = _wait_for_consumed(executor, request)
        assert changed.status == "completed"
        assert changed.evidence["state"] == "active"
        assert _project_snapshot(cfg.shared_root) == before
    finally:
        executor.shutdown()


def test_scheduler_quiescence_restarts_an_unfinished_census_after_revision_change(tmp_path):
    from qqtools.plugins.qexp.commands.group import change_worker, create_group
    from qqtools.plugins.qexp.scheduling.offline_authority import cancel_task

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project", runtime)
    init_shared_root(cfg.shared_root, "gpu-2", runtime_root=tmp_path / "other-runtime")
    create_group(cfg, "limited-group")
    change_worker(cfg, "limited-group", "gpu-1", "add")
    change_worker(cfg, "limited-group", "gpu-2", "add")
    for index in range(1, 66):
        task = submit(
            cfg,
            ["echo", "work"],
            requested_gpus=1,
            group="limited-group",
            placement={"mode": "group", "machines": []},
            task_id=f"{index:012d}",
            working_dir=tmp_path,
        )
        task_rec = load_task(cfg, task.task_id)
        task_rec.scheduling["gather"] = {"gather_id": f"g-{index}", "target_machine": "gpu-2", "generation": 1}
        save_task(cfg, task_rec)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    try:
        request = executor.prepare_scheduler_quiescence_probe(
            binding,
            revision,
            probe_state={"scheduling_model": "ranked_queue_v1", "continuation": None},
        )
        assert executor.start(request.request_id) is not None
        partial = _wait_for_consumed(executor, request)
        assert partial.status == "completed"
        assert partial.evidence["state"] == "pending"
        cont = partial.evidence["probe_state"]["continuation"]
        assert cont is not None and (cont.get("cursor") is not None or cont.get("pinned_witness") is not None)

        submit(
            cfg,
            ["echo", "new-work"],
            requested_gpus=1,
            group="limited-group",
            placement={"mode": "machines", "machines": ["gpu-1"]},
            position_intent="front",
            working_dir=tmp_path,
        )
        before = _project_snapshot(cfg.shared_root)
        request = executor.prepare_scheduler_quiescence_probe(
            binding, revision, probe_state=partial.evidence["probe_state"]
        )
        assert executor.start(request.request_id) is not None
        changed = _wait_for_consumed(executor, request)
        assert changed.status == "completed"
        assert changed.evidence["state"] == "active"
        # The newly eligible prefix must be checked, not skipped by the old continuation.
        assert changed.evidence["probe_state"]["continuation"] is None
        assert _project_snapshot(cfg.shared_root) == before
    finally:
        executor.shutdown()


@pytest.mark.parametrize("operation", ["primary", "quiescence"])
def test_probe_does_not_inherit_dispatch_cursor_suffix(tmp_path, operation):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "primary", runtime)
    task = submit(cfg, ["echo", "primary"], working_dir=tmp_path)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    try:
        observation = executor.prepare_scheduler_observe(
            binding,
            revision,
            lane="gpu",
            admission_role="primary",
        )
        executor.start(observation.request_id)
        observed = _wait_for_result(executor, observation.request_id)
        assert observed.evidence["candidate"]["task_id"] == task.task_id
        _wait_for_consumed(executor, observation)
        state = {"scheduling_model": "ranked_queue_v1", "continuation": None}
        if operation == "quiescence":
            request = executor.prepare_scheduler_quiescence_probe(binding, revision, probe_state=state)
        else:
            request = executor.prepare_scheduler_primary_probe(
                binding,
                revision,
                lane="gpu",
                round_id="a" * 32,
                phase="scan",
                capacity_digest="b" * 64,
                visible_capacity=1,
                free_capacity=1,
                group_gpu_usage={},
                probe_state=state,
            )
        before = _project_snapshot(cfg.shared_root)
        executor.start(request.request_id)
        result = _wait_for_consumed(executor, request)
        assert result.status == "completed"
        if operation == "quiescence":
            assert result.evidence["state"] == "active"
        else:
            assert result.evidence["demand"] == "runnable_now"
            assert "route_revisions" not in result.evidence
        assert _project_snapshot(cfg.shared_root) == before
    finally:
        executor.shutdown()


@pytest.mark.parametrize("started", [False, True])
def test_stale_primary_probe_reclaims_only_readonly_progress(tmp_path, started):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _cfg, binding, revision = _registered(tmp_path, "primary", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    try:
        request = executor.prepare_scheduler_primary_probe(
            binding,
            revision,
            lane="gpu",
            round_id="a" * 32,
            phase="scan",
            capacity_digest="b" * 64,
            visible_capacity=1,
            free_capacity=1,
            group_gpu_usage={},
            probe_state={"scheduling_model": "ranked_queue_v1", "continuation": None},
        )
        if started:
            executor.start(request.request_id)
            assert _wait_for_result(executor, request.request_id).status == "completed"
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            executor.poll()
            if executor.resolve_stale_primary_probe(request.request_id, request):
                break
            time.sleep(0.02)
        assert not executor.has_unfinished_work()
        assert executor.consume(request.request_id, request) is None
    finally:
        executor.shutdown()


def test_registration_renew_runs_in_fresh_worker_and_reports_durable_expiry(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    registration_path = cfg.shared_root / "machines" / cfg.machine_name / "registration.json"
    registration = read_json(registration_path)
    registration["registration"]["eligibility_expires_at"] = (
        # Keep eligibility valid through fresh-interpreter startup.  This is
        # still inside the 120-second renewal horizon exercised below.
        datetime.now(timezone.utc) + timedelta(seconds=30)
    ).isoformat()
    atomic_replace(registration_path, registration)

    request = executor.prepare_registration_renew(
        binding,
        revision,
        renewal_horizon_seconds=120.0,
    )
    executor.start(request.request_id)
    result = _wait_for_result(executor, request.request_id)

    assert result.status == "completed"
    assert result.evidence["outcome"] == "eligible"
    assert result.evidence["renewed"] is True
    assert result.evidence["renew_after_seconds"] == pytest.approx(10.0)
    assert (
        read_json(registration_path)["registration"]["eligibility_expires_at"]
        == result.evidence["eligibility_expires_at"]
    )
    deadline = time.monotonic() + 5.0
    while not executor.has_ready_result() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert executor.has_ready_result()
    assert _wait_for_consumed(executor, request) == result
    assert not executor.has_unfinished_work()


def test_fresh_worker_refreshes_stale_client_version_without_replacing_owner(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    registration_path = cfg.shared_root / "machines" / cfg.machine_name / "registration.json"
    envelope = read_json(registration_path)
    registration = envelope["registration"]
    registration["client_version"] = "0.0.1"
    preserved = {
        key: registration[key]
        for key in (
            "version",
            "project_id",
            "shared_root",
            "machine_name",
            "generation",
            "recovery_prepared",
            "runtime_instance_id",
            "runtime_root",
            "state",
            "created_at",
        )
    }
    atomic_replace(registration_path, envelope)

    request = executor.prepare_registration_renew(binding, revision, renewal_horizon_seconds=0.0)
    executor.start(request.request_id)
    result = _wait_for_result(executor, request.request_id)

    assert result.status == "completed"
    assert result.evidence["outcome"] == "eligible"
    assert result.evidence["renewed"] is True
    refreshed = read_json(registration_path)["registration"]
    assert refreshed["client_version"] == __version__
    assert {key: refreshed[key] for key in preserved} == preserved
    assert _wait_for_consumed(executor, request) == result
    executor.shutdown()


def test_registration_renew_stale_registry_does_not_write_shared_registration(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_registration_renew(binding, revision, renewal_horizon_seconds=120.0)
    registration_path = cfg.shared_root / "machines" / cfg.machine_name / "registration.json"
    before = registration_path.read_bytes()
    runtime.set_enabled(binding.project_id, False)

    executor.start(request.request_id)
    result = _wait_for_result(executor, request.request_id)

    assert result.status == "completed"
    assert result.evidence == {
        "outcome": "stale",
        "renewed": False,
        "eligibility_expires_at": None,
        "renew_after_seconds": None,
        "reason": "binding_fence",
    }
    assert registration_path.read_bytes() == before


def test_registration_renew_exception_after_write_boundary_is_outcome_unknown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_registration_renew(binding, revision, renewal_horizon_seconds=120.0)
    pid = os.getpid()
    ticks = project_io_worker_module._process_start_time_ticks(pid)
    assert ticks is not None
    process = ProjectIOProcess(
        request=request,
        pid=pid,
        start_time_ticks=ticks,
        started_at="2026-09-28T00:00:00+00:00",
        state="running",
    )
    executor._write_record(
        executor._record_path("processes", request.request_id),
        process.to_dict(),
        "project_io_process",
    )

    def fail_after_write_boundary(_request, _root, _paths, fence):
        fence.write_possible = True
        raise OSError("injected post-boundary failure")

    monkeypatch.setattr(project_io_machine_ops, "_registration_renew", fail_after_write_boundary)

    assert project_io_worker_module._run(runtime.root, request.request_id) == 0
    result = executor.load_result(request.request_id)
    assert result is not None
    assert result.status == "outcome_unknown"
    assert result.reason_code == "project_io_outcome_unknown"
    assert result.evidence == {}


def _authority_renewal_parameters(cfg, *, gpu_ids=(0,), reservation_root=None, project_id=None):
    task = submit(cfg, ["true"], requested_gpus=len(gpu_ids))
    attempt = claim_task(
        cfg, task.task_id, list(gpu_ids), reservation_runtime_root=reservation_root, project_id=project_id
    )
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    log = shared_attempt_log_path(cfg, task.task_id, attempt.attempt_id)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.touch()
    identity = {
        "wrapper_pid": 101,
        "wrapper_start_time_ticks": 202,
        "process_group_id": 303,
        "process_group_start_time_ticks": 404,
    }
    parameters = {
        "task_id": task.task_id,
        "attempt_id": attempt.attempt_id,
        "attempt_number": attempt.attempt_number,
        "fencing_token": attempt.current_fencing_token,
        "reservation_id": attempt.reservation_id,
    }
    manifest = local_paths(cfg.runtime_root)["processes"] / f"{attempt.attempt_id}.json"
    assert publish_running_registration(cfg, {**parameters, **identity, "process_created_at": utc_now()}, manifest)
    attempt_file = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    return {
        **parameters,
        "process_identity": identity,
        "source_revisions": {
            "task": load_task(cfg, task.task_id).meta["revision"],
            "attempt_digest": hashlib.sha256(attempt_file.read_bytes()).hexdigest(),
        },
    }


def test_missing_authority_renewal_worker_result_is_retryable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    parameters = _authority_renewal_parameters(cfg)
    before = _project_snapshot(cfg.shared_root)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_authority_renewal(binding, revision, **parameters)
    process = ProjectIOProcess(
        request=request,
        pid=999_999,
        start_time_ticks=1,
        started_at="2026-09-28T00:00:00+00:00",
        state="running",
    )
    executor._write_record(
        executor._record_path("processes", request.request_id),
        process.to_dict(),
        "project_io_process",
    )
    with monkeypatch.context() as patch:
        patch.setattr(project_io_executor_module, "inspect_process_identity", lambda *_args: "absent")
        executor.poll()
        result = executor.load_result(request.request_id)
        assert executor.consume(request.request_id, request) == result

    assert result is not None
    assert result.status == "retryable_error"
    assert result.reason_code == "project_io_worker_exited_without_result"
    assert result.evidence == {}
    assert not executor.has_unfinished_work()
    assert _project_snapshot(cfg.shared_root) == before

    retry = executor.prepare_authority_renewal(binding, revision, **parameters)
    try:
        executor.start(retry.request_id)
        observed = _wait_for_result(executor, retry.request_id)
        assert observed.status == "completed", observed
        assert observed.evidence["outcome"] == "not_required"
        assert _wait_for_consumed(executor, retry) == observed
        assert _project_snapshot(cfg.shared_root) == before
    finally:
        executor.shutdown()


def test_authority_renewal_observation_error_is_retryable_without_shared_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    parameters = _authority_renewal_parameters(cfg)
    before = _project_snapshot(cfg.shared_root)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_authority_renewal(binding, revision, **parameters)
    pid = os.getpid()
    ticks = project_io_worker_module._process_start_time_ticks(pid)
    assert ticks is not None
    process = ProjectIOProcess(
        request=request,
        pid=pid,
        start_time_ticks=ticks,
        started_at="2026-09-28T00:00:00+00:00",
        state="running",
    )
    executor._write_record(
        executor._record_path("processes", request.request_id),
        process.to_dict(),
        "project_io_process",
    )

    def fail_read(_cfg, **identity):
        assert identity["attempt_id"] == parameters["attempt_id"]
        assert identity["expected_attempt_digest"] == parameters["source_revisions"]["attempt_digest"]
        raise OSError("injected observation failure")

    monkeypatch.setattr(
        "qqtools.plugins.qexp.scheduling.project_io_transitions.renew_project_io_attempt_lease", fail_read
    )

    assert project_io_worker_module._run(runtime.root, request.request_id) == 0
    result = executor.load_result(request.request_id)
    assert result is not None
    assert result.status == "retryable_error"
    assert result.reason_code == "project_io_authority_renewal_failed"
    assert result.evidence == {"exception_type": "OSError"}
    assert _project_snapshot(cfg.shared_root) == before


def test_activation_observe_register_and_ack_run_in_fresh_workers(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    checkpoint = publish_project_activation(cfg, "test")["project_activation"]
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()

    observe = executor.prepare_activation_observe(binding, revision)
    executor.start(observe.request_id)
    observed = _wait_for_result(executor, observe.request_id)
    assert observed.status == "completed"
    assert observed.evidence == {
        "outcome": "observed",
        "checkpoint": {"epoch": checkpoint["epoch"], "sequence": checkpoint["sequence"]},
        "replay": {
            "epoch": checkpoint["epoch"],
            "sequence": checkpoint["sequence"],
            "reconstructed_floor": None,
            "complete": True,
        },
    }
    assert _wait_for_consumed(executor, observe) == observed

    # A temporarily unreadable consumer record is retryable and carries no retirement evidence.
    from qqtools.plugins.qexp.runtime.project_activation_consumers import consumer_progress_path

    path = consumer_progress_path(cfg.shared_root, runtime.instance_id, binding.registration_generation)
    path.mkdir(parents=True)
    interrupted = executor.prepare_activation_consumer_register(binding, revision, process_fence="process-a")
    executor.start(interrupted.request_id)
    failed = _wait_for_result(executor, interrupted.request_id)
    assert failed.status == "retryable_error"
    assert failed.reason_code == "project_io_activation_consumer_register_failed"
    assert "retired_at" not in failed.evidence
    assert _wait_for_consumed(executor, interrupted) == failed
    path.rmdir()

    register = executor.prepare_activation_consumer_register(
        binding,
        revision,
        process_fence="process-a",
    )
    executor.start(register.request_id)
    registered = _wait_for_result(executor, register.request_id)
    assert registered.status == "completed"
    assert registered.evidence == {"outcome": "registered", "acknowledgement": None}
    assert _wait_for_consumed(executor, register) == registered

    ack = executor.prepare_activation_consumer_ack(
        binding,
        revision,
        process_fence="process-a",
        epoch=checkpoint["epoch"],
        sequence=checkpoint["sequence"],
        require_current=True,
    )
    executor.start(ack.request_id)
    acknowledged = _wait_for_result(executor, ack.request_id)
    assert acknowledged.status == "completed"
    assert acknowledged.evidence == {
        "outcome": "acknowledged",
        "acknowledgement": {"epoch": checkpoint["epoch"], "sequence": checkpoint["sequence"]},
    }
    assert _wait_for_consumed(executor, ack) == acknowledged
    progress = read_consumer_progress(
        cfg.shared_root,
        runtime_id=runtime.instance_id,
        project_id=binding.project_id,
        registration_generation=binding.registration_generation,
    )
    assert progress is not None
    assert progress["project_activation_consumer"]["ack"] == acknowledged.evidence["acknowledgement"]


@pytest.mark.parametrize("operation", ["register", "ack"])
def test_retired_consumer_worker_returns_terminal_evidence(tmp_path, operation):
    from qqtools.plugins.qexp.runtime.project_activation_consumers import register_consumer, retire_consumer

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project", runtime)
    checkpoint = publish_project_activation(cfg, "work")["project_activation"]
    identity = dict(
        runtime_id=runtime.instance_id,
        project_id=binding.project_id,
        registration_generation=binding.registration_generation,
        process_fence="current",
    )
    register_consumer(cfg.shared_root, **identity)
    retire_consumer(cfg.shared_root, **identity)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    try:
        if operation == "register":
            request = executor.prepare_activation_consumer_register(binding, revision, process_fence="current")
        else:
            request = executor.prepare_activation_consumer_ack(
                binding, revision, process_fence="current", epoch=checkpoint["epoch"], sequence=checkpoint["sequence"]
            )
        executor.start(request.request_id)
        result = _wait_for_result(executor, request.request_id)
        assert result.status == "completed"
        assert datetime.fromisoformat(result.evidence["retired_at"]).tzinfo is not None
        assert result.evidence == {
            "retired_at": result.evidence["retired_at"],
            "outcome": "retired",
            "acknowledgement": None,
            "reason": "activation_consumer_generation_retired",
        }
    finally:
        executor.shutdown()


def test_activation_observe_derives_compacted_reconstruction_floor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    monkeypatch.setattr(project_activation_module, "_COMPACTION_BATCH", 3)
    checkpoint = None
    for index in range(3):
        checkpoint = publish_project_activation(cfg, f"work-{index}")["project_activation"]
    assert checkpoint is not None
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()

    request = executor.prepare_activation_observe(binding, revision)
    executor.start(request.request_id)
    result = _wait_for_result(executor, request.request_id)

    assert result.status == "completed"
    assert result.evidence["replay"] == {
        "epoch": checkpoint["epoch"],
        "sequence": checkpoint["sequence"],
        "reconstructed_floor": 3,
        "complete": True,
    }


def test_activation_observe_advances_replay_in_bounded_batches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    monkeypatch.setattr(project_activation_module, "_maybe_compact_activation_locked", lambda *_args: None)
    checkpoint = None
    for index in range(257):
        checkpoint = publish_project_activation(cfg, f"work-{index}")["project_activation"]
    assert checkpoint is not None
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()

    first = executor.prepare_activation_observe(binding, revision)
    executor.start(first.request_id)
    first_result = _wait_for_result(executor, first.request_id)
    assert first_result.evidence["replay"] == {
        "epoch": checkpoint["epoch"],
        "sequence": 256,
        "reconstructed_floor": None,
        "complete": False,
    }
    assert _wait_for_consumed(executor, first) == first_result

    second = executor.prepare_activation_observe(
        binding,
        revision,
        replay_epoch=checkpoint["epoch"],
        replay_sequence=256,
    )
    executor.start(second.request_id)
    second_result = _wait_for_result(executor, second.request_id)
    assert second_result.evidence["replay"] == {
        "epoch": checkpoint["epoch"],
        "sequence": checkpoint["sequence"],
        "reconstructed_floor": None,
        "complete": True,
    }


def test_activation_reobservation_refreshes_a_concurrently_advanced_compaction_floor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    monkeypatch.setattr(project_activation_module, "_maybe_compact_activation_locked", lambda *_args: None)
    checkpoint = None
    for index in range(556):
        checkpoint = publish_project_activation(cfg, f"work-{index}")["project_activation"]
    assert checkpoint is not None
    assert compact_project_activation(cfg.shared_root)["project_activation_snapshot"]["floor_sequence"] == 256
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()

    register = executor.prepare_activation_consumer_register(
        binding,
        revision,
        process_fence="process-a",
    )
    executor.start(register.request_id)
    assert _wait_for_result(executor, register.request_id).status == "completed"
    _wait_for_consumed(executor, register)

    first = executor.prepare_activation_observe(binding, revision)
    executor.start(first.request_id)
    first_result = _wait_for_result(executor, first.request_id)
    first_replay = first_result.evidence["replay"]
    assert first_replay == {
        "epoch": checkpoint["epoch"],
        "sequence": 512,
        "reconstructed_floor": 256,
        "complete": False,
    }
    _wait_for_consumed(executor, first)

    assert compact_project_activation(cfg.shared_root)["project_activation_snapshot"]["floor_sequence"] == 512
    stale_ack = executor.prepare_activation_consumer_ack(
        binding,
        revision,
        process_fence="process-a",
        epoch=checkpoint["epoch"],
        sequence=first_replay["sequence"],
        reconstructed_floor=first_replay["reconstructed_floor"],
    )
    executor.start(stale_ack.request_id)
    assert _wait_for_result(executor, stale_ack.request_id).status == "retryable_error"
    _wait_for_consumed(executor, stale_ack)

    refreshed = executor.prepare_activation_observe(
        binding,
        revision,
        replay_epoch=checkpoint["epoch"],
        replay_sequence=first_replay["sequence"],
    )
    executor.start(refreshed.request_id)
    refreshed_result = _wait_for_result(executor, refreshed.request_id)
    refreshed_replay = refreshed_result.evidence["replay"]
    assert refreshed_replay == {
        "epoch": checkpoint["epoch"],
        "sequence": checkpoint["sequence"],
        "reconstructed_floor": 512,
        "complete": True,
    }
    _wait_for_consumed(executor, refreshed)

    final_ack = executor.prepare_activation_consumer_ack(
        binding,
        revision,
        process_fence="process-a",
        epoch=checkpoint["epoch"],
        sequence=refreshed_replay["sequence"],
        reconstructed_floor=refreshed_replay["reconstructed_floor"],
        require_current=True,
    )
    executor.start(final_ack.request_id)
    final_result = _wait_for_result(executor, final_ack.request_id)
    assert final_result.status == "completed"
    assert final_result.evidence["outcome"] == "acknowledged"


def test_activation_mutation_exception_after_write_boundary_is_outcome_unknown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_activation_consumer_register(
        binding,
        revision,
        process_fence="process-a",
    )
    pid = os.getpid()
    ticks = project_io_worker_module._process_start_time_ticks(pid)
    assert ticks is not None
    process = ProjectIOProcess(
        request=request,
        pid=pid,
        start_time_ticks=ticks,
        started_at="2026-09-28T00:00:00+00:00",
        state="running",
    )
    executor._write_record(
        executor._record_path("processes", request.request_id),
        process.to_dict(),
        "project_io_process",
    )

    def fail_after_write_boundary(_request, _runtime_root, _paths, fence):
        fence.write_possible = True
        raise OSError("injected post-boundary failure")

    monkeypatch.setattr(project_io_activation_ops, "_activation_consumer_mutation", fail_after_write_boundary)

    assert project_io_worker_module._run(runtime.root, request.request_id) == 0
    result = executor.load_result(request.request_id)
    assert result is not None
    assert result.status == "outcome_unknown"
    assert result.reason_code == "project_io_outcome_unknown"
    assert result.evidence == {}


def test_maintenance_flush_event_publishes_shared_but_retains_local_source(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    event_id = "a" * 32
    event = {
        "event_id": event_id,
        "event_type": "test_diagnostic",
        "task_id": "task-a",
        "attempt_id": "task-a-attempt-1",
        "machine_name": "gpu-1",
        "timestamp": "2026-09-28T00:00:00+00:00",
        "details": {"reason": "test"},
    }
    bucket = event["attempt_id"]
    source = local_paths(runtime.project_paths(binding.project_id)["root"])["events"] / bucket / f"{event_id}.json"
    atomic_replace(source, event)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()

    request = executor.prepare_maintenance_flush_event(
        binding,
        revision,
        bucket=bucket,
        filename=source.name,
        event_id=event_id,
        sha256=digest,
    )
    executor.start(request.request_id)
    result = _wait_for_result(executor, request.request_id)

    assert result.status == "completed"
    assert result.evidence == {"outcome": "flushed", "event_id": event_id, "sha256": digest, "reason": None}
    assert read_json(shared_paths(cfg.shared_root)["events"] / "2026-09-28" / source.name) == event
    assert source.exists()
    assert _wait_for_consumed(executor, request) == result
    assert executor.retire_maintenance_event_source(request)
    assert not source.exists()


def test_maintenance_event_retirement_does_not_delete_concurrent_replacement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    event_id = "c" * 32
    bucket = "machine"
    source = local_paths(runtime.project_paths(binding.project_id)["root"])["events"] / bucket / f"{event_id}.json"
    original = {
        "event_id": event_id,
        "event_type": "original",
        "task_id": None,
        "machine_name": "gpu-1",
        "timestamp": "2026-09-28T00:00:00+00:00",
        "details": {},
    }
    replacement = {**original, "event_type": "replacement"}
    atomic_replace(source, original)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_maintenance_flush_event(
        binding,
        revision,
        bucket=bucket,
        filename=source.name,
        event_id=event_id,
        sha256=digest,
    )
    real_replace = project_io_executor_module.os.replace
    injected = False

    def replace_after_concurrent_write(source_path, destination_path, **kwargs):
        nonlocal injected
        if source_path == source.name and not injected:
            injected = True
            atomic_replace(source, replacement)
        return real_replace(source_path, destination_path, **kwargs)

    monkeypatch.setattr(project_io_executor_module.os, "replace", replace_after_concurrent_write)

    assert executor.retire_maintenance_event_source(request) is False
    assert read_json(source) == replacement


def test_maintenance_event_retirement_rejects_bucket_symlink_swap(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    event_id = "f" * 32
    events_root = local_paths(runtime.project_paths(binding.project_id)["root"])["events"]
    bucket = events_root / "machine"
    source = bucket / f"{event_id}.json"
    event = {
        "event_id": event_id,
        "event_type": "original",
        "task_id": None,
        "machine_name": "gpu-1",
        "timestamp": "2026-09-28T00:00:00+00:00",
        "details": {},
    }
    atomic_replace(source, event)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_maintenance_flush_event(
        binding,
        revision,
        bucket="machine",
        filename=source.name,
        event_id=event_id,
        sha256=digest,
    )
    original_bucket = events_root / "machine-original"
    bucket.rename(original_bucket)
    external = tmp_path / "external"
    atomic_replace(external / source.name, event)
    bucket.symlink_to(external, target_is_directory=True)

    assert executor.retire_maintenance_event_source(request) is False
    assert read_json(external / source.name) == event
    assert read_json(original_bucket / source.name) == event


def test_scheduler_observe_returns_exact_candidate_without_mutating_project(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    task = submit(cfg, ["echo", "ok"], working_dir=tmp_path)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    before = _project_snapshot(cfg.shared_root)

    request = executor.prepare_scheduler_observe(
        binding,
        revision,
        lane="gpu",
        admission_role="primary",
    )
    executor.start(request.request_id)
    result = _wait_for_result(executor, request.request_id)

    assert result.status == "completed"
    assert result.evidence["scheduling_model"] == "ranked_queue_v1"
    assert result.evidence["outcome"] == "candidate"
    assert result.evidence["reason"] == "candidate_ready"
    assert result.evidence["candidate"]["task_id"] == task.task_id
    assert result.evidence["candidate"]["attempt_id"] == f"{task.task_id}-attempt-1"
    assert result.evidence["candidate"]["lane"] == "gpu"
    assert result.evidence["cursor"] is None
    assert _project_snapshot(cfg.shared_root) == before
    assert _wait_for_consumed(executor, request) == result


def test_scheduler_launch_authorize_commits_exact_gate_and_replays_launch_id(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    task = submit(cfg, ["echo", "ok"], working_dir=tmp_path)
    attempt = claim_task(
        cfg,
        task.task_id,
        [0],
        reservation_runtime_root=runtime.root,
        project_id=binding.project_id,
        admission_role="primary",
    )
    assert attempt is not None
    identity = {
        "task_id": task.task_id,
        "attempt_id": attempt.attempt_id,
        "attempt_number": attempt.attempt_number,
        "fencing_token": attempt.current_fencing_token,
        "reservation_id": attempt.reservation_id,
    }
    executor = ProjectIOExecutor(runtime)
    executor_epoch = executor.begin_epoch()
    atomic_replace(
        local_paths(runtime.project_paths(binding.project_id)["root"])["clock_health"],
        {
            "clock_capability": {
                "status": "healthy",
                "reason": "healthy",
                "providers": ["linux_adjtimex"],
                "checked_at": datetime.now(timezone.utc).isoformat(),
                "observation": {
                    "observation_id": "b" * 32,
                    "provider": "linux_adjtimex",
                    "observed_at": datetime.now(timezone.utc).isoformat(),
                    "monotonic_observed_at": time.monotonic(),
                    "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip(),
                    "lower_error_seconds": -0.001,
                    "upper_error_seconds": 0.001,
                    "max_drift_rate": 0.0,
                    "provider_margin_seconds": 0.001,
                },
            }
        },
    )
    reservation_path = runtime.paths["active"] / f"{attempt.reservation_id}.json"
    reservation_record = read_json(reservation_path)
    reservation_record["reservation"]["executor_owner"] = {
        "executor_epoch": executor_epoch,
        "request_id": "a" * 32,
        "registration_generation": binding.registration_generation,
    }
    atomic_replace(reservation_path, reservation_record)
    reservation_identity = ReservationIdentity.from_record(reservation_record["reservation"])

    reconciliation = executor.prepare_scheduler_reservation_reconcile(
        binding,
        revision,
        reservation_identity=reservation_identity,
    )
    dead_reconciliation = ProjectIOProcess(
        reconciliation,
        2_000_000_000,
        1,
        reconciliation.prepared_at,
        "running",
    )
    atomic_replace(
        executor.paths["project_io_processes"] / f"{reconciliation.request_id}.json",
        dead_reconciliation.to_dict(),
    )
    executor.poll()
    interrupted = executor.load_result(reconciliation.request_id)
    assert interrupted is not None and interrupted.status == "outcome_unknown"
    assert executor.reset_ambiguous_scheduler_reservation_reconcile_for_retry(reconciliation.request_id, reconciliation)
    executor.start(reconciliation.request_id)
    replayed = _wait_for_consumed(executor, reconciliation)
    assert replayed.status == "completed"
    assert replayed.evidence["outcome"] == "prelaunch_retained"

    request = executor.prepare_scheduler_launch_authorize(
        binding,
        revision,
        claim_identity=identity,
        reservation_identity=reservation_identity,
    )
    dead_launch = ProjectIOProcess(request, 2_000_000_000, 1, request.prepared_at, "running")
    atomic_replace(
        executor.paths["project_io_processes"] / f"{request.request_id}.json",
        dead_launch.to_dict(),
    )
    executor.poll()
    ambiguous = executor.load_result(request.request_id)
    assert ambiguous is not None and ambiguous.status == "outcome_unknown"
    assert executor.reset_ambiguous_service_for_retry(
        request.request_id, request, expected_kind="scheduler_launch_authorize"
    )
    executor.start(request.request_id)
    result = _wait_for_consumed(executor, request)

    assert result.status == "completed"
    assert result.evidence["outcome"] == "authorized"
    assert result.evidence["claim_identity"] == identity
    launch_id = result.evidence["launch_id"]
    current = load_task(cfg, task.task_id)
    assert current.claim_control["active_claim"]["launch_state"] == "starting"
    assert current.claim_control["active_claim"]["launch_id"] == launch_id
    assert current.claim_control["active_claim"]["authority_mode"] == "holder_bound"
    assert current.claim_control["active_claim"]["lease_expires_at"] is None
    assert "ownership_transition" in current.claim_control["active_claim"]
    persisted_attempt_record = read_json(
        shared_paths(cfg.shared_root)["attempts"] / task.task_id / f"{attempt.attempt_number}.json"
    )
    persisted_attempt = persisted_attempt_record["attempt"]
    assert persisted_attempt["phase"] == "starting"
    assert persisted_attempt["authority_mode"] == "holder_bound"
    assert persisted_attempt["lease"]["expires_at"] is None
    assert persisted_attempt["authorization"]["launch_id"] == launch_id

    # Replay repairs the only permitted partial pair: Task launch authority
    # committed, while the matching Attempt write did not become durable.
    persisted_attempt["phase"] = "claimed"
    persisted_attempt["authority_mode"] = "bounded_lease"
    source_lease = current.claim_control["active_claim"]["ownership_transition"]["source_active_lease_evidence"]
    persisted_attempt["lease"] = source_lease["attempt"]
    persisted_attempt["authorization"].pop("launch_id")
    persisted_attempt["authorization"].pop("launch_handoff_timeout_seconds")
    persisted_attempt["timestamps"]["launch_authorized_at"] = None
    atomic_replace(
        shared_paths(cfg.shared_root)["attempts"] / task.task_id / f"{attempt.attempt_number}.json",
        persisted_attempt_record,
    )
    current.control["cancellation_requested_at"] = "2026-09-28T00:00:00Z"
    save_task(cfg, current)

    replay = executor.prepare_scheduler_launch_authorize(
        binding,
        revision,
        claim_identity=identity,
        reservation_identity=reservation_identity,
    )
    executor.start(replay.request_id)
    replayed = _wait_for_consumed(executor, replay)

    assert replayed.evidence["outcome"] == "authorized", replayed.evidence
    assert replayed.evidence["launch_id"] == launch_id
    repaired_attempt = read_json(
        shared_paths(cfg.shared_root)["attempts"] / task.task_id / f"{attempt.attempt_number}.json"
    )["attempt"]
    assert repaired_attempt["phase"] == "starting"
    assert repaired_attempt["authority_mode"] == "holder_bound"
    assert repaired_attempt["lease"]["expires_at"] is None
    assert repaired_attempt["authorization"]["launch_id"] == launch_id

    repaired_record = read_json(
        shared_paths(cfg.shared_root)["attempts"] / task.task_id / f"{attempt.attempt_number}.json"
    )
    repaired_record["attempt"]["timestamps"]["launch_authorized_at"] = "2000-01-01T00:00:00Z"
    atomic_replace(
        shared_paths(cfg.shared_root)["attempts"] / task.task_id / f"{attempt.attempt_number}.json",
        repaired_record,
    )
    inconsistent = executor.prepare_scheduler_launch_authorize(
        binding,
        revision,
        claim_identity=identity,
        reservation_identity=reservation_identity,
    )
    executor.start(inconsistent.request_id)
    inconsistent_result = _wait_for_consumed(executor, inconsistent)
    assert inconsistent_result.evidence["outcome"] == "denied"
    assert inconsistent_result.evidence["reason"] == "attempt_not_current"


@pytest.mark.parametrize("expires_at", ["2000-01-01T00:00:00Z", "not-a-timestamp"])
def test_scheduler_launch_authorize_denies_invalid_bounded_lease(tmp_path: Path, expires_at: str) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    task = submit(cfg, ["echo", "ok"], working_dir=tmp_path)
    attempt = claim_task(
        cfg,
        task.task_id,
        [0],
        reservation_runtime_root=runtime.root,
        project_id=binding.project_id,
        admission_role="primary",
    )
    assert attempt is not None
    current = load_task(cfg, task.task_id)
    current.claim_control["active_claim"]["lease_expires_at"] = expires_at
    save_task(cfg, current)
    attempt_path = shared_paths(cfg.shared_root)["attempts"] / task.task_id / f"{attempt.attempt_number}.json"
    attempt_record = read_json(attempt_path)
    attempt_record["attempt"]["lease"]["expires_at"] = expires_at
    atomic_replace(attempt_path, attempt_record)
    identity = {
        "task_id": task.task_id,
        "attempt_id": attempt.attempt_id,
        "attempt_number": attempt.attempt_number,
        "fencing_token": attempt.current_fencing_token,
        "reservation_id": attempt.reservation_id,
    }
    executor = ProjectIOExecutor(runtime)
    executor_epoch = executor.begin_epoch()
    reservation_path = runtime.paths["active"] / f"{attempt.reservation_id}.json"
    reservation_record = read_json(reservation_path)
    reservation_record["reservation"]["executor_owner"] = {
        "executor_epoch": executor_epoch,
        "request_id": "a" * 32,
        "registration_generation": binding.registration_generation,
    }
    atomic_replace(reservation_path, reservation_record)
    reservation_identity = ReservationIdentity.from_record(reservation_record["reservation"])

    request = executor.prepare_scheduler_launch_authorize(
        binding,
        revision,
        claim_identity=identity,
        reservation_identity=reservation_identity,
    )
    executor.start(request.request_id)
    result = _wait_for_consumed(executor, request)

    assert result.evidence["outcome"] == "denied"
    assert result.evidence["reason"] == "authority_unavailable"
    assert load_task(cfg, task.task_id).claim_control["active_claim"]["launch_state"] == "claimed"


def test_scheduler_launch_authorize_denies_after_holder_safe_deadline(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    task = submit(cfg, ["echo", "ok"], working_dir=tmp_path)
    attempt = claim_task(
        cfg,
        task.task_id,
        [0],
        reservation_runtime_root=runtime.root,
        project_id=binding.project_id,
        admission_role="primary",
    )
    assert attempt is not None
    expires_at = (datetime.now(timezone.utc) + timedelta(milliseconds=500)).isoformat().replace("+00:00", "Z")
    current = load_task(cfg, task.task_id)
    current.claim_control["active_claim"]["lease_expires_at"] = expires_at
    current.claim_control["active_claim"]["clock_error_bound_seconds"] = 1.0
    save_task(cfg, current)
    attempt_path = shared_paths(cfg.shared_root)["attempts"] / task.task_id / f"{attempt.attempt_number}.json"
    attempt_record = read_json(attempt_path)
    attempt_record["attempt"]["lease"]["expires_at"] = expires_at
    atomic_replace(attempt_path, attempt_record)
    identity = {
        "task_id": task.task_id,
        "attempt_id": attempt.attempt_id,
        "attempt_number": attempt.attempt_number,
        "fencing_token": attempt.current_fencing_token,
        "reservation_id": attempt.reservation_id,
    }
    executor = ProjectIOExecutor(runtime)
    executor_epoch = executor.begin_epoch()
    reservation_path = runtime.paths["active"] / f"{attempt.reservation_id}.json"
    reservation_record = read_json(reservation_path)
    reservation_record["reservation"]["executor_owner"] = {
        "executor_epoch": executor_epoch,
        "request_id": "a" * 32,
        "registration_generation": binding.registration_generation,
    }
    atomic_replace(reservation_path, reservation_record)
    reservation_identity = ReservationIdentity.from_record(reservation_record["reservation"])

    request = executor.prepare_scheduler_launch_authorize(
        binding,
        revision,
        claim_identity=identity,
        reservation_identity=reservation_identity,
    )
    executor.start(request.request_id)
    result = _wait_for_consumed(executor, request)

    assert result.evidence == {
        "outcome": "denied",
        "claim_identity": identity,
        "reason": "authority_unavailable",
    }


def test_scheduler_launch_authorize_post_write_epoch_change_reports_outcome_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    task = submit(cfg, ["true"], working_dir=tmp_path)
    attempt = claim_task(cfg, task.task_id, [0], reservation_runtime_root=runtime.root, project_id=binding.project_id)
    assert attempt is not None
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    reservation_record = read_json(runtime.paths["active"] / f"{attempt.reservation_id}.json")
    reservation_identity = ReservationIdentity.from_record(reservation_record["reservation"])
    identity = {
        "task_id": task.task_id,
        "attempt_id": attempt.attempt_id,
        "attempt_number": attempt.attempt_number,
        "fencing_token": attempt.current_fencing_token,
        "reservation_id": attempt.reservation_id,
    }
    request = executor.prepare_scheduler_launch_authorize(
        binding,
        revision,
        claim_identity=identity,
        reservation_identity=reservation_identity,
    )
    pid = os.getpid()
    ticks = project_io_worker_module._process_start_time_ticks(pid)
    assert ticks is not None
    process = ProjectIOProcess(
        request=request,
        pid=pid,
        start_time_ticks=ticks,
        started_at="2026-09-28T00:00:00+00:00",
        state="running",
    )
    executor._write_record(
        executor._record_path("processes", request.request_id),
        process.to_dict(),
        "project_io_process",
    )
    original = project_io_scheduler_ops._scheduler_launch_authorize

    def authorize_then_fence(req, rt, paths, fence):
        evidence = original(req, rt, paths, fence)
        assert fence.write_possible is True
        executor.fence_epoch()
        return evidence

    monkeypatch.setattr(project_io_scheduler_ops, "_scheduler_launch_authorize", authorize_then_fence)
    assert project_io_worker_module._run(runtime.root, request.request_id) == 0
    result = executor.load_result(request.request_id)
    assert result is not None
    assert result.status == "outcome_unknown"
    assert result.reason_code == "project_io_outcome_unknown"


def test_stale_primary_probe_resolution_retains_owned_live_child_without_process_record(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_scheduler_primary_probe(
        binding,
        revision,
        lane="gpu",
        round_id="a" * 32,
        phase="scan",
        capacity_digest="b" * 64,
        visible_capacity=1,
        free_capacity=1,
        group_gpu_usage={},
        probe_state={"scheduling_model": "ranked_queue_v1", "continuation": None},
    )

    class LiveChild:
        @staticmethod
        def poll():
            return None

    executor._children[request.request_id] = LiveChild()

    assert executor.resolve_stale_primary_probe(request.request_id, request) is False
    assert executor._record_path("requests", request.request_id).exists()
    assert request.request_id in executor._children
    executor._children.clear()


def test_scheduler_observe_rejects_oversized_project_record_before_parsing(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    task = submit(cfg, ["echo", "ok"], working_dir=tmp_path)
    task_file = shared_paths(cfg.shared_root)["tasks"] / f"{task.task_id}.json"
    task_file.write_bytes(task_file.read_bytes() + b" " * (8 * 1024 * 1024 + 1))
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()

    request = executor.prepare_scheduler_observe(
        binding,
        revision,
        lane="gpu",
        admission_role="primary",
    )
    executor.start(request.request_id)
    result = _wait_for_result(executor, request.request_id)

    assert result.status == "completed"
    assert result.evidence["outcome"] == "none"
    assert result.evidence["reason"] == "candidate_unresolved"


@pytest.mark.parametrize(
    "replay",
    [
        None,
        "committed",
        "partially_settled",
        "attempt_machine",
        "claim_machine",
        "restart_without_ack",
        "interrupted_reset",
    ],
)
def test_scheduler_claim_commits_shared_truth_without_touching_local_offer(tmp_path: Path, replay: str | None) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    task = submit(cfg, ["echo", "ok"], working_dir=tmp_path)
    executor = ProjectIOExecutor(runtime)
    executor_epoch = executor.begin_epoch()
    observe = executor.prepare_scheduler_observe(
        binding,
        revision,
        lane="gpu",
        admission_role="primary",
    )
    executor.start(observe.request_id)
    observed = _wait_for_result(executor, observe.request_id)
    candidate = dict(observed.evidence["candidate"])
    assert _wait_for_consumed(executor, observe) == observed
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
        executor_epoch=executor_epoch,
        executor_request_id=request_id,
        registration_generation=binding.registration_generation,
    )["reservation"]
    offer = {
        "offer_id": reservation["reservation_id"],
        "acquisition_id": reservation["acquisition_id"],
        "reservation_id": reservation["reservation_id"],
        "executor_epoch": executor_epoch,
        "request_id": request_id,
        "project_id": binding.project_id,
        "shared_root": str(binding.shared_root),
        "registration_generation": binding.registration_generation,
        "task_id": task.task_id,
        "attempt_id": candidate["attempt_id"],
        "attempt_number": candidate["attempt_number"],
        "fencing_token": candidate["fencing_token"],
        "lane": "gpu",
        "gpu_ids": [0],
        "cpu_slots": 0,
        "group_name": None,
        "group_dispatch_epoch": None,
        "group_worker_set_epoch": None,
        "worker_state_epoch": None,
        "worker_scheduling_role": None,
        "gpu_limit_gpus": None,
        "admitted_as_borrow": False,
    }
    claim = executor.prepare_scheduler_claim(
        binding,
        revision,
        lane="gpu",
        admission_role="primary",
        candidate=candidate,
        offer=offer,
        request_id=request_id,
        source_revisions=observed.evidence["source_revisions"],
    )
    identity = ReservationIdentity.from_record(reservation)

    executor.start(claim.request_id)
    if replay in {"restart_without_ack", "interrupted_reset"}:
        worker = executor._pool.find(claim.request_id)
        assert worker is not None
        with patch.object(worker, "acknowledged", return_value=None):
            claimed = _wait_for_result(executor, claim.request_id)
            assert executor.consume(claim.request_id, claim) is None
            executor._record_path("results", claim.request_id).unlink()
            worker.channel.close()
        worker.child.wait(timeout=5)
        restarted = ProjectIOExecutor(runtime)
        assert restarted.begin_epoch() != executor_epoch
        assert _wait_for_result(restarted, claim.request_id).status == "outcome_unknown"
        if replay == "interrupted_reset":
            controller = ProjectIOController(runtime, restarted)
            unlink = project_io_executor_module._durable_unlink

            def interrupt_after_unlink(path):
                unlink(path)
                raise OSError("interrupted after claim result removal")

            with patch("time.time", return_value=time.time() + 20), controller.admission_turn():
                before, _ = controller.turn_tracker.poll()
                assert before["overdue_worker_count"] == 0
                with (
                    patch.object(project_io_executor_module, "_durable_unlink", interrupt_after_unlink),
                    pytest.raises(OSError, match="after claim result removal"),
                ):
                    restarted.reset_ambiguous_claim_for_retry(claim.request_id, claim)
                assert not controller.turn_tracker.active
                after, outstanding = controller.turn_tracker.poll()
                assert outstanding == (claim,)
                assert after["overdue_worker_count"] == 1
        assert restarted.reset_ambiguous_claim_for_retry(claim.request_id, claim)
        process = restarted.start(claim.request_id, reconcile_fenced_claim=True)
        assert process is not None and process.pid != worker.child.pid
        confirmed = _wait_for_result(restarted, claim.request_id)
        assert confirmed.evidence == claimed.evidence
        claimed = confirmed
        executor = restarted
        replay = None
    else:
        claimed = _wait_for_result(executor, claim.request_id)

    assert claimed.status == "completed"
    assert claimed.evidence["outcome"] == "claimed"
    assert claimed.evidence["cursor_routes"] is None
    assert claimed.evidence["attempt_id"] == candidate["attempt_id"]
    assert load_task(cfg, task.task_id).claim_control["active_claim"]["reservation_id"] == reservation["reservation_id"]
    assert classify_executor_offer(runtime.root, identity) == "matching_provisional"
    if replay is not None:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            executor.poll()
            if executor.status_view()["active_worker_count"] == 0:
                break
            time.sleep(0.02)
        else:
            pytest.fail("claim worker did not exit")
        if replay == "claim_machine":
            changed = load_task(cfg, task.task_id)
            changed.claim_control["active_claim"]["machine_name"] = "different-owner"
            save_task(cfg, changed)
        before = load_task(cfg, task.task_id).to_dict()
        proof = cfg.shared_root / "schema/attempt-log-readiness.json"
        proof.unlink()
        attempt_record = attempt_path(cfg.shared_root, task.task_id, candidate["attempt_number"])
        if replay in {"partially_settled", "attempt_machine"}:
            evidence = read_json(attempt_record)
            if replay == "attempt_machine":
                evidence["attempt"]["machine_name"] = "different-owner"
            else:
                evidence["attempt"]["phase"] = "failed"
            atomic_replace(attempt_record, evidence)
        attempt_before = attempt_record.read_bytes()
        # Model loss of the confirmation after the shared claim committed.
        executor._record_path("results", claim.request_id).unlink()
        assert executor.start(claim.request_id) is not None
        replayed = _wait_for_result(executor, claim.request_id)
        assert load_task(cfg, task.task_id).to_dict() == before
        assert attempt_record.read_bytes() == attempt_before
        assert classify_executor_offer(runtime.root, identity) == "matching_provisional"
        if replay != "committed":
            assert replayed.status == "outcome_unknown"
            return
        assert replayed.status == "completed"
        assert replayed.evidence == claimed.evidence
        claimed = replayed
    assert attach_executor_offer(runtime.root, identity, candidate["attempt_id"], candidate["fencing_token"])
    assert classify_executor_offer(runtime.root, identity) == "matching_active"
    if claim.executor_epoch != executor._load_epoch().executor_epoch:
        assert executor.consume(claim.request_id, claim) is None
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            executor.poll()
            if executor._find_resolution(claim.request_id, claim) == ("stale", claimed):
                break
            time.sleep(0.02)
        else:
            pytest.fail("fenced claim result was not archived after worker exit")
    else:
        assert _wait_for_consumed(executor, claim) == claimed


@pytest.mark.parametrize("reason", ["task_changed", "attempt_logs_unverified"])
def test_scheduler_retains_cursor_for_fresh_observation(tmp_path: Path, reason: str) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    task = submit(cfg, ["echo", "ok"], working_dir=tmp_path)
    executor = ProjectIOExecutor(runtime)
    executor_epoch = executor.begin_epoch()
    observe = executor.prepare_scheduler_observe(
        binding,
        revision,
        lane="gpu",
        admission_role="primary",
    )
    executor.start(observe.request_id)
    observed = _wait_for_consumed(executor, observe)
    candidate = dict(observed.evidence["candidate"])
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
        executor_epoch=executor_epoch,
        executor_request_id=request_id,
        registration_generation=binding.registration_generation,
    )["reservation"]
    offer = {
        "offer_id": reservation["reservation_id"],
        "acquisition_id": reservation["acquisition_id"],
        "reservation_id": reservation["reservation_id"],
        "executor_epoch": executor_epoch,
        "request_id": request_id,
        "project_id": binding.project_id,
        "shared_root": str(binding.shared_root),
        "registration_generation": binding.registration_generation,
        "task_id": task.task_id,
        "attempt_id": candidate["attempt_id"],
        "attempt_number": candidate["attempt_number"],
        "fencing_token": candidate["fencing_token"],
        "lane": "gpu",
        "gpu_ids": [0],
        "cpu_slots": 0,
        "group_name": None,
        "group_dispatch_epoch": None,
        "group_worker_set_epoch": None,
        "worker_state_epoch": None,
        "worker_scheduling_role": None,
        "gpu_limit_gpus": None,
        "admitted_as_borrow": False,
    }
    changed = load_task(cfg, task.task_id)
    proof = cfg.shared_root / "schema/attempt-log-readiness.json"
    if reason == "task_changed":
        changed.meta["revision"] += 1
        save_task(cfg, changed)
    else:
        saved_proof = proof.read_bytes()
        proof.unlink()
    claim = executor.prepare_scheduler_claim(
        binding,
        revision,
        lane="gpu",
        admission_role="primary",
        candidate=candidate,
        offer=offer,
        request_id=request_id,
        source_revisions=observed.evidence["source_revisions"],
    )
    identity = ReservationIdentity.from_record(reservation)

    executor.start(claim.request_id)
    result = _wait_for_consumed(executor, claim)

    assert result.status == "completed"
    assert result.evidence["outcome"] == "no_claim"
    assert result.evidence["reason"] == reason
    assert result.evidence["cursor_routes"] is None
    assert classify_executor_offer(runtime.root, identity) == "matching_provisional"

    # Revision-only churn leaves this Task eligible. A subsequent observation
    # must still find it instead of silently abandoning it in ready_v3.
    if reason == "attempt_logs_unverified":
        proof.write_bytes(saved_proof)
    refreshed = executor.prepare_scheduler_observe(
        binding,
        revision,
        lane="gpu",
        admission_role="primary",
    )
    executor.start(refreshed.request_id)
    current = _wait_for_consumed(executor, refreshed)
    assert current.evidence["candidate"]["task_id"] == task.task_id
    assert current.evidence["candidate"]["task_revision"] == changed.meta["revision"]


def test_one_live_request_per_exact_binding_is_enforced(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_validate_binding(binding, revision)

    with pytest.raises(RuntimeError, match="binding|request|occupied"):
        executor.prepare_validate_binding(binding, revision)

    executor.start(request.request_id)
    _wait_for_result(executor, request.request_id)
    _wait_for_consumed(executor, request)
    assert cfg.shared_root.exists()


def test_prepare_does_not_resolve_the_project_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()

    def fail_resolve(*_args, **_kwargs):
        raise AssertionError("controller request preparation must not resolve the shared root")

    monkeypatch.setattr(Path, "resolve", fail_resolve)
    request = executor.prepare_validate_binding(binding, revision)

    assert request.canonical_shared_root == str(binding.shared_root)


def test_blocked_project_worker_does_not_block_healthy_peer_and_capacity_stays_bounded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    blocked_cfg, blocked, revision = _registered(tmp_path, "blocked", runtime)
    _healthy_cfg, healthy, revision = _registered(tmp_path, "healthy", runtime)
    identity = blocked_cfg.shared_root / "project" / "identity.json"
    identity.unlink()
    os.mkfifo(identity)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()

    blocked_request = executor.prepare_validate_binding(blocked, revision)
    executor.start(blocked_request.request_id)
    healthy_request = executor.prepare_validate_binding(healthy, revision)
    executor.start(healthy_request.request_id)
    healthy_result = _wait_for_result(executor, healthy_request.request_id)

    assert healthy_result.status == "completed"
    assert _wait_for_consumed(executor, healthy_request) == healthy_result
    status = executor.status_view()
    assert status["active_worker_count"] == 1
    assert status["free_slot_count"] == 3
    assert status["envelope"] == "healthy"
    assert status["blocking_project_ids"] == []
    human_status = render(
        CliOutput(
            OutputKind.AGENT_STATUS,
            {
                "action": "status",
                "machine_runtime_root": str(runtime.root),
                "agent_state": "active",
                "pid": os.getpid(),
                "registry_revision": revision,
                "projects": [],
                "upgrade": {"projects": []},
                "project_io_isolation": status,
            },
        ),
        "human",
    )
    assert "Attention required" not in human_status
    assert "Project I/O activity\n  State: in progress" in human_status
    assert "Blocking projects" not in human_status

    with monkeypatch.context() as patch:
        patch.setattr(
            project_io_executor_module.time,
            "time",
            lambda: (
                project_io_executor_module._timestamp_seconds(blocked_request.prepared_at)
                + PROJECT_IO_OVERDUE_SECONDS
                + 1.0
            ),
        )
        overdue = executor.status_view()
    assert overdue["envelope"] == "degraded"
    assert overdue["blocking_project_ids"] == [blocked.project_id]

    executor.shutdown()
    stopped = executor.status_view()
    assert stopped["active_worker_count"] + stopped["exit_unverified_worker_count"] <= 1


def _unindexed_drain_evidence(cfg, runtime, binding, count, *, keep_live=False):
    from qqtools.plugins.qexp.scheduling.offline_authority import cancel_task

    manifests = []
    for index in range(count):
        task = submit(cfg, ["true"])
        attempt = claim_task(
            cfg, task.task_id, [0], reservation_runtime_root=runtime.root, project_id=binding.project_id
        )
        assert attempt is not None
        cancel_task(cfg, task.task_id, reservation_runtime_root=runtime.root)
        evidence = local_paths(cfg.runtime_root)["processes"] / f"{attempt.attempt_id}.json"
        live = keep_live and index == count - 1
        atomic_replace(
            evidence,
            {
                "process": {
                    "task_id": task.task_id,
                    "attempt_id": attempt.attempt_id,
                    "fencing_token": attempt.current_fencing_token,
                    "wrapper_pid": os.getpid() if live else 99999991,
                    "wrapper_start_time_ticks": project_io_worker_module._process_start_time_ticks(os.getpid())
                    if live
                    else 1,
                }
            },
        )
        manifests.append(evidence)
    return manifests


def test_project_drain_reclaims_unindexed_terminal_evidence_and_preserves_live_writer(tmp_path, capsys):
    from qqtools.plugins.qexp.cli.entrypoint import main
    from qqtools.plugins.qexp.runtime.responsibility import responsibility_root
    from qqtools.plugins.qexp.runtime.responsibility_store import Ledger

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, _ = _registered(tmp_path, "project", runtime)
    cfg = replace(cfg, runtime_root=runtime.project_paths(binding.project_id)["root"])
    manifests = _unindexed_drain_evidence(cfg, runtime, binding, 52, keep_live=True)
    runtime.set_enabled(binding.project_id, False)
    ledger_root = responsibility_root(cfg.runtime_root)
    assert not ledger_root.exists() or not Ledger(ledger_root, is_observation=True).has_members(read_only=True)
    args = [
        "--machine-runtime-root",
        str(runtime.root),
        "project",
        "drain",
        str(cfg.project_root),
        "--format",
        "json",
    ]
    assert main(args) == 2
    first = json.loads(capsys.readouterr().out)
    assert 0 < first["cleanup"]["retired"] <= 4

    from qqtools.plugins.qexp.project_drain import cleanup_pass

    disabled = runtime.load_registry_uncached()[1][0]
    for _ in range(30):
        if not any(path.exists() for path in manifests[:-1]):
            break
        cleanup_pass(runtime, disabled)
    assert not any(path.exists() for path in manifests[:-1])
    assert manifests[-1].exists()
    document = read_json(manifests[-1])
    process = document["process"]
    process.update(wrapper_pid=99999991, wrapper_start_time_ticks=1)
    atomic_replace(manifests[-1], document)
    assert main([*args, "--wait", "--timeout", "5"]) == 0
    assert not manifests[-1].exists()


@pytest.mark.parametrize("wait", [False, True])
def test_project_drain_reclaims_settled_evidence_despite_corrupt_record(tmp_path, capsys, wait):
    from qqtools.plugins.qexp.cli.entrypoint import main
    from qqtools.plugins.qexp.runtime.directory_capture import directory_stream

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, _ = _registered(tmp_path, "project", runtime)
    cfg = replace(cfg, runtime_root=runtime.project_paths(binding.project_id)["root"])
    manifests = _unindexed_drain_evidence(cfg, runtime, binding, 10)
    processes = local_paths(cfg.runtime_root)["processes"]
    with directory_stream(processes) as advance:
        corrupt = processes / advance()[0]
    assert corrupt in manifests
    malformed = '{"process":'
    corrupt.write_text(malformed)
    runtime.set_enabled(binding.project_id, False)
    args = [
        "--machine-runtime-root",
        str(runtime.root),
        "project",
        "drain",
        str(cfg.project_root),
        "--format",
        "json",
        "--timeout",
        "10",
    ]
    if wait:
        args.append("--wait")
    assert main(args) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["state"] == "unavailable"
    assert result["inspection_complete"] is False
    assert result["cleanup"]["retired"] == len(manifests) - 1
    assert result["reason"].count(str(corrupt)) == 1
    assert "Expecting value" in result["reason"]
    assert corrupt.read_text() == malformed
    assert not any(path.exists() for path in manifests if path != corrupt)


@pytest.mark.parametrize("stalled", ["inspection", "cleanup"])
def test_project_drain_timeout_includes_inspection_and_cleanup(tmp_path, monkeypatch, stalled):
    from qqtools.plugins.qexp.project_drain import drain

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, _ = _registered(tmp_path, "project", runtime)
    runtime.set_enabled(binding.project_id, False)
    marker = tmp_path / "entered"
    if stalled == "inspection":
        patch = "module.local_state = stall"
    else:
        patch = 'module.local_state = lambda *_: {"state": "draining"}\nmodule.cleanup_pass = stall'
    script = (
        "import time\n"
        "from pathlib import Path\n"
        "from qqtools.plugins.qexp import project_drain as module\n"
        "def stall(*args, **kwargs):\n"
        f"    Path({str(marker)!r}).touch()\n"
        "    time.sleep(30)\n" + patch + "\n"
        "raise SystemExit(module.main())\n"
    )
    real_popen = subprocess.Popen

    def inject_stall(command, **kwargs):
        return real_popen([command[0], "-c", script, *command[3:]], **kwargs)

    monkeypatch.setattr(subprocess, "Popen", inject_stall)
    started = time.monotonic()
    result, code = drain(runtime, cfg.project_root, wait=True, timeout=1.5)
    assert marker.exists()
    assert time.monotonic() - started < 5
    assert code == 2 and not result["inspection_complete"]
    assert "Timed out" in result["reason"]


def test_prewarms_without_request_records_hold_slots_after_restart(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _, binding, revision = _registered(tmp_path, "healthy", runtime)
    real_popen = subprocess.Popen
    abandoned = []

    def hang_during_import(_command, **kwargs):
        return real_popen([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs)

    restarted = ProjectIOExecutor(runtime)
    try:
        with patch.object(project_io_executor_module.subprocess, "Popen", side_effect=hang_during_import):
            for _ in range(4):
                old = ProjectIOExecutor(runtime)
                old.begin_epoch()
                worker = old._pool.idle()
                assert worker is not None
                abandoned.append(worker.child)
                worker.channel.close()
        restarted.begin_epoch()
        assert restarted._pool.idle() is None
        assert restarted.status_view()["free_slot_count"] == 0
        with pytest.raises(ProjectIOProtocolError, match="capacity"):
            restarted.prepare_validate_binding(binding, revision)

        abandoned[0].kill()
        abandoned[0].wait(timeout=5)
        assert restarted.status_view()["free_slot_count"] == 1
        request = restarted.prepare_validate_binding(binding, revision)
        process = restarted.start(request.request_id)
        assert process is not None
        result = _wait_for_consumed(restarted, request)
        assert result.status == "completed"
        assert all(child.poll() is None for child in abandoned[1:])
    finally:
        for child in abandoned:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)
        restarted.shutdown()


def test_four_blocked_workers_prevent_a_fifth_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    bindings = []
    revision = 0
    for index in range(5):
        cfg, binding, revision = _registered(tmp_path, f"project-{index}", runtime)
        identity = cfg.shared_root / "project" / "identity.json"
        identity.unlink()
        os.mkfifo(identity)
        bindings.append(binding)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    requests = []
    for binding in bindings[:4]:
        request = executor.prepare_validate_binding(binding, revision)
        executor.start(request.request_id)
        requests.append(request)

    with pytest.raises(RuntimeError, match="capacity|occupied"):
        executor.prepare_validate_binding(bindings[4], revision)

    status = executor.status_view()
    assert status["active_worker_count"] == 4
    assert status["free_slot_count"] == 0
    assert status["envelope"] == "healthy"
    assert status["blocking_project_ids"] == []
    with monkeypatch.context() as patch:
        captured_now = max(project_io_executor_module._timestamp_seconds(request.prepared_at) for request in requests)
        patch.setattr(
            project_io_executor_module.time,
            "time",
            lambda: captured_now + PROJECT_IO_OVERDUE_SECONDS + 1.0,
        )
        overdue = executor.status_view()
    assert overdue["envelope"] == "exceeded"
    assert overdue["overdue_worker_count"] == 4
    assert len(overdue["blocking_project_ids"]) == 4
    rss_kib = []
    descriptor_counts = []
    for child in executor._children.values():
        process_root = Path("/proc") / str(child.pid)
        status_lines = (process_root / "status").read_text(encoding="ascii").splitlines()
        rss_line = next(line for line in status_lines if line.startswith("VmRSS:"))
        rss_kib.append(int(rss_line.split()[1]))
        descriptor_counts.append(len(tuple((process_root / "fd").iterdir())))
    assert len(rss_kib) == 4
    assert all(value <= 256 * 1024 for value in rss_kib)
    assert sum(rss_kib) <= 1024 * 1024
    # Fresh workers inherit only the executor's closed stdio and their blocked
    # shared-root handle; this guards against descriptor growth at capacity.
    assert all(value <= 16 for value in descriptor_counts)
    executor.shutdown()


def test_new_epoch_fences_a_late_result_before_consumption(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    executor = ProjectIOExecutor(runtime)
    first_epoch = executor.begin_epoch()
    request = executor.prepare_validate_binding(binding, revision)
    executor.start(request.request_id)
    assert _wait_for_result(executor, request.request_id).status == "completed"

    second_epoch = executor.begin_epoch()

    assert second_epoch != first_epoch
    assert executor.consume(request.request_id, request) is None
    assert executor.status_view()["executor_epoch"] == second_epoch


def test_live_worker_process_evidence_survives_published_result(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "blocked", runtime)
    identity = cfg.shared_root / "project" / "identity.json"
    identity.unlink()
    os.mkfifo(identity)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_validate_binding(binding, revision)
    executor.start(request.request_id)
    result = ProjectIOResult(
        request=request,
        status="retryable_error",
        reason_code="project_io_binding_validation_failed",
        completed_at="2026-09-28T00:00:01Z",
        evidence={"exception_type": "SyntheticFailure"},
    )
    executor._write_record(
        executor._record_path("results", request.request_id),
        result.to_dict(),
        "project_io_result",
    )

    assert executor.consume(request.request_id, request) is None
    for lane in ("requests", "processes", "results"):
        assert executor._record_path(lane, request.request_id).exists()

    pending_since = {}
    # Hold the identity sample fixed even if the worker exits between reads.
    with patch.object(executor, "_process_identity_state", return_value="live"):
        status = executor._status_from_records(
            executor._load_epoch(), *executor._scan_records(), pending_since=pending_since
        )
    assert status["active_worker_count"] == 1
    assert pending_since == {}
    executor.shutdown()


def test_archived_resolution_replays_transient_cleanup_after_crash_window(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_validate_binding(binding, revision)
    executor.start(request.request_id)
    result = _wait_for_result(executor, request.request_id)
    deadline = time.monotonic() + 5.0
    while executor._record_path("processes", request.request_id).exists() and time.monotonic() < deadline:
        executor.poll()
        time.sleep(0.02)
    assert not executor._record_path("processes", request.request_id).exists()
    with exclusive(executor.paths["project_io_lock"]):
        executor._commit_resolution(request.request_id, "consumed", request, result)

    executor.poll()
    assert executor._record_path("requests", request.request_id).exists()
    assert executor._record_path("results", request.request_id).exists()
    assert executor.consume(request.request_id, request) == result
    assert not executor._record_path("requests", request.request_id).exists()
    assert not executor._record_path("results", request.request_id).exists()


def test_restart_replays_archived_resolution_without_retaining_capacity(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_validate_binding(binding, revision)
    executor.start(request.request_id)
    result = _wait_for_result(executor, request.request_id)
    deadline = time.monotonic() + 5.0
    while executor._record_path("processes", request.request_id).exists() and time.monotonic() < deadline:
        executor.poll()
        time.sleep(0.02)
    with exclusive(executor.paths["project_io_lock"]):
        executor._commit_resolution(request.request_id, "consumed", request, result)

    idle = executor._pool.idle()
    assert idle is not None
    idle.channel.close()
    idle.child.wait(timeout=5)
    restarted = ProjectIOExecutor(runtime)
    restarted.begin_epoch()

    assert restarted.status_view()["free_slot_count"] == 4
    assert not restarted._record_path("requests", request.request_id).exists()
    assert not restarted._record_path("results", request.request_id).exists()


def test_large_snapshot_result_archives_without_repeating_request_payload(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _cfg, binding, revision = _registered(tmp_path, "project-a", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    summaries = [
        {
            "reservation_id": uuid.uuid4().hex,
            "project_id": binding.project_id,
            "group_name": None,
            "machine_name": "gpu-1",
            "task_id": f"task-{index}",
            "attempt_id": f"task-{index}-attempt-1",
            "gpu_ids": [index],
            "state": "active",
            "admission": None,
        }
        for index in range(129)
    ]
    request = executor.prepare_machine_snapshot_publish(
        binding,
        revision,
        instance_id="agent-1",
        pid=123,
        visible_gpu_ids=list(range(129)),
        reserved_gpu_ids=list(range(129)),
        reservation_summaries=summaries,
        heartbeat_interval_seconds=5.0,
        started_at="2026-09-28T00:00:00+00:00",
        gpu_policy={"mode": "all", "warnings": []},
    )
    result = ProjectIOResult(
        request=request,
        status="completed",
        reason_code=None,
        completed_at="2026-09-28T00:00:01+00:00",
        evidence={
            "outcome": "published",
            "snapshot_at": request.parameters["snapshot_at"],
            "reason": None,
        },
    )
    executor._write_record(
        executor._record_path("results", request.request_id),
        result.to_dict(),
        "project_io_result",
    )

    assert executor.consume(request.request_id, request) == result
    resolution = next(executor.paths["project_io_resolved"].iterdir())
    assert resolution.stat().st_size <= 65_536
    assert executor._find_resolution(request.request_id, request) == ("consumed", result)


def test_restart_archives_unconsumed_old_epoch_requests_as_stale(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    bindings = []
    revision = 0
    for index in range(4):
        _cfg, binding, revision = _registered(tmp_path, f"project-{index}", runtime)
        bindings.append(binding)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    requests = [executor.prepare_validate_binding(binding, revision) for binding in bindings]
    assert executor.status_view()["free_slot_count"] == 0

    idle = executor._pool.idle()
    assert idle is not None
    idle.channel.close()
    idle.child.wait(timeout=5)
    restarted = ProjectIOExecutor(runtime)
    restarted.begin_epoch()

    assert restarted.status_view()["free_slot_count"] == 4
    for request in requests:
        assert not restarted._record_path("requests", request.request_id).exists()


def test_unverified_worker_retains_stop_target_and_unreaped_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "blocked", runtime)
    identity = cfg.shared_root / "project" / "identity.json"
    identity.unlink()
    os.mkfifo(identity)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_validate_binding(binding, revision)
    executor.start(request.request_id)
    assert executor._mark_live_workers_stop_targeted()

    with monkeypatch.context() as patch:
        patch.setattr(project_io_executor_module, "inspect_process_identity", lambda *_args: "unverified")
        status = executor.poll()
        process = executor._load_process(request.request_id)

    assert process.state == "stop_targeted"
    assert status["envelope"] == "unknown"
    assert status["exit_unverified_worker_count"] == 1
    assert status["unreaped_worker_count"] == 1
    executor.shutdown()


def test_agent_status_reads_executor_projection_without_project_io(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    executor = ProjectIOExecutor(runtime)
    epoch = executor.begin_epoch()

    status = get_machine_agent_status(runtime)

    assert status["project_io_isolation"] == {
        "protocol_version": 1,
        "executor_epoch": epoch,
        "capacity": 4,
        "active_worker_count": 0,
        "overdue_worker_count": 0,
        "exit_unverified_worker_count": 0,
        "unreaped_worker_count": 0,
        "free_slot_count": 4,
        "supported_hang_limit": 2,
        "envelope": "healthy",
        "oldest_overdue_at": None,
        "blocking_project_ids": [],
    }


def test_empty_executor_shutdown_does_not_spend_worker_grace_periods(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    executor = ProjectIOExecutor(runtime)
    with patch.object(executor._pool, "spawn", side_effect=OSError("prewarm unavailable")):
        executor.begin_epoch()

    grace_calls: list[float] = []
    with monkeypatch.context() as scoped_patch:
        scoped_patch.setattr(executor, "_grace_period", grace_calls.append)
        status = executor.shutdown()

    assert grace_calls == []
    assert status["active_worker_count"] == 0
    assert status["envelope"] == "degraded"


def test_unknown_executor_shutdown_does_not_infer_worker_absence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    executor = ProjectIOExecutor(runtime)
    with patch.object(executor._pool, "spawn", side_effect=OSError("prewarm unavailable")):
        executor.begin_epoch()

    grace_calls: list[float] = []
    with monkeypatch.context() as scoped_patch:
        scoped_patch.setattr(executor, "poll", executor._unknown_status)
        scoped_patch.setattr(executor, "_grace_period", grace_calls.append)
        status = executor.shutdown()

    assert grace_calls == [2.0]
    assert status["envelope"] == "degraded"


def test_three_overdue_workers_keep_their_slots(tmp_path, monkeypatch):
    import signal

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    bindings = [_registered(tmp_path, f"project-{i}", runtime)[1] for i in range(5)]
    revision, _ = runtime.load_registry()
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    stopped = []
    try:
        for binding in bindings[:3]:
            request = executor.prepare_validate_binding(binding, revision)
            executor.start(request.request_id)
            child = executor._children[request.request_id]
            child.send_signal(signal.SIGSTOP)
            stopped.append(child)
        with monkeypatch.context() as delayed:
            future = time.time() + PROJECT_IO_OVERDUE_SECONDS + 1
            delayed.setattr(project_io_executor_module.time, "time", lambda: future)
            status = executor.status_view()
            assert status["envelope"] == "exceeded"
            assert status["active_worker_count"] == status["overdue_worker_count"] == 3
            assert status["free_slot_count"] == 1
            assert request.request_id in {req.request_id for req in executor.unresolved_requests()}
        fourth = executor.prepare_validate_binding(bindings[3], revision)
        executor.start(fourth.request_id)
        child = executor._children[fourth.request_id]
        child.send_signal(signal.SIGSTOP)
        stopped.append(child)
        with pytest.raises(RuntimeError, match="capacity|occupied"):
            executor.prepare_validate_binding(bindings[4], revision)
    finally:
        for proc in stopped:
            proc.send_signal(signal.SIGCONT)
        executor.shutdown()


def test_admission_projects_committed_process_and_result_changes_from_one_scan(tmp_path, monkeypatch):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _, binding, revision = _registered(tmp_path, "project", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_validate_binding(binding, revision)
    process = ProjectIOProcess(request, 2_000_000_000, 1, request.prepared_at, "running")
    path = executor._record_path("processes", request.request_id)
    executor._write_record(path, process.to_dict(), "project_io_process")

    scan = executor._scan_records
    scans = []

    def counted_scan(**kwargs):
        scans.append(kwargs)
        return scan(**kwargs)

    monkeypatch.setattr(executor, "_scan_records", counted_scan)

    project = executor._status_from_records

    def checked(epoch, requests, processes, results, **kwargs):
        # Disk is the independent oracle for every record, including deletion.
        assert (requests, processes, results) == scan()
        return project(epoch, requests, processes, results, **kwargs)

    monkeypatch.setattr(executor, "_status_from_records", checked)

    for identity, envelope in [
        (project_io_executor_module._PROCESS_UNVERIFIED, "unknown"),
        (project_io_executor_module._PROCESS_LIVE, "healthy"),
        (project_io_executor_module._PROCESS_ABSENT, "healthy"),
    ]:
        scans.clear()
        monkeypatch.setattr(project_io_executor_module, "inspect_process_identity", lambda *args: identity)
        status, requests = executor.admission_snapshot(replay_archives=False)
        assert requests == (request,)
        assert status["envelope"] == envelope
        assert scans == [{"discard_temporaries": True}]
    result = executor.load_result(request.request_id)
    assert result.status == "retryable_error"
    assert not path.exists()

    with exclusive(executor.paths["project_io_lock"]):
        executor._commit_resolution(request.request_id, "stale", request, result)
    status, requests = executor.admission_snapshot(replay_archives=True)
    assert requests == ()
    assert status["free_slot_count"] == status["capacity"]
    assert executor.load_result(request.request_id) is None


def test_admission_denies_worker_exit_during_projection_and_epoch_replacement(tmp_path, monkeypatch):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _, binding, revision = _registered(tmp_path, "project", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_validate_binding(binding, revision)
    process = ProjectIOProcess(request, 2_000_000_000, 1, request.prepared_at, "running")
    executor._write_record(
        executor._record_path("processes", request.request_id), process.to_dict(), "project_io_process"
    )
    identities = iter([project_io_executor_module._PROCESS_LIVE, project_io_executor_module._PROCESS_ABSENT])
    monkeypatch.setattr(project_io_executor_module, "inspect_process_identity", lambda *args: next(identities))
    status, requests = executor.admission_snapshot(replay_archives=False)
    assert status["envelope"] == "unknown"
    assert requests == (request,)

    monkeypatch.setattr(
        project_io_executor_module, "inspect_process_identity", lambda *args: project_io_executor_module._PROCESS_ABSENT
    )
    epoch = executor._load_epoch()
    epochs = iter([epoch, replace(epoch, executor_epoch="f" * 32)])
    monkeypatch.setattr(executor, "_load_epoch", lambda: next(epochs))
    status, requests = executor.admission_snapshot(replay_archives=False)
    assert status["envelope"] == "unknown"
    assert not requests


def test_start_publication_failure_retains_child_and_prevents_duplicate_launch(tmp_path, monkeypatch):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _, binding, revision = _registered(tmp_path, "project", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_validate_binding(binding, revision)

    child = executor._pool.idle().child
    with patch.object(child, "poll", return_value=None), patch.object(executor._pool, "spawn") as spawn:
        with patch.object(executor, "_write_record", side_effect=OSError("injected process publication failure")):
            with pytest.raises(OSError, match="publication failure"):
                executor.start(request.request_id)
        assert executor.start(request.request_id) is None
        spawn.assert_not_called()
        assert executor._children[request.request_id] is child
    assert executor.unresolved_requests() == (request,)
    assert executor.poll()["free_slot_count"] == executor.status_view()["capacity"] - 1


def test_concurrent_start_waits_for_exact_worker_identity(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _, binding, revision = _registered(tmp_path, "project", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_validate_binding(binding, revision)
    peer = ProjectIOExecutor(runtime)
    child_started = threading.Event()
    publish = threading.Event()

    def observe_ticks(pid):
        child_started.set()
        assert publish.wait(5)
        return project_io_worker_module._process_start_time_ticks(pid)

    monkeypatch.setattr(project_io_executor_module, "_process_start_time_ticks", observe_ticks)
    with patch.object(project_io_executor_module.subprocess, "Popen", wraps=subprocess.Popen) as spawn:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(executor.start, request.request_id)
            try:
                assert child_started.wait(5)
                second = pool.submit(peer.start, request.request_id)
                assert peer.poll()["envelope"] == "unknown"
            finally:
                publish.set()
            process = first.result(timeout=5)
            assert process is not None and process == second.result(timeout=5)
        spawn.assert_not_called()
        assert peer.begin_epoch() != request.executor_epoch
        with pytest.raises(ProjectIOProtocolError, match="fenced"):
            peer.start(request.request_id)
        spawn.assert_called_once()


def test_worker_start_measures_spawn_and_delayed_ticks_separately(tmp_path, monkeypatch):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _, binding, revision = _registered(tmp_path, "project", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    original = project_io_executor_module._process_start_time_ticks
    misses = iter([True, True, False])

    def ticks(pid):
        return None if next(misses, False) else original(pid)

    diagnostics = executor.start_diagnostics
    try:
        worker_ids = set()
        for delayed in (False, True):
            request = executor.prepare_validate_binding(binding, revision)
            monkeypatch.setattr(project_io_executor_module, "_process_start_time_ticks", ticks if delayed else original)
            process = executor.start(request.request_id)
            assert process is not None
            worker_ids.add((process.pid, process.start_time_ticks))
            assert _wait_for_consumed(executor, request).status == "completed"
        assert len(worker_ids) == 1
        assert diagnostics.counters["project_io.start.popen.calls"] == 1
        assert diagnostics.counters["project_io.start.tick_retry.calls"] == 1
        assert diagnostics.counters["project_io.start.tick_retries"] == 2
        assert diagnostics.elapsed_ns["project_io.start.tick_retry"] >= 20_000_000
    finally:
        executor.shutdown()


def test_dependency_scan_advances_dispatch_and_keeps_incomplete_probes_open(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from qqtools.plugins.qexp.queue_providers.ranked_v1 import provider as ranked_provider_mod
    from qqtools.plugins.qexp.runtime.ready_v3 import rebuild_ready_v3
    from qqtools.plugins.qexp.runtime.tasks import save_task
    from qqtools.plugins.qexp.runtime.work_budget import SliceBudget, probe_work_budget_policy

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "dependency-scan", runtime)
    parents = [submit(cfg, ["true"], task_id=f"z{idx:011d}", working_dir=tmp_path) for idx in range(2)]
    child = submit(
        cfg, ["true"], task_id="achd96f20000", depends_on_task_ids=[p.task_id for p in parents], working_dir=tmp_path
    )
    other = submit(cfg, ["true"], task_id="bndepend1399", working_dir=tmp_path)
    for parent in parents:
        parent.state.update(projection="succeeded", reason="completed")
        parent.meta["revision"] += 1
        save_task(cfg, parent)
    rebuild_ready_v3(cfg)
    now = 0
    real_operation_exists = ranked_provider_mod.operation_exists

    def slow_operation_exists(*args, **kwargs):
        nonlocal now
        now += 600_000_000
        return real_operation_exists(*args, **kwargs)

    real_observe_raw = ranked_provider_mod.observe_ranked_candidate_raw
    real_probe_primary_raw = ranked_provider_mod.probe_ranked_primary_demand_raw
    real_probe_quiescence_raw = ranked_provider_mod.probe_ranked_quiescence_raw

    worker = project_io_scheduler_ops
    monkeypatch.setattr(
        ranked_provider_mod,
        "observe_ranked_candidate_raw",
        lambda *args, **kwargs: real_observe_raw(*args, **{**kwargs, "operation_exists_fn": slow_operation_exists}),
    )
    monkeypatch.setattr(
        ranked_provider_mod,
        "probe_ranked_primary_demand_raw",
        lambda *args, **kwargs: real_probe_primary_raw(
            *args, **{**kwargs, "operation_exists_fn": slow_operation_exists}
        ),
    )
    monkeypatch.setattr(
        ranked_provider_mod,
        "probe_ranked_quiescence_raw",
        lambda *args, **kwargs: real_probe_quiescence_raw(
            *args, **{**kwargs, "operation_exists_fn": slow_operation_exists}
        ),
    )
    monkeypatch.setattr(worker, "SliceBudget", lambda: SliceBudget(clock_ns=lambda: now))
    monkeypatch.setattr(
        worker, "_probe_slice_budget", lambda: SliceBudget(policy=probe_work_budget_policy(), clock_ns=lambda: now)
    )
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_scheduler_observe(binding, revision, lane="gpu", admission_role="primary")
    first = worker._scheduler_observe(request, runtime.root)
    assert first["reason"] == "slice_exhausted"
    assert first["continuation"]["dependency_task_id"] == child.task_id
    assert first["continuation"]["dependency_after_index"] == 1

    resumed_request = replace(request, parameters={**request.parameters, "ranked_continuation": first["continuation"]})
    resumed = worker._scheduler_observe(resumed_request, runtime.root)
    assert resumed["candidate"]["task_id"] == child.task_id

    # Probe continuations are independent of the dispatch prefix and cannot close
    # a census while the first Task's prerequisites are only partially checked.
    state = {"scheduling_model": "ranked_queue_v1", "continuation": None}

    def probe_request(kind, **parameters):
        return SimpleNamespace(
            operation_kind=kind,
            project_id=binding.project_id,
            canonical_shared_root=str(cfg.shared_root),
            registry_revision=revision,
            registration_generation=binding.registration_generation,
            executor_epoch=request.executor_epoch,
            parameters={"probe_state": state, "machine_name": cfg.machine_name, **parameters},
        )

    primary = probe_request(
        "scheduler_primary_probe", phase="scan", lane="gpu", free_capacity=1, visible_capacity=1, group_gpu_usage={}
    )
    partial = worker._scheduler_primary_probe(primary, runtime.root)
    assert partial["demand"] == "unresolved"
    primary.parameters["probe_state"] = partial["probe_state"]
    assert worker._scheduler_primary_probe(primary, runtime.root)["demand"] == "runnable_now"
    for kind in ("scheduler_quiescence_probe",):
        probe = probe_request(kind, gpu_capacity=1, cpu_capacity=1)
        partial = worker._scheduler_quiescence_probe(probe, runtime.root)
        assert partial["state"] == "pending"
        probe.parameters["probe_state"] = partial["probe_state"]
        assert worker._scheduler_quiescence_probe(probe, runtime.root)["state"] == "active"

    # The already-read prerequisite can change before the child is revisited.
    # Even a completed advisory prefix never authorizes a stale claim.
    from tests.helpers.qexp.scheduling import claim_task

    parents[0].state.update(projection="queued", reason="retry")
    parents[0].meta["revision"] += 1
    save_task(cfg, parents[0])
    assert (
        claim_task(cfg, child.task_id, [0], reservation_runtime_root=runtime.root, project_id=binding.project_id)
        is None
    )
    # With child blocked on an unsatisfied prerequisite, dispatch advances past child to other.
    after_block = worker._scheduler_observe(request, runtime.root)
    if after_block["reason"] == "slice_exhausted":
        next_req = replace(
            request, parameters={**request.parameters, "ranked_continuation": after_block["continuation"]}
        )
        after_block = worker._scheduler_observe(next_req, runtime.root)
    assert after_block["candidate"]["task_id"] == other.task_id
    executor.shutdown()


@pytest.mark.parametrize("acquire", [shared, exclusive])
def test_uncontended_worker_lock_creates_no_wait_record(tmp_path, acquire):
    from types import SimpleNamespace

    from qqtools.plugins.qexp.runtime.worker_lock_wait import observe_worker_locks

    lock = tmp_path / "project" / "locks" / "registrations.lock"
    paths = {"project_io_epoch": tmp_path / "machine" / "epoch"}
    request = SimpleNamespace(
        canonical_shared_root=str(lock.parent.parent), request_id="a" * 32, executor_epoch="epoch"
    )
    with observe_worker_locks(paths, request, SimpleNamespace(pid=1, start_time_ticks=1)):
        with acquire(lock) as acquired:
            assert acquired
    assert not (paths["project_io_epoch"].parent / "lock-waits").exists()


def test_worker_status_explains_live_registration_lock_wait(tmp_path):
    from qqtools.plugins.qexp.agent.project_io.lock_wait_diagnostics import current_lock_waits
    from qqtools.plugins.qexp.agent.recovery_capture import inspect_recovery_capture

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "project", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_registration_renew(binding, revision, renewal_horizon_seconds=0)
    lock = cfg.shared_root / "locks/registrations.lock"
    with exclusive(lock):
        executor.start(request.request_id)
        deadline = time.monotonic() + 10
        while not (waits := current_lock_waits(runtime.paths)):
            assert time.monotonic() < deadline
            time.sleep(0.02)
        assert waits[0]["operation"] == "registration_renew" and waits[0]["path"] == str(lock)
        status = get_machine_agent_status(runtime)
        assert status["project_io_isolation"]["lock_waits"][0]["holder"] == "unknown"
        project = next(row for row in status["projects"] if row["project_id"] == binding.project_id)
        assert project["reason"] == "project_io_lock_wait"
        assert project["recovery_capture"] == inspect_recovery_capture(runtime, binding)
        assert project["group_authority"]["state"] == "unavailable"
        assert project["recovery_enrollment"]["blockers"] == ["project_io_lock_wait"]
    _wait_for_result(executor, request.request_id)
    assert current_lock_waits(runtime.paths) == []


def test_slow_shared_scan_claims_free_pair_without_disturbing_running_attempt(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.commands.group import create_group
    from qqtools.plugins.qexp.queue_providers.ranked_v1 import provider as ranked_provider_mod
    from qqtools.plugins.qexp.runtime.ready_v3 import rebuild_ready_v3
    from qqtools.plugins.qexp.runtime.resources.reservations import active_reservations
    from qqtools.plugins.qexp.runtime.work_budget import SliceBudget

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "slow-project", runtime)
    running = _authority_renewal_parameters(
        cfg, gpu_ids=(0, 1), reservation_root=runtime.root, project_id=binding.project_id
    )
    running_file = attempt_path(cfg.shared_root, running["task_id"], running["attempt_number"])
    original_attempt = read_json(running_file)
    assert original_attempt["attempt"]["phase"] == "running"
    parents = [submit(cfg, ["true"]) for _ in range(2)]
    for task in parents:
        task.state.update(projection="succeeded", reason="completed")
        task.meta["revision"] += 1
        save_task(cfg, task)
    create_group(cfg, "training")
    queued = []
    for i in range(3):
        task = submit(
            cfg,
            ["true"],
            task_id=f"j{i:011d}",
            group="training",
            requested_gpus=2,
            placement={"mode": "group", "machines": []},
            depends_on_task_ids=[t.task_id for t in parents],
            working_dir=tmp_path,
        )
        queued.append(task.task_id)
    rebuild_ready_v3(cfg)
    worker = project_io_scheduler_ops
    executor = ProjectIOExecutor(runtime)
    from tests.integration.qexp.test_project_io_controller import (
        _advance_until_validated,
        _observe_working_set_activation,
    )

    executor.begin_epoch()
    controller = ProjectIOController(runtime, executor)
    _, bindings = runtime.load_registry()
    _advance_until_validated(controller, bindings, revision, binding.project_id)
    _observe_working_set_activation(runtime, controller, bindings, revision)
    request = executor.prepare_scheduler_observe(binding, revision, lane="gpu", admission_role="primary")
    now = 0
    slices = []

    def budget():
        result = SliceBudget(clock_ns=lambda: now)
        slices.append(result)
        return result

    real_operation_exists = ranked_provider_mod.operation_exists
    real_observe_raw = ranked_provider_mod.observe_ranked_candidate_raw

    def delayed_operation_exists(*args, **kwargs):
        nonlocal now
        now += 60_000_000
        return real_operation_exists(*args, **kwargs)

    monkeypatch.setattr(worker, "SliceBudget", budget)
    monkeypatch.setattr(
        ranked_provider_mod,
        "observe_ranked_candidate_raw",
        lambda *args, **kwargs: real_observe_raw(*args, **{**kwargs, "operation_exists_fn": delayed_operation_exists}),
    )
    current_request = request
    observation = None
    for _ in range(len(parents) + 1):
        observation = worker._scheduler_observe(current_request, runtime.root)
        assert slices[-1].operations_used <= 256 and slices[-1].records_used <= 64
        if observation["candidate"]:
            break
        assert observation["reason"] == "slice_exhausted"
        assert observation["continuation"] is not None
        assert slices[-1].elapsed_ms >= 50
        current_request = replace(
            request, parameters={**request.parameters, "ranked_continuation": observation["continuation"]}
        )

    assert len(slices) == 2
    assert observation is not None
    task_id = observation["candidate"]["task_id"]
    assert task_id in queued
    # Deliver the measured worker's exact envelope to normal controller consumption.
    published = ProjectIOResult(request, "completed", None, utc_now(), observation)
    atomic_replace(executor._record_path("results", request.request_id), published.to_dict())
    observations = controller.advance_scheduler_observations(bindings, revision, lane="gpu", admission_role="primary")
    assert observations[binding.project_id]["candidate"]["task_id"] == task_id
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        completed = controller.advance_scheduler_claims(
            bindings,
            revision,
            lane="gpu",
            admission_role="primary",
            observations=observations,
            available_gpu_ids=[0, 1, 2, 3],
            available_cpu_slots=0,
        )
        if binding.project_id in completed:
            break
        observations = {}
        time.sleep(0.02)
    assert completed[binding.project_id]["outcome"] == "claimed"
    occupied = {item["task_id"]: item["gpu_ids"] for item in active_reservations(runtime.root)}
    assert occupied == {running["task_id"]: [0, 1], task_id: [2, 3]}
    assert read_json(running_file) == original_attempt
    executor.shutdown()


def test_primary_scan_resumes_past_a_full_operation_budget(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.runtime.paths import task_path
    from qqtools.plugins.qexp.runtime.ready_v3 import rebuild_ready_v3
    from qqtools.plugins.qexp.runtime.work_budget import SliceBudget

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "prefix", runtime)
    blocked = submit(cfg, ["true"], task_id="b00000000001", working_dir=tmp_path)
    submit(cfg, ["true"], task_id="z00000000001", working_dir=tmp_path)
    proto = submit(cfg, ["true"], task_id="p99999999999", working_dir=tmp_path)
    proto_dict = proto.to_dict()
    dep_ids = []
    for number in range(130):
        dep_id = f"p{number:011d}"
        dep_doc = json.loads(json.dumps(proto_dict))
        dep_doc["task"]["task_id"] = dep_id
        dep_doc["task"]["state"]["projection"] = "succeeded"
        dep_doc["task"]["state"]["reason"] = "completed"
        atomic_replace(task_path(cfg.shared_root, dep_id), dep_doc)
        dep_ids.append(dep_id)
    failed_id = "z99999999999"
    failed_doc = json.loads(json.dumps(proto_dict))
    failed_doc["task"]["task_id"] = failed_id
    failed_doc["task"]["state"]["projection"] = "failed"
    failed_doc["task"]["state"]["reason"] = "nonzero_exit"
    atomic_replace(task_path(cfg.shared_root, failed_id), failed_doc)
    dep_ids.append(failed_id)
    proto.state.update(projection="succeeded", reason="completed")
    proto.meta["revision"] += 1
    save_task(cfg, proto)
    blocked_rec = load_task(cfg, blocked.task_id)
    blocked_rec.depends_on_task_ids = sorted(dep_ids)
    blocked_rec.meta["revision"] += 1
    atomic_replace(task_path(cfg.shared_root, blocked.task_id), blocked_rec.to_dict())
    rebuild_ready_v3(cfg)

    worker = project_io_scheduler_ops
    slices = []

    def fresh_budget():
        result = SliceBudget(clock_ns=lambda: 0)
        slices.append(result)
        return result

    monkeypatch.setattr(worker, "_probe_slice_budget", fresh_budget)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    state = {"scheduling_model": "ranked_queue_v1", "continuation": None}
    request = executor.prepare_scheduler_primary_probe(
        binding,
        revision,
        lane="gpu",
        phase="scan",
        round_id="a" * 32,
        capacity_digest="b" * 64,
        probe_state=state,
        visible_capacity=4,
        free_capacity=2,
        group_gpu_usage={},
    )
    for tick in range(2):
        request = replace(request, parameters={**request.parameters, "probe_state": state})
        result = worker._scheduler_primary_probe(request, runtime.root)
        assert "route_revisions" not in result
        assert slices[-1].operations_used <= 256 and slices[-1].records_used <= 64
        state = result["probe_state"]
        if tick == 0:
            assert result["demand"] == "unresolved"
            assert state["continuation"]["dependency_task_id"] == blocked.task_id
            assert slices[-1].operations_used == 256
        else:
            assert result["demand"] == "runnable_now"
            assert state is None
    executor.shutdown()


def test_primary_lookup_at_hard_limit_retains_the_unexamined_slot(tmp_path):
    from qqtools.plugins.qexp.runtime.ready_v3 import bounded_first_fit_scan
    from qqtools.plugins.qexp.runtime.work_budget import SliceBudget

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1")
    task = submit(cfg, ["true"], working_dir=tmp_path)
    budget = SliceBudget(clock_ns=lambda: 0, operations_used=255)
    selected_ids: list[str] = []

    def select_first(_bucket, entry):
        selected_ids.append(entry.task_id)
        return "select"

    first = bounded_first_fit_scan(
        cfg,
        machine_name="gpu-1",
        lane="gpu",
        max_width=1,
        evaluator=select_first,
        budget=budget,
    )
    assert first["status"] == "budget_reached"
    assert selected_ids == []
    assert budget.operations_used == 256
    assert first["continuation"] is not None and not first["continuation"].cursor_active
    resumed = bounded_first_fit_scan(
        cfg,
        machine_name="gpu-1",
        lane="gpu",
        max_width=1,
        evaluator=select_first,
        continuation=first["continuation"],
        budget=SliceBudget(clock_ns=lambda: 0),
    )
    assert resumed["status"] == "selected"
    assert selected_ids == [task.task_id]


@pytest.mark.parametrize("kind", ["scheduler_primary_probe", "scheduler_quiescence_probe"])
def test_slow_empty_probe_finishes_only_after_both_watermarks_verify(tmp_path, monkeypatch, kind):
    from types import SimpleNamespace

    from qqtools.plugins.qexp.runtime.ready_v3 import ready_v3_state_path
    from qqtools.plugins.qexp.runtime.ready_v3 import traversal as ready_v3_traversal
    from qqtools.plugins.qexp.runtime.work_budget import SliceBudget

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "empty", runtime)
    worker = project_io_scheduler_ops
    now = 0
    slices = []

    def budget():
        result = SliceBudget(clock_ns=lambda: now)
        slices.append(result)
        return result

    monkeypatch.setattr(worker, "_probe_slice_budget", budget)
    real_read_owners = ready_v3_traversal.read_ready_v3_owners

    def slow_read_owners(*args, **kwargs):
        nonlocal now
        now += 55_000_000
        return real_read_owners(*args, **kwargs)

    monkeypatch.setattr(ready_v3_traversal, "read_ready_v3_owners", slow_read_owners)
    state_file = ready_v3_state_path(cfg.shared_root)
    initial_rev = read_json(state_file)["ready_v3"]["index_revision"]
    changed = False
    state = {"scheduling_model": "ranked_queue_v1", "continuation": None}
    request = SimpleNamespace(
        operation_kind=kind,
        canonical_shared_root=str(cfg.shared_root),
        project_id=binding.project_id,
        registration_generation=binding.registration_generation,
        registry_revision=revision,
        executor_epoch="epoch",
        parameters={
            "probe_state": state,
            "machine_name": cfg.machine_name,
            "lane": "gpu",
            "phase": "scan",
            "visible_capacity": 4,
            "free_capacity": 2,
            "group_gpu_usage": {},
            "gpu_capacity": 4,
            "cpu_capacity": 1,
        },
    )
    finished = False
    for _ in range(8):
        if kind == "scheduler_primary_probe":
            result = worker._scheduler_primary_probe(request, runtime.root)
            finished = result["demand"] == "no_primary_demand"
            if finished:
                assert result["emptiness_witness"]["index_revision"] == initial_rev + 1
            else:
                assert "route_revisions" not in result
                assert "emptiness_witness" not in result
        else:
            result = worker._scheduler_quiescence_probe(request, runtime.root)
            finished = result["state"] == "quiescent"
        assert slices[-1].operations_used <= 256 and slices[-1].records_used <= 64
        if finished:
            break
        if not changed:
            raw_state = read_json(state_file)
            raw_state["ready_v3"]["index_revision"] = initial_rev + 1
            atomic_replace(state_file, raw_state)
            changed = True
        request.parameters["probe_state"] = result["probe_state"]
    assert finished and changed and len(slices) >= 3


def test_paused_dispatch_marker_does_not_hide_next_eligible_task(tmp_path):
    from qqtools.plugins.qexp.commands.group import create_group, group_control

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "paused-prefix", runtime)
    create_group(cfg, "paused")
    submit(cfg, ["true"], group="paused", task_id="a00000000000", working_dir=tmp_path)
    second = submit(cfg, ["true"], task_id="b00000000000", working_dir=tmp_path)
    group_control(cfg, "paused", "pause")
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    worker = project_io_scheduler_ops
    observe = executor.prepare_scheduler_observe(binding, revision, lane="gpu", admission_role="primary")
    observed = worker._scheduler_observe(observe, runtime.root)
    assert observed["outcome"] == "candidate"
    assert observed["candidate"]["task_id"] == second.task_id
    executor.shutdown()


@pytest.mark.parametrize("supports_yields", [False, True])
def test_worker_publishes_scan_telemetry_only_to_capable_executor(tmp_path, monkeypatch, supports_yields):
    from qqtools.plugins.qexp.agent.project_io.scheduling.stalls import SCAN_YIELD_REQUEST_ENV, ScanYield

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _cfg, binding, revision = _registered(tmp_path, "yield-wire", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_scheduler_observe(binding, revision, lane="gpu", admission_role="primary")
    process = ProjectIOProcess(
        request=request, pid=os.getpid(), start_time_ticks=1, started_at=utc_now(), state="running"
    )
    executor._write_record(
        executor._record_path("processes", request.request_id), process.to_dict(), "project_io_process"
    )
    worker = project_io_scheduler_ops
    sample = ScanYield("home", "traversal", 0, None, None, 0, 0, None, None, 0, 63, 3)
    evidence = worker._scheduler_observe(request, runtime.root)
    evidence.update(reason="slice_exhausted", _scan_yield=sample)
    if supports_yields:
        monkeypatch.setenv(SCAN_YIELD_REQUEST_ENV, request.request_id)
    else:
        monkeypatch.delenv(SCAN_YIELD_REQUEST_ENV, raising=False)
    assert project_io_worker_module._publish_result(
        runtime.root, executor.paths, request, process, "completed", None, evidence
    )
    wire = read_json(executor._record_path("results", request.request_id))["project_io_result"]
    assert ("scan_yield" in wire) == supports_yields
    assert set(wire["evidence"]) == {
        "scheduling_model",
        "outcome",
        "reason",
        "source_revisions",
        "candidate",
        "cursor",
        "continuation",
        "witness",
    }
    assert executor.load_result(request.request_id).scan_yield == (sample if supports_yields else None)


@pytest.mark.parametrize("cut", ["epoch", "archive", "processes", "results", "requests"])
def test_stale_resolution_restarts_after_each_durable_step(tmp_path, monkeypatch, cut):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _, binding, revision = _registered(tmp_path, "project", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_validate_binding(binding, revision)
    key = request.request_id
    result = ProjectIOResult(
        request=request,
        status="retryable_error",
        reason_code="project_io_binding_validation_failed",
        completed_at=utc_now(),
        evidence={"exception_type": "SyntheticFailure"},
    )
    lanes = ("processes", "results", "requests")
    paths = {executor._record_path(lane, key): lane for lane in lanes}
    atomic_replace(executor._record_path("results", key), result.to_dict())
    events = []
    unlink = project_io_executor_module._durable_unlink

    def checkpoint(step):
        events.append(step)
        if step == cut:
            raise OSError(f"interrupted after {step}")

    def write(path, value):
        outcome = atomic_replace(path, value)
        if path == executor.paths["project_io_epoch"]:
            checkpoint("epoch")
        elif path.parent == executor.paths["project_io_resolved"]:
            checkpoint("archive")
        return outcome

    def remove(path):
        unlink(path)
        checkpoint(paths[path])

    with monkeypatch.context() as context:
        context.setattr(project_io_executor_module, "atomic_replace", write)
        context.setattr(project_io_executor_module, "_durable_unlink", remove)
        with pytest.raises(OSError, match=f"interrupted after {cut}"):
            executor.resolve_stale_request(key, request)
    order = ["epoch", "archive", *lanes]
    assert events == order[: order.index(cut) + 1]
    assert executor._find_resolution(key, request) == (None if cut == "epoch" else ("stale", result))
    restarted = ProjectIOExecutor(runtime)
    restarted.begin_epoch()
    assert restarted.resolve_stale_request(key, request)
    assert restarted._find_resolution(key, request) == ("stale", result)
    assert not any(path.exists() for path in paths)


def test_service_reset_requires_child_exit_and_invalidates_before_unlink(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.runtime.submission_control_continuation import submission_control_continuation

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _, binding, revision = _registered(tmp_path, "project", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_submission_control_service(
        binding, revision, continuation=submission_control_continuation()
    )
    key = request.request_id
    process = ProjectIOProcess(request, 2_000_000_000, 1, request.prepared_at, "running")
    atomic_replace(executor._record_path("processes", key), process.to_dict())
    executor.poll()
    unknown = executor.load_result(key)
    assert unknown.status == "outcome_unknown"
    assert not executor._record_path("processes", key).exists()

    def reset():
        return executor.reset_ambiguous_service_for_retry(key, request, expected_kind=request.operation_kind)

    child = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
    try:
        executor._children[key] = child
        assert not reset()
        assert not executor.resolve_stale_request(key, request)
        assert executor._children[key] is child
        assert executor.load_result(key) == unknown
    finally:
        child.stdin.close()
        try:
            child.wait(timeout=5)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)

    unlink = project_io_executor_module._durable_unlink
    controller = ProjectIOController(runtime, executor)

    def interrupt(path):
        assert not controller.turn_tracker.active
        assert path == executor._record_path("results", key)
        unlink(path)
        raise OSError("after result unlink")

    with controller.admission_turn():
        controller.turn_tracker.poll()
        assert controller.turn_tracker.active
        with monkeypatch.context() as context:
            context.setattr(project_io_executor_module, "_durable_unlink", interrupt)
            with pytest.raises(OSError, match="after result unlink"):
                reset()
        assert key not in executor._children
        assert executor.load_result(key) is None
        assert reset()
        assert controller.turn_tracker.poll()[1] == (request,)
    executor.begin_epoch()
    assert not reset()


def test_snapshot_driver_retries_stale_cleanup_within_admission_turn(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.agent.dispatch_loop import _advance_machine_snapshot_publications

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _, binding, revision = _registered(tmp_path, "project", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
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
    runtime.publish_machine_snapshot_intent(bindings=[], registry_revision=revision, reservations=[], **snapshot)
    key = request.request_id
    result = ProjectIOResult(request, "retryable_error", "project_io_machine_snapshot_publish_failed", utc_now(), {})
    atomic_replace(executor._record_path("results", key), result.to_dict())
    controller = ProjectIOController(runtime, executor)
    sync = project_io_executor_module._fsync_directory
    scandir = os.scandir
    history_scans = []

    def count_scans(directory):
        if directory == executor.paths["project_io_resolved"]:
            history_scans.append(directory)
        return scandir(directory)

    def interrupt(directory):
        if directory == executor.paths["project_io_results"]:
            raise OSError("result directory fsync failed")
        sync(directory)

    with controller.admission_turn():
        # The initial admission snapshot performs its own archive replay.
        assert controller.turn_tracker.poll()[1] == (request,)
        with monkeypatch.context() as context:
            context.setattr(project_io_executor_module, "_fsync_directory", interrupt)
            context.setattr(os, "scandir", count_scans)
            assert controller.advance_binding_validation([], revision) == {}
        assert not controller.turn_tracker.active
        assert len(history_scans) == 1
        assert executor.load_result(key) is None
        assert executor._load_request(key) == request
        assert executor._find_resolution(key, request) == ("stale", result)
        sequence = executor._load_epoch().completion_sequence
        _advance_machine_snapshot_publications(runtime, controller, (), registry_snapshot=(revision, ()))
        assert executor._find_resolution(key, request) == ("stale", result)
        assert executor._load_epoch().completion_sequence == sequence
        assert not executor._record_path("requests", key).exists()
        assert not controller.turn_tracker.unresolved_requests()


@pytest.mark.parametrize(
    "history", ["matching", "foreign", "consumed", "conflicting", "different_result", "missing_epoch"]
)
def test_stale_retry_respects_existing_resolution(tmp_path, history):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _, binding, revision = _registered(tmp_path, "project", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_validate_binding(binding, revision)
    key = request.request_id
    result = ProjectIOResult(request, "retryable_error", "project_io_binding_validation_failed", utc_now(), {})
    atomic_replace(executor._record_path("results", key), result.to_dict())
    archived_request = replace(request, registry_revision=revision + 1) if history == "foreign" else request
    archived_result = None if history == "different_result" else replace(result, request=archived_request)
    with exclusive(executor.paths["project_io_lock"]):
        executor._commit_resolution(
            key, "consumed" if history == "consumed" else "stale", archived_request, archived_result
        )
        if history == "conflicting":
            executor._commit_resolution(key, "stale", request, None)
    directory = executor.paths["project_io_resolved"]
    before = {path: path.read_bytes() for path in directory.iterdir()}
    sequence = executor._load_epoch().completion_sequence
    if history == "matching":
        assert executor.resolve_stale_request(key, request)
        assert not executor._record_path("requests", key).exists()
        assert executor.load_result(key) is None
    else:
        if history == "consumed":
            assert not executor.resolve_stale_request(key, request)
        elif history == "missing_epoch":
            epoch = executor._load_epoch()
            executor.paths["project_io_epoch"].unlink()
            with pytest.raises(ProjectIOProtocolError, match="epoch record is missing"):
                executor.resolve_stale_request(key, request)
            atomic_replace(executor.paths["project_io_epoch"], epoch.to_dict())
        else:
            with pytest.raises(ProjectIOProtocolError, match="conflict"):
                executor.resolve_stale_request(key, request)
        assert executor._load_request(key) == request
        assert executor.load_result(key) == result
    assert executor._load_epoch().completion_sequence == sequence
    assert {path: path.read_bytes() for path in directory.iterdir()} == before
    if history == "consumed":
        assert executor.consume(key, request) == result


def test_direct_stale_retry_after_interrupted_prior_epoch_reconciliation(tmp_path, monkeypatch):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _, binding, revision = _registered(tmp_path, "project", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_validate_binding(binding, revision)
    key = request.request_id
    result = ProjectIOResult(request, "retryable_error", "project_io_binding_validation_failed", utc_now(), {})
    atomic_replace(executor._record_path("results", key), result.to_dict())
    unlink = project_io_executor_module._durable_unlink

    def interrupt(path):
        if path == executor._record_path("requests", key):
            raise OSError("interrupted prior-epoch cleanup")
        unlink(path)

    with monkeypatch.context() as context:
        context.setattr(project_io_executor_module, "_durable_unlink", interrupt)
        assert executor.begin_epoch() != request.executor_epoch
    assert executor._load_request(key) == request
    assert executor.load_result(key) is None
    assert executor._find_resolution(key, request) == ("stale", result)
    sequence = executor._load_epoch().completion_sequence
    assert executor.resolve_stale_request(key, request)
    assert executor._find_resolution(key, request) == ("stale", result)
    assert executor._load_epoch().completion_sequence == sequence
    assert executor.consume(key, request) is None


@pytest.mark.parametrize("limit", ["count", "bytes", "all_pinned", "interrupted_eviction"])
def test_stale_retry_retains_unreconciled_receipt_under_pressure(tmp_path, monkeypatch, limit):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    bindings = []
    for name in ("a", "b", "c", "d"):
        _, binding, revision = _registered(tmp_path, name, runtime)
        bindings.append(binding)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    first, second, third, fourth = [executor.prepare_validate_binding(binding, revision) for binding in bindings]
    result = ProjectIOResult(first, "retryable_error", "project_io_binding_validation_failed", utc_now(), {})
    atomic_replace(executor._record_path("results", first.request_id), result.to_dict())
    unlink = project_io_executor_module._durable_unlink

    def interrupt(path):
        if path == executor._record_path("requests", first.request_id):
            raise OSError("interrupted cleanup")
        unlink(path)

    with monkeypatch.context() as context:
        context.setattr(project_io_executor_module, "_durable_unlink", interrupt)
        with pytest.raises(OSError, match="interrupted cleanup"):
            executor.resolve_stale_request(first.request_id, first)
    directory = executor.paths["project_io_resolved"]
    receipt = next(directory.iterdir())
    original = receipt.read_bytes()
    if limit == "all_pinned":
        monkeypatch.setattr(project_io_executor_module, "PROJECT_IO_MAX_RESOLVED_RECORDS", 1)
        with pytest.raises(ProjectIOProtocolError, match="unreconciled"):
            executor.resolve_stale_request(second.request_id, second)
        assert executor._load_request(second.request_id) == second
        assert list(directory.iterdir()) == [receipt]
    else:
        assert executor.resolve_stale_request(second.request_id, second)
        if limit == "bytes":
            monkeypatch.setattr(
                project_io_executor_module,
                "PROJECT_IO_MAX_RESOLVED_BYTES",
                sum(p.stat().st_size for p in directory.iterdir()),
            )
        else:
            if limit == "interrupted_eviction":
                assert executor.resolve_stale_request(fourth.request_id, fourth)
            monkeypatch.setattr(project_io_executor_module, "PROJECT_IO_MAX_RESOLVED_RECORDS", 2)
        assert executor.resolve_stale_request(third.request_id, third)
        assert len(list(directory.iterdir())) == 2
        assert executor._find_resolution(second.request_id, second) is None
        assert executor._find_resolution(third.request_id, third) == ("stale", None)
    assert receipt.read_bytes() == original
    assert executor.resolve_stale_request(first.request_id, first)
    assert executor._find_resolution(first.request_id, first) == ("stale", result)


def test_stale_retry_syncs_interrupted_process_retirement(tmp_path, monkeypatch):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _, binding, revision = _registered(tmp_path, "project", runtime)
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    request = executor.prepare_validate_binding(binding, revision)
    key = request.request_id
    controller = ProjectIOController(runtime, executor)
    sync = project_io_executor_module._fsync_directory
    synced = []

    def interrupt_once(directory):
        synced.append(directory)
        if len(synced) == 1:
            raise OSError("process directory fsync failed")
        sync(directory)

    with controller.admission_turn():
        assert controller.turn_tracker.poll()[1] == (request,)
        process = ProjectIOProcess(request, 2_000_000_000, 1, request.prepared_at, "running")
        atomic_replace(executor._record_path("processes", key), process.to_dict())
        with monkeypatch.context() as context:
            context.setattr(project_io_executor_module, "_fsync_directory", interrupt_once)
            with pytest.raises(OSError, match="process directory fsync failed"):
                executor.resolve_stale_request(key, request)
            assert not controller.turn_tracker.active
            assert executor._find_resolution(key, request) is None
            assert executor.resolve_stale_request(key, request)
        assert synced == [executor.paths["project_io_processes"]] * 2 + [
            executor.paths["project_io_results"],
            executor.paths["project_io_requests"],
        ]
        assert executor._find_resolution(key, request) == ("stale", None)


@pytest.mark.parametrize("lane,role", [("gpu", "primary"), ("gpu", "borrow"), ("cpu", "primary"), ("cpu", "borrow")])
def test_expired_setup_still_observes_first_fitting_task(tmp_path, monkeypatch, lane, role):
    from qqtools.plugins.qexp.commands.group import change_worker, create_group
    from qqtools.plugins.qexp.queue_providers.ranked_v1 import provider
    from qqtools.plugins.qexp.runtime.work_budget import SliceBudget

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "slow", runtime)
    params = {}
    if role == "borrow":
        create_group(cfg, "borrow-group")
        change_worker(cfg, "borrow-group", "gpu-1", "set", role="borrow")
        params.update(group="borrow-group", placement={"mode": "group", "machines": []})
    if lane == "cpu":
        params.update(requested_gpus=0, requested_cpus=1)
    task = submit(cfg, ["true"], working_dir=tmp_path, **params)
    worker = project_io_scheduler_ops
    now = 0
    budgets = []

    def fresh():
        budget = SliceBudget(clock_ns=lambda: now)
        budgets.append(budget)
        return budget

    def delay(fn):
        def read(*args, **kwargs):
            nonlocal now
            now += 75_000_000
            return fn(*args, **kwargs)

        return read

    monkeypatch.setattr(worker, "SliceBudget", fresh)
    monkeypatch.setattr(worker, "load_root_config", delay(worker.load_root_config))
    monkeypatch.setattr(provider, "read_gather_slot", delay(provider.read_gather_slot))
    executor = ProjectIOExecutor(runtime)
    try:
        executor.begin_epoch()
        request = executor.prepare_scheduler_observe(binding, revision, lane=lane, admission_role=role)
        result = worker._scheduler_observe(request, runtime.root)
        assert result["candidate"]["task_id"] == task.task_id
        assert len(budgets) == 1 and budgets[0].elapsed_ms >= 75
        assert budgets[0].records_used == 1 and 0 < budgets[0].operations_used <= 256
    finally:
        executor.shutdown()


def test_worker_ranked_yields_reach_stall_monitor_and_clear(tmp_path, monkeypatch):
    import os

    child = tmp_path / "slow-reader"
    child.mkdir()
    (child / "sitecustomize.py").write_text("""
import sys
import time
if 'qqtools.plugins.qexp.agent.project_io_worker' in sys.orig_argv:
    from qqtools.plugins.qexp.agent.project_io.handlers import scheduler_ops as ops
    original=ops.load_root_config
    def slow(*args,**kwargs):
        time.sleep(0.075)
        return original(*args,**kwargs)
    ops.load_root_config=slow
""")
    monkeypatch.setenv("PYTHONPATH", str(child) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, binding, revision = _registered(tmp_path, "slow", runtime)
    from qqtools.plugins.qexp.runtime.ready_v3 import rebuild_ready_v3

    parents = [submit(cfg, ["true"], working_dir=tmp_path) for _ in range(2)]
    task = submit(cfg, ["true"], working_dir=tmp_path, depends_on_task_ids=[p.task_id for p in parents])
    for parent in parents:
        parent.state.update(projection="succeeded", reason="completed")
        parent.meta["revision"] += 1
        save_task(cfg, parent)
    rebuild_ready_v3(cfg)
    executor = ProjectIOExecutor(runtime)
    try:
        executor.begin_epoch()

        def run(cont=None):
            req = executor.prepare_scheduler_observe(
                binding, revision, lane="gpu", admission_role="primary", ranked_continuation=cont
            )
            executor.start(req.request_id)
            result = _wait_for_result(executor, req.request_id, timeout=20)
            _wait_for_consumed(executor, req, timeout=20)
            return result

        for i in range(3):
            result = run()
            assert result.evidence["reason"] == "slice_exhausted"
            assert result.scan_yield and result.scan_yield.dependency_offset == 1
            assert result.scan_yield.elapsed_ms >= 75 and 0 < result.scan_yield.operations <= 256
            assert bool(executor.scan_stalls.active()) == (i == 2)
        assert len(executor.scan_stalls.take_warnings()) == 1
        resumed = run(result.evidence["continuation"])
        assert resumed.evidence["candidate"]["task_id"] == task.task_id
        assert not executor.scan_stalls.active()
    finally:
        executor.shutdown()


def _write_raw_prior_epoch_record(
    executor: ProjectIOExecutor,
    lane: str,
    record_type: str,
    request_id: str,
    payload: dict[str, object],
) -> Path:
    path = executor._record_path(lane, request_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(path, {record_type: payload})
    return path


def _v1411_request_payload(
    *,
    runtime_id: str,
    executor_epoch: str,
    request_id: str,
    operation_kind: str,
    project_id: str,
    canonical_shared_root: str,
    registration_generation: str,
    registry_revision: int,
    parameters: dict[str, object],
    source_revisions: dict[str, object] | None = None,
) -> dict[str, object]:
    """Build a genuinely flattened v1.4.11 project_io_request payload."""
    return {
        "protocol_version": project_io_executor_module.PROJECT_IO_PROTOCOL_VERSION,
        "runtime_id": runtime_id,
        "executor_epoch": executor_epoch,
        "request_id": request_id,
        "operation_kind": operation_kind,
        "project_id": project_id,
        "canonical_shared_root": canonical_shared_root,
        "registration_generation": registration_generation,
        "registry_revision": registry_revision,
        "source_revisions": {} if source_revisions is None else source_revisions,
        "provisional_offer_id": None,
        "prepared_at": utc_now(),
        "parameters": parameters,
    }


def _v1411_result_payload(req_payload: dict[str, object], evidence: dict[str, object]) -> dict[str, object]:
    """Build a genuinely flattened v1.4.11 project_io_result payload (no nested 'request')."""
    return {
        **req_payload,
        "status": "completed",
        "reason_code": None,
        "completed_at": utc_now(),
        "evidence": evidence,
    }


def _v1411_legacy_case(case: str, binding: object) -> tuple[str, str, dict[str, object], dict[str, object]]:
    """Return (operation_kind, project_id, parameters, result_evidence) for each v1.4.11 case."""
    if case == "scheduler_primary_probe_legacy_null_keys":
        return (
            "scheduler_primary_probe",
            binding.project_id,
            {
                "machine_name": binding.machine_name,
                "lane": "gpu",
                "round_id": "a" * 32,
                "phase": "scan",
                "capacity_digest": "b" * 64,
                "visible_capacity": 4,
                "free_capacity": 4,
                "group_gpu_usage": {},
                "probe_state": None,
            },
            {
                "scheduling_model": "ranked_queue_v1",
                "demand": "no_primary_demand",
                "probe_state": {"scheduling_model": "ranked_queue_v1", "continuation": None},
                "route_revisions": None,
                "emptiness_witness": {
                    "scheduling_model": "ranked_queue_v1",
                    "index_revision": 1,
                    "rebuild_generation": 1,
                    "owners_revision": 1,
                    "owners_digest": "a" * 64,
                    "groups_digest": "b" * 64,
                    "activation_epoch": None,
                    "activation_sequence": None,
                    "min_aggregation_needed": None,
                    "min_exceeded_visible_needed": None,
                    "limit_blocked_group_usage": {},
                    "earliest_offer_deadline_utc": None,
                },
            },
        )
    if case == "authority_orphan_recovery":
        process_identity = {
            "wrapper_pid": 999999,
            "wrapper_start_time_ticks": 12345,
            "process_group_id": 999999,
            "process_group_start_time_ticks": 12345,
        }
        binding_signature = ["sig-legacy-1"]
        attempt_digest = "c" * 64
        committed_digest = "d" * 64
        return (
            "authority_orphan_recovery",
            binding.project_id,
            {
                "machine_name": binding.machine_name,
                "task_id": "t-legacy",
                "attempt_id": "t-legacy-attempt-1",
                "attempt_number": 1,
                "fencing_token": 1,
                "reservation_id": "res-legacy-0001",
                "process_identity": process_identity,
                "binding_signature": binding_signature,
                "replay_only": False,
            },
            {
                "outcome": "recovered",
                "reason": None,
                "machine_name": binding.machine_name,
                "task_id": "t-legacy",
                "attempt_id": "t-legacy-attempt-1",
                "attempt_number": 1,
                "fencing_token": 1,
                "reservation_id": "res-legacy-0001",
                "process_identity": process_identity,
                "binding_signature": binding_signature,
                "source_revisions": {"task": 2, "attempt_digest": attempt_digest},
                "committed_revisions": {"task": 3, "attempt_digest": committed_digest},
                "recovered_fencing_token": 2,
                "lease_expires_at": "2026-12-20T00:00:00Z",
                "authority_granted": False,
                "local_effects": [],
            },
        )
    if case == "idle_job_probe":
        return (
            "idle_job_probe",
            binding.project_id,
            {
                "machine_name": binding.machine_name,
                "gpu_capacity": 4,
                "cpu_capacity": 2,
                "probe_state": {"scheduling_model": "ranked_queue_v1", "continuation": None},
            },
            {
                "state": "quiescent",
                "scheduling_model": "ranked_queue_v1",
                "probe_state": {"scheduling_model": "ranked_queue_v1", "continuation": None},
            },
        )
    if case == "idle_decision_guard":
        return (
            "idle_decision_guard",
            "@idle-decision",
            {},
            {"closed": True},
        )
    return (
        "scheduler_due_offer",
        binding.project_id,
        {"machine_name": binding.machine_name},
        {"outcome": "noop", "reason": "no_due_deadline", "task_id": None},
    )


@pytest.mark.parametrize(
    "case",
    [
        "scheduler_primary_probe_legacy_null_keys",
        "authority_orphan_recovery",
        "idle_job_probe",
        "idle_decision_guard",
        "scheduler_due_offer",
    ],
)
@pytest.mark.parametrize("shape", ["request_only", "request_and_result", "result_only_interrupted_unlink"])
def test_begin_epoch_retires_dead_prior_epoch_legacy_records(tmp_path, case, shape):
    """Verify dead prior-epoch flattened v1.4.11 leftover records are retired without trapping startup."""
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _, binding, revision = _registered(tmp_path, f"legacy-{case}-{shape}", runtime)
    executor = ProjectIOExecutor(runtime)
    prior_epoch = executor.begin_epoch()
    executor.shutdown()

    request_id = uuid.uuid4().hex
    operation_kind, project_id, params, result_evidence = _v1411_legacy_case(case, binding)
    req_payload = _v1411_request_payload(
        runtime_id=executor.runtime_id,
        executor_epoch=prior_epoch,
        request_id=request_id,
        operation_kind=operation_kind,
        project_id=project_id,
        canonical_shared_root=str(binding.shared_root),
        registration_generation=(
            executor.runtime_id if operation_kind == "idle_decision_guard" else binding.registration_generation
        ),
        registry_revision=revision,
        parameters=params,
        source_revisions=(
            {"task": 2, "attempt_digest": "c" * 64} if operation_kind == "authority_orphan_recovery" else {}
        ),
    )
    if shape in {"request_only", "request_and_result"}:
        _write_raw_prior_epoch_record(executor, "requests", "project_io_request", request_id, req_payload)
    if shape in {"request_and_result", "result_only_interrupted_unlink"}:
        _write_raw_prior_epoch_record(
            executor,
            "results",
            "project_io_result",
            request_id,
            _v1411_result_payload(req_payload, result_evidence),
        )

    restarted = ProjectIOExecutor(runtime)
    try:
        new_epoch = restarted.begin_epoch()
        assert new_epoch != prior_epoch
        status = restarted.status_view()
        assert status["envelope"] == "healthy"
        assert not restarted._record_path("requests", request_id).exists()
        assert not restarted._record_path("results", request_id).exists()
    finally:
        restarted.shutdown()


def test_begin_epoch_retires_dead_prior_epoch_legacy_record_with_dead_process(tmp_path):
    """A flattened prior-epoch record with an absent worker process is cleanly retired."""
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _, binding, revision = _registered(tmp_path, "legacy-dead-proc", runtime)
    executor = ProjectIOExecutor(runtime)
    prior_epoch = executor.begin_epoch()
    executor.shutdown()

    request_id = uuid.uuid4().hex
    operation_kind, project_id, params, result_evidence = _v1411_legacy_case("authority_orphan_recovery", binding)
    req_payload = _v1411_request_payload(
        runtime_id=executor.runtime_id,
        executor_epoch=prior_epoch,
        request_id=request_id,
        operation_kind=operation_kind,
        project_id=project_id,
        canonical_shared_root=str(binding.shared_root),
        registration_generation=(
            executor.runtime_id if operation_kind == "idle_decision_guard" else binding.registration_generation
        ),
        registry_revision=revision,
        parameters=params,
        source_revisions=(
            {"task": 2, "attempt_digest": "c" * 64} if operation_kind == "authority_orphan_recovery" else {}
        ),
    )
    _write_raw_prior_epoch_record(executor, "requests", "project_io_request", request_id, req_payload)
    _write_raw_prior_epoch_record(
        executor,
        "results",
        "project_io_result",
        request_id,
        _v1411_result_payload(req_payload, result_evidence),
    )
    _write_raw_prior_epoch_record(
        executor,
        "processes",
        "project_io_process",
        request_id,
        {
            **req_payload,
            "pid": 2_000_000_000,
            "start_time_ticks": 1,
            "started_at": utc_now(),
            "state": "running",
        },
    )

    restarted = ProjectIOExecutor(runtime)
    try:
        restarted.begin_epoch()
        assert restarted.status_view()["envelope"] == "healthy"
        assert not restarted._record_path("requests", request_id).exists()
        assert not restarted._record_path("results", request_id).exists()
        assert not restarted._record_path("processes", request_id).exists()
    finally:
        restarted.shutdown()


def test_begin_epoch_fails_closed_on_prior_epoch_unverified_process_or_conflicting_identities(tmp_path, monkeypatch):
    """Unverified process identity or conflicting epoch across lanes must fail closed to unknown."""
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _, binding, revision = _registered(tmp_path, "legacy-conflict", runtime)
    executor = ProjectIOExecutor(runtime)
    prior_epoch = executor.begin_epoch()
    executor.shutdown()

    # Case 1: Conflicting executor_epoch between flattened request and result envelopes.
    req_id_conflict = uuid.uuid4().hex
    operation_kind, project_id, params, result_evidence = _v1411_legacy_case("idle_job_probe", binding)
    req_payload = _v1411_request_payload(
        runtime_id=executor.runtime_id,
        executor_epoch=prior_epoch,
        request_id=req_id_conflict,
        operation_kind=operation_kind,
        project_id=project_id,
        canonical_shared_root=str(binding.shared_root),
        registration_generation=binding.registration_generation,
        registry_revision=revision,
        parameters=params,
        source_revisions=(
            {"task": 2, "attempt_digest": "c" * 64} if operation_kind == "authority_orphan_recovery" else {}
        ),
    )
    _write_raw_prior_epoch_record(executor, "requests", "project_io_request", req_id_conflict, req_payload)
    _write_raw_prior_epoch_record(
        executor,
        "results",
        "project_io_result",
        req_id_conflict,
        _v1411_result_payload({**req_payload, "executor_epoch": uuid.uuid4().hex}, result_evidence),
    )
    restarted = ProjectIOExecutor(runtime)
    try:
        restarted.begin_epoch()
        assert restarted.status_view()["envelope"] == "unknown"
        assert restarted._record_path("requests", req_id_conflict).exists()
        assert restarted._record_path("results", req_id_conflict).exists()
    finally:
        restarted.shutdown()

    # Clean up conflicting records and test unverified process identity.
    executor._record_path("requests", req_id_conflict).unlink()
    executor._record_path("results", req_id_conflict).unlink()
    req_id_unverified = uuid.uuid4().hex
    req_payload_u = _v1411_request_payload(
        runtime_id=executor.runtime_id,
        executor_epoch=prior_epoch,
        request_id=req_id_unverified,
        operation_kind=operation_kind,
        project_id=project_id,
        canonical_shared_root=str(binding.shared_root),
        registration_generation=binding.registration_generation,
        registry_revision=revision,
        parameters=params,
        source_revisions=(
            {"task": 2, "attempt_digest": "c" * 64} if operation_kind == "authority_orphan_recovery" else {}
        ),
    )
    _write_raw_prior_epoch_record(executor, "requests", "project_io_request", req_id_unverified, req_payload_u)
    _write_raw_prior_epoch_record(
        executor,
        "processes",
        "project_io_process",
        req_id_unverified,
        {
            **req_payload_u,
            "pid": 12345,
            "start_time_ticks": 67890,
            "started_at": utc_now(),
            "state": "running",
        },
    )
    monkeypatch.setattr(
        project_io_executor_module,
        "inspect_process_identity",
        lambda _pid, _ticks: project_io_executor_module._PROCESS_UNVERIFIED,
    )
    restarted_u = ProjectIOExecutor(runtime)
    try:
        restarted_u.begin_epoch()
        assert restarted_u.status_view()["envelope"] == "unknown"
        assert restarted_u._record_path("requests", req_id_unverified).exists()
        assert restarted_u._record_path("processes", req_id_unverified).exists()
    finally:
        restarted_u.shutdown()


def test_begin_epoch_fails_closed_when_prior_epoch_legacy_record_has_live_process(tmp_path):
    """A malformed prior-epoch record with a live worker process attached must fail closed to unknown."""
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _, binding, revision = _registered(tmp_path, "legacy-live", runtime)
    executor = ProjectIOExecutor(runtime)
    prior_epoch = executor.begin_epoch()
    executor.shutdown()

    request_id = uuid.uuid4().hex
    operation_kind, project_id, params, _ = _v1411_legacy_case("authority_orphan_recovery", binding)
    req_payload = _v1411_request_payload(
        runtime_id=executor.runtime_id,
        executor_epoch=prior_epoch,
        request_id=request_id,
        operation_kind=operation_kind,
        project_id=project_id,
        canonical_shared_root=str(binding.shared_root),
        registration_generation=(
            executor.runtime_id if operation_kind == "idle_decision_guard" else binding.registration_generation
        ),
        registry_revision=revision,
        parameters=params,
        source_revisions=(
            {"task": 2, "attempt_digest": "c" * 64} if operation_kind == "authority_orphan_recovery" else {}
        ),
    )
    _write_raw_prior_epoch_record(executor, "requests", "project_io_request", request_id, req_payload)
    _write_raw_prior_epoch_record(
        executor,
        "processes",
        "project_io_process",
        request_id,
        {
            **req_payload,
            "pid": os.getpid(),
            "start_time_ticks": project_io_worker_module._process_start_time_ticks(os.getpid()),
            "started_at": utc_now(),
            "state": "running",
        },
    )

    restarted = ProjectIOExecutor(runtime)
    try:
        restarted.begin_epoch()
        assert restarted.status_view()["envelope"] == "unknown"
        assert restarted._record_path("requests", request_id).exists()
        assert restarted._record_path("processes", request_id).exists()
    finally:
        restarted.shutdown()


def test_reconcile_fails_closed_on_malformed_current_epoch_record(tmp_path):
    """A malformed current-epoch record must never be retired and must fail closed to unknown."""
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    _, binding, revision = _registered(tmp_path, "current-malformed", runtime)
    executor = ProjectIOExecutor(runtime)
    current_epoch = executor.begin_epoch()
    try:
        request_id = uuid.uuid4().hex
        operation_kind, project_id, params, result_evidence = _v1411_legacy_case(
            "scheduler_primary_probe_legacy_null_keys", binding
        )
        req_payload = _v1411_request_payload(
            runtime_id=executor.runtime_id,
            executor_epoch=current_epoch,
            request_id=request_id,
            operation_kind=operation_kind,
            project_id=project_id,
            canonical_shared_root=str(binding.shared_root),
            registration_generation=binding.registration_generation,
            registry_revision=revision,
            parameters=params,
        )
        _write_raw_prior_epoch_record(executor, "requests", "project_io_request", request_id, req_payload)
        _write_raw_prior_epoch_record(
            executor,
            "results",
            "project_io_result",
            request_id,
            _v1411_result_payload(req_payload, result_evidence),
        )
        assert executor.status_view()["envelope"] == "unknown"
        with exclusive(executor.paths["project_io_lock"]):
            with pytest.raises(ValueError):
                executor._reconcile_locked(epoch=executor._load_epoch())
        assert executor._record_path("requests", request_id).exists()
    finally:
        executor.shutdown()


def test_executor_clean_subprocess_import_isolation() -> None:
    """Importing project_io.executor in a fresh interpreter must not load operations or handlers."""
    code = (
        "import json, sys\n"
        "import qqtools.plugins.qexp.agent.project_io.executor\n"
        "loaded = sorted(\n"
        "    name for name in sys.modules\n"
        "    if name == 'qqtools.plugins.qexp.agent.project_io.executor'\n"
        "    or name == 'qqtools.plugins.qexp.agent.project_io.operations'\n"
        "    or name == 'qqtools.plugins.qexp.agent.project_io.handlers'\n"
        "    or name.startswith('qqtools.plugins.qexp.agent.project_io.handlers.')\n"
        ")\n"
        "print(json.dumps(loaded))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    loaded = json.loads(proc.stdout)
    assert loaded == ["qqtools.plugins.qexp.agent.project_io.executor"]
