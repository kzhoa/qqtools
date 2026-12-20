"""Regression tests for read-only ProjectIO snapshot and reservation scan TOCTOU races."""

from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.drain_inspection import inspect_local_drain
from qqtools.plugins.qexp.agent.lifecycle import inspect_local_project_io_drain
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
from qqtools.plugins.qexp.agent.project_io.protocol.records import (
    PROJECT_IO_PROTOCOL_VERSION,
    ProjectIOProcess,
    ProjectIORequest,
    ProjectIOResult,
)
from qqtools.plugins.qexp.agent.project_io.transport import ProjectIOProtocolError
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.runtime.locks import exclusive
from qqtools.plugins.qexp.runtime.records import utc_now


def _setup_two_bindings(tmp_path: Path):
    runtime = MachineRuntime((tmp_path / "machine").resolve())
    initialize_machine(runtime, "g1")
    cfg_a = init_shared_root((tmp_path / "proj-a" / ".qexp").resolve(), "g1", runtime_root=runtime.root)
    cfg_b = init_shared_root((tmp_path / "proj-b" / ".qexp").resolve(), "g1", runtime_root=runtime.root)
    binding_a = runtime.add_binding(cfg_a.shared_root, "g1")
    binding_b = runtime.add_binding(cfg_b.shared_root, "g1")
    return runtime, binding_a, binding_b


def test_read_only_snapshot_waits_for_concurrent_project_io_writer_without_toctou(tmp_path: Path) -> None:
    runtime, binding_a, binding_b = _setup_two_bindings(tmp_path)
    executor = ProjectIOExecutor(runtime)
    epoch = executor.begin_epoch()
    stop_event = threading.Event()
    writer_error: list[BaseException] = []

    def churn_sibling_records() -> None:
        try:
            while not stop_event.is_set():
                request_id = uuid.uuid4().hex
                req = ProjectIORequest(
                    protocol_version=PROJECT_IO_PROTOCOL_VERSION,
                    runtime_id=executor.runtime_id,
                    executor_epoch=epoch,
                    request_id=request_id,
                    operation_kind="validate_binding",
                    project_id=binding_a.project_id,
                    canonical_shared_root=str(binding_a.shared_root),
                    registration_generation=binding_a.registration_generation,
                    registry_revision=0,
                    source_revisions={},
                    provisional_offer_id=None,
                    prepared_at=utc_now(),
                    parameters={"machine_name": "g1"},
                )
                proc = ProjectIOProcess(req, 999999, 1, req.prepared_at, "running")
                res = ProjectIOResult(req, "fenced", "project_io_executor_epoch_fenced", utc_now(), {})
                with exclusive(executor.paths["project_io_lock"]):
                    executor._write_record(executor._record_path("requests", request_id), req.to_dict(), "req")
                    executor._write_record(executor._record_path("processes", request_id), proc.to_dict(), "proc")
                with exclusive(executor.paths["project_io_lock"]):
                    executor._write_record(executor._record_path("results", request_id), res.to_dict(), "res")
                    executor._record_path("processes", request_id).unlink(missing_ok=True)
                with exclusive(executor.paths["project_io_lock"]):
                    executor._record_path("results", request_id).unlink(missing_ok=True)
                    executor._record_path("requests", request_id).unlink(missing_ok=True)
                time.sleep(0.001)
        except BaseException as exc:
            writer_error.append(exc)

    thread = threading.Thread(target=churn_sibling_records, daemon=True)
    thread.start()
    try:
        for _ in range(150):
            blockers = inspect_local_project_io_drain(runtime, binding_b)
            assert blockers == []
            status = executor.status_view()
            assert status["envelope"] != "unknown"
    finally:
        stop_event.set()
        thread.join(timeout=5.0)
        executor.shutdown()
    assert not writer_error


def test_read_only_snapshot_fails_closed_when_lock_busy_and_never_creates_lock_file(tmp_path: Path) -> None:
    runtime = MachineRuntime((tmp_path / "fresh-machine").resolve())
    initialize_machine(runtime, "g1")
    executor = ProjectIOExecutor(runtime, runtime_id=runtime.observe_instance_id())
    assert not executor.paths["project_io_lock"].exists()
    epoch, requests, processes, results = executor.read_only_snapshot(missing_epoch_ok=True)
    assert epoch is None
    assert (requests, processes, results) == ({}, {}, {})
    assert not executor.paths["project_io_lock"].exists()

    live_executor = ProjectIOExecutor(runtime)
    live_executor.begin_epoch()
    try:
        with exclusive(live_executor.paths["project_io_lock"]):
            with pytest.raises(ProjectIOProtocolError, match="remained busy"):
                live_executor.read_only_snapshot(missing_epoch_ok=True, lock_timeout=0.02)
            # status_view() remains lock-free so paused live writers do not turn it unknown.
            assert live_executor.status_view()["envelope"] == "healthy"
    finally:
        live_executor.shutdown()


def test_reservation_scans_tolerate_concurrent_unlink_but_fail_closed_on_broken_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime, binding_a, binding_b = _setup_two_bindings(tmp_path)
    vanishing = runtime.paths["active"] / "sibling-vanishing.json"
    vanishing.write_text('{"reservation": {"reservation_id": "sibling-vanishing", "project_id": "other"}}')

    from qqtools.plugins.qexp.agent import context as context_mod
    from qqtools.plugins.qexp.agent import drain_inspection as drain_mod

    real_read_json = drain_mod.read_json

    def unlink_then_read(path: Path):
        if path == vanishing:
            path.unlink(missing_ok=True)
            raise FileNotFoundError(path)
        return real_read_json(path)

    from dataclasses import replace

    monkeypatch.setattr(drain_mod, "read_json", unlink_then_read)
    disabled_b = replace(binding_b, enabled=False)
    inspection = inspect_local_drain(runtime, disabled_b.project_id, disabled_b.shared_root, disabled_b)
    assert inspection["state"] == "drained"
    assert inspection["errors"] == []

    vanishing.write_text('{"reservation": {"reservation_id": "sibling-vanishing", "project_id": "other"}}')
    monkeypatch.setattr(context_mod, "read_json", unlink_then_read)
    assert runtime.binding_blockers(disabled_b, read_only=True) == []

    # Broken symlink must still fail closed (never silently ignored as unlinked).
    broken = runtime.paths["active"] / "broken-link.json"
    broken.symlink_to(tmp_path / "does-not-exist.json")
    monkeypatch.undo()
    broken_inspection = inspect_local_drain(runtime, disabled_b.project_id, disabled_b.shared_root, disabled_b)
    assert broken_inspection["state"] == "unavailable"
    assert broken_inspection["errors"]
    with pytest.raises(OSError):
        runtime.binding_blockers(disabled_b, read_only=True)
