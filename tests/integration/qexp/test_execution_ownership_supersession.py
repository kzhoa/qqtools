"""Integration tests for Delivery 1 execution ownership consolidation and cancel supersession."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_io.controller import ProjectIOController
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
from qqtools.plugins.qexp.agent.project_io.supervision.coordinator import AttemptSupervisionCoordinator
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.cli.entrypoint import main as cli_main
from qqtools.plugins.qexp.cli.lifecycle_doctor_evidence import operation_evidence
from qqtools.plugins.qexp.commands.group import create_group
from qqtools.plugins.qexp.commands.task import cancel, retry, submit
from qqtools.plugins.qexp.commands.wait import wait_for_task
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.doctor import verify_integrity
from qqtools.plugins.qexp.infrastructure.process import process_start_time_ticks
from qqtools.plugins.qexp.layout import shared_attempt_log_path
from qqtools.plugins.qexp.observer import inspect_current_task
from qqtools.plugins.qexp.offline_records import inspect_attempt
from qqtools.plugins.qexp.runtime.authority_scan import scan_shared_machine_ownership
from qqtools.plugins.qexp.runtime.group_namespace import read_group
from qqtools.plugins.qexp.runtime.historical_retry import HistoricalRetryError
from qqtools.plugins.qexp.runtime.paths import attempt_path, local_paths
from qqtools.plugins.qexp.runtime.records import AttemptRecord, utc_now
from qqtools.plugins.qexp.runtime.resources.reservations import reservation_snapshot
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.supersession import inspect_supersession_event
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.runtime.termination import decision_path
from qqtools.plugins.qexp.runtime.worker_removal_discovery import (
    advance_removal_discovery_locked,
    initialize_removal_discovery,
)
from qqtools.plugins.qexp.task_list_observation import enrich_task_rows
from tests.helpers.qexp.scheduling import authorize_launch, claim_task

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _until(step, predicate, *, timeout: float = 15.0):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = step()
        if predicate(last):
            return last
        time.sleep(0.02)
    raise AssertionError(f"condition not met within {timeout}s; last={last!r}")


def _make_running_holder_bound_task(
    tmp_path: Path,
    *,
    machine_name: str = "gpu-1",
    group: str | None = None,
    phase: str = "running",
    cancel_requested: bool = False,
) -> tuple[RootConfig, Any, AttemptRecord, Path]:
    cfg = init_shared_root(tmp_path / ".qexp", machine_name, runtime_root=tmp_path / "rt")
    if group is not None:
        create_group(cfg, group, workers=[machine_name])
    task = submit(cfg, ["sleep", "60"], group=group)
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    path = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    stored = AttemptRecord.from_dict(read_json(path))
    log = cfg.shared_root / "logs" / task.task_id / f"{attempt.attempt_id}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.touch()
    stored.process["log_references"] = [str(log)]
    stored.phase = phase
    stored.process.update(
        {
            "wrapper_pid": 43210,
            "wrapper_start_time_ticks": 1001,
            "process_group_id": 43210,
            "process_group_start_time_ticks": 1001,
        }
    )
    if cancel_requested:
        stored.termination["requested_at"] = utc_now()
        stored.termination["requested_by_operation_id"] = "op-cancel-1"
    atomic_replace(path, stored.to_dict())
    running_task = load_task(cfg, task.task_id)
    running_task.claim_control["active_claim"]["launch_state"] = phase
    if cancel_requested:
        running_task.claim_control["active_claim"]["termination_decision_id"] = "dec-pending-1"
        running_task.control["cancellation_requested_at"] = utc_now()
        running_task.control["cancellation_operation_id"] = "op-cancel-1"
        running_task.control["terminate_running"] = True
    running_task.state = {"projection": "running", "reason": "running"}
    running_task.meta["revision"] += 1
    save_task(cfg, running_task)
    return cfg, running_task, stored, path


def test_cancel_supersede_attempt_closes_cancel_deadlock_and_all_readers(tmp_path: Path, monkeypatch) -> None:
    cfg, running_task, running_attempt, att_path = _make_running_holder_bound_task(
        tmp_path,
        cancel_requested=True,
    )
    original_epoch = running_task.claim_control["fencing_epoch"]
    original_cancel_at = running_task.control["cancellation_requested_at"]

    # retry --supersede-attempt still rejects cancel-pending Tasks and points to cancel --supersede-attempt.
    with pytest.raises(ValueError, match="qexp cancel .* --supersede-attempt"):
        retry(cfg, running_task.task_id, supersede_attempt=running_attempt.attempt_id)

    dispatched: list[Any] = []
    monkeypatch.setattr(
        "qqtools.plugins.qexp.lifecycle.dispatch_task_lifecycle_hooks_noexcept",
        lambda _cfg, event: dispatched.append(event),
    )

    cancelled = cancel(cfg, running_task.task_id, supersede_attempt=running_attempt.attempt_id)
    assert cancelled.state["projection"] == "cancelled"
    assert cancelled.state["reason"] == "attempt_superseded_by_cancel"
    assert cancelled.claim_control["active_claim"] is None
    assert cancelled.claim_control["fencing_epoch"] == original_epoch + 1
    assert cancelled.attempt_control["current_attempt_id"] is None
    assert cancelled.control["terminate_running"] is False
    assert cancelled.control["cancellation_requested_at"] == original_cancel_at
    assert cancelled.control["termination_acknowledged_at"] is None
    assert cancelled.control["termination_result"] is None
    receipt = cancelled.attempt_control["last_supersession"]
    assert receipt["target_state"] == "cancelled"
    assert receipt["attempt_id"] == running_attempt.attempt_id
    assert len(dispatched) == 1
    assert dispatched[0].phase == "cancelled"
    assert dispatched[0].reason == "attempt_superseded_by_cancel"

    # Historical Attempt keeps its phase and receives ownership_superseded annotation.
    historical = AttemptRecord.from_dict(read_json(att_path))
    assert historical.phase == "running"
    assert historical.authorization["ownership_superseded"]["operation_id"] == receipt["operation_id"]

    # Audit event uses attempt_superseded_by_cancel.
    event_path, event_doc, exists = inspect_supersession_event(cfg.shared_root, receipt)
    assert exists
    assert event_path.exists()
    assert event_doc["event_type"] == "attempt_superseded_by_cancel"

    # 1. Shared machine ownership scan reports 0 blockers (unblocks machine retire & cleanup waivers).
    _, blockers = scan_shared_machine_ownership(cfg.shared_root, cfg.machine_name, verify_stamps=True)
    assert blockers == []

    # 2. wait_for_task settles cleanly as cancelled (exit code 1, task_exit_code=None).
    wait_result, exit_code = wait_for_task(cfg, running_task.task_id, timeout_seconds=1.0, poll_interval_seconds=0.05)
    assert exit_code == 1
    assert wait_result["outcome"] == "cancelled"
    assert wait_result["reason"] == "attempt_superseded_by_cancel"
    assert wait_result["task_exit_code"] is None
    assert wait_result["selected_attempt_id"] == running_attempt.attempt_id

    # 3. observer.inspect_current_task reads cleanly without CurrentObservationError.
    observed = inspect_current_task(cfg, running_task.task_id)
    assert observed["phase"] == "cancelled"

    # 4. task_list_observation.enrich_task_rows reads cleanly without identity_mismatch.
    rows = [{"task_id": running_task.task_id, "phase": "cancelled"}]
    enriched = enrich_task_rows(cfg, [cancelled], rows, ["location"])
    assert enriched[0]["location"]["status"] == "absent"

    # 5. Ordinary retry rejects as retry_not_eligible with qexp clone hint.
    with pytest.raises(HistoricalRetryError) as exc_info:
        retry(cfg, running_task.task_id)
    assert exc_info.value.reason == "retry_not_eligible"
    assert "qexp clone" in str(exc_info.value)

    # 6. doctor.verify_integrity emits no critical reservation_claim_mismatch for superseded local reservation.
    integrity = verify_integrity(cfg)
    critical_codes = [issue["code"] for issue in integrity["issues"] if issue["severity"] == "critical"]
    assert "reservation_claim_mismatch" not in critical_codes


def test_cancel_supersede_starting_attempt_offline_and_doctor_evidence(tmp_path: Path) -> None:
    cfg, running_task, starting_attempt, att_path = _make_running_holder_bound_task(
        tmp_path,
        phase="starting",
        cancel_requested=True,
    )
    cancel(cfg, running_task.task_id, supersede_attempt=starting_attempt.attempt_id)

    # offline_records.inspect_attempt accepts cancel-superseded starting Attempt without a successor.
    inspect_attempt(cfg.shared_root, att_path, read_json(att_path))

    # lifecycle_doctor_evidence does NOT emit permanent blocking superseded_starting_attempt.
    _, attempts, errors = operation_evidence(cfg.shared_root, version=7)
    assert errors == []
    assert attempts == []


def test_cancel_supersede_crash_replay_suppresses_duplicate_webhook_and_rejects_cross_action(
    tmp_path: Path, monkeypatch
) -> None:
    cfg, running_task, running_attempt, att_path = _make_running_holder_bound_task(
        tmp_path,
        cancel_requested=True,
    )
    dispatched: list[Any] = []
    monkeypatch.setattr(
        "qqtools.plugins.qexp.lifecycle.dispatch_task_lifecycle_hooks_noexcept",
        lambda _cfg, event: dispatched.append(event),
    )

    first = cancel(cfg, running_task.task_id, supersede_attempt=running_attempt.attempt_id)
    epoch_after_first = first.claim_control["fencing_epoch"]
    receipt = first.attempt_control["last_supersession"]
    event_path, _, _ = inspect_supersession_event(cfg.shared_root, receipt)
    assert len(dispatched) == 1

    # Simulate crash after save_task before Attempt annotation and audit event.
    historical = AttemptRecord.from_dict(read_json(att_path))
    historical.authorization.pop("ownership_superseded", None)
    historical.authorization.pop("supersession_receipt", None)
    atomic_replace(att_path, historical.to_dict())
    event_path.unlink()

    # Exact replay repairs annotation and event, keeps fencing_epoch, and suppresses duplicate webhook!
    replayed = cancel(cfg, running_task.task_id, supersede_attempt=running_attempt.attempt_id)
    assert replayed.claim_control["fencing_epoch"] == epoch_after_first
    assert len(dispatched) == 1
    repaired = AttemptRecord.from_dict(read_json(att_path))
    assert repaired.authorization["ownership_superseded"]["operation_id"] == receipt["operation_id"]
    assert event_path.exists()

    # Cross-action replay (retry --supersede-attempt against a cancel-superseded receipt) is rejected.
    with pytest.raises(ValueError, match="already superseded with target state 'cancelled'"):
        retry(cfg, running_task.task_id, supersede_attempt=running_attempt.attempt_id)


def test_cancel_supersede_rejects_acknowledged_termination_and_claimed_attempt(tmp_path: Path) -> None:
    # 1. Pre-launch claimed Attempt is rejected.
    cfg_claimed = init_shared_root(tmp_path / "c1" / ".qexp", "gpu-1", runtime_root=tmp_path / "c1" / "rt")
    t1 = submit(cfg_claimed, ["sleep", "60"])
    a1 = claim_task(cfg_claimed, t1.task_id, [0])
    assert a1 is not None
    with pytest.raises(ValueError, match="pre-launch claimed Attempts cannot be superseded"):
        cancel(cfg_claimed, t1.task_id, supersede_attempt=a1.attempt_id)

    # 2. Already-acknowledged termination on Attempt or Task is rejected.
    cfg_ack, t2, a2, att_path = _make_running_holder_bound_task(tmp_path / "c2", cancel_requested=True)
    stored = AttemptRecord.from_dict(read_json(att_path))
    stored.termination["acknowledged_at"] = utc_now()
    stored.termination["result"] = "terminated"
    atomic_replace(att_path, stored.to_dict())
    with pytest.raises(ValueError, match="acknowledged termination"):
        cancel(cfg_ack, t2.task_id, supersede_attempt=a2.attempt_id)


def test_worker_removal_discovery_accepts_cancel_and_retry_superseded_group_tasks(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    create_group(cfg, "grp-a", workers=["gpu-1"])

    def _start_grouped(name: str, gpu: int) -> tuple[Any, AttemptRecord]:
        task = submit(cfg, ["sleep", "60"], group="grp-a", name=name)
        att = claim_task(cfg, task.task_id, [gpu])
        assert att is not None
        assert authorize_launch(cfg, task.task_id, att.attempt_id, att.current_fencing_token)
        p = attempt_path(cfg.shared_root, task.task_id, att.attempt_number)
        rec = AttemptRecord.from_dict(read_json(p))
        shared_attempt_log_path(cfg, task.task_id, att.attempt_id).touch()
        rec.phase = "running"
        atomic_replace(p, rec.to_dict())
        t = load_task(cfg, task.task_id)
        t.claim_control["active_claim"]["launch_state"] = "running"
        t.state = {"projection": "running", "reason": "running"}
        t.meta["revision"] += 1
        save_task(cfg, t)
        return t, rec

    t_cancel, a_cancel = _start_grouped("cancel-me", 0)
    cancel(cfg, t_cancel.task_id, supersede_attempt=a_cancel.attempt_id)

    t_retry, a_retry = _start_grouped("retry-me", 1)
    retry(cfg, t_retry.task_id, supersede_attempt=a_retry.attempt_id)

    group_doc = read_group(cfg.shared_root, "grp-a")
    control = {
        "operation_id": "op-wrem-1",
        "operation_type": "worker_remove_v2",
        "group_name": "grp-a",
        "machine_name": "gpu-1",
        "state": "preparing",
        "terminate_running": True,
        "discovery": None,
    }
    initialize_removal_discovery(cfg, control, group_doc)
    for _ in range(20):
        step = advance_removal_discovery_locked(cfg, control, group_doc)
        assert control["state"] != "blocked", f"Unexpected worker removal block: {control}"
        if step.ready or not step.progressed:
            break
    assert control["state"] != "blocked"


def _setup_supervised_runtime(tmp_path: Path, *, write_exit_observation: bool, exit_code: int = 0):
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    revision, bindings = runtime.load_registry()
    binding = bindings[0]
    project_paths = runtime.project_paths(binding.project_id)
    local_cfg = RootConfig.from_canonical_paths(cfg.shared_root, cfg.project_root, "gpu-1", project_paths["root"])

    task = submit(local_cfg, ["sleep", "60"])
    attempt = claim_task(
        local_cfg,
        task.task_id,
        [0],
        reservation_runtime_root=runtime.root,
        project_id=binding.project_id,
    )
    assert attempt is not None
    assert authorize_launch(
        local_cfg,
        task.task_id,
        attempt.attempt_id,
        attempt.current_fencing_token,
        reservation_runtime_root=runtime.root,
    )
    process_identity = {
        "wrapper_pid": None,
        "wrapper_start_time_ticks": None,
        "process_group_id": 2_000_000_000,
        "process_group_start_time_ticks": 1,
    }
    att_file = attempt_path(local_cfg.shared_root, task.task_id, attempt.attempt_number)
    stored = AttemptRecord.from_dict(read_json(att_file))
    shared_attempt_log_path(local_cfg, task.task_id, attempt.attempt_id).touch()
    stored.phase = "running"
    stored.process.update(process_identity)
    created_at = utc_now()
    stored.timestamps["process_created_at"] = created_at
    stored.timestamps["running_at"] = created_at
    atomic_replace(att_file, stored.to_dict())

    running_task = load_task(local_cfg, task.task_id)
    running_task.claim_control["active_claim"]["launch_state"] = "running"
    running_task.state = {"projection": "running", "reason": "running"}
    running_task.meta["revision"] += 1
    save_task(local_cfg, running_task)

    lpaths = local_paths(project_paths["root"])
    process = {
        "protocol_version": 1,
        "machine_name": binding.machine_name,
        "task_id": task.task_id,
        "attempt_id": attempt.attempt_id,
        "fencing_token": attempt.current_fencing_token,
        "reservation_id": attempt.reservation_id,
        **process_identity,
        "process_created_at": created_at,
        "created_at": created_at,
        "observed_state": "running",
        "supervisor": "agent",
        "authority_state": "healthy",
        "created_by": "agent",
    }
    atomic_replace(lpaths["registrations"] / f"{attempt.attempt_id}.json", {"process_registration": process})
    manifest = lpaths["processes"] / f"{attempt.attempt_id}.json"
    atomic_replace(manifest, {"process": process})
    if write_exit_observation:
        obs = lpaths["observations"] / f"{attempt.attempt_id}.json"
        atomic_replace(
            obs,
            {
                "exit_observation": {
                    "protocol_version": 1,
                    "task_id": task.task_id,
                    "attempt_id": attempt.attempt_id,
                    "observed_exit_code": exit_code,
                    "observed_at": utc_now(),
                }
            },
        )
    return runtime, local_cfg, binding, revision, running_task, stored, lpaths, manifest, att_file


@pytest.mark.parametrize("exit_code", [0, -15])
def test_returning_host_natural_exit_after_cancel_supersession_settles_attempt_only(
    tmp_path: Path, exit_code: int
) -> None:
    runtime, cfg, binding, revision, task, attempt, _paths, manifest, att_file = _setup_supervised_runtime(
        tmp_path,
        write_exit_observation=True,
        exit_code=exit_code,
    )
    cancel(cfg, task.task_id, supersede_attempt=attempt.attempt_id)
    task_before = load_task(cfg, task.task_id).to_dict()

    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    controller = ProjectIOController(runtime, executor)
    coordinator = AttemptSupervisionCoordinator(runtime, controller)
    try:
        _until(lambda: controller.advance_binding_validation([binding], revision), bool)

        def advance():
            coordinator.advance_terminal_completions([binding], revision)
            return read_json(manifest)["process"].get("observed_state"), len(reservation_snapshot(runtime.root).active)

        _until(advance, lambda value: value == ("exited", 0))
        assert load_task(cfg, task.task_id).to_dict() == task_before
        settled = AttemptRecord.from_dict(read_json(att_file))
        assert settled.phase == ("succeeded" if exit_code == 0 else "failed")
        assert settled.result["exit_code"] == exit_code

        # Even AFTER historical Attempt settles to succeeded/failed, wait_for_task settles as cancelled!
        wait_result, wait_rc = wait_for_task(cfg, task.task_id, timeout_seconds=1.0, poll_interval_seconds=0.05)
        assert wait_rc == 1
        assert wait_result["outcome"] == "cancelled"
        assert wait_result["reason"] == "attempt_superseded_by_cancel"
        assert wait_result["task_exit_code"] is None
    finally:
        coordinator.close()
        executor.shutdown()


def test_returning_host_committed_sigkill_termination_after_cancel_supersession_releases_gpu(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    revision, bindings = runtime.load_registry()
    binding = bindings[0]
    project_paths = runtime.project_paths(binding.project_id)
    local_cfg = RootConfig.from_canonical_paths(cfg.shared_root, cfg.project_root, "gpu-1", project_paths["root"])

    task = submit(local_cfg, ["sleep", "60"])
    attempt = claim_task(
        local_cfg,
        task.task_id,
        [0],
        reservation_runtime_root=runtime.root,
        project_id=binding.project_id,
    )
    assert attempt is not None
    assert authorize_launch(
        local_cfg,
        task.task_id,
        attempt.attempt_id,
        attempt.current_fencing_token,
        reservation_runtime_root=runtime.root,
    )
    child = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        ticks = process_start_time_ticks(child.pid)
        assert ticks is not None
        process_identity = {
            "wrapper_pid": None,
            "wrapper_start_time_ticks": None,
            "process_group_id": child.pid,
            "process_group_start_time_ticks": ticks,
        }
        att_file = attempt_path(local_cfg.shared_root, task.task_id, attempt.attempt_number)
        stored = AttemptRecord.from_dict(read_json(att_file))
        shared_attempt_log_path(local_cfg, task.task_id, attempt.attempt_id).touch()
        stored.phase = "running"
        stored.process.update(process_identity)
        created_at = utc_now()
        stored.timestamps["process_created_at"] = created_at
        stored.timestamps["running_at"] = created_at
        atomic_replace(att_file, stored.to_dict())

        running_task = load_task(local_cfg, task.task_id)
        running_task.claim_control["active_claim"]["launch_state"] = "running"
        running_task.state = {"projection": "running", "reason": "running"}
        running_task.control["terminate_running"] = True
        running_task.control["cancellation_requested_at"] = created_at
        running_task.meta["revision"] += 1
        save_task(local_cfg, running_task)

        lpaths = local_paths(project_paths["root"])
        process = {
            "protocol_version": 1,
            "machine_name": binding.machine_name,
            "task_id": task.task_id,
            "attempt_id": attempt.attempt_id,
            "fencing_token": attempt.current_fencing_token,
            "reservation_id": attempt.reservation_id,
            **process_identity,
            "process_created_at": created_at,
            "created_at": created_at,
            "observed_state": "running",
            "supervisor": "agent",
            "authority_state": "healthy",
            "created_by": "agent",
        }
        atomic_replace(lpaths["registrations"] / f"{attempt.attempt_id}.json", {"process_registration": process})
        manifest = lpaths["processes"] / f"{attempt.attempt_id}.json"
        atomic_replace(manifest, {"process": process})

        # Phase 1: Old host commits termination decision, signals & kills child, then partitions before final publish.
        decisions_dir = lpaths["termination_decisions"]
        executor1 = ProjectIOExecutor(runtime)
        executor1.begin_epoch()
        controller1 = ProjectIOController(runtime, executor1)
        coordinator1 = AttemptSupervisionCoordinator(runtime, controller1)
        try:
            _until(lambda: controller1.advance_binding_validation([binding], revision), bool)

            def wait_for_confirmed_decision():
                child.poll()
                coordinator1.advance_terminations([binding], revision)
                for p in decisions_dir.rglob("*.json"):
                    doc = read_json(p).get("termination_decision", {})
                    if doc.get("shared_commitment") == "committed" and doc.get("state") == "confirmed":
                        return doc
                return None

            # Stop right after local decision reaches confirmed (or if it already committed before partition,
            # simulate partition by testing via a decision captured right before final publish).
            # To make the partition deterministic, block publication in executor1 while letting commit+signal finish.
            original_publish = controller1.advance_authority_terminal_publications
            controller1.advance_authority_terminal_publications = lambda *_a, **_kw: {}
            decision_doc = _until(wait_for_confirmed_decision, bool)
            assert decision_doc["shared_commitment"] == "committed"
            assert decision_doc["state"] == "confirmed"
            controller1.advance_authority_terminal_publications = original_publish
        finally:
            coordinator1.close()
            executor1.shutdown()

        # Phase 2: While old host is partitioned, operator runs cancel --supersede-attempt.
        assert load_task(local_cfg, task.task_id).state["projection"] == "running"
        assert len(reservation_snapshot(runtime.root).active) == 1
        cancel(local_cfg, task.task_id, supersede_attempt=attempt.attempt_id)
        task_before = load_task(local_cfg, task.task_id).to_dict()
        assert task_before["task"]["state"]["projection"] == "cancelled"
        assert task_before["task"]["state"]["reason"] == "attempt_superseded_by_cancel"

        # Phase 3: Old host reconnects with a fresh coordinator; must publish historical cancelled & release GPU!
        executor2 = ProjectIOExecutor(runtime)
        executor2.begin_epoch()
        controller2 = ProjectIOController(runtime, executor2)
        coordinator2 = AttemptSupervisionCoordinator(runtime, controller2)
        try:
            _until(lambda: controller2.advance_binding_validation([binding], revision), bool)

            def advance_recovery():
                coordinator2.advance_terminations([binding], revision)
                settled_now = AttemptRecord.from_dict(read_json(att_file))
                return settled_now.phase, len(reservation_snapshot(runtime.root).active)

            _until(advance_recovery, lambda value: value == ("cancelled", 0))
            assert load_task(local_cfg, task.task_id).to_dict() == task_before
            settled = AttemptRecord.from_dict(read_json(att_file))
            assert settled.phase == "cancelled"
            assert settled.result["reason"] in {"terminated_by_agent", "termination_process_already_exited"}
            assert settled.termination["result"] in {"terminated", "already_exited"}
            assert settled.termination["acknowledged_at"] is not None
            assert settled.termination["project_io_publication_id"] is not None
            assert read_json(manifest)["process"].get("observed_state") == "exited"
        finally:
            coordinator2.close()
            executor2.shutdown()
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=5)


def test_cli_cancel_supersede_attempt_contract_and_validation(tmp_path: Path, capsys) -> None:
    cfg, running_task, running_attempt, _att_path = _make_running_holder_bound_task(
        tmp_path,
        cancel_requested=True,
    )
    machine_runtime_root = cfg.runtime_root.parent / "machine-runtime"
    MachineRuntime(machine_runtime_root).ensure_binding(cfg.shared_root, cfg.machine_name)
    base = [
        "--project",
        str(cfg.shared_root),
        "--runtime-root",
        str(cfg.runtime_root),
        "--machine-runtime-root",
        str(machine_runtime_root),
    ]

    # Rejects --group, --all, phase handles, and multi-target calls.
    for bad_args in (
        ["cancel", running_task.task_id, "--group", "g1", "--supersede-attempt", running_attempt.attempt_id],
        ["cancel", running_task.task_id, "--all", "--supersede-attempt", running_attempt.attempt_id],
        ["cancel", "@running", "--supersede-attempt", running_attempt.attempt_id],
        ["cancel", running_task.task_id, "other", "--supersede-attempt", running_attempt.attempt_id],
    ):
        assert cli_main([*base, *bad_args, "--format=json"]) == 2
        capsys.readouterr()

    # Exact single-Task invocation skips interactive prompt and returns BATCH_MUTATION JSON.
    argv = [*base, "cancel", running_task.task_id, "--supersede-attempt", running_attempt.attempt_id, "--format=json"]
    assert cli_main(argv) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["action"] == "cancel"
    assert payload["accepted"] == [{"task_id": running_task.task_id, "reason": "attempt_superseded_by_cancel"}]
    assert payload["superseded_attempt_id"] == running_attempt.attempt_id
    assert payload["terminate_old_process"] is False
    assert payload["duplicate_execution_risk"] is True
    assert "may still be running" in payload["warning"]

    # Idempotent CLI replay returns 0 cleanly without error.
    assert cli_main(argv) == 0
    replayed = json.loads(capsys.readouterr().out)
    assert replayed["superseded_attempt_id"] == running_attempt.attempt_id


def test_wait_pinned_on_retry_superseded_attempt_reports_superseded_after_later_cancel(tmp_path: Path) -> None:
    """Codex P1 #1: wait pinned on A1 reports superseded (exit 5) even if A2 is later cancel-superseded."""
    from qqtools.plugins.qexp.commands.wait import _exit_code, _initial_observation, _observe_selected

    cfg, running_task, attempt1, _ = _make_running_holder_bound_task(tmp_path, cancel_requested=False)
    selection, initial_result = _initial_observation(cfg, running_task.task_id)
    assert initial_result is None
    assert selection.attempt_id == attempt1.attempt_id

    # Supersede Attempt 1 by retry -> queues Attempt 2
    retry(cfg, running_task.task_id, supersede_attempt=attempt1.attempt_id)

    # Claim and launch Attempt 2 as holder_bound running
    attempt2 = claim_task(cfg, running_task.task_id, [1])
    assert attempt2 is not None
    assert attempt2.attempt_number == 2
    assert authorize_launch(cfg, running_task.task_id, attempt2.attempt_id, attempt2.current_fencing_token)
    att2_path = attempt_path(cfg.shared_root, running_task.task_id, attempt2.attempt_number)
    stored2 = AttemptRecord.from_dict(read_json(att2_path))
    stored2.phase = "running"
    atomic_replace(att2_path, stored2.to_dict())
    t2 = load_task(cfg, running_task.task_id)
    t2.claim_control["active_claim"]["launch_state"] = "running"
    save_task(cfg, t2)

    # Cancel-supersede Attempt 2
    cancel(cfg, running_task.task_id, supersede_attempt=attempt2.attempt_id)

    # Original wait pinned on Attempt 1 must settle as superseded (exit 5), NOT cancelled (exit 1)!
    result = _observe_selected(cfg, selection)
    assert result is not None
    assert result["outcome"] == "superseded"
    assert result["reason"] == "lifecycle_superseded"
    assert _exit_code(result["outcome"]) == 5


def test_wait_queued_cancel_after_retry_supersession_covers_all_three_selections(tmp_path: Path) -> None:
    """Codex R2 P1 #1: A1 -> retry --supersede-attempt A1 -> ordinary cancel before A2 claimed."""
    from qqtools.plugins.qexp.commands.wait import _exit_code, _initial_observation, _observe_selected

    cfg, running_task, attempt1, _ = _make_running_holder_bound_task(tmp_path, cancel_requested=False)
    sel_a1, init_a1 = _initial_observation(cfg, running_task.task_id)
    assert init_a1 is None and sel_a1.attempt_id == attempt1.attempt_id

    # Supersede A1 by retry -> Task is queued for unclaimed A2 (current_attempt_number=1, next_attempt_number=2).
    retry(cfg, running_task.task_id, supersede_attempt=attempt1.attempt_id)
    sel_a2, init_a2 = _initial_observation(cfg, running_task.task_id)
    assert init_a2 is None and sel_a2.attempt_number == 2 and sel_a2.attempt_id is None

    # Ordinary cancel before A2 is claimed.
    cancel(cfg, running_task.task_id)

    # 1. New wait observes cancelled (exit 1), never identity_mismatch (exit 6).
    _sel_new, res_new = _initial_observation(cfg, running_task.task_id)
    assert res_new is not None
    assert res_new["outcome"] == "cancelled"
    assert res_new["reason"] == "cancelled_by_user"
    assert _exit_code(res_new["outcome"]) == 1

    # 2. Wait pinned on A1 settles as superseded (exit 5), never identity_mismatch.
    res_a1 = _observe_selected(cfg, sel_a1)
    assert res_a1 is not None
    assert res_a1["outcome"] == "superseded"
    assert res_a1["reason"] == "lifecycle_superseded"
    assert _exit_code(res_a1["outcome"]) == 5

    # 3. Wait pinned on queued A2 settles as cancelled (exit 1), never superseded.
    res_a2 = _observe_selected(cfg, sel_a2)
    assert res_a2 is not None
    assert res_a2["outcome"] == "cancelled"
    assert res_a2["reason"] == "cancelled_by_user"
    assert _exit_code(res_a2["outcome"]) == 1


def test_wait_for_task_started_queued_for_a1_reports_superseded_after_retry_and_cancel(tmp_path: Path) -> None:
    """Codex R3 P1 #1: public wait_for_task() started while queued for A1 returns superseded (exit 5)."""
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["sleep", "60"])
    step = {"count": 0}

    def _on_sleep(_seconds: float) -> None:
        step["count"] += 1
        if step["count"] == 1:
            att1 = claim_task(cfg, task.task_id, [0])
            assert att1 is not None
            assert authorize_launch(cfg, task.task_id, att1.attempt_id, att1.current_fencing_token)
            att1_path = attempt_path(cfg.shared_root, task.task_id, att1.attempt_number)
            stored = AttemptRecord.from_dict(read_json(att1_path))
            log = cfg.shared_root / "logs" / task.task_id / f"{att1.attempt_id}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            log.touch()
            stored.process["log_references"] = [str(log)]
            stored.phase = "running"
            atomic_replace(att1_path, stored.to_dict())
            running = load_task(cfg, task.task_id)
            running.claim_control["active_claim"]["launch_state"] = "running"
            save_task(cfg, running)
            retry(cfg, task.task_id, supersede_attempt=att1.attempt_id)
            cancel(cfg, task.task_id)

    result, exit_code = wait_for_task(cfg, task.task_id, poll_interval_seconds=0.01, sleep=_on_sleep)
    assert result["outcome"] == "superseded"
    assert result["reason"] == "lifecycle_superseded"
    assert exit_code == 5


@pytest.mark.parametrize("corruption", ["next_number_gap", "receipt_wrong_attempt", "retains_active_claim"])
def test_wait_fails_closed_on_contradictory_cancelled_retry_successor(tmp_path: Path, corruption: str) -> None:
    """Codex R3/R4 P1: contradictory ownership evidence fails closed (exit 6) for fresh, pinned-A1, and pinned-A2 waits."""
    from qqtools.plugins.qexp.commands.wait import _ObservationProblem, _observe_selected, _Selection

    cfg, running_task, attempt1, _ = _make_running_holder_bound_task(tmp_path, cancel_requested=False)
    retry(cfg, running_task.task_id, supersede_attempt=attempt1.attempt_id)
    cancel(cfg, running_task.task_id)

    corrupted = load_task(cfg, running_task.task_id)
    if corruption == "next_number_gap":
        corrupted.attempt_control["next_attempt_number"] = 9
    elif corruption == "receipt_wrong_attempt":
        corrupted.attempt_control["last_supersession"]["attempt_id"] = f"{running_task.task_id}-attempt-99"
    elif corruption == "retains_active_claim":
        corrupted.claim_control["active_claim"] = {
            **running_task.claim_control["active_claim"],
            "attempt_id": f"{running_task.task_id}-attempt-2",
            "attempt_number": 2,
            "fencing_token": 99,
        }
    save_task(cfg, corrupted)

    # 1. Newly started wait fails closed (exit 6).
    result, exit_code = wait_for_task(cfg, running_task.task_id, poll_interval_seconds=0.01)
    assert result["outcome"] == "observation_failed"
    assert result["reason"] == "identity_mismatch"
    assert exit_code == 6

    # 2. Already-running wait pinned on queued A1 (1, None) fails closed (identity_mismatch).
    with pytest.raises(_ObservationProblem) as exc_a1:
        _observe_selected(cfg, _Selection(running_task.task_id, 1, None))
    assert exc_a1.value.code == "identity_mismatch"

    # 3. Already-running wait pinned on queued A2 (2, None) fails closed (identity_mismatch).
    with pytest.raises(_ObservationProblem) as exc_a2:
        _observe_selected(cfg, _Selection(running_task.task_id, 2, None))
    assert exc_a2.value.code == "identity_mismatch"
