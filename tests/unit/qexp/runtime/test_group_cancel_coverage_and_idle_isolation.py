"""Regression tests for bounded group_cancel coverage waits and Idle Job isolation."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent import dispatch_loop
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_io.controller import ProjectIOController
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.commands.group import change_worker, group_control
from qqtools.plugins.qexp.runtime import (
    group_control_step,
    maintenance_full_audit,
    maintenance_outbox,
    maintenance_service,
)
from qqtools.plugins.qexp.runtime.group_discovery.coverage import CoverageStatus, GroupCoverage
from qqtools.plugins.qexp.runtime.maintenance_outbox import (
    _SELECT_CACHE,
    activate_work,
    has_idle_blocking_waiting_work,
    prepare_work,
    project_wait_summary,
    read_work,
    select_due_work,
    update_work,
)
from qqtools.plugins.qexp.runtime.operation_store import locate_operation_path
from qqtools.plugins.qexp.runtime.store import read_json
from qqtools.plugins.qexp.runtime.work_budget import InvocationLedger
from qqtools.plugins.qexp.scheduling.offline_authority import cancel_task
from tests.helpers.qexp_discovery import discover_group, isolated_group


def _advance_target_operation(cfg, operation_id: str) -> dict:
    for _ in range(32):
        result = maintenance_service._advance_outbox(cfg, reservation_runtime_root=cfg.runtime_root, max_scan=1)
        identity = result.get("descriptor_identity", result.get("descriptor", {}).get("identity", {}))
        if identity.get("target_id") == operation_id:
            return result
    raise AssertionError(f"group control {operation_id} was not selected")


@pytest.mark.parametrize("action", ["cancel", "remove"])
def test_stalled_membership_coverage_escalates_to_intervention_after_bounded_retries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    cfg = isolated_group(tmp_path, tail=0)
    task = submit(cfg, ["true"], group="experiment")
    if action == "cancel":
        operation_id = group_control(cfg, "experiment", "cancel")["cancellation_operation"]["operation_id"]
    else:
        cancel_task(cfg, task.task_id)
        operation_id = change_worker(cfg, "experiment", "g1", "remove")["worker_control"]["operation_id"]

    key = dict(kind="group_cancel", target_id=operation_id, work_generation=operation_id)
    path = locate_operation_path(cfg, "group_control", operation_id)
    monkeypatch.setattr(
        maintenance_full_audit,
        "create_invocation_ledger",
        lambda limit: InvocationLedger(semantic_item_limit=limit, clock_ns=lambda: 0),
    )

    # First call advances or waits on the operation; start counting from its recorded retry_count.
    update_work(cfg, **key, due_at="2000-01-01T00:00:00+00:00", publish_activation=False)
    first = _advance_target_operation(cfg, operation_id)
    assert first["maintenance_state"] == "waiting"
    assert first["idle_blocking"] is False
    start_retry = read_work(cfg, **key)["retry_count"]

    # Drive zero-progress retries up to the escalation threshold.
    threshold = group_control_step.MAX_COVERAGE_WAIT_RETRIES
    for attempt in range(start_retry + 1, threshold):
        update_work(cfg, **key, due_at="2000-01-01T00:00:00+00:00", publish_activation=False)
        result = _advance_target_operation(cfg, operation_id)
        current = read_work(cfg, **key)
        assert current is not None
        assert result["maintenance_state"] == "waiting"
        assert result["idle_blocking"] is False
        assert current["state"] == "waiting"
        assert current["retry_count"] == attempt
        assert current["failure"]["code"] == "membership_coverage_pending"

    # The threshold-th zero-progress retry must escalate out of TransientWait to intervention.
    update_work(cfg, **key, due_at="2000-01-01T00:00:00+00:00", publish_activation=False)
    final = _advance_target_operation(cfg, operation_id)
    retired = read_work(cfg, **key)
    control = read_json(path)["group_control"]

    assert final["maintenance_state"] == "intervention"
    assert not final.get("idle_blocking", False)
    assert retired is not None
    assert retired["state"] == "intervention"
    assert retired["failure"]["code"] == "membership_coverage_stalled"
    assert retired["failure"]["type"] == "Intervention"
    assert retired["retirement_proof"]["code"] == "membership_coverage_stalled"
    assert retired["retirement_proof"]["retry_count"] == threshold
    assert retired["retirement_proof"]["coverage_prefix"] == 0
    assert retired["retirement_proof"]["high_watermark"] >= 1
    assert control["state"] == "blocked"
    assert control["blocked_reason"] == "membership_coverage_stalled"

    # Once retired to intervention, the outbox has no waiting work for this operation.
    assert select_due_work(cfg, max_scan=1)["descriptor"] is None


def test_coverage_prefix_advancement_resets_stall_counter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = isolated_group(tmp_path, tail=0)
    submit(cfg, ["true"], group="experiment")
    submit(cfg, ["true"], group="experiment")
    operation_id = group_control(cfg, "experiment", "cancel")["cancellation_operation"]["operation_id"]
    key = dict(kind="group_cancel", target_id=operation_id, work_generation=operation_id)
    monkeypatch.setattr(
        maintenance_full_audit,
        "create_invocation_ledger",
        lambda limit: InvocationLedger(semantic_item_limit=limit, clock_ns=lambda: 0),
    )

    simulated_prefix = [0]

    def fake_status(self) -> CoverageStatus:
        return CoverageStatus(prefix=simulated_prefix[0], tail=2, is_complete=False, reason=None)

    monkeypatch.setattr(GroupCoverage, "status", fake_status)
    monkeypatch.setattr(GroupCoverage, "advance", lambda self, max_members=64: fake_status(self))

    # Reach one retry short of escalation at prefix=0.
    update_work(cfg, **key, due_at="2000-01-01T00:00:00+00:00", publish_activation=False)
    _advance_target_operation(cfg, operation_id)
    seeded = read_work(cfg, **key)
    assert seeded is not None
    update_work(
        cfg,
        **key,
        state="waiting",
        due_at="2000-01-01T00:00:00+00:00",
        retry_count=group_control_step.MAX_COVERAGE_WAIT_RETRIES - 1,
        cursor={
            **seeded["cursor"],
            "coverage_wait_retries": group_control_step.MAX_COVERAGE_WAIT_RETRIES - 1,
        },
        failure={"code": "membership_coverage_pending", "phase": seeded["phase"], "type": "TransientWait"},
        publish_activation=False,
    )

    # Background discovery makes partial progress (prefix 0 -> 1 < high_watermark 2).
    simulated_prefix[0] = 1
    result = _advance_target_operation(cfg, operation_id)
    current = read_work(cfg, **key)
    assert result["maintenance_state"] == "waiting"
    assert result["idle_blocking"] is False
    assert current is not None
    assert current["state"] == "waiting"
    assert current["retry_count"] == 0
    assert current["cursor"]["coverage_prefix"] == 1
    assert "coverage_wait_retries" not in current["cursor"]
    assert current["failure"] is None


def test_group_cancel_immediately_blocks_on_invalid_coverage_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = isolated_group(tmp_path, tail=0)
    submit(cfg, ["true"], group="experiment")
    operation_id = group_control(cfg, "experiment", "cancel")["cancellation_operation"]["operation_id"]
    key = dict(kind="group_cancel", target_id=operation_id, work_generation=operation_id)
    path = locate_operation_path(cfg, "group_control", operation_id)
    monkeypatch.setattr(
        maintenance_full_audit,
        "create_invocation_ledger",
        lambda limit: InvocationLedger(semantic_item_limit=limit, clock_ns=lambda: 0),
    )
    monkeypatch.setattr(
        GroupCoverage,
        "status",
        lambda self: CoverageStatus(prefix=0, tail=1, is_complete=False, reason="invalid_state"),
    )

    update_work(cfg, **key, due_at="2000-01-01T00:00:00+00:00", publish_activation=False)
    result = _advance_target_operation(cfg, operation_id)
    retired = read_work(cfg, **key)
    control = read_json(path)["group_control"]

    assert result["maintenance_state"] == "intervention"
    assert retired is not None
    assert retired["state"] == "intervention"
    assert retired["retirement_proof"]["code"] == "membership_coverage_invalid_state"
    assert control["state"] == "blocked"
    assert control["blocked_reason"] == "membership_coverage_invalid_state"


def test_waiting_group_cancel_does_not_block_idle_job_across_polls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = isolated_group(tmp_path, tail=0)
    submit(cfg, ["true"], group="experiment")
    operation_id = group_control(cfg, "experiment", "cancel")["cancellation_operation"]["operation_id"]
    key = dict(kind="group_cancel", target_id=operation_id, work_generation=operation_id)
    monkeypatch.setattr(
        maintenance_full_audit,
        "create_invocation_ledger",
        lambda limit: InvocationLedger(semantic_item_limit=limit, clock_ns=lambda: 0),
    )

    # Poll 1: drain any prior submission descriptor and run group_cancel -> waiting with idle_blocking=False.
    update_work(cfg, **key, due_at="2000-01-01T00:00:00+00:00", publish_activation=False)
    first = _advance_target_operation(cfg, operation_id)
    assert first["maintenance_state"] == "waiting"
    assert first["idle_blocking"] is False

    # Poll 2: descriptor is future-due (select_due_work returns descriptor=None, next_due_at=...).
    # Drain any other active descriptors first so only group_cancel remains waiting.
    future = (datetime.now(timezone.utc) + timedelta(seconds=60)).isoformat()
    update_work(cfg, **key, state="waiting", due_at=future, publish_activation=False)
    for _ in range(16):
        second = maintenance_service.advance_maintenance_work(
            cfg, reservation_runtime_root=cfg.runtime_root, max_scan=1
        )
        if second["maintenance_state"] == "waiting":
            break
    else:
        raise AssertionError("waiting outbox state was not observed")
    assert second["maintenance_state"] == "waiting"
    assert second["idle_blocking"] is False
    assert has_idle_blocking_waiting_work(cfg) is False

    # Once coverage finishes, group_cancel completes cleanly.
    discover_group(cfg)
    update_work(cfg, **key, due_at="2000-01-01T00:00:00+00:00", publish_activation=False)
    resumed = _advance_target_operation(cfg, operation_id)
    assert resumed["maintenance_state"] in {"running", "completed"}


def test_controller_does_not_add_waiting_group_cancel_to_idle_blocked_projects(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    project_root = tmp_path / "project"
    cfg = init_shared_root(project_root / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    revision, bindings = runtime.load_registry()

    submit(cfg, ["true"], group="experiment")
    operation_id = group_control(cfg, "experiment", "cancel")["cancellation_operation"]["operation_id"]
    key = dict(kind="group_cancel", target_id=operation_id, work_generation=operation_id)
    future = (datetime.now(timezone.utc) + timedelta(seconds=30)).isoformat()
    update_work(cfg, **key, state="waiting", due_at=future, publish_activation=False)

    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    try:
        controller = ProjectIOController(runtime, executor)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            configs = controller.advance_binding_validation(bindings, revision)
            if binding.project_id in configs:
                break
            time.sleep(0.02)
        else:
            raise AssertionError("binding was not validated")

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            completions = controller.advance_maintenance_descriptor_work(bindings, revision)
            if completions.get(binding.project_id, {}).get("maintenance_state") == "waiting":
                break
            time.sleep(0.02)
        else:
            raise AssertionError("waiting group_cancel descriptor was not observed")

        assert binding.project_id in runtime.maintenance_retry_deadlines
        assert binding.project_id not in runtime.maintenance_retry_idle_blocked_projects

        # Clear retry timer cleanly via normal activation path.
        runtime.maintenance_retry_deadlines[binding.project_id] = (binding, time.monotonic() - 1.0)
        dispatch_loop._activate_due_maintenance_retries(runtime, bindings)
        assert binding.project_id not in runtime.maintenance_retry_deadlines
        assert binding.project_id not in runtime.maintenance_retry_idle_blocked_projects
    finally:
        executor.shutdown()


def test_waiting_group_cancel_does_not_mask_coexisting_idle_blocking_descriptor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = isolated_group(tmp_path, tail=0)
    submit(cfg, ["true"], group="experiment")
    operation_id = group_control(cfg, "experiment", "cancel")["cancellation_operation"]["operation_id"]
    key = dict(kind="group_cancel", target_id=operation_id, work_generation=operation_id)
    monkeypatch.setattr(
        maintenance_full_audit,
        "create_invocation_ledger",
        lambda limit: InvocationLedger(semantic_item_limit=limit, clock_ns=lambda: 0),
    )

    # Add a coexisting future-due deadline_index descriptor in the same project.
    deadline_desc = activate_work(
        cfg,
        prepare_work(cfg, kind="deadline_index", target_id="task-coexist", work_generation="gen-1"),
        publish_activation=False,
    )
    future = (datetime.now(timezone.utc) + timedelta(seconds=120)).isoformat()
    update_work(
        cfg,
        kind="deadline_index",
        target_id=deadline_desc["identity"]["target_id"],
        work_generation=deadline_desc["identity"]["work_generation"],
        state="waiting",
        due_at=future,
        publish_activation=False,
    )

    # Running group_cancel into a waiting state must preserve project-wide idle_blocking=True.
    update_work(cfg, **key, due_at="2000-01-01T00:00:00+00:00", publish_activation=False)
    result = _advance_target_operation(cfg, operation_id)
    assert result["maintenance_state"] == "waiting"
    assert result["idle_blocking"] is True
    assert has_idle_blocking_waiting_work(cfg) is True


def test_idle_blocking_cache_honors_queue_epoch_and_selection_revision_fence(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    future = (datetime.now(timezone.utc) + timedelta(seconds=120)).isoformat()
    desc = activate_work(
        cfg,
        prepare_work(cfg, kind="deadline_index", target_id="task-fenced", work_generation="gen-1"),
        publish_activation=False,
    )
    update_work(
        cfg,
        kind="deadline_index",
        target_id=desc["identity"]["target_id"],
        work_generation=desc["identity"]["work_generation"],
        state="waiting",
        due_at=future,
        publish_activation=False,
    )

    # Inject a stale cache entry claiming idle_blocking=False under a mismatched epoch/revision.
    cache_key = Path(cfg.shared_root)
    _SELECT_CACHE[cache_key] = ("stale-epoch", -1, future, False)

    assert has_idle_blocking_waiting_work(cfg) is True
    selection = select_due_work(cfg, max_scan=1, include_idle_blocking=True)
    assert selection["descriptor"] is None
    assert selection["next_due_at"] == future
    assert selection["idle_blocking"] is True


def test_prepared_descriptor_aggregate_wait_is_non_idle_blocking(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    future = (datetime.now(timezone.utc) + timedelta(seconds=120)).isoformat()
    prepared = prepare_work(cfg, kind="availability", target_id="handoff-only", work_generation="gen-1")
    update_work(
        cfg,
        kind="availability",
        target_id=prepared["identity"]["target_id"],
        work_generation=prepared["identity"]["work_generation"],
        state="prepared",
        due_at=future,
        publish_activation=False,
    )

    assert has_idle_blocking_waiting_work(cfg) is False
    selection = select_due_work(cfg, max_scan=1, include_idle_blocking=True)
    assert selection["descriptor"] is None
    assert selection["next_due_at"] == future
    assert selection["idle_blocking"] is False


def test_unrelated_prior_retries_do_not_trigger_immediate_coverage_stall(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = isolated_group(tmp_path, tail=0)
    submit(cfg, ["true"], group="experiment")
    operation_id = group_control(cfg, "experiment", "cancel")["cancellation_operation"]["operation_id"]
    key = dict(kind="group_cancel", target_id=operation_id, work_generation=operation_id)
    monkeypatch.setattr(
        maintenance_full_audit,
        "create_invocation_ledger",
        lambda limit: InvocationLedger(semantic_item_limit=limit, clock_ns=lambda: 0),
    )

    # Simulate many prior unrelated retries (e.g., maintenance_budget_unavailable).
    update_work(
        cfg,
        **key,
        state="waiting",
        due_at="2000-01-01T00:00:00+00:00",
        retry_count=group_control_step.MAX_COVERAGE_WAIT_RETRIES + 5,
        failure={"code": "maintenance_budget_unavailable", "phase": "operation", "type": "TransientWait"},
        publish_activation=False,
    )

    # The first membership_coverage_pending wait must NOT immediately escalate to intervention.
    result = _advance_target_operation(cfg, operation_id)
    current = read_work(cfg, **key)
    assert result["maintenance_state"] == "waiting"
    assert current is not None
    assert current["state"] == "waiting"
    assert current["failure"]["code"] == "membership_coverage_pending"


def test_intervening_budget_failure_resets_saved_coverage_wait_counter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = isolated_group(tmp_path, tail=0)
    submit(cfg, ["true"], group="experiment")
    operation_id = group_control(cfg, "experiment", "cancel")["cancellation_operation"]["operation_id"]
    key = dict(kind="group_cancel", target_id=operation_id, work_generation=operation_id)
    monkeypatch.setattr(
        maintenance_full_audit,
        "create_invocation_ledger",
        lambda limit: InvocationLedger(semantic_item_limit=limit, clock_ns=lambda: 0),
    )

    # Seed a high saved coverage_wait_retries counter followed by an intervening non-coverage failure.
    current = read_work(cfg, **key)
    assert current is not None
    update_work(
        cfg,
        **key,
        state="waiting",
        due_at="2000-01-01T00:00:00+00:00",
        retry_count=group_control_step.MAX_COVERAGE_WAIT_RETRIES - 1,
        cursor={
            **current["cursor"],
            "coverage_wait_retries": group_control_step.MAX_COVERAGE_WAIT_RETRIES - 1,
        },
        failure={"code": "maintenance_budget_unavailable", "phase": "operation", "type": "TransientWait"},
        publish_activation=False,
    )

    # Next coverage wait must reset the coverage streak instead of escalating immediately.
    result = _advance_target_operation(cfg, operation_id)
    after = read_work(cfg, **key)
    assert result["maintenance_state"] == "waiting"
    assert after is not None
    assert after["state"] == "waiting"
    assert after["failure"]["code"] == "membership_coverage_pending"
    assert "coverage_wait_retries" not in after["cursor"]


def test_mixed_descriptor_waiting_preserves_earliest_retry_deadline_both_orders(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = isolated_group(tmp_path, tail=0)
    submit(cfg, ["true"], group="experiment")
    operation_id = group_control(cfg, "experiment", "cancel")["cancellation_operation"]["operation_id"]
    gc_key = dict(kind="group_cancel", target_id=operation_id, work_generation=operation_id)
    monkeypatch.setattr(
        maintenance_full_audit,
        "create_invocation_ledger",
        lambda limit: InvocationLedger(semantic_item_limit=limit, clock_ns=lambda: 0),
    )

    # Drain initial submission descriptor so only our two descriptors remain.
    future_far = (datetime.now(timezone.utc) + timedelta(seconds=60)).isoformat()
    update_work(cfg, **gc_key, state="waiting", due_at=future_far, publish_activation=False)
    for _ in range(16):
        step = maintenance_service._advance_outbox(cfg, reservation_runtime_root=cfg.runtime_root, max_scan=1)
        if step["maintenance_state"] == "waiting":
            break

    # Order 1: availability descriptor due in 2s; group_cancel selected and gets a 60s wait.
    avail = activate_work(
        cfg,
        prepare_work(cfg, kind="availability", target_id="avail-early", work_generation="gen-1"),
        publish_activation=False,
    )
    avail_key = dict(kind="availability", target_id="avail-early", work_generation="gen-1")
    early_due = (datetime.now(timezone.utc) + timedelta(seconds=2)).isoformat()
    update_work(cfg, **avail_key, state="waiting", due_at=early_due, publish_activation=False)
    update_work(
        cfg, **gc_key, state="waiting", due_at="2000-01-01T00:00:00+00:00", retry_count=6, publish_activation=False
    )

    result_gc = _advance_target_operation(cfg, operation_id)
    assert result_gc["maintenance_state"] == "waiting"
    assert result_gc["idle_blocking"] is True
    assert result_gc["next_due_at"] == early_due

    # Order 2: group_cancel due in 2s; availability selected and gets a long wait.
    gc_early = (datetime.now(timezone.utc) + timedelta(seconds=2)).isoformat()
    update_work(cfg, **gc_key, state="waiting", due_at=gc_early, publish_activation=False)
    update_work(
        cfg, **avail_key, state="waiting", due_at="2000-01-01T00:00:00+00:00", retry_count=6, publish_activation=False
    )
    monkeypatch.setattr(
        maintenance_service,
        "_advance_operation_work",
        lambda _cfg, desc, **_kw: {"state": "waiting", "reason": "availability_busy"},
    )
    result_avail = _advance_target_operation(cfg, avail["identity"]["target_id"])
    assert result_avail["maintenance_state"] == "waiting"
    assert result_avail["idle_blocking"] is True
    assert result_avail["next_due_at"] == gc_early


def test_controller_schedules_earliest_deadline_across_mixed_descriptors(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    revision, bindings = runtime.load_registry()

    submit(cfg, ["true"], group="experiment")
    operation_id = group_control(cfg, "experiment", "cancel")["cancellation_operation"]["operation_id"]
    gc_key = dict(kind="group_cancel", target_id=operation_id, work_generation=operation_id)
    # Coexisting idle-blocking descriptor due in 15s while group_cancel is due in 90s.
    avail = activate_work(
        cfg,
        prepare_work(cfg, kind="availability", target_id="avail-ctrl", work_generation="gen-1"),
        publish_activation=False,
    )
    early_due = (datetime.now(timezone.utc) + timedelta(seconds=15)).isoformat()
    late_due = (datetime.now(timezone.utc) + timedelta(seconds=90)).isoformat()
    update_work(
        cfg,
        kind="availability",
        target_id=avail["identity"]["target_id"],
        work_generation=avail["identity"]["work_generation"],
        state="waiting",
        due_at=early_due,
        publish_activation=False,
    )
    update_work(cfg, **gc_key, state="waiting", due_at=late_due, publish_activation=False)

    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    try:
        controller = ProjectIOController(runtime, executor)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            configs = controller.advance_binding_validation(bindings, revision)
            if binding.project_id in configs:
                break
            time.sleep(0.02)
        else:
            raise AssertionError("binding was not validated")

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            completions = controller.advance_maintenance_descriptor_work(bindings, revision)
            if completions.get(binding.project_id, {}).get("maintenance_state") == "waiting":
                break
            time.sleep(0.02)
        else:
            raise AssertionError("waiting mixed-descriptor state was not observed")

        assert binding.project_id in runtime.maintenance_retry_deadlines
        assert binding.project_id in runtime.maintenance_retry_idle_blocked_projects
        _, retry_at = runtime.maintenance_retry_deadlines[binding.project_id]
        remaining = retry_at - time.monotonic()
        # Scheduled retry must follow the ~15s availability deadline, not the 90s group_cancel deadline.
        assert 1.0 < remaining < 30.0
    finally:
        executor.shutdown()


def test_idle_blocking_classification_avoids_unbounded_descriptor_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    future = (datetime.now(timezone.utc) + timedelta(seconds=120)).isoformat()
    for idx in range(25):
        prepared = prepare_work(cfg, kind="availability", target_id=f"prepared-{idx}", work_generation="gen-1")
        update_work(
            cfg,
            kind="availability",
            target_id=prepared["identity"]["target_id"],
            work_generation=prepared["identity"]["work_generation"],
            state="prepared",
            due_at=future,
            publish_activation=False,
        )

    active_reads = 0
    original_read_record = maintenance_outbox._read_record

    def counted_read_record(path, *args, **kwargs):
        nonlocal active_reads
        if path.parent.name == "active":
            active_reads += 1
        return original_read_record(path, *args, **kwargs)

    monkeypatch.setattr(maintenance_outbox, "_read_record", counted_read_record)

    # Every bounded max_scan=1 step (including the final step that completes the cycle)
    # must read at most 1 active descriptor, never rescanning all 25 slots.
    for step_idx in range(25):
        active_reads = 0
        selection = select_due_work(cfg, max_scan=1, include_idle_blocking=True)
        assert selection["descriptor"] is None
        assert selection["more"] is (step_idx < 24)
        assert active_reads == 1
    assert selection["idle_blocking"] is False

    # Aggregate idle-blocking and wait-summary queries must read 0 descriptor files.
    active_reads = 0
    assert has_idle_blocking_waiting_work(cfg) is False
    summary = project_wait_summary(cfg)
    assert summary["idle_blocking"] is False
    assert summary["next_due_at"] == future
    assert summary["has_runnable"] is False
    assert active_reads == 0


def test_l1_mixed_version_tolerance_for_legacy_queue_slots_and_cursor_without_new_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L1 rolling-upgrade compatibility (B10): old queue.json slots and old group_cancel cursors remain safe."""
    from qqtools.plugins.qexp.runtime.store import atomic_replace

    cfg = isolated_group(tmp_path, tail=0)
    submit(cfg, ["true"], group="experiment")
    operation_id = group_control(cfg, "experiment", "cancel")["cancellation_operation"]["operation_id"]
    gc_key = dict(kind="group_cancel", target_id=operation_id, work_generation=operation_id)
    monkeypatch.setattr(
        maintenance_full_audit,
        "create_invocation_ledger",
        lambda limit: InvocationLedger(semantic_item_limit=limit, clock_ns=lambda: 0),
    )

    # 1. Pre-existing group_cancel descriptor cursor without coverage_prefix / coverage_wait_retries
    #    (already waiting on membership_coverage_pending from an older version).
    current = read_work(cfg, **gc_key)
    assert current is not None
    legacy_cursor = {
        k: v for k, v in current["cursor"].items() if k not in {"coverage_prefix", "coverage_wait_retries"}
    }
    update_work(
        cfg,
        **gc_key,
        state="waiting",
        due_at="2000-01-01T00:00:00+00:00",
        retry_count=5,
        cursor=legacy_cursor,
        failure={"code": "membership_coverage_pending", "phase": current["phase"], "type": "TransientWait"},
        publish_activation=False,
    )
    res = _advance_target_operation(cfg, operation_id)
    after = read_work(cfg, **gc_key)
    assert res["maintenance_state"] == "waiting"
    assert after is not None
    # Upgraded reader recognizes the prior coverage failure and starts tracking coverage_wait_retries=2.
    assert after["cursor"]["coverage_wait_retries"] == 2

    # 2. Pre-existing queue.json active_slots written by an older version (only identity + filename, no state/due_at).
    avail = prepare_work(cfg, kind="availability", target_id="legacy-slot", work_generation="gen-1")
    queue_path = maintenance_outbox._state_path(cfg)
    raw_queue = read_json(queue_path)
    for pos_key, entry in raw_queue["maintenance_queue"]["active_slots"].items():
        raw_queue["maintenance_queue"]["active_slots"][pos_key] = {
            "identity": entry["identity"],
            "filename": entry["filename"],
        }
    atomic_replace(queue_path, raw_queue)
    _SELECT_CACHE.clear()

    # Conservative fail-closed behavior when state/due_at metadata is absent:
    # non-group_cancel slot is treated as idle_blocking=True and has_runnable=True.
    assert has_idle_blocking_waiting_work(cfg) is True
    summary = project_wait_summary(cfg)
    assert summary["idle_blocking"] is True
    assert summary["has_runnable"] is True
    # Subsequent selection refreshes slot metadata cleanly without error.
    selected = select_due_work(cfg, max_scan=4, include_idle_blocking=True)
    assert selected["descriptor"] is not None or selected["next_due_at"] is not None
    assert avail["identity"]["target_id"] == "legacy-slot"


def test_crash_between_descriptor_write_and_queue_update_fails_closed_and_repairs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B11: a crash after writing a mutated descriptor cannot leave present-but-stale slot metadata."""
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    future = (datetime.now(timezone.utc) + timedelta(seconds=120)).isoformat()
    prepared = prepare_work(cfg, kind="availability", target_id="crash-target", work_generation="gen-1")
    update_work(
        cfg,
        kind="availability",
        target_id=prepared["identity"]["target_id"],
        work_generation=prepared["identity"]["work_generation"],
        state="prepared",
        due_at=future,
        publish_activation=False,
    )
    assert has_idle_blocking_waiting_work(cfg) is False

    # Simulate a crash after the descriptor is updated from prepared -> pending (due now),
    # before the final queue.json metadata write completes.
    write_calls = 0
    original_write_queue = maintenance_outbox._write_queue_state_locked

    def crash_on_second_queue_write(*args, **kwargs):
        nonlocal write_calls
        write_calls += 1
        if write_calls == 2:
            raise OSError("simulated crash before final queue metadata commit")
        return original_write_queue(*args, **kwargs)

    monkeypatch.setattr(maintenance_outbox, "_write_queue_state_locked", crash_on_second_queue_write)
    with pytest.raises(OSError, match="simulated crash"):
        activate_work(cfg, prepared, publish_activation=False)

    # Restore normal queue writer; inspect persisted state after the simulated crash.
    monkeypatch.setattr(maintenance_outbox, "_write_queue_state_locked", original_write_queue)
    raw_queue = read_json(maintenance_outbox._state_path(cfg))["maintenance_queue"]
    slot_entry = raw_queue["active_slots"][str(prepared["queue_position"])]
    assert "state" not in slot_entry
    assert "due_at" not in slot_entry
    revision_after_crash = raw_queue["selection_revision"]

    # Fail-closed: absent metadata must treat non-group_cancel slot as idle-blocking and runnable.
    assert has_idle_blocking_waiting_work(cfg) is True
    summary = project_wait_summary(cfg)
    assert summary["idle_blocking"] is True
    assert summary["has_runnable"] is True

    # Subsequent select_due_work repairs slot metadata and bumps selection_revision.
    selected = select_due_work(cfg, max_scan=1, include_idle_blocking=True)
    assert selected["descriptor"] is not None
    assert selected["descriptor"]["state"] == "pending"
    repaired_queue = read_json(maintenance_outbox._state_path(cfg))["maintenance_queue"]
    assert repaired_queue["selection_revision"] > revision_after_crash
    repaired_slot = repaired_queue["active_slots"][str(prepared["queue_position"])]
    assert repaired_slot["state"] == "pending"
    assert isinstance(repaired_slot["due_at"], str)
