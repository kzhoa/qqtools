"""Fault-injection tests for commit_prepared_cancellation_locked across all 3 consumers."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.commands.group import create_group
from qqtools.plugins.qexp.commands.task import submit
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.runtime import execution_transitions
from qqtools.plugins.qexp.runtime.admission_contexts import LockedMutationContext, WriteHandle
from qqtools.plugins.qexp.runtime.attempt_supersession import supersede_active_attempt
from qqtools.plugins.qexp.runtime.execution_transitions import commit_prepared_cancellation_locked
from qqtools.plugins.qexp.runtime.gather import GATHER_WRITER_CAPABILITY, read_gather_slot, write_gather_slot
from qqtools.plugins.qexp.runtime.mutation_contracts import PublicationOutcome, TaskTransitionKind, TruthOutcome
from qqtools.plugins.qexp.runtime.mutation_coordinator import (
    MutationCoordinator,
    PreparedTransition,
    PublicationResult,
    TruthCommitResult,
)
from qqtools.plugins.qexp.runtime.paths import attempt_path, machine_path, machine_registration_path, shared_paths
from qqtools.plugins.qexp.runtime.project_activation import read_project_id
from qqtools.plugins.qexp.runtime.project_format import RANKED_QUEUE_CAPABILITY
from qqtools.plugins.qexp.runtime.ready_v3.store import list_dirty_markers, recover_dirty_markers
from qqtools.plugins.qexp.runtime.records import RECORD_SCHEMA_VERSION, AttemptRecord, TaskRecord, utc_now
from qqtools.plugins.qexp.runtime.scheduling_mutations import retire_task_scheduling
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.task_queue_controls import arm_task_gather
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.scheduling.offline_authority import cancel_task


def _make_cfg(tmp_path: Path, machine_name: str = "g1") -> RootConfig:
    return init_shared_root(
        (tmp_path / "proj" / ".qexp").resolve(),
        machine_name,
        runtime_root=(tmp_path / "machine" / machine_name).resolve(),
    )


def _register_machine(cfg: RootConfig, machine_name: str = "g1") -> None:
    now = datetime.now(timezone.utc)
    project_id = read_project_id(cfg.shared_root)
    if not machine_path(cfg.shared_root, machine_name).exists():
        init_shared_root(
            cfg.shared_root,
            machine_name,
            runtime_root=cfg.runtime_root.parent / machine_name,
        )
    atomic_replace(
        machine_registration_path(cfg.shared_root, machine_name),
        {
            "registration": {
                "version": 1,
                "project_id": project_id,
                "shared_root": str(cfg.shared_root),
                "machine_name": machine_name,
                "generation": "reg-gen-1",
                "runtime_instance_id": f"rt-{machine_name}",
                "runtime_root": str(cfg.runtime_root),
                "state": "eligible",
                "eligibility_expires_at": (now + timedelta(hours=1)).isoformat().replace("+00:00", "Z"),
                "recovery_prepared": True,
            }
        },
    )
    agent_path = shared_paths(cfg.shared_root)["machines"] / machine_name / "state" / "agent.json"
    policy: dict[str, Any] = {
        "visible_status": "available",
        "visible_gpu_ids": [0, 1],
        "draining_gpu_ids": [],
    }
    atomic_replace(
        agent_path,
        {
            "agent": {
                "machine_name": machine_name,
                "instance_id": f"inst-{machine_name}",
                "pid": 12345,
                "configured_mode": "active",
                "observed_state": "idle",
                "started_at": (now - timedelta(minutes=5)).isoformat().replace("+00:00", "Z"),
                "heartbeat_at": now.isoformat().replace("+00:00", "Z"),
                "heartbeat_interval_seconds": 10.0,
                "registration_generation": "reg-gen-1",
                "writer_capabilities": [RANKED_QUEUE_CAPABILITY, GATHER_WRITER_CAPABILITY],
                "gpu_policy": policy,
            }
        },
    )


def _prepare_queued_cancel(
    cfg: RootConfig, task: TaskRecord
) -> tuple[MutationCoordinator, LockedMutationContext, PreparedTransition]:
    before = TaskRecord.from_dict(task.to_dict())
    after = TaskRecord.from_dict(task.to_dict())
    after.state.update({"projection": "cancelled", "reason": "cancelled_by_user"})
    retire_task_scheduling(after)
    after.meta["revision"] += 1
    after.meta["updated_at"] = utc_now()
    locked_ctx = LockedMutationContext(cfg, lock_scope=(f"task:{task.task_id}",))
    coordinator = MutationCoordinator(cfg)
    plan = coordinator.plan_transition(
        WriteHandle(cfg),
        TaskTransitionKind.QUEUED_CANCELLATION,
        previous_tasks=[before],
        current_tasks=[after],
        expected_ready_gen={task.task_id: before.ready_generation},
    )
    prepared = coordinator.prepare_locked(
        locked_ctx,
        plan,
        before_tasks=[before],
        planned_after_tasks=[after],
    )
    return coordinator, locked_ctx, prepared


def test_commit_prepared_cancellation_validates_contract(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    task = submit(cfg, ["echo", "a"], requested_gpus=1)
    coordinator, locked_ctx, prepared = _prepare_queued_cancel(cfg, task)
    try:
        wrong_plan = coordinator.plan_transition(
            WriteHandle(cfg),
            TaskTransitionKind.ORDINARY_QUEUE_CONTROL,
            previous_tasks=[task],
            current_tasks=[task],
        )
        wrong_kind = PreparedTransition(
            plan=wrong_plan,
            op_id=prepared.op_id,
            policy=wrong_plan.policy,
            before_tasks=prepared.before_tasks,
            planned_after_tasks=prepared.planned_after_tasks,
        )
        with pytest.raises(ValueError, match="QUEUED_CANCELLATION"):
            commit_prepared_cancellation_locked(coordinator, locked_ctx, wrong_kind)

        empty_target = PreparedTransition(
            plan=prepared.plan,
            op_id=prepared.op_id,
            policy=prepared.policy,
            before_tasks=(),
            planned_after_tasks=(),
        )
        with pytest.raises(ValueError, match="exactly one task"):
            commit_prepared_cancellation_locked(coordinator, locked_ctx, empty_target)

        other = submit(cfg, ["echo", "b"], requested_gpus=1)
        mismatched = PreparedTransition(
            plan=prepared.plan,
            op_id=prepared.op_id,
            policy=prepared.policy,
            before_tasks=prepared.before_tasks,
            planned_after_tasks=(other,),
        )
        with pytest.raises(ValueError, match="must share task_id"):
            commit_prepared_cancellation_locked(coordinator, locked_ctx, mismatched)
    finally:
        coordinator.clear_intent(
            locked_ctx,
            prepared.op_id,
            TruthOutcome.DEFINITELY_NOT_COMMITTED,
            PublicationOutcome.NOT_PUBLISHED,
        )


def test_commit_prepared_cancellation_error_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_cfg(tmp_path)

    # Case 1: truth error > publication error > clear error
    task_truth = submit(cfg, ["echo", "truth"], requested_gpus=1)
    coordinator, locked_ctx, prepared = _prepare_queued_cancel(cfg, task_truth)
    truth_err = OSError("truth_write_failed")
    pub_err = RuntimeError("publication_failed")
    clear_err = OSError("clear_failed")
    monkeypatch.setattr(
        coordinator,
        "commit_truth",
        lambda *_a, **_k: TruthCommitResult(outcome=TruthOutcome.OUTCOME_UNKNOWN, error=truth_err),
    )
    monkeypatch.setattr(
        coordinator,
        "publish_locked",
        lambda *_a, **_k: PublicationResult(outcome=PublicationOutcome.UNKNOWN, error=pub_err),
    )
    monkeypatch.setattr(coordinator, "clear_intent", lambda *_a, **_k: (False, clear_err))
    with pytest.raises(OSError) as caught_truth:
        commit_prepared_cancellation_locked(coordinator, locked_ctx, prepared)
    assert caught_truth.value is truth_err

    # Case 2: truth committed + publication error + clear error -> publication error wins
    task_pub = submit(cfg, ["echo", "pub"], requested_gpus=1)
    coordinator2, locked_ctx2, prepared2 = _prepare_queued_cancel(cfg, task_pub)
    monkeypatch.setattr(
        coordinator2,
        "commit_truth",
        lambda *_a, **_k: TruthCommitResult(outcome=TruthOutcome.COMMITTED, error=None),
    )
    monkeypatch.setattr(
        coordinator2,
        "publish_locked",
        lambda *_a, **_k: PublicationResult(outcome=PublicationOutcome.UNKNOWN, error=pub_err),
    )
    monkeypatch.setattr(coordinator2, "clear_intent", lambda *_a, **_k: (False, clear_err))
    with pytest.raises(RuntimeError) as caught_pub:
        commit_prepared_cancellation_locked(coordinator2, locked_ctx2, prepared2)
    assert caught_pub.value is pub_err

    # Case 3: truth + publication succeeded + clear error -> clear error raised
    task_clear = submit(cfg, ["echo", "clear"], requested_gpus=1)
    coordinator3, locked_ctx3, prepared3 = _prepare_queued_cancel(cfg, task_clear)
    monkeypatch.setattr(
        coordinator3,
        "commit_truth",
        lambda *_a, **_k: TruthCommitResult(outcome=TruthOutcome.COMMITTED, error=None),
    )
    monkeypatch.setattr(
        coordinator3,
        "publish_locked",
        lambda *_a, **_k: PublicationResult(outcome=PublicationOutcome.PUBLISHED, error=None),
    )
    monkeypatch.setattr(coordinator3, "clear_intent", lambda *_a, **_k: (False, clear_err))
    with pytest.raises(OSError) as caught_clear:
        commit_prepared_cancellation_locked(coordinator3, locked_ctx3, prepared3)
    assert caught_clear.value is clear_err


def test_commit_prepared_cancellation_keyboard_interrupt_retains_dirty_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    task = submit(cfg, ["echo", "interrupt"], requested_gpus=1)
    coordinator, locked_ctx, prepared = _prepare_queued_cancel(cfg, task)
    interrupt = KeyboardInterrupt("truth_interrupted")

    def interrupt_truth(*_a, **_k):
        raise interrupt

    monkeypatch.setattr(coordinator, "commit_truth", interrupt_truth)
    with pytest.raises(KeyboardInterrupt) as caught:
        commit_prepared_cancellation_locked(coordinator, locked_ctx, prepared)
    assert caught.value is interrupt
    assert len(list_dirty_markers(cfg)) == 1
    assert recover_dirty_markers(cfg) == 1
    assert recover_dirty_markers(cfg) == 0


def test_cancel_task_gather_aba_preserves_newer_slot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_cfg(tmp_path)
    _register_machine(cfg, "g1")
    task_a = submit(cfg, ["echo", "a"], requested_gpus=1)
    task_b = submit(cfg, ["echo", "b"], requested_gpus=1)
    assert arm_task_gather(cfg, task_a.task_id, "g1")["counts"]["accepted"] == 1
    old_slot = read_gather_slot(cfg.shared_root, "g1")
    assert old_slot is not None

    original_retire = execution_transitions.retire_gather_sidecar_if_cleared
    newer_holder: dict[str, object] = {}

    def inject_aba_before_unlink(root_cfg, before_task, after_task, *, slot_lock_held=False):
        newer = replace(
            old_slot,
            gather_id="gth_0123456789abcdef",
            generation=old_slot.generation + 1,
            task_id=task_b.task_id,
        )
        write_gather_slot(root_cfg.shared_root, newer)
        newer_holder["slot"] = newer
        return original_retire(root_cfg, before_task, after_task, slot_lock_held=slot_lock_held)

    monkeypatch.setattr(
        execution_transitions,
        "retire_gather_sidecar_if_cleared",
        inject_aba_before_unlink,
    )
    cancelled = cancel_task(cfg, task_a.task_id)
    assert cancelled.state["projection"] == "cancelled"
    assert cancelled.gather_state is None
    assert read_gather_slot(cfg.shared_root, "g1") == newer_holder["slot"]


def _make_holder_bound_running_task(cfg: RootConfig) -> tuple[TaskRecord, AttemptRecord]:
    create_group(cfg, "grp", workers=["g1"])
    task = submit(cfg, ["echo", "run"], requested_gpus=1, group="grp")
    now = utc_now()
    attempt = AttemptRecord(
        attempt_id=f"{task.task_id}-attempt-1",
        task_id=task.task_id,
        attempt_number=1,
        machine_name="g1",
        reservation_id="res-1",
        assigned_gpus=[0],
        current_fencing_token=1,
        token_history=[1],
        phase="running",
        authority_mode="holder_bound",
        lease={"expires_at": None, "renewed_at": None, "clock_evidence": None},
        authorization={
            "launch_id": "launch-1",
            "authorized_at": now,
            "handoff_timeout_seconds": 60,
        },
        process={
            "wrapper_pid": 20001,
            "wrapper_start_time_ticks": 100,
            "process_group_id": 20002,
            "process_group_start_time_ticks": 101,
        },
        termination={"requested_at": None, "confirmed_at": None, "reason": None},
        result={"exit_code": None, "reason": None, "finished_at": None},
        timestamps={"claimed_at": now, "starting_at": now, "running_at": now},
        meta={
            "schema_version": RECORD_SCHEMA_VERSION,
            "revision": 1,
            "created_at": now,
            "updated_at": now,
            "updated_by": "g1",
        },
    )
    task.state = {"projection": "running", "reason": None}
    task.attempt_control["current_attempt_id"] = attempt.attempt_id
    task.attempt_control["current_attempt_number"] = 1
    task.attempt_control["next_attempt_number"] = 2
    task.claim_control["fencing_epoch"] = 1
    task.claim_control["active_claim"] = {
        "attempt_id": attempt.attempt_id,
        "attempt_number": 1,
        "machine_name": "g1",
        "reservation_id": "res-1",
        "fencing_token": 1,
        "launch_state": "running",
        "authority_mode": "holder_bound",
        "queue_origin": "ranked_v3",
        "launch_id": "launch-1",
        "launch_authorized_at": now,
        "launch_handoff_timeout_seconds": 60,
    }
    task.meta["revision"] += 1
    task.meta["updated_at"] = now
    save_task(cfg, task)
    atomic_replace(attempt_path(cfg.shared_root, task.task_id, 1), attempt.to_dict())
    return load_task(cfg, task.task_id), attempt


def test_attempt_supersession_cancel_interruption_and_replay_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    _register_machine(cfg, "g1")
    task, attempt = _make_holder_bound_running_task(cfg)

    interrupt = KeyboardInterrupt("publish_interrupted")

    def interrupt_publish(self, locked_ctx, prepared, truth_result):
        raise interrupt

    with monkeypatch.context() as patch:
        patch.setattr(MutationCoordinator, "publish_locked", interrupt_publish)
        with pytest.raises(KeyboardInterrupt) as caught:
            supersede_active_attempt(cfg, task.task_id, attempt.attempt_id, target_state="cancelled")
        assert caught.value is interrupt

    current = load_task(cfg, task.task_id)
    assert current.state["projection"] == "cancelled"
    assert current.state["reason"] == "attempt_superseded_by_cancel"
    assert current.claim_control["active_claim"] is None
    assert len(list_dirty_markers(cfg)) == 1
    assert recover_dirty_markers(cfg) == 1
    assert recover_dirty_markers(cfg) == 0

    replayed_task, replayed_event = supersede_active_attempt(
        cfg,
        task.task_id,
        attempt.attempt_id,
        target_state="cancelled",
    )
    assert replayed_event is None
    assert replayed_task.state["projection"] == "cancelled"
    assert load_task(cfg, task.task_id).meta["revision"] == current.meta["revision"]
