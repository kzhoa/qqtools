from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp.commands import batch_mutations
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.layout import project_id
from qqtools.plugins.qexp.runtime.observation.api import ObservationError
from qqtools.plugins.qexp.runtime.records import AttemptRecord, TaskRecord, TaskSpec
from qqtools.plugins.qexp.scheduling.offline_authority import ConditionalMutationSkipped


def _cfg(tmp_path: Path) -> RootConfig:
    return RootConfig(tmp_path / ".qexp", tmp_path, "gpu-1", tmp_path / "runtime")


def _failed_pair() -> tuple[TaskRecord, AttemptRecord]:
    task = TaskRecord.new_ranked(task_id="task-1", machine="gpu-1", spec=TaskSpec(["true"], "/tmp", 1), queue_rank=1)
    task.state.update({"projection": "failed", "reason": None})
    task.attempt_control.update(
        current_attempt_number=1,
        current_attempt_id="attempt-1",
        next_attempt_number=2,
    )
    attempt = AttemptRecord.claimed(
        task,
        "gpu-1",
        [0],
        "reservation-1",
        1,
        authority_mode="holder_bound",
        clock_evidence=None,
        attempt_id="attempt-1",
    )
    attempt.phase = "failed"
    return task, attempt


def _frozen_target(cfg: RootConfig, task: TaskRecord) -> batch_mutations.FrozenTaskTarget:
    return batch_mutations.FrozenTaskTarget(
        task_id=task.task_id,
        project_id=project_id(cfg.shared_root),
        expected_revision=task.meta["revision"],
        expected_projection=task.state["projection"],
        expected_attempt_id=task.attempt_control["current_attempt_id"],
        expected_attempt_number=task.attempt_control["current_attempt_number"],
        expected_has_active_claim=False,
    )


def test_freeze_task_rejects_embedded_task_id_mismatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    embedded = TaskRecord.new_ranked(
        task_id="embedded-task", machine="gpu-1", spec=TaskSpec(["true"], "/tmp", 1), queue_rank=1
    )
    monkeypatch.setattr(batch_mutations, "load_task", lambda _cfg, _task_id: embedded)

    with pytest.raises(ObservationError, match="record contains Task ID 'embedded-task'"):
        batch_mutations._freeze_task(cfg, project_id(cfg.shared_root), "requested-task")


@pytest.mark.parametrize("mismatch", ["task_number", "task_id", "attempt_number", "attempt_id", "attempt_task_id"])
def test_guarded_retry_rejects_frozen_attempt_identity_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mismatch: str,
) -> None:
    cfg = _cfg(tmp_path)
    task, attempt = _failed_pair()
    target = _frozen_target(cfg, task)
    current_task = TaskRecord.from_dict(task.to_dict())
    current_attempt = AttemptRecord.from_dict(attempt.to_dict())

    if mismatch == "task_number":
        current_task.attempt_control["current_attempt_number"] = 2
    elif mismatch == "task_id":
        current_task.attempt_control["current_attempt_id"] = "attempt-2"
    elif mismatch == "attempt_number":
        current_attempt.attempt_number = 2
    elif mismatch == "attempt_id":
        current_attempt.attempt_id = "attempt-2"
    else:
        current_attempt.task_id = "other-task"

    def retry_stub(_cfg, _task_id, *, expected_check):
        reason = expected_check(current_task, current_attempt)
        raise ConditionalMutationSkipped(reason)

    monkeypatch.setattr(batch_mutations.task_commands, "retry", retry_stub)
    payload, exit_code = batch_mutations.execute_guarded_retry(cfg, [target])

    assert exit_code == 1
    assert payload["accepted"] == []
    assert payload["skipped"] == [{"task_id": "task-1", "reason": "state_changed_since_preview"}]


@pytest.mark.parametrize("field", ["task_id", "attempt_number", "attempt_id"])
def test_guarded_cancel_rechecks_frozen_attempt_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    field: str,
) -> None:
    cfg = _cfg(tmp_path)
    task, _attempt = _failed_pair()
    task.state.update({"projection": "queued", "reason": None})
    target = _frozen_target(cfg, task)
    current_task = TaskRecord.from_dict(task.to_dict())
    if field == "task_id":
        current_task.task_id = "other-task"
    elif field == "attempt_number":
        current_task.attempt_control["current_attempt_number"] = 2
    else:
        current_task.attempt_control["current_attempt_id"] = "attempt-2"

    def cancel_stub(_cfg, _task_id, **kwargs):
        reason = kwargs["expected_check"](current_task)
        raise ConditionalMutationSkipped(reason)

    monkeypatch.setattr(batch_mutations, "cancel_task", cancel_stub)
    payload, exit_code = batch_mutations.execute_guarded_cancel(
        cfg,
        SimpleNamespace(reservation_root=tmp_path),
        [target],
    )

    assert exit_code == 1
    assert payload["accepted"] == []
    assert payload["skipped"] == [{"task_id": "task-1", "reason": "state_changed_since_preview"}]


@pytest.mark.parametrize("observation_failure", [False, True])
def test_guarded_retry_mixed_results_keep_exit_precedence(tmp_path, monkeypatch, observation_failure):
    from dataclasses import replace

    from qqtools.plugins.qexp.commands.retry_outcome import _RetryCommittedWithIndexError

    cfg = _cfg(tmp_path)
    target = _frozen_target(cfg, _failed_pair()[0])
    targets = [replace(target, task_id=name) for name in ("committed", "stale", "failed", "normal")]

    def retry_stub(_cfg, task_id, *, expected_check):
        if task_id == "committed":
            raise _RetryCommittedWithIndexError
        if task_id == "stale":
            raise ConditionalMutationSkipped("state_changed_since_preview")
        if task_id == "failed":
            if observation_failure:
                raise ObservationError("unavailable", "read failed")
            raise OSError("unknown")

    monkeypatch.setattr(batch_mutations.task_commands, "retry", retry_stub)
    result, code = batch_mutations.execute_guarded_retry(cfg, targets, is_bulk=True)
    assert code == (6 if observation_failure else 1)
    assert result["accepted"] == [
        {"task_id": "committed", "reason": "queued_next_attempt_index_recovery"},
        {"task_id": "normal", "reason": "queued_next_attempt"},
    ]
    assert result["skipped"] == [{"task_id": "stale", "reason": "state_changed_since_preview"}]
    assert result["failed"] == [{"task_id": "failed", "reason": "unavailable" if observation_failure else "unknown"}]
