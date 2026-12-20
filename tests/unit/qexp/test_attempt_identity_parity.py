"""Additive parity characterization tests for current-attempt identity validation and supersession."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from qqtools.plugins.qexp import observer
from qqtools.plugins.qexp import task_list_observation as tlo
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.domain.attempt_invariants import validate_current_attempt_identity
from qqtools.plugins.qexp.layout import ensure_shared_layout
from qqtools.plugins.qexp.observer import CurrentObservationError
from qqtools.plugins.qexp.runtime.group_namespace import initialize_group_authority
from qqtools.plugins.qexp.runtime.group_working_set import initialize_index as initialize_group_index
from qqtools.plugins.qexp.runtime.paths import attempt_path, shared_paths, submission_path, task_path
from qqtools.plugins.qexp.runtime.project_format import (
    PROJECT_FORMAT_VERSION,
    RANKED_QUEUE_CAPABILITY,
    schema_version_path,
)
from qqtools.plugins.qexp.runtime.rank_authority import initialize_rank_authority
from qqtools.plugins.qexp.runtime.ready_v3 import ensure_ready_v3_initialized
from qqtools.plugins.qexp.runtime.records import AttemptRecord, TaskRecord, TaskSpec, utc_now
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.supersession import supersession_annotation, supersession_operation_id


def _make_project(tmp_path: Path, machine: str = "g1") -> RootConfig:
    project_root = tmp_path / "proj"
    shared_root = project_root / ".qexp"
    runtime_root = tmp_path / "runtime"
    shared_root.mkdir(parents=True, exist_ok=True)
    runtime_root.mkdir(parents=True, exist_ok=True)
    cfg = RootConfig(
        project_root=project_root, shared_root=shared_root, runtime_root=runtime_root, machine_name=machine
    )
    ensure_shared_layout(cfg)
    atomic_replace(
        schema_version_path(cfg),
        {
            "schema": {
                "name": "qexp-runtime",
                "version": PROJECT_FORMAT_VERSION,
                "minimum_reader_version": PROJECT_FORMAT_VERSION,
                "created_at": utc_now(),
                "required_capabilities": ["task-events-v2", RANKED_QUEUE_CAPABILITY],
            }
        },
    )
    atomic_replace(
        shared_paths(shared_root)["project"] / "identity.json",
        {"project": {"project_id": "0123456789abcdef", "shared_root": str(shared_root)}},
    )
    initialize_group_authority(shared_root, "0123456789abcdef")
    initialize_group_index(shared_root)
    initialize_rank_authority(cfg, min_rank=0, max_rank=0, revision=0)
    ensure_ready_v3_initialized(cfg)
    return cfg


def _save_task_and_submission(cfg: RootConfig, task: TaskRecord) -> None:
    op_id = task.submission_operation_id
    if op_id is not None:
        atomic_replace(
            submission_path(cfg.shared_root, op_id),
            {
                "submission": {
                    "operation_id": op_id,
                    "state": "committed",
                    "resolved_context": {"task_ids": [task.task_id]},
                }
            },
        )
    atomic_replace(task_path(cfg.shared_root, task.task_id), task.to_dict())


def _save_attempt(cfg: RootConfig, attempt: AttemptRecord) -> None:
    atomic_replace(attempt_path(cfg.shared_root, attempt.task_id, attempt.attempt_number), attempt.to_dict())


def _make_task(
    cfg: RootConfig,
    workdir: Path,
    task_id: str = "task-1",
    *,
    projection: str = "queued",
    attempt_number: int | None = None,
    attempt_id: str | None = None,
) -> TaskRecord:
    spec = TaskSpec(command=["echo", task_id], working_directory=str(workdir), requested_gpus=1, lane="gpu")
    task = TaskRecord.new_ranked(
        task_id=task_id,
        machine=cfg.machine_name,
        spec=spec,
        queue_rank=1,
        operation_id=f"sub_{task_id}",
    )
    task.state["projection"] = projection
    task.attempt_control["current_attempt_number"] = attempt_number
    task.attempt_control["current_attempt_id"] = attempt_id
    if attempt_number is not None:
        task.attempt_control["next_attempt_number"] = attempt_number + 1
    _save_task_and_submission(cfg, task)
    return task


def _make_running_pair(
    cfg: RootConfig,
    workdir: Path,
    task_id: str = "task-run",
    *,
    attempt_phase: str = "running",
    fencing_token: int = 1,
    reservation_id: str = "res-1",
) -> tuple[TaskRecord, AttemptRecord]:
    task = _make_task(
        cfg,
        workdir,
        task_id=task_id,
        projection="running",
        attempt_number=1,
        attempt_id=f"att_{task_id}_1",
    )
    task.claim_control["fencing_epoch"] = fencing_token
    task.claim_control["active_claim"] = {
        "attempt_id": f"att_{task_id}_1",
        "attempt_number": 1,
        "fencing_token": fencing_token,
        "machine_name": cfg.machine_name,
        "reservation_id": reservation_id,
        "authority_mode": "holder_bound",
    }
    _save_task_and_submission(cfg, task)

    attempt = AttemptRecord.claimed(
        task,
        cfg.machine_name,
        [0],
        reservation_id,
        fencing_token,
        authority_mode="holder_bound",
        clock_evidence=None,
        attempt_id=f"att_{task_id}_1",
    )
    attempt.attempt_number = 1
    attempt.phase = attempt_phase
    attempt.authorization["launch_id"] = "launch-1"
    attempt.process.update(wrapper_pid=100, wrapper_start_time_ticks=200)
    _save_attempt(cfg, attempt)
    return task, attempt


def _enrich_location(cfg: RootConfig, task: TaskRecord) -> dict:
    row = observer._task_view(task)
    return tlo.enrich_task_rows(cfg, (task,), (row,), ("location",))[0]


# ---------------------------------------------------------------------------
# 1. Queued task with current_attempt_id=None -> (None, None)
# ---------------------------------------------------------------------------


def test_queued_task_without_current_attempt_returns_none(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path)
    workdir = tmp_path / "work"
    workdir.mkdir()
    task = _make_task(cfg, workdir, task_id="t_queued", projection="queued", attempt_number=None, attempt_id=None)

    assert observer._read_current_attempt(cfg, task) == (None, None)
    assert tlo._read_attempt(cfg, task) == (None, None)

    inspected = observer.inspect_current_task(cfg, task.task_id)
    assert inspected["selected_attempt"] is None

    enriched = _enrich_location(cfg, task)
    assert enriched["location"]["observation_state"] == "absent"


# ---------------------------------------------------------------------------
# 2. Running task with consistent active_claim & attempt -> succeeds
# ---------------------------------------------------------------------------


def test_running_task_consistent_claim_and_attempt_succeeds(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path)
    workdir = tmp_path / "work"
    workdir.mkdir()
    task, attempt = _make_running_pair(cfg, workdir, task_id="t_run_ok")

    obs_att, obs_reason = observer._read_current_attempt(cfg, task)
    tlo_att, tlo_reason = tlo._read_attempt(cfg, task)
    assert obs_att is not None and obs_att.attempt_id == attempt.attempt_id and obs_reason is None
    assert tlo_att is not None and tlo_att.attempt_id == attempt.attempt_id and tlo_reason is None

    inspected = observer.inspect_current_task(cfg, task.task_id)
    assert inspected["selected_attempt"] is not None
    assert inspected["selected_attempt"]["attempt_id"] == attempt.attempt_id

    enriched = _enrich_location(cfg, task)
    assert enriched["location"]["observation_state"] == "available"
    assert enriched["location"]["machine_name"] == cfg.machine_name


# ---------------------------------------------------------------------------
# 3. Running task with mismatched fencing_token, machine_name, attempt_id, or attempt.phase
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field", ["fencing_token", "machine_name", "attempt_id", "attempt_phase"])
def test_running_task_claim_mismatches_reject_in_both_observers(tmp_path: Path, field: str) -> None:
    cfg = _make_project(tmp_path)
    workdir = tmp_path / "work"
    workdir.mkdir()
    task, attempt = _make_running_pair(cfg, workdir, task_id=f"t_mismatch_{field}")

    if field == "fencing_token":
        task.claim_control["active_claim"]["fencing_token"] = 999
    elif field == "machine_name":
        task.claim_control["active_claim"]["machine_name"] = "other_machine"
    elif field == "attempt_id":
        task.claim_control["active_claim"]["attempt_id"] = "att_other"
    elif field == "attempt_phase":
        attempt.phase = "succeeded"
        _save_attempt(cfg, attempt)
    _save_task_and_submission(cfg, task)

    with pytest.raises(CurrentObservationError):
        observer._read_current_attempt(cfg, task)
    with pytest.raises(CurrentObservationError):
        observer.inspect_current_task(cfg, task.task_id)

    assert tlo._read_attempt(cfg, task) == (None, "identity_mismatch")
    enriched = _enrich_location(cfg, task)
    assert enriched["location"]["observation_state"] == "unavailable"
    assert enriched["location"]["reason"] == "identity_mismatch"


# ---------------------------------------------------------------------------
# 4. Running task with attempt.phase == "claimed" and mismatched reservation_id
# ---------------------------------------------------------------------------


def test_running_claimed_reservation_id_mismatch_diverges_between_observers(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path)
    workdir = tmp_path / "work"
    workdir.mkdir()
    task, attempt = _make_running_pair(
        cfg,
        workdir,
        task_id="t_claimed_res",
        attempt_phase="claimed",
        reservation_id="res-claim",
    )
    attempt.reservation_id = "res-different"
    _save_attempt(cfg, attempt)

    # observer._read_current_attempt does NOT check reservation_id -> accepts
    obs_att, obs_reason = observer._read_current_attempt(cfg, task)
    assert obs_att is not None and obs_att.attempt_id == attempt.attempt_id and obs_reason is None
    inspected = observer.inspect_current_task(cfg, task.task_id)
    assert inspected["selected_attempt"]["attempt_id"] == attempt.attempt_id

    # task_list_observation._read_attempt DOES check reservation_id when phase == "claimed" -> rejects
    assert tlo._read_attempt(cfg, task) == (None, "identity_mismatch")
    enriched = _enrich_location(cfg, task)
    assert enriched["location"]["reason"] == "identity_mismatch"


# ---------------------------------------------------------------------------
# 5. Attemptless terminal task (projection="cancelled", current_attempt_id=None, current_attempt_number=None)
# ---------------------------------------------------------------------------


def test_attemptless_terminal_task_diverges_between_observers(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path)
    workdir = tmp_path / "work"
    workdir.mkdir()
    task = _make_task(
        cfg,
        workdir,
        task_id="t_term_no_att",
        projection="cancelled",
        attempt_number=None,
        attempt_id=None,
    )

    assert tlo._read_attempt(cfg, task) == (None, None)
    enriched = _enrich_location(cfg, task)
    assert enriched["location"]["observation_state"] == "absent"

    assert observer._read_current_attempt(cfg, task) == (None, "identity_mismatch")
    inspected = observer.inspect_current_task(cfg, task.task_id)
    assert inspected["selected_attempt"] is None
    assert inspected["observation_state"] == "unavailable"
    assert inspected["observation_reason"] == "identity_mismatch"


# ---------------------------------------------------------------------------
# 6. Cleanup task -> task_list_observation returns (None, "cleanup")
# ---------------------------------------------------------------------------


def test_cleanup_task_returns_cleanup_in_task_list_observation(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path)
    workdir = tmp_path / "work"
    workdir.mkdir()
    task = _make_task(cfg, workdir, task_id="t_cleanup", projection="queued", attempt_number=None, attempt_id=None)
    task.control["cleanup_state"] = "pending"
    _save_task_and_submission(cfg, task)

    assert tlo._read_attempt(cfg, task) == (None, "cleanup")
    enriched = _enrich_location(cfg, task)
    assert enriched["location"]["observation_state"] == "unavailable"
    assert enriched["location"]["reason"] == "cleanup"


# ---------------------------------------------------------------------------
# 7. Superseded cancelled terminal task with detached running Attempt -> BOTH accept
# ---------------------------------------------------------------------------


def test_superseded_cancelled_task_with_running_attempt_accepted_by_both(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path)
    workdir = tmp_path / "work"
    workdir.mkdir()

    task = _make_task(
        cfg,
        workdir,
        task_id="t_superseded",
        projection="cancelled",
        attempt_number=1,
        attempt_id="att_old_1",
    )
    task.claim_control["fencing_epoch"] = 2
    task.claim_control["active_claim"] = None

    attempt = AttemptRecord.claimed(
        task,
        cfg.machine_name,
        [0],
        "res_old_1",
        1,
        authority_mode="holder_bound",
        clock_evidence=None,
        attempt_id="att_old_1",
    )
    attempt.attempt_number = 1
    attempt.phase = "running"

    op_id = supersession_operation_id(task.task_id, attempt.attempt_id, 1, 0)
    receipt = {
        "operation_id": op_id,
        "task_id": task.task_id,
        "operator_machine": cfg.machine_name,
        "timestamp": utc_now(),
        "source_task_revision": 0,
        "old_machine": cfg.machine_name,
        "attempt_id": attempt.attempt_id,
        "attempt_number": 1,
        "fencing_token": 1,
        "reservation_id": "res_old_1",
        "last_observation": {"phase": "running"},
        "observation_uncertain": True,
        "duplicate_risk_acknowledged": True,
        "terminate_old_process": False,
        "target_state": "cancelled",
    }
    # Point attempt_control.current_attempt_id to a different id or keep current_attempt_number=1?
    # Note: has_superseded_ownership requires task.attempt_control["current_attempt_id"] != attempt.attempt_id,
    # while _read_current_attempt / _read_attempt require current_id == None when current_id != attempt.attempt_id
    # for a terminal task!
    task.attempt_control["current_attempt_id"] = None
    task.attempt_control["current_attempt_number"] = 1
    task.attempt_control["last_supersession"] = receipt

    attempt.authorization["ownership_superseded"] = supersession_annotation(receipt)
    attempt.authorization["supersession_receipt"] = receipt

    _save_task_and_submission(cfg, task)
    _save_attempt(cfg, attempt)

    obs_att, obs_reason = observer._read_current_attempt(cfg, task)
    tlo_att, tlo_reason = tlo._read_attempt(cfg, task)
    assert obs_att is not None and obs_att.attempt_id == attempt.attempt_id and obs_reason is None
    assert tlo_att is not None and tlo_att.attempt_id == attempt.attempt_id and tlo_reason is None

    inspected = observer.inspect_current_task(cfg, task.task_id)
    assert inspected["selected_attempt"]["attempt_id"] == attempt.attempt_id


# ---------------------------------------------------------------------------
# 8. Terminal task with running Attempt WITHOUT valid supersession receipt -> rejected
# ---------------------------------------------------------------------------


def test_terminal_task_with_running_attempt_without_supersession_rejected(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path)
    workdir = tmp_path / "work"
    workdir.mkdir()

    task = _make_task(
        cfg,
        workdir,
        task_id="t_term_nosup",
        projection="cancelled",
        attempt_number=1,
        attempt_id="att_term_1",
    )
    attempt = AttemptRecord.claimed(
        task,
        cfg.machine_name,
        [0],
        "res-1",
        1,
        authority_mode="holder_bound",
        clock_evidence=None,
        attempt_id="att_term_1",
    )
    attempt.attempt_number = 1
    attempt.phase = "running"
    _save_attempt(cfg, attempt)

    with pytest.raises(CurrentObservationError):
        observer._read_current_attempt(cfg, task)
    with pytest.raises(CurrentObservationError):
        observer.inspect_current_task(cfg, task.task_id)

    assert tlo._read_attempt(cfg, task) == (None, "identity_mismatch")
    enriched = _enrich_location(cfg, task)
    assert enriched["location"]["reason"] == "identity_mismatch"


# ---------------------------------------------------------------------------
# 9. Blocked / queued task with current_attempt_id set
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("projection", ["blocked", "queued"])
@pytest.mark.parametrize(
    "attempt_phase,expected_valid",
    [
        ("claimed", True),
        ("starting", True),
        ("running", True),
        ("succeeded", False),
        ("failed", False),
        ("cancelled", False),
    ],
)
def test_blocked_or_queued_task_with_current_attempt_id(
    tmp_path: Path, projection: str, attempt_phase: str, expected_valid: bool
) -> None:
    cfg = _make_project(tmp_path)
    workdir = tmp_path / "work"
    workdir.mkdir()

    task = _make_task(
        cfg,
        workdir,
        task_id=f"t_{projection}_{attempt_phase}",
        projection=projection,
        attempt_number=1,
        attempt_id="att_1",
    )
    attempt = AttemptRecord.claimed(
        task,
        cfg.machine_name,
        [0],
        "res-1",
        1,
        authority_mode="holder_bound",
        clock_evidence=None,
        attempt_id="att_1",
    )
    attempt.attempt_number = 1
    attempt.phase = attempt_phase
    _save_attempt(cfg, attempt)

    obs_att, obs_reason = observer._read_current_attempt(cfg, task)
    tlo_att, tlo_reason = tlo._read_attempt(cfg, task)
    if expected_valid:
        assert obs_att is not None and obs_att.attempt_id == "att_1" and obs_reason is None
        assert tlo_att is not None and tlo_att.attempt_id == "att_1" and tlo_reason is None
    else:
        assert (obs_att, obs_reason) == (None, "identity_mismatch")
        assert (tlo_att, tlo_reason) == (None, "identity_mismatch")


# ---------------------------------------------------------------------------
# 10. Attempt identity mismatches (task_id, attempt_number, attempt_id)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mismatch_field", ["task_id", "attempt_number", "attempt_id"])
def test_attempt_identity_mismatches_rejected(tmp_path: Path, mismatch_field: str) -> None:
    cfg = _make_project(tmp_path)
    workdir = tmp_path / "work"
    workdir.mkdir()

    task, attempt = _make_running_pair(cfg, workdir, task_id=f"t_id_{mismatch_field}")
    if mismatch_field == "task_id":
        attempt.task_id = "wrong_task_id"
    elif mismatch_field == "attempt_number":
        attempt.attempt_number = 99
    elif mismatch_field == "attempt_id":
        attempt.attempt_id = "wrong_attempt_id"
    # Save directly under the expected path (task.task_id, 1) to bypass attempt_log_write_guard
    # so the file is loaded and identity-checked by the observers.
    target = attempt_path(cfg.shared_root, task.task_id, 1)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(attempt.to_dict()), encoding="utf-8")

    with pytest.raises(CurrentObservationError):
        observer._read_current_attempt(cfg, task)
    with pytest.raises(CurrentObservationError):
        observer.inspect_current_task(cfg, task.task_id)

    assert tlo._read_attempt(cfg, task) == (None, "identity_mismatch")
    enriched = _enrich_location(cfg, task)
    assert enriched["location"]["reason"] == "identity_mismatch"


# ---------------------------------------------------------------------------
# 11. Direct unit tests for domain.attempt_invariants.validate_current_attempt_identity
# ---------------------------------------------------------------------------


def test_validate_current_attempt_identity_direct_cases(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path)
    workdir = tmp_path / "work"
    workdir.mkdir()
    task, attempt = _make_running_pair(
        cfg,
        workdir,
        task_id="t_direct",
        attempt_phase="claimed",
        reservation_id="res-claim",
    )

    # Mismatched task_id / attempt_number / current_number
    bad_task_att = AttemptRecord.from_dict(attempt.to_dict())
    bad_task_att.task_id = "other"
    assert validate_current_attempt_identity(task, bad_task_att, current_number=1) == (
        False,
        "attempt_identity_mismatch",
    )
    assert validate_current_attempt_identity(task, attempt, current_number=2) == (
        False,
        "attempt_identity_mismatch",
    )
    bad_num_att = AttemptRecord.from_dict(attempt.to_dict())
    bad_num_att.attempt_number = True  # type: ignore[assignment]
    assert validate_current_attempt_identity(task, bad_num_att, current_number=1) == (
        False,
        "attempt_identity_mismatch",
    )

    # Mismatched current_attempt_id
    bad_id_att = AttemptRecord.from_dict(attempt.to_dict())
    bad_id_att.attempt_id = "att_wrong"
    assert validate_current_attempt_identity(task, bad_id_att, current_number=1) == (
        False,
        "attempt_id_mismatch",
    )

    # Running: reservation_id mismatch only rejected when require_claimed_reservation_match=True and phase=="claimed"
    res_mismatch_att = AttemptRecord.from_dict(attempt.to_dict())
    res_mismatch_att.reservation_id = "res-other"
    assert validate_current_attempt_identity(
        task, res_mismatch_att, current_number=1, require_claimed_reservation_match=False
    ) == (True, None)
    assert validate_current_attempt_identity(
        task, res_mismatch_att, current_number=1, require_claimed_reservation_match=True
    ) == (False, "active_claim_attempt_mismatch")

    # Terminal projections: matching, mismatched, superseded cancelled vs non-cancelled
    task.state["projection"] = "cancelled"
    assert validate_current_attempt_identity(task, attempt, current_number=1, is_superseded=False) == (
        False,
        "terminal_phase_mismatch",
    )
    assert validate_current_attempt_identity(task, attempt, current_number=1, is_superseded=True) == (
        True,
        "superseded_terminal",
    )
    task.state["projection"] = "failed"
    assert validate_current_attempt_identity(task, attempt, current_number=1, is_superseded=True) == (
        False,
        "terminal_phase_mismatch",
    )
    failed_att = AttemptRecord.from_dict(attempt.to_dict())
    failed_att.phase = "failed"
    assert validate_current_attempt_identity(task, failed_att, current_number=1) == (True, None)

    # Blocked without current_attempt_id or unknown projection -> identity_mismatch
    task.state["projection"] = "blocked"
    task.attempt_control["current_attempt_id"] = None
    assert validate_current_attempt_identity(task, attempt, current_number=1) == (False, "identity_mismatch")
    task.state["projection"] = "unknown_state"
    assert validate_current_attempt_identity(task, attempt, current_number=1) == (False, "identity_mismatch")


def test_validate_current_attempt_identity_lazy_is_superseded_callable(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path)
    workdir = tmp_path / "work"
    workdir.mkdir()
    task, attempt = _make_running_pair(cfg, workdir, task_id="t_lazy", attempt_phase="running")
    task.state["projection"] = "cancelled"

    calls = 0

    def _superseded_true() -> bool:
        nonlocal calls
        calls += 1
        return True

    def _superseded_false() -> bool:
        nonlocal calls
        calls += 1
        return False

    # Mismatched task_id / attempt_number / attempt_id must NOT evaluate callable is_superseded
    bad_task_att = AttemptRecord.from_dict(attempt.to_dict())
    bad_task_att.task_id = "other"
    assert validate_current_attempt_identity(task, bad_task_att, current_number=1, is_superseded=_superseded_true) == (
        False,
        "attempt_identity_mismatch",
    )
    assert validate_current_attempt_identity(task, attempt, current_number=2, is_superseded=_superseded_true) == (
        False,
        "attempt_identity_mismatch",
    )
    bad_id_att = AttemptRecord.from_dict(attempt.to_dict())
    bad_id_att.attempt_id = "att_wrong"
    assert validate_current_attempt_identity(task, bad_id_att, current_number=1, is_superseded=_superseded_true) == (
        False,
        "attempt_id_mismatch",
    )
    assert calls == 0

    # Non-cancelled terminal projection must NOT evaluate callable is_superseded
    task.state["projection"] = "failed"
    assert validate_current_attempt_identity(task, attempt, current_number=1, is_superseded=_superseded_true) == (
        False,
        "terminal_phase_mismatch",
    )
    assert calls == 0

    # Cancelled projection with valid identity and non-cancelled phase DOES evaluate callable is_superseded
    task.state["projection"] = "cancelled"
    assert validate_current_attempt_identity(task, attempt, current_number=1, is_superseded=_superseded_true) == (
        True,
        "superseded_terminal",
    )
    assert calls == 1
    assert validate_current_attempt_identity(task, attempt, current_number=1, is_superseded=_superseded_false) == (
        False,
        "terminal_phase_mismatch",
    )
    assert calls == 2


def test_cancelled_identity_mismatch_skips_superseded_ownership_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_project(tmp_path)
    workdir = tmp_path / "work"
    workdir.mkdir()

    calls = 0

    def _fail_if_called(*_args: object, **_kwargs: object) -> bool:
        nonlocal calls
        calls += 1
        raise AssertionError("has_superseded_ownership must not be called before Attempt identity checks pass")

    monkeypatch.setattr(observer, "has_superseded_ownership", _fail_if_called)
    monkeypatch.setattr(tlo, "has_superseded_ownership", _fail_if_called)

    # Case 1: cancelled task, non-cancelled attempt phase, mismatched task_id
    task1, attempt1 = _make_running_pair(cfg, workdir, task_id="t_bad_tid", attempt_phase="running")
    task1.state["projection"] = "cancelled"
    _save_task_and_submission(cfg, task1)
    attempt1.task_id = "t_other"
    attempt_path(cfg.shared_root, task1.task_id, 1).write_text(json.dumps(attempt1.to_dict()), encoding="utf-8")

    with pytest.raises(CurrentObservationError):
        observer._read_current_attempt(cfg, task1)
    assert tlo._read_attempt(cfg, task1) == (None, "identity_mismatch")
    assert calls == 0

    # Case 2: cancelled task, non-cancelled attempt phase, mismatched attempt_id
    task2, attempt2 = _make_running_pair(cfg, workdir, task_id="t_bad_aid", attempt_phase="running")
    task2.state["projection"] = "cancelled"
    _save_task_and_submission(cfg, task2)
    attempt2.attempt_id = "att_wrong_id"
    _save_attempt(cfg, attempt2)

    with pytest.raises(CurrentObservationError):
        observer._read_current_attempt(cfg, task2)
    assert tlo._read_attempt(cfg, task2) == (None, "identity_mismatch")
    assert calls == 0
