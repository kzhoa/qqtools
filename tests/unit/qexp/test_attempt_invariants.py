"""Unit tests for pure claim, attempt, fencing, and process-identity invariants."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from qqtools.plugins.qexp.domain.attempt_invariants import (
    attempt_matches_identity,
    bounded_lease_is_current,
    claim_matches_attempt_identity,
    claim_matches_launch_envelope,
    has_termination_request,
    has_valid_authority_mode,
    is_cleanup_pending_on_task,
    is_terminal_task_attempt_pair,
    offer_matches_claim_candidate,
    process_identity_fields_match,
    valid_utc_timestamp,
    validate_launch_claim_identity,
)
from qqtools.plugins.qexp.runtime.records import AttemptRecord, TaskRecord, TaskSpec


def _sample_task() -> TaskRecord:
    return TaskRecord.new_ranked(
        task_id="task00000001",
        machine="gpu-1",
        spec=TaskSpec(command=["echo", "ok"], working_directory="/tmp", requested_gpus=1),
        queue_rank=1,
    )


def _sample_attempt(task: TaskRecord, *, authority_mode: str = "bounded_lease") -> AttemptRecord:
    return AttemptRecord.claimed(
        task,
        "gpu-1",
        [0],
        "res-1",
        1,
        authority_mode=authority_mode,
        clock_evidence=None,
        lease_seconds=120,
        attempt_id="task00000001-attempt-1",
    )


def test_valid_utc_timestamp_accepts_z_and_utc_offset_only() -> None:
    assert valid_utc_timestamp("2026-12-09T12:00:00Z")
    assert valid_utc_timestamp("2026-12-09T12:00:00+00:00")
    assert not valid_utc_timestamp("2026-12-09T12:00:00")
    assert not valid_utc_timestamp("2026-12-09T12:00:00+02:00")
    assert not valid_utc_timestamp("")
    assert not valid_utc_timestamp(None)
    assert not valid_utc_timestamp("x" * 41)


def test_bounded_lease_is_current_accounts_for_holder_bound() -> None:
    task = _sample_task()
    attempt = _sample_attempt(task)
    now = datetime(2026, 12, 9, 12, 0, 0, tzinfo=timezone.utc)
    expiry = (now + timedelta(seconds=30)).isoformat().replace("+00:00", "Z")
    attempt.lease["expires_at"] = expiry
    claim = {"lease_expires_at": expiry, "clock_error_bound_seconds": 5.0}

    assert bounded_lease_is_current(claim, attempt, now_utc=now)
    assert not bounded_lease_is_current(
        {"lease_expires_at": expiry, "clock_error_bound_seconds": 30.0},
        attempt,
        now_utc=now,
    )
    assert not bounded_lease_is_current(
        {"lease_expires_at": expiry, "clock_error_bound_seconds": -1.0},
        attempt,
        now_utc=now,
    )
    assert not bounded_lease_is_current(
        {"lease_expires_at": expiry, "clock_error_bound_seconds": True},
        attempt,
        now_utc=now,
    )
    assert not bounded_lease_is_current(
        {"lease_expires_at": "2026-12-09T12:05:00Z", "clock_error_bound_seconds": 0.0},
        attempt,
        now_utc=now,
    )


def test_validate_launch_claim_identity_enforces_exact_contract() -> None:
    valid = {
        "task_id": "task00000001",
        "attempt_id": "task00000001-attempt-1",
        "attempt_number": 1,
        "fencing_token": 1,
        "reservation_id": "res-1",
    }
    assert validate_launch_claim_identity(valid) == valid

    for bad in (
        {**valid, "extra": 1},
        {**valid, "attempt_number": True},
        {**valid, "fencing_token": 0},
        {**valid, "attempt_id": "task00000001-attempt-2"},
        "not-a-mapping",
    ):
        with pytest.raises(ValueError):
            validate_launch_claim_identity(bad)


def test_claim_and_attempt_identity_predicates() -> None:
    task = _sample_task()
    attempt = _sample_attempt(task)
    claim = {
        "attempt_id": attempt.attempt_id,
        "attempt_number": 1,
        "fencing_token": 1,
        "machine_name": "gpu-1",
        "reservation_id": "res-1",
        "authority_mode": "bounded_lease",
        "launch_id": "launch-1",
        "launch_state": "starting",
    }
    task.attempt_control["current_attempt_id"] = attempt.attempt_id
    task.attempt_control["current_attempt_number"] = 1
    task.claim_control["active_claim"] = claim

    assert claim_matches_attempt_identity(
        task,
        claim,
        task_id=task.task_id,
        attempt_id=attempt.attempt_id,
        attempt_number=1,
        fencing_token=1,
        machine_name="gpu-1",
        reservation_id="res-1",
        require_reservation_id=True,
    )
    assert not claim_matches_attempt_identity(
        task,
        claim,
        task_id=task.task_id,
        attempt_id=attempt.attempt_id,
        attempt_number=1,
        fencing_token=2,
        machine_name="gpu-1",
    )
    assert attempt_matches_identity(
        attempt,
        task_id=task.task_id,
        attempt_id=attempt.attempt_id,
        attempt_number=1,
        fencing_token=1,
        machine_name="gpu-1",
        reservation_id="res-1",
        require_reservation_id=True,
    )
    assert not attempt_matches_identity(
        attempt,
        task_id=task.task_id,
        attempt_id=attempt.attempt_id,
        attempt_number=1,
        fencing_token=1,
        machine_name="gpu-2",
    )
    assert has_valid_authority_mode(claim, attempt)
    assert claim_matches_launch_envelope(
        claim,
        attempt_id=attempt.attempt_id,
        fencing_token=1,
        launch_id="launch-1",
        machine_name="gpu-1",
    )
    assert not claim_matches_launch_envelope(
        {**claim, "launch_state": "claimed"},
        attempt_id=attempt.attempt_id,
        fencing_token=1,
        launch_id="launch-1",
        machine_name="gpu-1",
    )


def test_process_identity_termination_cleanup_and_terminal_pair_predicates() -> None:
    task = _sample_task()
    attempt = _sample_attempt(task)
    attempt.process = {
        "wrapper_pid": 100,
        "wrapper_start_time_ticks": 10,
        "process_group_id": 200,
        "process_group_start_time_ticks": 20,
    }
    assert process_identity_fields_match(attempt, {"process_group_id": 200})
    assert not process_identity_fields_match(attempt, {"process_group_id": 201})

    claim: dict[str, object] = {}
    assert not has_termination_request(task, claim, attempt)
    assert not is_cleanup_pending_on_task(task)
    task.control["terminate_running"] = True
    assert has_termination_request(task, claim, attempt)
    task.control["cleanup_state"] = "pending"
    assert is_cleanup_pending_on_task(task)

    task.state.update({"projection": "succeeded", "reason": "completed"})
    task.attempt_control["current_attempt_id"] = None
    task.attempt_control["current_attempt_number"] = 1
    task.claim_control["active_claim"] = None
    attempt.phase = "succeeded"
    attempt.result["reason"] = "completed"
    assert is_terminal_task_attempt_pair(task, attempt, 1, require_matching_termination_result=True)
    attempt.phase = "failed"
    assert not is_terminal_task_attempt_pair(task, attempt, 1)


def test_offer_matches_claim_candidate() -> None:
    candidate = {
        "task_id": "task00000001",
        "lane": "gpu",
        "attempt_id": "task00000001-attempt-1",
        "attempt_number": 1,
        "fencing_token": 1,
        "group_name": "grp",
        "group_dispatch_epoch": 2,
        "group_worker_set_epoch": 3,
        "worker_state_epoch": 4,
        "worker_scheduling_role": "borrow",
        "gpu_limit_gpus": 2,
    }
    offer = {
        "project_id": "proj-1",
        "shared_root": "/shared/.qexp",
        "registration_generation": "gen-1",
        "reservation_id": "res-1",
        "admitted_as_borrow": True,
        **candidate,
    }
    assert offer_matches_claim_candidate(
        candidate,
        offer,
        project_id="proj-1",
        shared_root="/shared/.qexp",
        registration_generation="gen-1",
        admission_role="borrow",
    )
    assert not offer_matches_claim_candidate(
        candidate,
        offer,
        project_id="proj-1",
        shared_root="/shared/.qexp",
        registration_generation="gen-1",
        admission_role="primary",
    )
