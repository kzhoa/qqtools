from __future__ import annotations

import hashlib
import signal
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp import layout as qexp_layout
from qqtools.plugins.qexp.authority import AuthoritySupervisor
from qqtools.plugins.qexp.commands.group import create_group
from qqtools.plugins.qexp.infrastructure.process import process_start_time_ticks as _process_start_time_ticks
from qqtools.plugins.qexp.layout import load_root_config, migrate_schema5_to_schema6
from qqtools.plugins.qexp.lease import (
    ClockCapability,
    ClockObservation,
    LeasePolicy,
    LeaseRenewalOutcome,
    lease_policy_path,
    load_lease_policy,
    save_lease_policy,
)
from qqtools.plugins.qexp.runtime.attempt_recovery import recover_running_attempt
from qqtools.plugins.qexp.runtime.paths import attempt_path, shared_paths, task_path
from qqtools.plugins.qexp.runtime.process_evidence import ProcessEvidence
from qqtools.plugins.qexp.runtime.records import AttemptRecord, utc_now
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.runtime.termination import (
    commit_local_unavailable,
    commit_signal,
    create_decision,
    decision_path,
    is_recovery_blocked,
    send_signals,
    update_decision,
)
from qqtools.plugins.qexp.scheduler import (
    authorize_launch,
    claim_task,
    commit_shared_termination,
    expire_claim,
    reconcile_running_tasks,
    renew_attempt_lease,
    renew_project_io_attempt_lease,
    resume_starting_attempt,
)
from tests.fixtures.qexp_legacy_ownership import persist_legacy_renewal, persist_legacy_termination_decision

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def test_renewal_error_is_classified_without_fencing(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    monkeypatch.setattr("qqtools.plugins.qexp.scheduler.load_task", lambda *_: (_ for _ in ()).throw(OSError("down")))
    result = renew_attempt_lease(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    assert result.outcome is LeaseRenewalOutcome.RETRYABLE_ERROR
    assert result.error and result.error.error_type == "OSError"


@pytest.mark.parametrize("failed_write", [None, "before", "after"])
def test_project_io_renewal_replays_after_task_commit_without_old_revision_rejection(
    failed_write,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    observation = ClockObservation(
        observation_id="a" * 32,
        provider="linux_adjtimex",
        observed_at="2026-09-28T00:00:00Z",
        monotonic_observed_at=time.monotonic(),
        boot_id="test-boot",
        lower_error_seconds=-0.001,
        upper_error_seconds=0.001,
        max_drift_rate=0.0,
        provider_margin_seconds=0.001,
    )
    monkeypatch.setattr(
        "qqtools.plugins.qexp.scheduler.clock_capability",
        lambda *_args: ClockCapability("healthy", "healthy", observation, (observation.provider,)),
    )
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    attempt_file = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    stored_attempt = AttemptRecord.from_dict(read_json(attempt_file))
    stored_attempt.phase = "running"
    stored_attempt.process.update(
        {
            "wrapper_pid": 101,
            "wrapper_start_time_ticks": 202,
            "process_group_id": 303,
            "process_group_start_time_ticks": 404,
        }
    )
    atomic_replace(attempt_file, stored_attempt.to_dict())
    task_file = task_path(cfg.shared_root, task.task_id)
    task_value = read_json(task_file)
    task_value["task"]["state"]["projection"] = "running"
    task_value["task"]["claim_control"]["active_claim"]["launch_state"] = "running"
    atomic_replace(task_file, task_value)
    expected_task_revision = task_value["meta"]["revision"]
    expected_attempt_digest = hashlib.sha256(attempt_file.read_bytes()).hexdigest()
    request_id = "b" * 32
    parameters = {
        "request_id": request_id,
        "task_id": task.task_id,
        "attempt_id": stored_attempt.attempt_id,
        "attempt_number": stored_attempt.attempt_number,
        "fencing_token": stored_attempt.current_fencing_token,
        "reservation_id": stored_attempt.reservation_id,
        "process_identity": {
            key: stored_attempt.process[key]
            for key in (
                "wrapper_pid",
                "wrapper_start_time_ticks",
                "process_group_id",
                "process_group_start_time_ticks",
            )
        },
        "expected_task_revision": expected_task_revision,
        "expected_attempt_digest": expected_attempt_digest,
    }
    # Fresh requests cannot extend a post-launch lease, even with a healthy clock.
    before_task = task_file.read_bytes()
    before_attempt = attempt_file.read_bytes()
    fresh = renew_project_io_attempt_lease(cfg, mutation_fence=lambda: None, **parameters)
    assert fresh["outcome"] == "observed_stale"
    assert fresh["reason"] == "legacy_ownership_evidence_incomplete"
    assert task_file.read_bytes() == before_task
    assert attempt_file.read_bytes() == before_attempt
    observation_file = shared_paths(cfg.shared_root)["clock_observations"] / cfg.machine_name / f"{request_id}.json"
    assert not observation_file.exists()

    plan = persist_legacy_renewal(cfg, task.task_id, request_id, observation)
    planned_renewed_at = plan["renewed_at"]
    task_after_other_update = read_json(task_file)
    task_after_other_update["meta"]["revision"] += 1
    task_after_other_update["meta"]["updated_at"] = "2099-01-01T00:00:00Z"
    atomic_replace(task_file, task_after_other_update)
    atomic_replace(lease_policy_path(cfg), {"lease_policy": {"malformed": True}})

    if failed_write:

        def fail_repair(path, value, **kwargs):
            assert path == attempt_file
            if failed_write == "before":
                raise OSError("Attempt replace failed")
            atomic_replace(path, value)
            return None  # Replacement completed, but its durability witness was unavailable.

        with monkeypatch.context() as scoped:
            scoped.setattr("qqtools.plugins.qexp.scheduler.atomic_replace", fail_repair)
            with pytest.raises(OSError):
                renew_project_io_attempt_lease(cfg, mutation_fence=lambda: None, **parameters)

    replayed = renew_project_io_attempt_lease(cfg, mutation_fence=lambda: None, **parameters)

    assert replayed["outcome"] == "renewed"
    assert replayed["committed_revisions"] == {
        "task": read_json(task_file)["meta"]["revision"],
        "attempt_digest": hashlib.sha256(attempt_file.read_bytes()).hexdigest(),
    }
    renewed_task = read_json(task_file)["task"]
    renewed_attempt = AttemptRecord.from_dict(read_json(attempt_file))
    assert renewed_task["claim_control"]["active_claim"]["clock_observation_id"] == request_id
    assert renewed_attempt.lease["clock_evidence"]["observation_id"] == request_id
    assert renewed_attempt.lease["renewed_at"] == planned_renewed_at
    assert renewed_attempt.lease["renewed_at"] != task_after_other_update["meta"]["updated_at"]
    assert renewed_task["claim_control"]["active_claim"]["lease_expires_at"] == renewed_attempt.lease["expires_at"]
    lease_policy_path(cfg).unlink()

    # Replaying the same durable operation is idempotent.
    before_task = task_file.read_bytes()
    before_attempt = attempt_file.read_bytes()
    again = renew_project_io_attempt_lease(cfg, mutation_fence=lambda: None, replay_only=True, **parameters)
    assert again == replayed
    assert task_file.read_bytes() == before_task
    assert attempt_file.read_bytes() == before_attempt


def test_local_irreversible_commitment_blocks_recovery(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    decision = create_decision(
        cfg,
        task_id="task",
        attempt_id="attempt",
        fencing_token=7,
        process={"process_group_id": 1, "process_group_start_time_ticks": 2},
        authority_outcome="authority_unavailable",
        reason="lease_authority_unavailable",
    )
    commit_local_unavailable(cfg, "attempt", decision["decision_id"])
    assert is_recovery_blocked(cfg, "attempt")
    commit_signal(cfg, "attempt", decision["decision_id"])
    assert is_recovery_blocked(cfg, "attempt")


@pytest.mark.parametrize("has_existing", [False, True])
@pytest.mark.parametrize("field", ["authority_outcome", "reason", "both"])
def test_deadline_only_decision_writer_rejects_without_mutation(tmp_path: Path, field: str, has_existing: bool):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    parameters = {
        "task_id": "task",
        "attempt_id": "attempt",
        "fencing_token": 7,
        "process": {"process_group_id": 1234, "process_group_start_time_ticks": 5678},
        "authority_outcome": "cancellation_requested",
        "reason": "cancellation_requested",
        "decision_id": "historical-decision",
    }
    if field in {"authority_outcome", "both"}:
        parameters["authority_outcome"] = "holder_safe_deadline_elapsed"
    if field in {"reason", "both"}:
        parameters["reason"] = "holder_safe_deadline_elapsed"
    path = decision_path(cfg, "attempt", "historical-decision")
    if has_existing:
        persist_legacy_termination_decision(cfg, **parameters)
    before = path.read_bytes() if has_existing else None
    with pytest.raises(ValueError, match="only be read as historical evidence"):
        create_decision(cfg, **parameters)
    assert (path.read_bytes() if path.exists() else None) == before


def test_deadline_only_decision_cannot_commit_or_send_a_signal(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    decision = persist_legacy_termination_decision(
        cfg,
        task_id="task",
        attempt_id="attempt",
        fencing_token=7,
        process={"process_group_id": 1234, "process_group_start_time_ticks": 5678},
        authority_outcome="holder_safe_deadline_elapsed",
        reason="holder_safe_deadline_elapsed",
    )
    sent: list[tuple[int, int]] = []
    monkeypatch.setattr("qqtools.plugins.qexp.runtime.termination.os.killpg", lambda *args: sent.append(args))

    with pytest.raises(RuntimeError, match="deadline-only termination decisions cannot authorize signals"):
        commit_signal(cfg, "attempt", decision["decision_id"])
    with pytest.raises(RuntimeError, match="deadline-only termination decisions cannot authorize signals"):
        send_signals(cfg, "attempt", decision["decision_id"], grace_seconds=0)

    stored = read_json(cfg.runtime_root / "termination-decisions" / "attempt" / f"{decision['decision_id']}.json")[
        "termination_decision"
    ]
    assert stored["state"] == "pending"
    assert sent == []


def test_unqualified_clock_creates_local_safe_claim_and_blocks_expiry(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    monkeypatch.setattr(
        "qqtools.plugins.qexp.scheduler.clock_capability",
        lambda *_args: ClockCapability("unavailable", "no_qualified_provider"),
    )
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert attempt.authority_mode == "holder_bound"
    renewal = renew_attempt_lease(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    assert renewal.outcome is LeaseRenewalOutcome.NOT_REQUIRED
    assert not expire_claim(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    assert recover_running_attempt(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token) is None


@pytest.mark.parametrize("has_wrapper", [False, True])
@pytest.mark.parametrize("isolated", [False, True])
def test_exact_legacy_running_execution_is_adopted_without_lease_renewal(
    tmp_path: Path, has_wrapper: bool, isolated: bool
):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None and attempt.authority_mode == "bounded_lease"
    process_identity = {
        "wrapper_pid": 1001 if has_wrapper else None,
        "wrapper_start_time_ticks": 2002 if has_wrapper else None,
        "process_group_id": 3003,
        "process_group_start_time_ticks": 4004,
    }
    launch_id = "legacy-launch"
    launch_time = "2026-10-01T00:00:00Z"
    task_path = cfg.shared_root / "tasks" / f"{task.task_id}.json"
    running_task = load_task(cfg, task.task_id)
    running_claim = running_task.claim_control["active_claim"]
    running_claim.update(
        {
            "launch_state": "running",
            "launch_id": launch_id,
            "launch_authorized_at": launch_time,
        }
    )
    running_task.state = {"projection": "running", "reason": "running"}
    running_task.meta["revision"] += 1
    save_task(cfg, running_task)
    path = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    running_attempt = AttemptRecord.from_dict(read_json(path))
    running_attempt.phase = "running"
    running_attempt.authorization["launch_id"] = launch_id
    running_attempt.timestamps["launch_authorized_at"] = launch_time
    running_attempt.process.update(process_identity)
    atomic_replace(path, running_attempt.to_dict())

    task_before = task_path.read_bytes()
    attempt_before = path.read_bytes()
    incomplete = renew_attempt_lease(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    assert incomplete.outcome is LeaseRenewalOutcome.RETRYABLE_ERROR
    assert incomplete.error.error_type == "LegacyOwnershipEvidenceIncomplete"
    assert task_path.read_bytes() == task_before
    assert path.read_bytes() == attempt_before

    if isolated:
        result = renew_project_io_attempt_lease(
            cfg,
            request_id="b" * 32,
            task_id=task.task_id,
            attempt_id=attempt.attempt_id,
            attempt_number=attempt.attempt_number,
            fencing_token=attempt.current_fencing_token,
            reservation_id=attempt.reservation_id,
            process_identity=process_identity,
            expected_task_revision=running_task.meta["revision"],
            expected_attempt_digest=hashlib.sha256(attempt_before).hexdigest(),
            mutation_fence=lambda: None,
        )
        assert result["outcome"] == "not_required"
        assert result["committed_revisions"] == {
            "task": read_json(task_path)["meta"]["revision"],
            "attempt_digest": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    else:
        renewal = renew_attempt_lease(
            cfg,
            task.task_id,
            attempt.attempt_id,
            attempt.current_fencing_token,
            process_identity=process_identity,
        )

        assert renewal.outcome is LeaseRenewalOutcome.NOT_REQUIRED
    adopted_task = load_task(cfg, task.task_id)
    adopted_attempt = AttemptRecord.from_dict(read_json(path))
    assert adopted_task.claim_control["active_claim"]["authority_mode"] == "holder_bound"
    assert adopted_attempt.authority_mode == "holder_bound"
    assert adopted_task.claim_control["active_claim"]["lease_expires_at"] is None
    assert adopted_attempt.lease["expires_at"] is None
    assert adopted_attempt.phase == "running"
    assert adopted_attempt.process == running_attempt.process
    assert task_path.exists()


def test_shared_termination_commitment_rejects_renewal(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    task_file = cfg.shared_root / "tasks" / f"{task.task_id}.json"
    value = read_json(task_file)
    claim = value["task"]["claim_control"]["active_claim"]
    claim["termination_decision_id"] = "decision-1"
    claim["termination_decision_token"] = attempt.current_fencing_token
    previous_expiry = claim["lease_expires_at"]
    atomic_replace(task_file, value)
    result = renew_attempt_lease(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    assert result.outcome is LeaseRenewalOutcome.AUTHORITY_CHANGED
    assert read_json(task_file)["task"]["claim_control"]["active_claim"]["lease_expires_at"] == previous_expiry


@pytest.mark.parametrize("operation", ["authorize", "resume"])
def test_expired_prelaunch_authority_cannot_become_durable(tmp_path: Path, operation: str):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None and attempt.authority_mode == "bounded_lease"
    current = load_task(cfg, task.task_id)
    current.claim_control["active_claim"]["lease_expires_at"] = "2000-01-01T00:00:00Z"
    attempt.lease["expires_at"] = "2000-01-01T00:00:00Z"
    save_task(cfg, current)
    path = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    atomic_replace(path, attempt.to_dict())
    task_before, attempt_before = load_task(cfg, task.task_id).to_dict(), path.read_bytes()
    if operation == "authorize":
        assert not authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    else:
        assert resume_starting_attempt(cfg, task.task_id) is None
    assert load_task(cfg, task.task_id).to_dict() == task_before
    assert path.read_bytes() == attempt_before


def test_explicit_cancellation_accepts_exact_process_group_without_wrapper(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    identity = {
        "wrapper_pid": None,
        "wrapper_start_time_ticks": None,
        "process_group_id": 303,
        "process_group_start_time_ticks": 404,
    }
    attempt.process.update(identity)
    atomic_replace(attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number), attempt.to_dict())
    current = load_task(cfg, task.task_id)
    current.control["terminate_running"] = True
    save_task(cfg, current)
    assert (
        renew_attempt_lease(
            cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token, process_identity=identity
        ).outcome
        is LeaseRenewalOutcome.TERMINATION_REQUESTED
    )
    incomplete = {**identity, "wrapper_pid": 101}
    assert (
        renew_attempt_lease(
            cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token, process_identity=incomplete
        ).outcome
        is LeaseRenewalOutcome.AUTHORITY_CHANGED
    )


@pytest.mark.parametrize("mismatch", ["attempt", "token"])
def test_successor_cancellation_does_not_authorize_old_holder_termination(tmp_path: Path, mismatch: str):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    current = load_task(cfg, task.task_id)
    current.control["terminate_running"] = True
    save_task(cfg, current)
    result = renew_attempt_lease(
        cfg,
        task.task_id,
        "old-holder" if mismatch == "attempt" else attempt.attempt_id,
        attempt.current_fencing_token - 1 if mismatch == "token" else attempt.current_fencing_token,
    )
    assert result.outcome is LeaseRenewalOutcome.AUTHORITY_CHANGED


def test_historical_timeout_marker_cannot_create_a_new_signal_decision(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    identity = {
        "wrapper_pid": 101,
        "wrapper_start_time_ticks": 202,
        "process_group_id": 303,
        "process_group_start_time_ticks": 404,
    }
    attempt.process.update(identity)
    atomic_replace(attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number), attempt.to_dict())
    current = load_task(cfg, task.task_id)
    current.claim_control["active_claim"].update(
        termination_decision_id="historical-timeout",
        termination_decision_token=attempt.current_fencing_token,
    )
    save_task(cfg, current)
    process = {"task_id": task.task_id, "attempt_id": attempt.attempt_id, **identity}
    supervisor = AuthoritySupervisor(cfg)
    supervisor._renew_or_isolate(task.task_id, attempt.attempt_id, attempt.current_fencing_token, process)
    assert list((cfg.runtime_root / "termination-decisions").rglob("*.json")) == []
    assert process["authority_state"] == "isolated"


def test_committed_termination_is_completed_by_agent_and_blocks_recovery(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    decision = create_decision(
        cfg,
        task_id=task.task_id,
        attempt_id=attempt.attempt_id,
        fencing_token=attempt.current_fencing_token,
        process={"process_group_id": 1, "process_group_start_time_ticks": 2},
        authority_outcome="termination_required",
        reason="fenced",
    )
    assert commit_shared_termination(
        cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token, decision["decision_id"]
    )
    atomic_replace(
        cfg.runtime_root / "processes" / f"{attempt.attempt_id}.json",
        {
            "process": {
                "task_id": task.task_id,
                "attempt_id": attempt.attempt_id,
                "fencing_token": attempt.current_fencing_token,
                "process_group_id": 1,
            }
        },
    )
    monkeypatch.setattr(
        "qqtools.plugins.qexp.scheduler.inspect_group_identity",
        lambda *_args: ProcessEvidence(state="unknown", reason="read_failed"),
    )
    monkeypatch.setattr("qqtools.plugins.qexp.runtime.termination._matches_process_group", lambda *_args: False)
    reconcile_running_tasks(cfg)
    stored = read_json(
        cfg.runtime_root / "termination-decisions" / attempt.attempt_id / f"{decision['decision_id']}.json"
    )["termination_decision"]
    assert stored["state"] == "confirmed"
    assert stored["shared_commitment"] == "committed"


def test_sigkill_is_not_confirmed_until_process_identity_is_absent(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    decision = create_decision(
        cfg,
        task_id="task",
        attempt_id="attempt",
        fencing_token=7,
        process={"process_group_id": 1, "process_group_start_time_ticks": 2},
        authority_outcome="termination_required",
        reason="fenced",
    )
    commit_signal(cfg, "attempt", decision["decision_id"])
    monkeypatch.setattr("qqtools.plugins.qexp.runtime.termination._matches_process_group", lambda *_args: True)
    monkeypatch.setattr("qqtools.plugins.qexp.runtime.termination.os.killpg", lambda *_args: None)
    current = send_signals(cfg, "attempt", decision["decision_id"], grace_seconds=0)
    assert current["state"] == "sigkill_sent"
    monkeypatch.setattr("qqtools.plugins.qexp.runtime.termination._matches_process_group", lambda *_args: False)
    assert send_signals(cfg, "attempt", decision["decision_id"], grace_seconds=0)["state"] == "confirmed"


def test_termination_decision_rejects_state_rollback_and_wait_confirmation(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    decision = create_decision(
        cfg,
        task_id="task",
        attempt_id="attempt",
        fencing_token=7,
        process={"process_group_id": 1, "process_group_start_time_ticks": 2},
        authority_outcome="termination_required",
        reason="fenced",
    )
    commit_signal(cfg, "attempt", decision["decision_id"])
    with pytest.raises(RuntimeError, match="confirmation requires absent process identity"):
        update_decision(cfg, "attempt", decision["decision_id"], state="confirmed", confirmation="runner_waited")
    with pytest.raises(RuntimeError, match="not monotonic"):
        update_decision(cfg, "attempt", decision["decision_id"], state="pending")


def test_termination_confirmation_uses_real_process_group_identity(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    child = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        decision = create_decision(
            cfg,
            task_id="task",
            attempt_id="attempt",
            fencing_token=7,
            process={
                "process_group_id": child.pid,
                "process_group_start_time_ticks": _process_start_time_ticks(child.pid),
            },
            authority_outcome="termination_required",
            reason="fenced",
        )
        commit_signal(cfg, "attempt", decision["decision_id"])
        state = send_signals(cfg, "attempt", decision["decision_id"], grace_seconds=0)
        assert state["state"] in {"sigterm_sent", "sigkill_sent", "confirmed"}
        child.wait(timeout=5)
        assert send_signals(cfg, "attempt", decision["decision_id"], grace_seconds=0)["state"] == "confirmed"
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)


@pytest.mark.parametrize("grouped", [False, True])
def test_expired_prelaunch_claim_requeues_without_creating_an_orphan(tmp_path: Path, grouped: bool):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    if grouped:
        create_group(cfg, "exp")
    task = submit(cfg, ["echo", "ok"], **({"group": "exp"} if grouped else {}))
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    current = load_task(cfg, task.task_id)
    current.claim_control["active_claim"]["lease_expires_at"] = "2000-01-01T00:00:00Z"
    attempt.lease["expires_at"] = current.claim_control["active_claim"]["lease_expires_at"]
    atomic_replace(attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number), attempt.to_dict())
    save_task(cfg, current)

    assert expire_claim(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)

    current = load_task(cfg, task.task_id)
    expired = AttemptRecord.from_dict(read_json(attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)))
    assert expired.phase == "cancelled"
    assert expired.result["reason"] == "lease_expired_before_launch"
    assert expired.timestamps["finished_at"] is not None
    assert expired.timestamps["orphaned_at"] is None
    assert current.state["projection"] == "queued"
    assert current.claim_control["active_claim"] is None
    assert not expire_claim(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    replacement = claim_task(cfg, task.task_id, [0])
    assert replacement is not None
    assert replacement.attempt_id != attempt.attempt_id


def test_launch_ownership_does_not_use_policy_ttl_after_authorization(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    create_group(cfg, "exp")
    save_lease_policy(cfg, LeasePolicy(ttl_seconds=180))
    task = submit(cfg, ["echo", "ok"], group="exp", sharing_mode="spillover")
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    assert not expire_claim(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    current_task = load_task(cfg, task.task_id)
    current_attempt = AttemptRecord.from_dict(
        read_json(attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number))
    )
    assert current_task.claim_control["active_claim"]["authority_mode"] == "holder_bound"
    assert current_attempt.authority_mode == "holder_bound"
    assert current_attempt.lease["expires_at"] is None
    renewal = renew_attempt_lease(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    assert renewal.outcome is LeaseRenewalOutcome.NOT_REQUIRED


def test_schema5_migration_requires_drain_then_writes_policy(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    schema = cfg.shared_root / "schema" / "version.json"
    value = read_json(schema)
    value["schema"]["version"] = 5
    value["schema"]["minimum_reader_version"] = 5
    atomic_replace(schema, value)
    migrate_schema5_to_schema6(cfg)
    upgraded = load_root_config(cfg.shared_root, "g1", cfg.runtime_root, require_initialized=False)
    with pytest.raises(RuntimeError, match="requires cpu-lane-v1"):
        qexp_layout.validate_root_contract(upgraded)
    assert load_lease_policy(upgraded).ttl_seconds == 120


def test_schema5_migration_rejects_active_claim(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    assert claim_task(cfg, task.task_id, [0])
    schema = cfg.shared_root / "schema" / "version.json"
    value = read_json(schema)
    value["schema"]["version"] = 5
    value["schema"]["minimum_reader_version"] = 5
    atomic_replace(schema, value)
    with pytest.raises(RuntimeError, match="requires no active claims"):
        migrate_schema5_to_schema6(cfg)


@pytest.mark.parametrize("crash_point", ["after_parking", "before_promotion", "after_promotion"])
def test_schema5_migration_recovers_after_source_is_parked(tmp_path: Path, monkeypatch, crash_point):
    import qqtools.plugins.qexp.layout as layout

    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    task_file = cfg.shared_root / "tasks" / f"{task.task_id}.json"
    legacy_task = read_json(task_file)
    legacy_task["meta"]["schema_version"] = 5
    legacy_task["task"]["control"].pop("cleanup_operation_id")
    legacy_task["task"]["control"].pop("cleanup_state")
    legacy_task["task"]["placement_runtime"].pop("offer_clock_evidence")
    atomic_replace(task_file, legacy_task)
    schema = cfg.shared_root / "schema" / "version.json"
    value = read_json(schema)
    value["schema"].update({"version": 5, "minimum_reader_version": 5})
    atomic_replace(schema, value)

    original_rename = layout.os.rename
    is_crash_injected = False

    def crash_after_parking(source, destination):
        nonlocal is_crash_injected
        is_promoting = source.name == ".qexp" and ".schema6-stage-" in str(source.parent)
        if is_promoting and crash_point == "before_promotion":
            is_crash_injected = True
            raise OSError("simulated crash before staged-root promotion")
        result = original_rename(source, destination)
        if (crash_point == "after_parking" and ".schema5-backup-" in destination.name) or (
            crash_point == "after_promotion" and is_promoting
        ):
            is_crash_injected = True
            raise OSError("simulated crash after rename")
        return result

    monkeypatch.setattr(layout.os, "rename", crash_after_parking)
    with pytest.raises(OSError, match="simulated crash"):
        migrate_schema5_to_schema6(cfg)
    assert is_crash_injected
    assert cfg.shared_root.exists() == (crash_point == "after_promotion")

    monkeypatch.setattr(layout.os, "rename", original_rename)
    migrate_schema5_to_schema6(cfg)
    upgraded = load_root_config(cfg.shared_root, "g1", cfg.runtime_root, require_initialized=False)
    with pytest.raises(RuntimeError, match="requires cpu-lane-v1"):
        qexp_layout.validate_root_contract(upgraded)
    restored = read_json(upgraded.shared_root / "tasks" / f"{task.task_id}.json")
    assert restored["meta"]["schema_version"] == 6
    assert restored["task"]["control"]["cleanup_operation_id"] is None
    backup = next(tmp_path.glob(".qexp.schema5-backup-*"))
    original = read_json(backup / "tasks" / f"{task.task_id}.json")
    assert original == legacy_task


def test_schema5_replay_preserves_source_changed_after_staging(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    schema_path = cfg.shared_root / "schema/version.json"
    schema = read_json(schema_path)
    schema["schema"]["version"] = 5
    atomic_replace(schema_path, schema)

    def interrupt(*args):
        raise OSError("before first rename")

    with monkeypatch.context() as patch:
        patch.setattr(qexp_layout, "_promote_staged_root", interrupt)
        with pytest.raises(OSError, match="before first rename"):
            migrate_schema5_to_schema6(cfg)
    late = cfg.shared_root / "events" / "late.json"
    atomic_replace(late, {"event": "late"})
    with pytest.raises(RuntimeError, match="source changed"):
        migrate_schema5_to_schema6(cfg)
    assert read_json(late) == {"event": "late"}
    assert not list(tmp_path.glob(".qexp.schema5-backup-*"))


def test_bounded_signal_progress_preserves_grace_and_restarts_conservatively(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from qqtools.plugins.qexp.runtime import termination

    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    decision = create_decision(
        cfg,
        task_id="task",
        attempt_id="attempt",
        fencing_token=1,
        process={"process_group_id": 12345678, "process_group_start_time_ticks": 42},
        authority_outcome="termination_required",
        reason="cancelled",
    )
    commit_signal(cfg, "attempt", decision["decision_id"])
    now = [0.0]
    is_alive = [True]
    signals = []
    monkeypatch.setattr(termination, "_matches_process_group", lambda *_args: is_alive[0])
    monkeypatch.setattr(termination, "os", SimpleNamespace(killpg=lambda pgid, sig: signals.append((pgid, sig))))

    def forbidden_sleep(_seconds):
        pytest.fail("bounded termination waited under the Attempt lock")

    monkeypatch.setattr(termination, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=forbidden_sleep))

    def advance(deadline):
        with termination.attempt_control_lock(cfg, "attempt"):
            return termination.advance_signals(
                cfg, "attempt", decision["decision_id"], sigterm_deadline=deadline, grace_seconds=5
            )

    first, deadline = advance(None)
    assert first["state"] == "sigterm_sent"
    assert deadline == 5
    assert len(signals) == 1
    now[0] = 4.9
    waiting, deadline = advance(deadline)
    assert waiting["state"] == "sigterm_sent"
    assert len(signals) == 1
    # A restart after the original grace elapsed still grants a full new grace.
    now[0] = 20
    waiting, deadline = advance(None)
    assert deadline == 25
    assert len(signals) == 1
    now[0] = 24.9
    waiting, deadline = advance(deadline)
    assert waiting["state"] == "sigterm_sent"
    assert len(signals) == 1
    now[0] = 25
    killed, deadline = advance(deadline)
    assert killed["state"] == "sigkill_sent"
    assert len(signals) == 2
    assert [item[1] for item in signals] == [signal.SIGTERM, signal.SIGKILL]
    assert deadline is None
    is_alive[0] = False
    confirmed, deadline = advance(None)
    assert confirmed["state"] == "confirmed"
    assert confirmed["confirmation"] == "identity_absent"
    assert advance(None)[0]["state"] == "confirmed"
    assert len(signals) == 2
