from __future__ import annotations

import signal
import subprocess
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.authority import AuthoritySupervisor
from qqtools.plugins.qexp.commands.group import create_group
from qqtools.plugins.qexp.infrastructure.clock import ClockCapability
from qqtools.plugins.qexp.infrastructure.process import process_start_time_ticks as _process_start_time_ticks
from qqtools.plugins.qexp.runtime.lease import LeasePolicy, LeaseRenewalOutcome, save_lease_policy
from qqtools.plugins.qexp.runtime.paths import attempt_path
from qqtools.plugins.qexp.runtime.process_evidence import ProcessEvidence
from qqtools.plugins.qexp.runtime.records import AttemptRecord
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.runtime.termination import (
    commit_local_unavailable,
    commit_signal,
    create_decision,
    is_recovery_blocked,
    send_signals,
    update_decision,
)
from qqtools.plugins.qexp.scheduling.offline_authority import (
    commit_shared_termination,
    expire_claim,
    reconcile_running_tasks,
    renew_attempt_lease,
    resume_starting_attempt,
)
from tests.helpers.qexp.scheduling import authorize_launch, claim_task

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def test_renewal_error_is_classified_without_fencing(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    monkeypatch.setattr(
        "qqtools.plugins.qexp.scheduling.offline_authority.load_task",
        lambda *_: (_ for _ in ()).throw(OSError("down")),
    )
    result = renew_attempt_lease(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    assert result.outcome is LeaseRenewalOutcome.RETRYABLE_ERROR
    assert result.error and result.error.error_type == "OSError"


def test_local_irreversible_commitment_blocks_recovery(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    decision = create_decision(
        cfg,
        task_id="task",
        attempt_id="attempt",
        fencing_token=7,
        process={"process_group_id": 1, "process_group_start_time_ticks": 2},
        authority_outcome="termination_requested",
        reason="termination_requested",
    )
    commit_local_unavailable(cfg, "attempt", decision["decision_id"])
    assert is_recovery_blocked(cfg, "attempt")
    commit_signal(cfg, "attempt", decision["decision_id"])
    assert is_recovery_blocked(cfg, "attempt")


def test_unqualified_clock_creates_local_safe_claim_and_blocks_expiry(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    monkeypatch.setattr(
        "tests.helpers.qexp.scheduling.clock_capability",
        lambda *_args: ClockCapability("unavailable", "no_qualified_provider"),
    )
    monkeypatch.setattr(
        "qqtools.plugins.qexp.scheduling.offline_authority.clock_capability",
        lambda *_args: ClockCapability("unavailable", "no_qualified_provider"),
    )
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert attempt.authority_mode == "holder_bound"
    renewal = renew_attempt_lease(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    assert renewal.outcome is LeaseRenewalOutcome.NOT_REQUIRED
    assert not expire_claim(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)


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
        authority_outcome="termination_requested",
        reason="termination_requested",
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
        "qqtools.plugins.qexp.scheduling.offline_authority.inspect_group_identity",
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
        authority_outcome="termination_requested",
        reason="termination_requested",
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
        authority_outcome="termination_requested",
        reason="termination_requested",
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
            authority_outcome="termination_requested",
            reason="termination_requested",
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
    assert "orphaned_at" not in expired.timestamps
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
    task = submit(cfg, ["echo", "ok"], group="exp")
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


def test_offline_renewal_rejects_prelaunch_bounded_lease_without_shared_writes(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None and attempt.authority_mode == "bounded_lease"
    task_file = cfg.shared_root / "tasks" / f"{task.task_id}.json"
    attempt_file = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    clock_dir = cfg.shared_root / "clock-observations"

    def shared_snapshot() -> tuple[bytes, bytes, dict[str, bytes]]:
        clock_files = (
            {str(p.relative_to(clock_dir)): p.read_bytes() for p in sorted(clock_dir.rglob("*")) if p.is_file()}
            if clock_dir.exists()
            else {}
        )
        return task_file.read_bytes(), attempt_file.read_bytes(), clock_files

    before = shared_snapshot()
    result = renew_attempt_lease(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    assert result.outcome is LeaseRenewalOutcome.RETRYABLE_ERROR
    assert result.error is not None
    assert result.error.error_type == "InvalidAuthorityMode"
    assert shared_snapshot() == before

    mismatched = renew_attempt_lease(
        cfg,
        task.task_id,
        attempt.attempt_id,
        attempt.current_fencing_token,
        process_identity={
            "wrapper_pid": None,
            "wrapper_start_time_ticks": None,
            "process_group_id": 303,
            "process_group_start_time_ticks": 404,
        },
    )
    assert mismatched.outcome is LeaseRenewalOutcome.AUTHORITY_CHANGED
    assert shared_snapshot() == before

    # Mismatched authority_mode between Task claim and Attempt fails closed as AUTHORITY_CHANGED.
    attempt_doc = read_json(attempt_file)
    attempt_doc["attempt"]["authority_mode"] = "holder_bound"
    attempt_doc["attempt"]["lease"]["expires_at"] = None
    atomic_replace(attempt_file, attempt_doc)
    after_mode_edit = shared_snapshot()
    mismatched_mode = renew_attempt_lease(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    assert mismatched_mode.outcome is LeaseRenewalOutcome.AUTHORITY_CHANGED
    assert shared_snapshot() == after_mode_edit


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
        authority_outcome="termination_requested",
        reason="termination_requested",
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
