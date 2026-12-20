"""Regression tests for the v1.4.12 section 3.2 Attempt read/write boundary."""

from __future__ import annotations

from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.commands.plumbing import list_task_attempts, show_task_attempt
from qqtools.plugins.qexp.commands.task import retry
from qqtools.plugins.qexp.offline_records import inspect_attempt
from qqtools.plugins.qexp.prelaunch_recovery import _launch_result
from qqtools.plugins.qexp.runtime.authority_scan import scan_shared_machine_ownership
from qqtools.plugins.qexp.runtime.paths import attempt_path
from qqtools.plugins.qexp.runtime.records import ATTEMPT_PHASES, AttemptRecord
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from tests.helpers.qexp.scheduling import claim_task


def _make_task_and_attempt(tmp_path: Path):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "boundary"])
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    return cfg, task, attempt


def test_active_current_orphaned_attempt_and_unknown_phase_fail_closed(tmp_path: Path):
    """Case 1: Active/current orphaned Attempt and unknown phases fail closed with zero mutations."""
    assert ATTEMPT_PHASES == ("claimed", "starting", "running", "succeeded", "failed", "cancelled")

    cfg, task, attempt = _make_task_and_attempt(tmp_path)
    path = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    raw = read_json(path)
    raw["attempt"]["phase"] = "orphaned"
    atomic_replace(path, raw)
    task_before = load_task(cfg, task.task_id).to_dict()
    attempt_before = path.read_bytes()

    with pytest.raises(ValueError, match="orphaned"):
        AttemptRecord.from_dict(read_json(path))

    with pytest.raises(ValueError, match="orphaned"):
        show_task_attempt(cfg, task.task_id, attempt.attempt_number)

    # Even without an active claim, retrying an active/current orphaned Attempt fails closed.
    task_no_claim = load_task(cfg, task.task_id)
    task_no_claim.claim_control["active_claim"] = None
    save_task(cfg, task_no_claim)
    task_before = load_task(cfg, task.task_id).to_dict()
    with pytest.raises(ValueError, match="orphaned"):
        retry(cfg, task.task_id)

    unknown = dict(raw, attempt=dict(raw["attempt"], phase="future_unknown_phase"))
    with pytest.raises(ValueError, match="future_unknown_phase"):
        AttemptRecord.from_dict(unknown, allow_historical_orphaned=True)

    # New writes strictly reject orphaned phase.
    loaded_historical = AttemptRecord.from_dict(raw, allow_historical_orphaned=True)
    with pytest.raises(ValueError, match="orphaned"):
        loaded_historical.to_dict()

    assert load_task(cfg, task.task_id).to_dict() == task_before
    assert path.read_bytes() == attempt_before


def test_detached_non_current_historical_orphaned_attempt_is_read_only_inspectable(tmp_path: Path):
    """Case 2: Historical non-current orphaned Attempt detached by retry stays readable without crashing others."""
    cfg, task, attempt = _make_task_and_attempt(tmp_path)
    unrelated = submit(cfg, ["echo", "unrelated"])
    path = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    raw = read_json(path)
    raw["attempt"]["phase"] = "orphaned"
    raw["attempt"]["timestamps"]["orphaned_at"] = "2026-12-01T00:00:00Z"
    atomic_replace(path, raw)

    current_task = load_task(cfg, task.task_id)
    current_task.claim_control["active_claim"] = None
    current_task.claim_control["fencing_epoch"] = attempt.current_fencing_token + 1
    current_task.attempt_control["current_attempt_id"] = None
    current_task.state.update({"projection": "queued", "reason": "orphan_superseded_by_retry"})
    save_task(cfg, current_task)

    # Default read fails closed; explicit historical read succeeds read-only.
    with pytest.raises(ValueError, match="orphaned"):
        AttemptRecord.from_dict(read_json(path))
    hist = AttemptRecord.from_dict(read_json(path), allow_historical_orphaned=True)
    assert hist.phase == "orphaned"
    with pytest.raises(ValueError, match="orphaned"):
        hist.to_dict()

    # Inspection and offline audit stay healthy and do not crash unrelated Tasks.
    listed = list_task_attempts(cfg, task.task_id)
    assert [item["phase"] for item in listed["items"]] == ["orphaned"]
    shown = show_task_attempt(cfg, task.task_id, attempt.attempt_number)
    assert shown["phase"] == "orphaned"
    inspect_attempt(cfg.shared_root, path, raw)
    _stamps, blockers = scan_shared_machine_ownership(cfg.shared_root, cfg.machine_name)
    assert attempt.attempt_id not in blockers
    assert load_task(cfg, unrelated.task_id).state["projection"] == "queued"


@pytest.mark.parametrize("phase", ["running", "succeeded", "failed", "cancelled"])
def test_already_recovered_attempts_retain_historical_orphaned_and_recovered_timestamps(tmp_path: Path, phase: str):
    """Case 3: Already-recovered Attempts retain orphaned_at+recovered_at; v1.4.11 orphaned_at=None is omitted on write."""
    cfg, task, attempt = _make_task_and_attempt(tmp_path)
    path = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    raw = read_json(path)

    # Normal v1.4.11 Attempt with orphaned_at: None is accepted and omitted on new writes.
    assert "orphaned_at" not in attempt.to_dict()["attempt"]["timestamps"]
    raw_null = read_json(path)
    raw_null["attempt"]["timestamps"]["orphaned_at"] = None
    parsed_null = AttemptRecord.from_dict(raw_null)
    assert "orphaned_at" not in parsed_null.to_dict()["attempt"]["timestamps"]

    # Already-recovered non-claimed Attempt with non-null orphaned_at + recovered_at stays valid.
    raw["attempt"]["phase"] = phase
    raw["attempt"]["timestamps"]["orphaned_at"] = "2026-12-01T00:00:00Z"
    raw["attempt"]["timestamps"]["recovered_at"] = "2026-12-01T00:01:00Z"
    recovered = AttemptRecord.from_dict(raw)
    assert recovered.phase == phase
    written = recovered.to_dict()["attempt"]["timestamps"]
    assert written["orphaned_at"] == "2026-12-01T00:00:00Z"
    assert written["recovered_at"] == "2026-12-01T00:01:00Z"


def test_claimed_attempt_with_non_null_orphaned_at_blocks_auto_requeue(tmp_path: Path):
    """Case 4: claimed Attempt with non-null orphaned_at still triggers launch_evidence_conflict."""
    cfg, task, attempt = _make_task_and_attempt(tmp_path)
    path = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    raw = read_json(path)
    raw["attempt"]["phase"] = "claimed"
    raw["attempt"]["timestamps"]["orphaned_at"] = "2026-12-01T00:00:00Z"
    loaded = AttemptRecord.from_dict(raw)
    claim = dict(load_task(cfg, task.task_id).claim_control["active_claim"])
    result: dict[str, object] = {}

    assert _launch_result(cfg, task.task_id, claim, loaded, result) == "launch_evidence_conflict"


def test_historical_orphaned_decoder_preserves_full_post_init_validation(tmp_path: Path):
    """P1-4: allow_historical_orphaned=True must not bypass AttemptRecord.__post_init__ checks."""
    cfg, task, attempt = _make_task_and_attempt(tmp_path)
    path = attempt_path(cfg.shared_root, task.task_id, attempt.attempt_number)
    raw = read_json(path)
    raw["attempt"]["phase"] = "orphaned"
    raw["attempt"]["authority_mode"] = None

    with pytest.raises(ValueError, match="authority"):
        AttemptRecord.from_dict(raw, allow_historical_orphaned=True)

    with pytest.raises(ValueError, match="authority"):
        AttemptRecord.from_dict_for_task(raw, task=None)

    # Restore valid authority_mode and confirm Task-aware boundary rejects active/current.
    raw["attempt"]["authority_mode"] = "holder_bound"
    with pytest.raises(ValueError, match="orphaned"):
        AttemptRecord.from_dict_for_task(raw, task=load_task(cfg, task.task_id))


def test_persisted_historical_orphan_survives_journal_claim_terminal_doctor_and_cleanup(tmp_path: Path):
    """P1-4 E2E: historical non-current orphan works across Group journal, successor claim, doctor, and cleanup."""
    from qqtools.plugins.qexp.commands.cleanup import _cleanup_required_machines
    from qqtools.plugins.qexp.doctor import verify_integrity
    from qqtools.plugins.qexp.runtime.group_discovery.rechecks import GroupRechecks
    from qqtools.plugins.qexp.runtime.group_discovery.task_change_journal import record_task_change
    from qqtools.plugins.qexp.runtime.locks import group_writer_lock
    from qqtools.plugins.qexp.runtime.worker_removal_discovery import _current_attempt
    from qqtools.plugins.qexp.scheduling.offline_authority import fail_attempt
    from tests.helpers.qexp_discovery import isolated_group

    cfg = isolated_group(tmp_path, tail=0)
    task = submit(cfg, ["echo", "hist"], group="experiment")
    unrelated = submit(cfg, ["echo", "unrelated"], group="experiment")
    attempt1 = claim_task(cfg, task.task_id, [0])
    assert attempt1 is not None

    # Persist a pre-upgrade detached historical orphaned Attempt #1 after orphan retry.
    path1 = attempt_path(cfg.shared_root, task.task_id, 1)
    raw1 = read_json(path1)
    raw1["attempt"]["phase"] = "orphaned"
    raw1["attempt"]["timestamps"]["orphaned_at"] = "2026-12-01T00:00:00Z"
    atomic_replace(path1, raw1)

    queued_task = load_task(cfg, task.task_id)
    queued_task.claim_control["active_claim"] = None
    queued_task.claim_control["fencing_epoch"] = attempt1.current_fencing_token + 1
    queued_task.attempt_control["current_attempt_id"] = None
    queued_task.state.update({"projection": "queued", "reason": "orphan_superseded_by_retry"})
    save_task(cfg, queued_task)

    # Initialize the Group change journal (rechecks) and verify record_task_change does not crash.
    journal = GroupRechecks(cfg.shared_root, "experiment")
    with group_writer_lock(cfg, "experiment"):
        journal.snapshot(initialize=True)
    with record_task_change(cfg, queued_task, "retry", details={"source": "p1_4_e2e"}):
        pass

    # Worker removal's _current_attempt helper reads historical orphan #1 without error.
    assert _current_attempt(cfg, load_task(cfg, task.task_id)).phase == "orphaned"

    # Successor claim -> terminal -> cleanup required machines.
    attempt2 = claim_task(cfg, task.task_id, [1])
    assert attempt2 is not None and attempt2.attempt_number == 2
    assert fail_attempt(cfg, task.task_id, attempt2.attempt_id, attempt2.current_fencing_token, "done")
    terminal_task = load_task(cfg, task.task_id)
    assert terminal_task.state["projection"] == "failed"
    assert _cleanup_required_machines(cfg, terminal_task) == [cfg.machine_name]

    # doctor.verify_integrity recognizes the historical non-current orphan as valid.
    integrity = verify_integrity(cfg)
    assert not any(issue["code"] == "attempt_invalid" for issue in integrity["issues"])

    # Unrelated Task remains queued and healthy.
    assert load_task(cfg, unrelated.task_id).state["projection"] == "queued"


def test_cancelled_historical_orphan_cleanup_snapshot_witness_and_worker_removal(tmp_path: Path):
    """P1-2: pre-upgrade orphan -> retried -> queued -> cancelled before successor claim works end-to-end.

    Also verifies a blocked same-slot orphan counterexample still fails closed.
    """
    from qqtools.plugins.qexp.runtime import cleanup_maintenance
    from qqtools.plugins.qexp.runtime.responsibility_store import Conflict
    from qqtools.plugins.qexp.runtime.supersession import is_attempt_detached_from_task
    from qqtools.plugins.qexp.runtime.worker_removal_discovery import MemberIdentity, _BlockedStep, _classify_locked
    from tests.helpers.qexp_discovery import isolated_group

    cfg = isolated_group(tmp_path, tail=0)
    task = submit(cfg, ["echo", "cancel-hist"], group="experiment")
    attempt1 = claim_task(cfg, task.task_id, [0])
    assert attempt1 is not None

    # Persist pre-upgrade historical orphaned Attempt #1.
    path1 = attempt_path(cfg.shared_root, task.task_id, 1)
    raw1 = read_json(path1)
    raw1["attempt"]["phase"] = "orphaned"
    raw1["attempt"]["timestamps"]["orphaned_at"] = "2026-12-01T00:00:00Z"
    atomic_replace(path1, raw1)

    # Retry -> queued -> cancelled before successor claim (retains current_attempt_number=1).
    cancelled = load_task(cfg, task.task_id)
    cancelled.claim_control["active_claim"] = None
    cancelled.claim_control["fencing_epoch"] = attempt1.current_fencing_token + 1
    cancelled.attempt_control["current_attempt_id"] = None
    cancelled.attempt_control["current_attempt_number"] = 1
    cancelled.state.update({"projection": "cancelled", "reason": "cancelled_by_user"})
    save_task(cfg, cancelled)

    decoded = AttemptRecord.from_dict_for_task(raw1, task=cancelled)
    assert decoded.phase == "orphaned"
    assert is_attempt_detached_from_task(cfg.shared_root, cancelled, decoded) is True

    # Cleanup snapshot validation, witness creation, and frozen-Task replay (task=None).
    cleanup = {"task_id": cancelled.task_id, "operation_id": "op-p1-2-cancel"}
    mutated, present = cleanup_maintenance._ensure_monotonic_group_discovery_snapshot(
        cfg, cleanup, cancelled, capture_attempt=True
    )
    assert mutated is True
    assert present is True
    assert cleanup["group_discovery_outcome"]["attempt"] == raw1

    # Replay after Task deletion using frozen Task snapshot (task=None).
    mutated_replay, present_replay = cleanup_maintenance._ensure_monotonic_group_discovery_snapshot(
        cfg, cleanup, None, attempt_number=1, capture_attempt=True
    )
    assert mutated_replay is False
    assert present_replay is True

    # Worker removal classification accepts the cancelled historical orphan.
    member = MemberIdentity(
        sequence=cancelled.group_membership_sequence,
        task_id=cancelled.task_id,
        operation_id=cancelled.submission_operation_id,
    )
    discovery = {"sensitive": {str(member.sequence): {"reason": "test"}}}
    _classify_locked(cfg, {}, {}, discovery, member, "experiment", task_already_locked=True)
    assert str(member.sequence) not in discovery["sensitive"]

    # Counterexample: blocked same-slot orphan (current_attempt_id still points to Attempt #1)
    # MUST fail closed in both cleanup snapshot validation and Worker removal classification.
    blocked = submit(cfg, ["echo", "blocked-hist"], group="experiment")
    blocked_a1 = claim_task(cfg, blocked.task_id, [1])
    assert blocked_a1 is not None
    blocked_path = attempt_path(cfg.shared_root, blocked.task_id, 1)
    blocked_raw = read_json(blocked_path)
    blocked_raw["attempt"]["phase"] = "orphaned"
    blocked_raw["attempt"]["timestamps"]["orphaned_at"] = "2026-12-01T00:00:00Z"
    atomic_replace(blocked_path, blocked_raw)
    blocked_task = load_task(cfg, blocked.task_id)
    blocked_task.claim_control["active_claim"] = None
    blocked_task.state.update({"projection": "cancelled", "reason": "cancelled_by_user"})
    save_task(cfg, blocked_task)

    with pytest.raises(Conflict, match="cleanup_attempt_witness_corrupt"):
        cleanup_maintenance._validate_attempt_snapshot(
            blocked_raw,
            blocked.task_id,
            expected_attempt_number=1,
            task=blocked_task,
            shared_root=cfg.shared_root,
        )

    blocked_member = MemberIdentity(
        sequence=blocked_task.group_membership_sequence,
        task_id=blocked_task.task_id,
        operation_id=blocked_task.submission_operation_id,
    )
    with pytest.raises(_BlockedStep, match="task_attempt_coherence_invalid|attempt_invalid"):
        _classify_locked(cfg, {}, {}, {"sensitive": {}}, blocked_member, "experiment", task_already_locked=True)

    # Counterexample (P1-2): frozen Task snapshot belonging to a DIFFERENT task_id
    # (retaining valid Attempt evidence and matching fencing fields) MUST fail closed
    # before any destructive progress in _restore_and_admit_before_delete().
    import copy

    mismatched_frozen = copy.deepcopy(cleanup["group_discovery_outcome"])
    mismatched_frozen["task"]["task"]["task_id"] = "other-task-id"
    mismatched_op = {
        "meta": {"revision": 1},
        "cleanup": {
            "task_id": cancelled.task_id,
            "operation_id": "op-p1-2-mismatch",
            "group_name": "experiment",
            "submission_operation_id": cancelled.submission_operation_id,
            "group_discovery_outcome": mismatched_frozen,
        },
    }
    blocked_guard = cleanup_maintenance._restore_and_admit_before_delete(
        cfg, mismatched_op, {"stage": "attempts_delete", "offset": 0, "snapshot_attempt_number": 1}
    )
    assert blocked_guard is not None
    assert blocked_guard["state"] == "intervention"
    assert "does not match Task truth" in blocked_guard["reason"]
    assert path1.exists()
