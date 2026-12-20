"""Unit tests for lock-free L1-compatible cleanup acknowledgement waivers."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.authority import AuthoritySupervisor
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.layout import ensure_machine_layout, initialize_shared_root, save_machine_registration
from qqtools.plugins.qexp.runtime.cleanup_waivers import (
    WAIVED_REASON_MACHINE_RETIRED,
    WAIVED_REASON_MACHINE_SUPERSEDED,
    WAIVED_REASON_UNREGISTERED_MACHINE,
    apply_unregistered_machine_waivers,
    build_waived_acknowledgement,
    can_apply_unregistered_waiver,
    preview_automatic_cleanup_waivers,
    resolve_automatic_cleanup_waivers,
    validate_unregistered_machine_waiver,
)
from qqtools.plugins.qexp.runtime.operation_store import archive_operation, write_active_operation
from qqtools.plugins.qexp.runtime.paths import attempt_path, local_paths, machine_registration_path, shared_paths
from qqtools.plugins.qexp.runtime.project_activation import read_project_id
from qqtools.plugins.qexp.runtime.records import RECORD_SCHEMA_VERSION, AttemptRecord, TaskRecord, TaskSpec
from qqtools.plugins.qexp.runtime.registration_protocol import (
    RESERVATION_VERSION,
    TARGET_REGISTRATION_VERSION,
    reservation_path,
)
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.supersession import supersession_annotation, supersession_operation_id
from qqtools.plugins.qexp.runtime.tasks import save_task


def _utc_offset(*, seconds: int) -> str:
    return (
        (datetime.now(timezone.utc) + timedelta(seconds=seconds))
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _make_project(tmp_path: Path, local_machine: str = "g1") -> tuple[RootConfig, str]:
    project_root = tmp_path / "proj"
    shared_root = project_root / ".qexp"
    runtime_root = tmp_path / "runtimes" / local_machine
    project_root.mkdir(parents=True)
    runtime_root.mkdir(parents=True)
    cfg = RootConfig(
        shared_root=shared_root,
        project_root=project_root,
        machine_name=local_machine,
        runtime_root=runtime_root,
    )
    initialize_shared_root(cfg)
    ensure_machine_layout(cfg)
    return cfg, read_project_id(cfg.shared_root)


def _peer_cfg(cfg: RootConfig, machine_name: str) -> RootConfig:
    runtime_root = cfg.runtime_root.parent / machine_name
    return RootConfig.from_canonical_paths(cfg.shared_root, cfg.project_root, machine_name, runtime_root)


def _write_registration(
    cfg: RootConfig,
    project_id: str,
    machine_name: str,
    *,
    state: str = "eligible",
    expiry_offset_seconds: int = 600,
    generation: str = "gen-peer-1",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    peer = _peer_cfg(cfg, machine_name)
    now = "2026-12-13T20:00:00Z"
    record: dict[str, Any] = {
        "version": TARGET_REGISTRATION_VERSION,
        "project_id": project_id,
        "shared_root": str(cfg.shared_root),
        "machine_name": machine_name,
        "generation": generation,
        "recovery_prepared": True,
        "client_version": "1.4.6",
        "runtime_instance_id": f"rt-{machine_name}",
        "runtime_root": str(peer.runtime_root),
        "state": state,
        "eligibility_expires_at": _utc_offset(seconds=expiry_offset_seconds),
        "created_at": now,
        "updated_at": now,
    }
    if state == "retired":
        record.update(
            {
                "retired_at": "2026-12-13T20:10:00Z",
                "retired_by_machine": cfg.machine_name,
                "retired_reason": "operator_retired_expired_peer",
                "retired_generation": generation,
            }
        )
    elif state == "superseded":
        record.update(
            {
                "superseded_by_generation": f"{generation}-next",
            }
        )
    if extra:
        record.update(extra)
    save_machine_registration(peer, {"registration": record})
    return record


def _spec() -> TaskSpec:
    return TaskSpec(command=["python", "train.py"], working_directory="/tmp", requested_gpus=1)


def _write_terminal_task_with_attempt(
    cfg: RootConfig, task_id: str, machine_name: str
) -> tuple[TaskRecord, AttemptRecord]:
    task = TaskRecord.new_ranked(task_id=task_id, machine=machine_name, spec=_spec(), queue_rank=1)
    attempt = AttemptRecord.claimed(
        task,
        machine_name,
        [0],
        f"res-{task_id}",
        1,
        authority_mode="holder_bound",
        clock_evidence=None,
        attempt_id=f"{task_id}-attempt-1",
    )
    attempt.phase = "failed"
    attempt.authority_mode = None
    attempt.timestamps["finished_at"] = "2026-12-13T19:00:00Z"
    attempt.result = {"exit_code": 1, "signal": None, "category": "process_exit", "reason": "non_zero_exit"}
    task.attempt_control = {
        "next_attempt_number": 2,
        "current_attempt_id": attempt.attempt_id,
        "current_attempt_number": 1,
    }
    task.claim_control = {"fencing_epoch": 1, "active_claim": None}
    task.state = {"projection": "failed", "reason": "non_zero_exit", "phase_changed_at": "2026-12-13T19:00:00Z"}
    save_task(cfg, task)
    target_attempt_path = attempt_path(cfg.shared_root, task_id, 1)
    target_attempt_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(target_attempt_path, attempt.to_dict())
    return task, attempt


def _write_running_task_with_attempt(
    cfg: RootConfig, task_id: str, machine_name: str
) -> tuple[TaskRecord, AttemptRecord]:
    task = TaskRecord.new_ranked(task_id=task_id, machine=machine_name, spec=_spec(), queue_rank=1)
    attempt = AttemptRecord.claimed(
        task,
        machine_name,
        [0],
        f"res-{task_id}",
        1,
        authority_mode="holder_bound",
        clock_evidence=None,
        attempt_id=f"{task_id}-attempt-1",
    )
    attempt.phase = "running"
    task.attempt_control = {
        "next_attempt_number": 2,
        "current_attempt_id": attempt.attempt_id,
        "current_attempt_number": 1,
    }
    task.claim_control = {
        "fencing_epoch": 1,
        "active_claim": {
            "machine_name": machine_name,
            "attempt_id": attempt.attempt_id,
            "attempt_number": 1,
            "fencing_token": 1,
            "reservation_id": attempt.reservation_id,
            "authority_mode": "holder_bound",
        },
    }
    task.state = {"projection": "running", "reason": None, "phase_changed_at": "2026-12-13T19:30:00Z"}
    save_task(cfg, task)
    target_attempt_path = attempt_path(cfg.shared_root, task_id, 1)
    target_attempt_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(target_attempt_path, attempt.to_dict())
    return task, attempt


def test_build_waived_acknowledgement_populates_l1_fields_and_provenance() -> None:
    retired_ack = build_waived_acknowledgement(
        "g1",
        reason=WAIVED_REASON_MACHINE_RETIRED,
        now="2026-12-13T20:30:00Z",
        registration={
            "retired_at": "2026-12-13T20:10:00Z",
            "retired_generation": "gen-g3",
            "ignored_field": "x",
        },
    )
    assert retired_ack == {
        "acknowledged_at": "2026-12-13T20:30:00Z",
        "removed": [],
        "waived": True,
        "waived_reason": "machine_retired",
        "waived_by_machine": "g1",
        "retired_at": "2026-12-13T20:10:00Z",
        "retired_generation": "gen-g3",
    }

    superseded_ack = build_waived_acknowledgement(
        "g1",
        reason=WAIVED_REASON_MACHINE_SUPERSEDED,
        now="2026-12-13T20:31:00Z",
        registration={
            "superseded_at": "2026-12-13T20:05:00Z",
            "superseded_by_machine": "g4-new",
            "superseded_generation": "gen-old",
            "superseded_by_generation": "gen-new",
        },
    )
    assert superseded_ack == {
        "acknowledged_at": "2026-12-13T20:31:00Z",
        "removed": [],
        "waived": True,
        "waived_reason": "machine_superseded",
        "waived_by_machine": "g1",
        "superseded_at": "2026-12-13T20:05:00Z",
        "superseded_by_machine": "g4-new",
        "superseded_generation": "gen-old",
        "superseded_by_generation": "gen-new",
    }

    unreg_ack = build_waived_acknowledgement(
        "g1",
        reason=WAIVED_REASON_UNREGISTERED_MACHINE,
        now="2026-12-13T20:32:00Z",
    )
    assert unreg_ack == {
        "acknowledged_at": "2026-12-13T20:32:00Z",
        "removed": [],
        "waived": True,
        "waived_reason": "operator_waived_unregistered_machine",
        "waived_by_machine": "g1",
    }

    with pytest.raises(ValueError, match="Unsupported cleanup waiver reason"):
        build_waived_acknowledgement("g1", reason="unknown_reason")
    with pytest.raises(ValueError, match="Acknowledgement timestamp"):
        build_waived_acknowledgement("g1", reason=WAIVED_REASON_UNREGISTERED_MACHINE, now="  ")


def test_automatic_cleanup_waivers_waive_retired_and_superseded_and_fail_closed_for_others(tmp_path: Path) -> None:
    cfg, project_id = _make_project(tmp_path, local_machine="g1")

    # Local machine registration is retired on disk to verify local machine is NEVER auto-waived.
    _write_registration(cfg, project_id, "g1", state="retired", generation="gen-g1")
    _write_registration(cfg, project_id, "g3", state="retired", generation="gen-g3")
    _write_registration(
        cfg,
        project_id,
        "g4",
        state="superseded",
        generation="gen-g4",
        extra={"superseded_at": "2026-12-13T20:15:00Z", "superseded_by_machine": "g4b"},
    )
    _write_registration(cfg, project_id, "g5", state="eligible", expiry_offset_seconds=900, generation="gen-g5")
    _write_registration(cfg, project_id, "g6", state="eligible", expiry_offset_seconds=-900, generation="gen-g6")

    # Corrupt registration for g7.
    corrupt_path = machine_registration_path(cfg.shared_root, "g7")
    corrupt_path.parent.mkdir(parents=True, exist_ok=True)
    corrupt_path.write_text("{corrupt json", encoding="utf-8")

    # Legacy machine.json without registration.json for g8; missing directory altogether for g9.
    g8_dir = shared_paths(cfg.shared_root)["machines"] / "g8"
    g8_dir.mkdir(parents=True, exist_ok=True)
    atomic_replace(g8_dir / "machine.json", {"machine_name": "g8"})

    # Already-acknowledged retired peer g10 must not be overwritten or reported as newly waived.
    _write_registration(cfg, project_id, "g10", state="retired", generation="gen-g10")
    existing_ack = {"acknowledged_at": "2026-12-13T18:00:00Z", "removed": ["/tmp/old.log"]}

    required = ["g1", "g3", "g4", "g5", "g6", "g7", "g8", "g9", "g10"]
    acknowledgements: dict[str, Any] = {"g10": dict(existing_ack)}

    preview = preview_automatic_cleanup_waivers(cfg, required, acknowledgements)
    assert preview == {
        "g3": WAIVED_REASON_MACHINE_RETIRED,
        "g4": WAIVED_REASON_MACHINE_SUPERSEDED,
    }
    assert set(acknowledgements) == {"g10"}

    newly_waived = resolve_automatic_cleanup_waivers(
        cfg,
        required,
        acknowledgements,
        now="2026-12-13T20:40:00Z",
    )
    assert newly_waived == ["g3", "g4"]
    assert acknowledgements["g10"] == existing_ack
    assert "g1" not in acknowledgements
    for blocked_peer in ("g5", "g6", "g7", "g8", "g9"):
        assert blocked_peer not in acknowledgements

    assert acknowledgements["g3"] == {
        "acknowledged_at": "2026-12-13T20:40:00Z",
        "removed": [],
        "waived": True,
        "waived_reason": "machine_retired",
        "waived_by_machine": "g1",
        "retired_at": "2026-12-13T20:10:00Z",
        "retired_generation": "gen-g3",
    }
    assert acknowledgements["g4"] == {
        "acknowledged_at": "2026-12-13T20:40:00Z",
        "removed": [],
        "waived": True,
        "waived_reason": "machine_superseded",
        "waived_by_machine": "g1",
        "superseded_at": "2026-12-13T20:15:00Z",
        "superseded_by_machine": "g4b",
        "superseded_by_generation": "gen-g4-next",
    }

    # Second pass is idempotent.
    assert resolve_automatic_cleanup_waivers(cfg, required, acknowledgements) == []


def test_validate_unregistered_machine_waiver_allows_legacy_and_missing_dirs_and_fenced_orphans(tmp_path: Path) -> None:
    cfg, _ = _make_project(tmp_path, local_machine="g1")

    # Legacy machine directory with machine.json but no registration.json.
    g8_dir = shared_paths(cfg.shared_root)["machines"] / "g8"
    g8_dir.mkdir(parents=True, exist_ok=True)
    atomic_replace(g8_dir / "machine.json", {"machine_name": "g8"})
    _write_terminal_task_with_attempt(cfg, "0123456789ab", "g8")

    # Historical peer g9 with no machines/g9/ directory at all, plus a fenced-out superseded orphaned Attempt.
    task = TaskRecord.new_ranked(task_id="abcdefghjkm0", machine="g9", spec=_spec(), queue_rank=1)
    orphan = AttemptRecord.claimed(
        task,
        "g9",
        [0],
        "res-orphan",
        1,
        authority_mode="holder_bound",
        clock_evidence=None,
        attempt_id="abcdefghjkm0-attempt-1",
    )
    orphan_doc = orphan.to_dict()
    orphan_doc["attempt"]["phase"] = "orphaned"
    task.attempt_control = {
        "next_attempt_number": 2,
        "current_attempt_id": None,
        "current_attempt_number": 1,
    }
    task.claim_control = {"fencing_epoch": 2, "active_claim": None}
    task.state = {"projection": "cancelled", "reason": "cancelled_by_user", "phase_changed_at": "2026-12-13T19:00:00Z"}
    save_task(cfg, task)
    orphan_path = attempt_path(cfg.shared_root, task.task_id, 1)
    orphan_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(orphan_path, orphan_doc)

    assert validate_unregistered_machine_waiver(cfg, " g8 ") == "g8"
    assert validate_unregistered_machine_waiver(cfg, "g9") == "g9"
    assert not (shared_paths(cfg.shared_root)["machines"] / "g9").exists()


@pytest.mark.parametrize(
    ("projection", "reason", "has_successor", "should_allow"),
    [
        ("blocked", "orphaned_attempt_requires_recovery", False, False),
        ("cancelled", "cancelled_by_user", False, True),
        ("queued", "orphan_superseded_by_retry", False, True),
        ("queued", None, True, True),
    ],
)
def test_validate_unregistered_machine_waiver_requires_explicit_detachment_proof(
    tmp_path: Path,
    projection: str,
    reason: str | None,
    has_successor: bool,
    should_allow: bool,
) -> None:
    """Codex P1-2: missing active claim + higher fencing epoch alone must NOT waive an unresolved orphan."""
    cfg, _ = _make_project(tmp_path, local_machine="g1")
    task = TaskRecord.new_ranked(task_id="orphanproof1", machine="g9", spec=_spec(), queue_rank=1)
    orphan = AttemptRecord.claimed(
        task,
        "g9",
        [0],
        "res-orphan-1",
        1,
        authority_mode="holder_bound",
        clock_evidence=None,
        attempt_id="orphanproof1-attempt-1",
    )
    orphan_doc = orphan.to_dict()
    orphan_doc["attempt"]["phase"] = "orphaned"
    orphan_path = attempt_path(cfg.shared_root, task.task_id, 1)
    orphan_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(orphan_path, orphan_doc)

    if has_successor:
        successor = AttemptRecord.claimed(
            task,
            "g9",
            [0],
            "res-orphan-2",
            2,
            authority_mode="holder_bound",
            clock_evidence=None,
            attempt_id="orphanproof1-attempt-2",
        )
        successor.attempt_number = 2
        successor.phase = "failed"
        successor.authority_mode = None
        atomic_replace(attempt_path(cfg.shared_root, task.task_id, 2), successor.to_dict())
        task.attempt_control = {
            "next_attempt_number": 3,
            "current_attempt_id": None,
            "current_attempt_number": 2,
        }
        task.claim_control = {"fencing_epoch": 3, "active_claim": None}
    else:
        task.attempt_control = {
            "next_attempt_number": 2,
            "current_attempt_id": None,
            "current_attempt_number": 1,
        }
        task.claim_control = {"fencing_epoch": 2, "active_claim": None}
    task.state = {"projection": projection, "reason": reason, "phase_changed_at": "2026-12-13T19:00:00Z"}
    save_task(cfg, task)

    if should_allow:
        assert validate_unregistered_machine_waiver(cfg, "g9") == "g9"
    else:
        with pytest.raises(ValueError, match="orphanproof1-attempt-1"):
            validate_unregistered_machine_waiver(cfg, "g9")


def test_validate_unregistered_machine_waiver_allows_committed_superseded_ownership_attempt(tmp_path: Path) -> None:
    cfg, _ = _make_project(tmp_path, local_machine="g1")
    task = TaskRecord.new_ranked(task_id="superseded01", machine="g8", spec=_spec(), queue_rank=1)
    old_attempt = AttemptRecord.claimed(
        task,
        "g8",
        [0],
        "res-old",
        1,
        authority_mode="holder_bound",
        clock_evidence=None,
        attempt_id="superseded01-attempt-1",
    )
    old_attempt.phase = "running"
    op_id = supersession_operation_id(task.task_id, old_attempt.attempt_id, 1, 1)
    receipt = {
        "operation_id": op_id,
        "task_id": task.task_id,
        "operator_machine": "g1",
        "timestamp": "2026-12-13T19:10:00Z",
        "source_task_revision": 1,
        "old_machine": "g8",
        "attempt_id": old_attempt.attempt_id,
        "attempt_number": 1,
        "fencing_token": 1,
        "reservation_id": "res-old",
        "last_observation": {"observed": False},
        "observation_uncertain": True,
        "duplicate_risk_acknowledged": True,
        "terminate_old_process": False,
    }
    old_attempt.authorization["supersession_receipt"] = receipt
    old_attempt.authorization["ownership_superseded"] = supersession_annotation(receipt)

    task.attempt_control = {"next_attempt_number": 2, "current_attempt_id": None, "current_attempt_number": None}
    new_attempt = AttemptRecord.claimed(
        task,
        "g1",
        [0],
        "res-new",
        2,
        authority_mode="holder_bound",
        clock_evidence=None,
        attempt_id="superseded01-attempt-2",
    )
    new_attempt.attempt_number = 2
    new_attempt.phase = "succeeded"
    new_attempt.authority_mode = None
    new_attempt.timestamps["finished_at"] = "2026-12-13T19:20:00Z"
    new_attempt.result = {"exit_code": 0, "signal": None, "category": "succeeded", "reason": "exit_zero"}

    task.attempt_control = {
        "next_attempt_number": 3,
        "current_attempt_id": new_attempt.attempt_id,
        "current_attempt_number": 2,
        "last_supersession": receipt,
    }
    task.claim_control = {"fencing_epoch": 2, "active_claim": None}
    task.state = {"projection": "succeeded", "reason": "exit_zero", "phase_changed_at": "2026-12-13T19:20:00Z"}
    save_task(cfg, task)
    p1 = attempt_path(cfg.shared_root, task.task_id, 1)
    p2 = attempt_path(cfg.shared_root, task.task_id, 2)
    p1.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(p1, old_attempt.to_dict())
    atomic_replace(p2, new_attempt.to_dict())

    assert validate_unregistered_machine_waiver(cfg, "g8") == "g8"


def test_validate_unregistered_machine_waiver_rejects_registered_reserved_local_and_active_work(tmp_path: Path) -> None:
    cfg, project_id = _make_project(tmp_path, local_machine="g1")

    # Invalid machine names and local machine.
    for bad_name in ("", "   ", ".", "..", "a/b", "a\\b", "bad name"):
        with pytest.raises(ValueError):
            validate_unregistered_machine_waiver(cfg, bad_name)
    with pytest.raises(ValueError, match="Cannot waive local machine"):
        validate_unregistered_machine_waiver(cfg, "g1")

    # Eligible and expired registrations direct operator to qexp admin retire.
    _write_registration(cfg, project_id, "g2", state="eligible", expiry_offset_seconds=600)
    with pytest.raises(ValueError, match="qexp admin retire"):
        validate_unregistered_machine_waiver(cfg, "g2")

    _write_registration(cfg, project_id, "g2exp", state="eligible", expiry_offset_seconds=-600)
    with pytest.raises(ValueError, match="qexp admin retire"):
        validate_unregistered_machine_waiver(cfg, "g2exp")

    # Retired and superseded registrations report automatic waiver.
    _write_registration(cfg, project_id, "g3", state="retired")
    with pytest.raises(ValueError, match="already automatically waived"):
        validate_unregistered_machine_waiver(cfg, "g3")

    _write_registration(cfg, project_id, "g4", state="superseded")
    with pytest.raises(ValueError, match="already automatically waived"):
        validate_unregistered_machine_waiver(cfg, "g4")

    # Corrupt registration fails closed with ValueError.
    corrupt_reg = machine_registration_path(cfg.shared_root, "g5")
    corrupt_reg.parent.mkdir(parents=True, exist_ok=True)
    corrupt_reg.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot be read or validated"):
        validate_unregistered_machine_waiver(cfg, "g5")

    # Competing registration-replacement reservation is rejected with ValueError.
    reserved_peer = _peer_cfg(cfg, "g6")
    res_file = reservation_path(reserved_peer)
    res_file.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        res_file,
        {
            "registration_reservation": {
                "version": RESERVATION_VERSION,
                "transaction_id": "tx-1",
                "project_id": project_id,
                "shared_root": str(cfg.shared_root),
                "runtime_id": "rt-other",
                "runtime_root": "/tmp/rt-other",
                "old_machine_name": "g6-old",
                "old_generation": "gen-old",
                "requested_machine_name": "g6",
                "target_generation": "gen-target",
            }
        },
    )
    with pytest.raises(ValueError, match="reserved by another registration replacement"):
        validate_unregistered_machine_waiver(cfg, "g6")

    # Unregistered peer with unresolved active Attempt is rejected listing the blocking Attempt ID.
    _, active_attempt = _write_running_task_with_attempt(cfg, "activetask01", "g8")
    with pytest.raises(ValueError, match=active_attempt.attempt_id):
        validate_unregistered_machine_waiver(cfg, "g8")


def test_apply_unregistered_machine_waivers_rechecks_registration_lock_free(tmp_path: Path) -> None:
    cfg, project_id = _make_project(tmp_path, local_machine="g1")

    # Initially both g8 and g9 are unregistered.
    assert validate_unregistered_machine_waiver(cfg, "g8") == "g8"
    assert validate_unregistered_machine_waiver(cfg, "g9") == "g9"
    assert can_apply_unregistered_waiver(cfg, "g8") is True
    assert can_apply_unregistered_waiver(cfg, "g9") is True
    assert can_apply_unregistered_waiver(cfg, "g1") is False

    # Simulate g9 concurrently registering before cleanup acquires task_lock.
    _write_registration(cfg, project_id, "g9", state="eligible", expiry_offset_seconds=600)
    assert can_apply_unregistered_waiver(cfg, "g9") is False

    acknowledgements: dict[str, Any] = {}
    newly_waived = apply_unregistered_machine_waivers(
        cfg,
        ["g1", "g8", "g9"],
        acknowledgements,
        ["g1", "g8", "g9", "unrelated_peer"],
        now="2026-12-13T20:50:00Z",
    )
    assert newly_waived == ["g8"]
    assert set(acknowledgements) == {"g8"}
    assert acknowledgements["g8"] == {
        "acknowledged_at": "2026-12-13T20:50:00Z",
        "removed": [],
        "waived": True,
        "waived_reason": "operator_waived_unregistered_machine",
        "waived_by_machine": "g1",
    }

    untouched: dict[str, Any] = {}
    for bad_seq in ("g8", b"g8"):
        with pytest.raises(ValueError, match="waived_unregistered must be a sequence"):
            apply_unregistered_machine_waivers(cfg, ["g1", "g8"], untouched, bad_seq)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="required_machines must be a sequence"):
            apply_unregistered_machine_waivers(cfg, bad_seq, untouched, ["g8"])  # type: ignore[arg-type]
    assert untouched == {}


def test_waived_acknowledgements_satisfy_authority_completed_cleanup_tombstone_proof(tmp_path: Path) -> None:
    cfg, project_id = _make_project(tmp_path, local_machine="g1")
    _write_registration(cfg, project_id, "g3", state="retired", generation="gen-g3")

    task_id = "cleanedtask1"
    required = ["g1", "g3", "g8"]
    acknowledgements: dict[str, Any] = {
        "g1": {"acknowledged_at": "2026-12-13T20:45:00Z", "removed": []},
    }
    assert resolve_automatic_cleanup_waivers(cfg, required, acknowledgements, now="2026-12-13T20:45:01Z") == ["g3"]
    assert apply_unregistered_machine_waivers(
        cfg,
        required,
        acknowledgements,
        ["g8"],
        now="2026-12-13T20:45:01Z",
    ) == ["g8"]

    # Persist and archive completed cleanup tombstone, then verify returning g3 accepts the tombstone in AuthoritySupervisor.
    operation = {
        "meta": {
            "schema_version": RECORD_SCHEMA_VERSION,
            "revision": 2,
            "created_at": "2026-12-13T20:45:00Z",
            "updated_at": "2026-12-13T20:45:02Z",
            "updated_by": {"actor_type": "cli", "machine_name": "g1", "process_id": "1"},
        },
        "cleanup": {
            "operation_id": "op-clean-1",
            "task_id": task_id,
            "state": "completed",
            "group_name": None,
            "submission_operation_id": None,
            "terminal_state": "failed",
            "created_at": "2026-12-13T20:45:00Z",
            "required_machines": required,
            "acknowledgements": acknowledgements,
            "pending_machines": [],
            "completed_at": "2026-12-13T20:45:02Z",
        },
    }
    write_active_operation(cfg, "cleanup", task_id, operation)
    archive_operation(cfg, "cleanup", task_id, operation)

    returning_g3 = RootConfig(
        shared_root=cfg.shared_root,
        project_root=cfg.project_root,
        machine_name="g3",
        runtime_root=tmp_path / "runtimes" / "g3",
    )
    ensure_machine_layout(returning_g3)
    attempt_id = f"{task_id}-attempt-1"
    obs_path = local_paths(returning_g3.runtime_root)["observations"] / f"{attempt_id}.json"
    atomic_replace(
        obs_path,
        {
            "exit_observation": {
                "protocol_version": 1,
                "task_id": task_id,
                "attempt_id": attempt_id,
                "observed_exit_code": 1,
            }
        },
    )

    request = AuthoritySupervisor(returning_g3)._cleanup_request(task_id, attempt_id)
    assert request is not None
    assert request.identity == attempt_id
    assert request.payload == {"task_id": task_id, "attempt_number": 1}
    assert request.receipt["task_id"] == task_id
    assert request.receipt["basis"] == "completed_task_cleanup"


def test_validate_unregistered_machine_waiver_fails_closed_on_orphan_attempt_without_task(tmp_path: Path) -> None:
    cfg, _ = _make_project(tmp_path, local_machine="g1")
    orphan_file = attempt_path(cfg.shared_root, "missingtask01", 1)
    orphan_file.parent.mkdir(parents=True, exist_ok=True)
    orphan_file.write_text('{"attempt": {"attempt_id": "a1", "attempt_number": 1}}', encoding="utf-8")

    with pytest.raises(ValueError, match="Attempt without a corresponding Task"):
        validate_unregistered_machine_waiver(cfg, "g8")


def test_cleanup_waivers_never_acquire_registration_or_machine_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import qqtools.plugins.qexp.runtime.locks as runtime_locks

    cfg, project_id = _make_project(tmp_path, local_machine="g1")
    _write_registration(cfg, project_id, "g3", state="retired", generation="gen-g3")

    def _forbidden_lock(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"cleanup waivers must remain lock-free: {args!r} {kwargs!r}")

    monkeypatch.setattr(runtime_locks, "exclusive", _forbidden_lock)
    monkeypatch.setattr(runtime_locks, "machine_lock", _forbidden_lock)

    assert validate_unregistered_machine_waiver(cfg, "g8") == "g8"
    assert preview_automatic_cleanup_waivers(cfg, ["g1", "g3", "g8"], {}) == {"g3": WAIVED_REASON_MACHINE_RETIRED}

    acknowledgements: dict[str, Any] = {}
    assert resolve_automatic_cleanup_waivers(cfg, ["g1", "g3", "g8"], acknowledgements) == ["g3"]
    assert can_apply_unregistered_waiver(cfg, "g8") is True
    assert apply_unregistered_machine_waivers(cfg, ["g1", "g3", "g8"], acknowledgements, ["g8"]) == ["g8"]
    assert set(acknowledgements) == {"g3", "g8"}


def test_finalize_cleanup_operation_handles_intervention_descriptor_without_degrading_projection(
    tmp_path: Path,
) -> None:
    from qqtools.plugins.qexp.runtime.cleanup_maintenance import _finalize_cleanup_operation
    from qqtools.plugins.qexp.runtime.dependency_projection import (
        projection_mutation,
        read_projection_state,
        synchronize_task_edges,
    )
    from qqtools.plugins.qexp.runtime.maintenance_outbox import retire_work
    from qqtools.plugins.qexp.runtime.operation_store import active_operation_path, archived_operation_path
    from qqtools.plugins.qexp.runtime.paths import task_path
    from qqtools.plugins.qexp.runtime.store import read_json

    cfg, _ = _make_project(tmp_path, local_machine="g1")
    task_id = "k4s3ffdj6nnb"
    op_id = f"cleanup-{task_id}"
    task = TaskRecord.new_ranked(task_id=task_id, machine="g1", spec=_spec(), queue_rank=1)
    task.submission_operation_id = "sub-op-1"
    task.state["projection"] = "failed"
    task.control["cleanup_operation_id"] = op_id
    task.control["cleanup_state"] = "waiting_ack"
    save_task(cfg, task)
    with projection_mutation(cfg):
        synchronize_task_edges(cfg, before=None, after=task)

    operation = {
        "schema_version": RECORD_SCHEMA_VERSION,
        "meta": {"revision": 1, "updated_at": "2026-12-14T00:00:00Z"},
        "cleanup": {
            "operation_id": op_id,
            "task_id": task_id,
            "state": "waiting_ack",
            "group_name": None,
            "submission_operation_id": "sub-op-1",
            "terminal_state": "failed",
            "created_at": "2026-12-14T00:00:00Z",
            "required_machines": ["g1"],
            "acknowledgements": {
                "g1": {
                    "machine_name": "g1",
                    "runtime_root": str(cfg.runtime_root),
                    "acknowledged_at": "2026-12-14T00:00:01Z",
                }
            },
            "pending_machines": [],
            "completed_at": None,
        },
    }
    write_active_operation(cfg, "cleanup", task_id, operation)
    retire_work(
        cfg,
        kind="cleanup",
        target_id=op_id,
        work_generation=op_id,
        state="intervention",
        proof={"source": "test_prior_intervention"},
    )

    removed = _finalize_cleanup_operation(cfg, operation)

    assert str(task_path(cfg.shared_root, task_id)) in removed
    assert not task_path(cfg.shared_root, task_id).exists()
    assert not active_operation_path(cfg, "cleanup", task_id).exists()
    archived = read_json(archived_operation_path(cfg, "cleanup", task_id))
    assert archived["cleanup"]["state"] == "completed"
    assert archived["cleanup"]["group_discovery_outcome"]["task"]["task"]["task_id"] == task_id
    assert read_projection_state(cfg)["state"] == "active"


def test_finalize_cleanup_operation_malformed_outcome_does_not_degrade_projection(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.runtime.cleanup_maintenance import _finalize_cleanup_operation
    from qqtools.plugins.qexp.runtime.dependency_projection import (
        projection_mutation,
        read_projection_state,
        synchronize_task_edges,
    )
    from qqtools.plugins.qexp.runtime.responsibility_store import Conflict

    cfg, _ = _make_project(tmp_path, local_machine="g1")
    task_id = "k4s3ffdj6nnc"
    op_id = f"cleanup-{task_id}"
    task = TaskRecord.new_ranked(task_id=task_id, machine="g1", spec=_spec(), queue_rank=1)
    task.submission_operation_id = "sub-op-2"
    task.state["projection"] = "failed"
    save_task(cfg, task)
    with projection_mutation(cfg):
        synchronize_task_edges(cfg, before=None, after=task)

    operation = {
        "schema_version": RECORD_SCHEMA_VERSION,
        "meta": {"revision": 1, "updated_at": "2026-12-14T00:00:00Z"},
        "cleanup": {
            "operation_id": op_id,
            "task_id": task_id,
            "state": "waiting_ack",
            "group_name": None,
            "submission_operation_id": "sub-op-2",
            "terminal_state": "failed",
            "created_at": "2026-12-14T00:00:00Z",
            "required_machines": ["g1"],
            "acknowledgements": {},
            "pending_machines": [],
            "completed_at": None,
            "group_discovery_outcome": "malformed",
        },
    }
    write_active_operation(cfg, "cleanup", task_id, operation)

    with pytest.raises(Conflict, match="malformed"):
        _finalize_cleanup_operation(cfg, operation)
    assert read_projection_state(cfg)["state"] == "active"
