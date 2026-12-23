"""Integration tests for ``projections.runner.{contracts, local_eligibility}`` (G2-PR08)."""

from __future__ import annotations

import ast
from dataclasses import fields
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp import isolation, kernel, project, storage
from qqtools.plugins.qexp.projections import runner

_T0 = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
_DIGEST_A = kernel.Digest("a" * 64)
_DIGEST_B = kernel.Digest("b" * 64)


def _sample_ids() -> tuple[
    kernel.OperationId, kernel.TaskId, kernel.AttemptId, kernel.AcquisitionId, kernel.MachineName
]:
    op_id = kernel.OperationId("obl-cleanup-001")
    task_id = kernel.TaskId("0194abc12345")
    attempt_id = kernel.AttemptId(task_id=task_id, attempt_number=1)
    acq_id = kernel.AcquisitionId("acq-001")
    machine = kernel.MachineName("node-a")
    return op_id, task_id, attempt_id, acq_id, machine


def test_reexports_and_outbox_tail_proof_exit_predicate() -> None:
    assert runner.OutboxTailProof is project.OutboxTailProof
    assert runner.ObligationKey is kernel.ObligationKey
    assert runner.ProgressScope is kernel.ProgressScope
    assert runner.WaitScope is kernel.WaitScope
    assert runner.WorkBudget is kernel.WorkBudget
    assert runner.BudgetReservation is kernel.BudgetReservation

    # All 4 (more, idle_blocking) combinations; confirmed_global_empty is audit-only.
    cases = [
        (False, False, True, True),
        (False, False, False, True),
        (False, True, False, False),
        (True, False, False, False),
        (True, True, False, False),
    ]
    for more, idle_blocking, global_empty, expected in cases:
        proof = runner.OutboxTailProof(
            more=more,
            idle_blocking=idle_blocking,
            confirmed_global_empty=global_empty,
            outbox_rev=kernel.Revision(1),
            active_slot_count=0 if global_empty else 1,
            deferred_count=0 if global_empty else 1,
        )
        assert runner.is_outbox_idle_clear(proof) is expected

    with pytest.raises(kernel.ValidationError):
        runner.is_outbox_idle_clear(object())  # type: ignore[arg-type]


def test_local_cleanup_intent_is_8_field_isomorphic_with_isolation() -> None:
    runner_fields = tuple(f.name for f in fields(runner.LocalCleanupIntent))
    iso_fields = tuple(f.name for f in fields(isolation.contracts.LocalCleanupIntent))
    assert len(runner_fields) == 8
    assert runner_fields == iso_fields

    op_id, task_id, attempt_id, _acq_id, machine = _sample_ids()
    intent = runner.LocalCleanupIntent(
        obligation_id=op_id,
        task_id=task_id,
        cleanup_revision=kernel.Revision(3),
        required_local_machine=machine,
        expected_attempt_ids=(attempt_id,),
        shared_proof_kind="task_terminal",
        shared_proof_ref="tasks/0194abc12345/v3.json",
        shared_proof_digest=_DIGEST_A,
    )
    round_trip = runner.LocalCleanupIntent.from_dict(intent.to_dict())
    assert round_trip == intent

    for valid_kind in ("task_terminal", "task_tombstone", "cleanup_operation"):
        item = runner.LocalCleanupIntent.from_dict({**intent.to_dict(), "shared_proof_kind": valid_kind})
        assert item.shared_proof_kind == valid_kind

    with pytest.raises(kernel.ValidationError, match="shared_proof_kind"):
        runner.LocalCleanupIntent(
            obligation_id=op_id,
            task_id=task_id,
            cleanup_revision=kernel.Revision(3),
            required_local_machine=machine,
            expected_attempt_ids=(attempt_id,),
            shared_proof_kind="arbitrary_kind",  # type: ignore[arg-type]
            shared_proof_ref="tasks/0194abc12345/v3.json",
            shared_proof_digest=_DIGEST_A,
        )
    with pytest.raises(kernel.ValidationError, match="shared_proof_kind"):
        runner.LocalCleanupIntent.from_dict({**intent.to_dict(), "shared_proof_kind": "none_present"})


def test_local_cleanup_ack_evidence_validation_and_conversion() -> None:
    runner_fields = tuple(f.name for f in fields(runner.LocalCleanupAckEvidence))
    iso_wire_fields = tuple(f.name for f in fields(isolation.contracts.LocalCleanupAckEvidence))
    assert len(runner_fields) == 10
    assert runner_fields[:4] == ("obligation_id", "task_id", "cleanup_revision", "machine_name")
    assert runner_fields[4:] == iso_wire_fields

    op_id, task_id, attempt_id, acq_id, machine = _sample_ids()
    attempt_2 = kernel.AttemptId(task_id=task_id, attempt_number=2)

    # Strictly reject unverified none_present.
    with pytest.raises(kernel.ValidationError, match="cleanup_receipt"):
        runner.LocalCleanupAckEvidence.from_wire_fields(
            obligation_id=op_id,
            task_id=task_id,
            cleanup_revision=kernel.Revision(4),
            machine_name=machine,
            proof_kind="none_present",
            receipt_id="rcpt-001",
            receipt_digest=_DIGEST_B,
            cleaned_acquisition_ids=(acq_id,),
            verified_attempt_ids=(attempt_id,),
            completed_at="2026-12-21T12:00:00Z",
        )

    # Reject incomplete verified_attempt_ids against expected_attempt_ids.
    with pytest.raises(kernel.ValidationError, match="Missing verified attempts"):
        runner.LocalCleanupAckEvidence.from_wire_fields(
            obligation_id=op_id,
            task_id=task_id,
            cleanup_revision=kernel.Revision(4),
            machine_name=machine,
            proof_kind="cleanup_receipt",
            receipt_id="rcpt-001",
            receipt_digest=_DIGEST_B,
            cleaned_acquisition_ids=(acq_id,),
            verified_attempt_ids=(attempt_id,),
            completed_at="2026-12-21T12:00:00Z",
            expected_attempt_ids=(attempt_id, attempt_2),
        )

    # Reject cross-task attempt_id.
    other_attempt = kernel.AttemptId(task_id=kernel.TaskId("0194abcdef99"), attempt_number=1)
    with pytest.raises(kernel.ValidationError, match="not in"):
        runner.LocalCleanupAckEvidence.from_wire_fields(
            obligation_id=op_id,
            task_id=task_id,
            cleanup_revision=kernel.Revision(4),
            machine_name=machine,
            proof_kind="verified_no_local_residue",
            receipt_id="rcpt-002",
            receipt_digest=_DIGEST_B,
            cleaned_acquisition_ids=(),
            verified_attempt_ids=(other_attempt,),
            completed_at="2026-12-21T12:00:00Z",
        )

    ev = runner.LocalCleanupAckEvidence.from_wire_fields(
        obligation_id=op_id,
        task_id=task_id,
        cleanup_revision=kernel.Revision(4),
        machine_name=machine,
        proof_kind="cleanup_receipt",
        receipt_id="rcpt-003",
        receipt_digest=_DIGEST_B,
        cleaned_acquisition_ids=(acq_id,),
        verified_attempt_ids=(attempt_id, attempt_2),
        completed_at="2026-12-21T12:00:00Z",
        expected_attempt_ids=(attempt_id,),
    )
    assert runner.LocalCleanupAckEvidence.from_dict(ev.to_dict()) == ev

    req = ev.to_cleanup_ack_request(expected_attempt_ids=(attempt_id, attempt_2))
    assert type(req) is project.CleanupAckRequest
    assert req.obligation_id == op_id
    assert req.task_id == task_id
    assert req.machine_name == machine
    assert req.proof_kind == "cleanup_receipt"
    assert req.receipt_id == "rcpt-003"
    assert req.receipt_digest == _DIGEST_B
    assert req.verified_attempt_ids == frozenset({attempt_id, attempt_2})
    assert req.acknowledged_at == "2026-12-21T12:00:00Z"


def test_local_eligibility_lock_rank_and_read_only_guard(tmp_path: Path) -> None:
    assert int(runner.LocalMaintenanceEligibilityLockRank.MAINTENANCE_LOCAL_ELIGIBILITY) == 80
    assert runner.PEER_LOCAL_RECHECK_SECONDS == 15.0
    assert runner.LOCAL_BLOCKER_RECHECK_SECONDS == 5.0
    assert runner.ELIGIBILITY_MAX_BYTES == 1_048_576
    assert runner.ELIGIBILITY_LAZY_VERIFY_BATCH == 16

    runtime_root = tmp_path / "runtime"
    runtime_root.mkdir()
    store = runner.LocalEligibilityStore(runtime_root, project_key="proj-alpha")

    # Under read_only_guard with absent lock/state files, read view must return empty without writing.
    with storage.read_only_guard("test_ro"):
        snap = store.read_local_eligibility_view()
    assert snap.merge_seq == 0
    assert snap.entries == {}
    assert snap.local_order == ()
    assert not store.lock_key.path.exists()
    assert not store.file_path.exists()


def test_local_eligibility_merge_seq_cas_blocks_stale_resurrection(tmp_path: Path) -> None:
    store = runner.LocalEligibilityStore(tmp_path / "rt", project_key="proj-cas")

    # Worker A observes merge_seq=0 and reports LOCAL_BLOCKER (5s recheck).
    r1 = store.merge_step_result(
        obligation_id="obl-1",
        wait_scope=kernel.WaitScope.LOCAL_BLOCKER,
        now_utc=_T0,
        expected_merge_seq=0,
    )
    assert r1.applied is True
    assert r1.merge_seq == 1
    assert r1.snapshot.entries["obl-1"].defer_until == kernel.format_utc_seconds(_T0 + timedelta(seconds=5))

    # Worker B clears obl-1 at merge_seq=1 -> merge_seq=2.
    r2 = store.merge_step_result(
        obligation_id="obl-1",
        wait_scope=kernel.WaitScope.NONE,
        now_utc=_T0 + timedelta(seconds=1),
        expected_merge_seq=1,
        clear_entry=True,
    )
    assert r2.applied is True
    assert r2.merge_seq == 2
    assert "obl-1" not in r2.snapshot.entries

    # Stale Worker A (still holding expected_merge_seq=0) tries to resurrect LOCAL_BLOCKER.
    stale_blocker = store.merge_step_result(
        obligation_id="obl-1",
        wait_scope=kernel.WaitScope.LOCAL_BLOCKER,
        now_utc=_T0 + timedelta(seconds=2),
        expected_merge_seq=0,
    )
    assert stale_blocker.applied is False
    assert stale_blocker.conflict is True
    assert stale_blocker.merge_seq == 2
    assert "obl-1" not in stale_blocker.snapshot.entries

    # Stale worker also cannot resurrect PEER_LOCAL (15s recheck) at expected_merge_seq=1.
    stale_peer = store.merge_step_result(
        obligation_id="obl-1",
        wait_scope=kernel.WaitScope.PEER_LOCAL,
        now_utc=_T0 + timedelta(seconds=2),
        expected_merge_seq=1,
    )
    assert stale_peer.applied is False
    assert stale_peer.conflict is True
    assert "obl-1" not in store.read_local_eligibility_view().entries

    # Fresh write at merge_seq=2 applies PEER_LOCAL with exact 15s window.
    r3 = store.merge_step_result(
        obligation_id="obl-2",
        wait_scope=kernel.WaitScope.PEER_LOCAL,
        now_utc=_T0 + timedelta(seconds=3),
        expected_merge_seq=2,
    )
    assert r3.applied is True
    assert r3.merge_seq == 3
    assert r3.snapshot.entries["obl-2"].defer_until == kernel.format_utc_seconds(_T0 + timedelta(seconds=18))


def test_local_eligibility_fifo_rotation_and_lazy_verify_and_byte_bound(tmp_path: Path) -> None:
    store = runner.LocalEligibilityStore(tmp_path / "rt", project_key="proj-fifo")

    seq = 0
    for oid in ("obl-a", "obl-b", "obl-c"):
        res = store.merge_step_result(
            obligation_id=oid,
            wait_scope=kernel.WaitScope.NONE,
            now_utc=_T0,
            expected_merge_seq=seq,
        )
        seq = res.merge_seq
    assert store.read_local_eligibility_view().local_order == ("obl-a", "obl-b", "obl-c")

    # Cycling each head item rotates fairly without starving any obligation.
    res = store.merge_step_result(
        obligation_id="obl-a",
        wait_scope=kernel.WaitScope.NONE,
        now_utc=_T0,
        expected_merge_seq=seq,
    )
    assert res.snapshot.local_order == ("obl-b", "obl-c", "obl-a")
    assert res.snapshot.project_local_order() == ((0, "obl-b"), (1, "obl-c"), (2, "obl-a"))

    # Lazy verification processes at most ELIGIBILITY_LAZY_VERIFY_BATCH (16) entries per pass.
    seq = res.merge_seq
    for idx in range(20):
        res = store.merge_step_result(
            obligation_id=f"item-{idx:02d}",
            wait_scope=kernel.WaitScope.PEER_LOCAL,
            now_utc=_T0,
            expected_merge_seq=seq,
        )
        seq = res.merge_seq
    seen: list[str] = []
    v1 = store.verify_batch(
        now_utc=_T0 + timedelta(seconds=1),
        verify_entry=lambda entry: seen.append(entry.obligation_id) or entry.obligation_id != "item-00",
    )
    assert v1.verified_count == 16
    assert len(seen) == 16
    assert v1.evicted_count == 1
    assert "item-00" not in v1.snapshot.entries
    # Next pass starts at item-16 (not item-17!) despite eviction of item-00.
    seen_2: list[str] = []
    v2 = store.verify_batch(
        now_utc=_T0 + timedelta(seconds=2),
        verify_entry=lambda entry: seen_2.append(entry.obligation_id) or True,
        max_items=4,
    )
    assert v2.verified_count == 4
    assert seen_2[0] == "item-16"

    # Byte bound enforces strict <= max_bytes by pruning expired/oldest entries.
    bounded = runner.LocalEligibilityStore(tmp_path / "rt-bounded", project_key="proj-cap", max_bytes=1024)
    b_seq = 0
    for idx in range(30):
        out = bounded.merge_step_result(
            obligation_id=f"cap-item-{idx:03d}",
            wait_scope=kernel.WaitScope.LOCAL_BLOCKER,
            now_utc=_T0 + timedelta(seconds=idx),
            expected_merge_seq=b_seq,
        )
        b_seq = out.merge_seq
    encoded = storage.canonical_json_bytes(bounded.read_local_eligibility_view().to_dict())
    assert len(encoded) <= 1024


def test_local_eligibility_forbids_nested_shared_and_local_locks(tmp_path: Path) -> None:
    locks = storage.LockHierarchy()
    store = runner.LocalEligibilityStore(tmp_path / "rt", project_key="proj-lock", locks=locks)

    shared_key = storage.LockKey(domain="shared", rank=10, path=tmp_path / "shared.lock")
    with locks.shared(shared_key, create=True):
        with pytest.raises(storage.LockOrderViolationError):
            store.merge_step_result(
                obligation_id="obl-1",
                wait_scope=kernel.WaitScope.LOCAL_BLOCKER,
                now_utc=_T0,
                expected_merge_seq=0,
            )
        with pytest.raises(storage.LockOrderViolationError):
            store.read_local_eligibility_view()

    other_local_key = storage.LockKey(domain="local", rank=20, path=tmp_path / "other-local.lock")
    with locks.exclusive(other_local_key, create=True):
        with pytest.raises(storage.LockOrderViolationError):
            store.merge_step_result(
                obligation_id="obl-1",
                wait_scope=kernel.WaitScope.LOCAL_BLOCKER,
                now_utc=_T0,
                expected_merge_seq=0,
            )


def test_runner_modules_respect_import_whitelist() -> None:
    runner_dir = Path(runner.__file__).parent
    forbidden = ("machine", "execution", "isolation", "agent", "app")
    for py_path in sorted(runner_dir.glob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for bad in forbidden:
                    assert f"qexp.{bad}" not in node.module
                    assert node.module != bad
                if node.level >= 2 and node.module.split(".")[0] in forbidden:
                    raise AssertionError(f"Forbidden relative import {node.module} in {py_path.name}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert f"qexp.{bad}" not in alias.name
