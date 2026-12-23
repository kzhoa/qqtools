"""Integration tests for ``qexp_v2.execution.{evidence, env, launch_gate}``.

Exercises real filesystem durability, ``O_NOFOLLOW`` symlink rejection,
``LAUNCH_GATE(50)`` mutual exclusion, dual-runner competition, ``task_env``
verification, guardian env lossless round-trips, and zero-``machine`` runner-leaf
import isolation (without ``setuptools`` or ``rich``).
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.execution.env import (
    GUARDIAN_TARGET_ENV_PREFIX,
    PORTABLE_ENV_KEYS,
    TASK_ENV_CURATED_KEYS,
    TOOLCHAIN_ENV_KEYS,
    decode_guardian_target_env,
    encode_guardian_target_env,
    resolve_task_env,
    verify_task_env_digest,
)
from qqtools.plugins.qexp.execution.errors import (
    AlreadyClaimedByOtherError,
    EvidenceCorruptError,
    LaunchGateError,
    TaskEnvResolutionError,
)
from qqtools.plugins.qexp.execution.evidence import (
    EVIDENCE_MAX_BYTES,
    EVIDENCE_SCHEMA_VERSION,
    ExitRecord,
    IntentPendingRecord,
    LaunchAbortedRecord,
    LaunchIntentRecord,
    RegistrationRecord,
    attempt_evidence_dir,
    evidence_record_digest,
    exit_path,
    intent_path,
    intent_pending_path,
    launch_aborted_path,
    progress_mailbox_path,
    read_exit,
    read_intent_pending,
    read_launch_aborted,
    read_launch_intent,
    read_registration,
    registration_path,
    termination_dir,
    write_exit,
    write_intent_pending,
    write_launch_aborted,
    write_launch_intent,
    write_registration,
)
from qqtools.plugins.qexp.execution.launch_gate import (
    LaunchGateLock,
    LocalLaunchGateLockRank,
    claim_intent_pending,
    commit_launch_intent,
    launch_gate_lock_key,
    launch_gate_lock_path,
    seal_launch_aborted,
)
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    BootId,
    Digest,
    FencingToken,
    HostId,
    Incarnation,
    InstanceId,
    LaunchClaimant,
    LaunchId,
    MachineName,
    Nonce,
    ProcessIdentity,
    ProjectId,
    RuntimeId,
    TaskId,
    ValidationError,
)
from qqtools.plugins.qexp.storage.codec import canonical_json_digest
from qqtools.plugins.qexp.storage.errors import AlreadyExistsError, RecordSizeError
from qqtools.plugins.qexp.storage.locks import assert_lock_stack_empty

REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src"

_PROJECT_ID = ProjectId("proj-alpha")
_TASK_ID = TaskId("0123456789ab")
_ATTEMPT_ID = AttemptId(_TASK_ID, 1)
_ACQ_ID = AcquisitionId("acq-1")
_LAUNCH_ID = LaunchId("b" * 32)
_NONCE_1 = Nonce("c" * 32)
_NONCE_2 = Nonce("d" * 32)
_RUNTIME_A = RuntimeId("a" * 64)
_RUNTIME_B = RuntimeId("e" * 64)
_INSTANCE_ID = InstanceId("f" * 32)
_HOST_ID = HostId("host-node-1")
_BOOT_ID = BootId("00000000-0000-4000-8000-000000000001")
_TIMESTAMP = "2026-12-20T14:00:00.000000Z"


def _make_claimant(*, nonce: Nonce = _NONCE_1, wrapper_pid: int = 12345) -> LaunchClaimant:
    return LaunchClaimant(
        runtime_id=_RUNTIME_A,
        project_id=_PROJECT_ID,
        binding_gen=Incarnation("inc-1"),
        acquisition_id=_ACQ_ID,
        attempt_id=_ATTEMPT_ID,
        fencing_token=FencingToken(7),
        launch_id=_LAUNCH_ID,
        runner_nonce=nonce,
        host_id=_HOST_ID,
        boot_id=_BOOT_ID,
        pid_ns=4026531836,
        wrapper_pid=wrapper_pid,
        wrapper_start_ticks=98765432,
    )


def _make_process_identity() -> ProcessIdentity:
    return ProcessIdentity(
        host_id=_HOST_ID,
        boot_id=_BOOT_ID,
        pid_ns=4026531836,
        wrapper_pid=12345,
        wrapper_start_ticks=98765432,
        process_group_id=12346,
        process_group_start_ticks=98765499,
    )


def _make_intent_pending(*, nonce: Nonce = _NONCE_1, wrapper_pid: int = 12345) -> IntentPendingRecord:
    return IntentPendingRecord(
        task_id=_TASK_ID,
        attempt_number=1,
        claimant=_make_claimant(nonce=nonce, wrapper_pid=wrapper_pid),
        created_at=_TIMESTAMP,
    )


def _make_launch_aborted(
    *,
    status: str = "COMPENSATED_CLOSED",
    nonce: Nonce | None = _NONCE_1,
    cause: str = "creator_dead_before_intent",
) -> LaunchAbortedRecord:
    return LaunchAbortedRecord(
        status=status,  # type: ignore[arg-type]
        project_id=_PROJECT_ID,
        task_id=_TASK_ID,
        attempt_id=_ATTEMPT_ID,
        acquisition_id=_ACQ_ID,
        fencing_token=FencingToken(7),
        launch_id=_LAUNCH_ID,
        runner_nonce=nonce,
        cause=cause,
        revocation_proof={"release_due": True, "tx_id": "tx-rev-1"} if status == "REVOKED" else None,
        sealed_by_instance_id=_INSTANCE_ID,
        created_at=_TIMESTAMP,
    )


def _make_launch_intent(*, nonce: Nonce = _NONCE_1, wrapper_pid: int = 12345) -> LaunchIntentRecord:
    return LaunchIntentRecord(
        claimant=_make_claimant(nonce=nonce, wrapper_pid=wrapper_pid),
        task_id=_TASK_ID,
        attempt_number=1,
        assigned_gpus=(0, 2),
        is_cpu_only=False,
        command=(sys.executable, "-c", "print('hi')"),
        working_directory="/work/proj",
        consume_winner_proof={
            "cell_incarnation": "cell-1",
            "rev": 3,
            "tx_id": "tx-win-1",
            "commit_nonce": "1" * 32,
        },
        created_at=_TIMESTAMP,
    )


def _make_registration() -> RegistrationRecord:
    return RegistrationRecord(
        project_id=_PROJECT_ID,
        task_id=_TASK_ID,
        attempt_id=_ATTEMPT_ID,
        attempt_number=1,
        acquisition_id=_ACQ_ID,
        fencing_token=FencingToken(7),
        launch_id=_LAUNCH_ID,
        runner_nonce=_NONCE_1,
        machine_name=MachineName("gpu-node-1"),
        process_identity=_make_process_identity(),
        assigned_gpus=(0, 2),
        is_cpu_only=False,
        command=(sys.executable, "-c", "print('hi')"),
        working_directory="/work/proj",
        process_created_at=_TIMESTAMP,
        created_at=_TIMESTAMP,
    )


def _make_exit(*, exit_code: int = 0, sig: int | None = None) -> ExitRecord:
    return ExitRecord(
        project_id=_PROJECT_ID,
        task_id=_TASK_ID,
        attempt_id=_ATTEMPT_ID,
        attempt_number=1,
        acquisition_id=_ACQ_ID,
        fencing_token=FencingToken(7),
        launch_id=_LAUNCH_ID,
        runner_nonce=_NONCE_1,
        process_identity=_make_process_identity(),
        observed_exit_code=exit_code,
        signal=sig,
        observed_at=_TIMESTAMP,
    )


def _make_task_env_doc(
    *,
    inherit_mode: str = "auto",
    explicit_env: dict[str, str] | None = None,
    captured_present: dict[str, str] | None = None,
    captured_unset: list[str] | None = None,
    submitting_runtime_id: str | None = _RUNTIME_A.value,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "schema_version": 2,
        "submitting_runtime_id": submitting_runtime_id,
        "captured_present": {} if captured_present is None else captured_present,
        "captured_unset": [] if captured_unset is None else captured_unset,
        "tasks": [
            {
                "task_id": _TASK_ID.value,
                "inherit_mode": inherit_mode,
                "explicit_env": {} if explicit_env is None else explicit_env,
            }
        ],
    }
    return {**body, "env_digest": canonical_json_digest(body)}


def test_evidence_paths_and_five_immutable_records_roundtrip(tmp_path: Path) -> None:
    assert EVIDENCE_SCHEMA_VERSION == 2
    assert EVIDENCE_MAX_BYTES == 65_536

    ev_dir = attempt_evidence_dir(tmp_path, _PROJECT_ID, _ATTEMPT_ID)
    assert ev_dir == tmp_path / "evidence" / _PROJECT_ID.value / _ATTEMPT_ID.value
    assert intent_pending_path(tmp_path, _PROJECT_ID, _ATTEMPT_ID) == ev_dir / "intent_pending.json"
    assert launch_aborted_path(tmp_path, _PROJECT_ID, _ATTEMPT_ID) == ev_dir / "launch_aborted.json"
    assert intent_path(tmp_path, _PROJECT_ID, _ATTEMPT_ID) == ev_dir / "intent.json"
    assert registration_path(tmp_path, _PROJECT_ID, _ATTEMPT_ID) == ev_dir / "registration.json"
    assert exit_path(tmp_path, _PROJECT_ID, _ATTEMPT_ID) == ev_dir / "exit.json"
    assert termination_dir(tmp_path, _PROJECT_ID, _ATTEMPT_ID) == ev_dir / "termination"
    assert progress_mailbox_path(tmp_path, _PROJECT_ID, _ATTEMPT_ID) == ev_dir / "progress.json"

    assert read_intent_pending(tmp_path, _PROJECT_ID, _ATTEMPT_ID) is None
    assert read_launch_aborted(tmp_path, _PROJECT_ID, _ATTEMPT_ID) is None
    assert read_launch_intent(tmp_path, _PROJECT_ID, _ATTEMPT_ID) is None
    assert read_registration(tmp_path, _PROJECT_ID, _ATTEMPT_ID) is None
    assert read_exit(tmp_path, _PROJECT_ID, _ATTEMPT_ID) is None

    pending = _make_intent_pending()
    aborted = _make_launch_aborted(status="REVOKED")
    intent = _make_launch_intent()
    reg = _make_registration()
    exit_rec = _make_exit(exit_code=78, sig=None)

    write_intent_pending(tmp_path, pending)
    write_launch_aborted(tmp_path, aborted)
    write_launch_intent(tmp_path, intent)
    write_registration(tmp_path, reg)
    write_exit(tmp_path, exit_rec)

    assert read_intent_pending(tmp_path, _PROJECT_ID, _ATTEMPT_ID) == pending
    assert read_launch_aborted(tmp_path, _PROJECT_ID, _ATTEMPT_ID) == aborted
    assert read_launch_intent(tmp_path, _PROJECT_ID, _ATTEMPT_ID) == intent
    assert read_registration(tmp_path, _PROJECT_ID, _ATTEMPT_ID) == reg
    assert read_exit(tmp_path, _PROJECT_ID, _ATTEMPT_ID) == exit_rec

    for rec in (pending, aborted, intent, reg, exit_rec):
        digest = evidence_record_digest(rec)
        assert isinstance(digest, Digest)
        assert digest.value == canonical_json_digest(rec.to_dict())

    # All 5 files are strictly write-once.
    with pytest.raises(AlreadyExistsError):
        write_intent_pending(tmp_path, pending)
    with pytest.raises(AlreadyExistsError):
        write_launch_aborted(tmp_path, aborted)
    with pytest.raises(AlreadyExistsError):
        write_launch_intent(tmp_path, intent)
    with pytest.raises(AlreadyExistsError):
        write_registration(tmp_path, reg)
    with pytest.raises(AlreadyExistsError):
        write_exit(tmp_path, exit_rec)


def test_evidence_validation_rejects_unknown_keys_bool_exit_symlink_and_oversize(tmp_path: Path) -> None:
    pending = _make_intent_pending()
    pending_file = write_intent_pending(tmp_path, pending)
    payload = pending.to_dict()
    payload["extra_unknown"] = 1
    pending_file.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(EvidenceCorruptError):
        read_intent_pending(tmp_path, _PROJECT_ID, _ATTEMPT_ID)

    # Reject unknown key inside nested claimant.
    nested_bad = pending.to_dict()
    nested_bad["claimant"]["unexpected"] = True
    pending_file.write_text(json.dumps(nested_bad), encoding="utf-8")
    with pytest.raises(EvidenceCorruptError):
        read_intent_pending(tmp_path, _PROJECT_ID, _ATTEMPT_ID)

    # Reject wrong schema_version.
    bad_ver = pending.to_dict()
    bad_ver["schema_version"] = 1
    pending_file.write_text(json.dumps(bad_ver), encoding="utf-8")
    with pytest.raises(EvidenceCorruptError):
        read_intent_pending(tmp_path, _PROJECT_ID, _ATTEMPT_ID)

    # Reject bool/None/float observed_exit_code in both constructor and reader.
    for bad_code in (True, False, None, 0.0):
        with pytest.raises(ValidationError):
            _make_exit(exit_code=bad_code)  # type: ignore[arg-type]

    exit_file = write_exit(tmp_path, _make_exit(exit_code=0))
    for bad_code in (True, False, None, 1.5):
        bad_exit = _make_exit(exit_code=0).to_dict()
        bad_exit["observed_exit_code"] = bad_code
        exit_file.write_text(json.dumps(bad_exit), encoding="utf-8")
        with pytest.raises(EvidenceCorruptError):
            read_exit(tmp_path, _PROJECT_ID, _ATTEMPT_ID)

    # Reject symlink evidence file.
    real_target = tmp_path / "real-intent.json"
    real_target.write_text(json.dumps(_make_launch_intent().to_dict()), encoding="utf-8")
    symlink_path = intent_path(tmp_path, _PROJECT_ID, _ATTEMPT_ID)
    symlink_path.symlink_to(real_target)
    with pytest.raises(EvidenceCorruptError):
        read_launch_intent(tmp_path, _PROJECT_ID, _ATTEMPT_ID)

    # Reject oversize evidence file (> 65_536 bytes) on both read and write.
    reg_file = registration_path(tmp_path, _PROJECT_ID, _ATTEMPT_ID)
    reg_file.write_bytes(b" " * (EVIDENCE_MAX_BYTES + 1))
    with pytest.raises(EvidenceCorruptError):
        read_registration(tmp_path, _PROJECT_ID, _ATTEMPT_ID)

    oversize_aborted = _make_launch_aborted(
        cause="x" * 100,
    )
    huge_proof = {"blob": "a" * (EVIDENCE_MAX_BYTES + 10)}
    oversize_record = LaunchAbortedRecord(
        status="REVOKED",
        project_id=_PROJECT_ID,
        task_id=_TASK_ID,
        attempt_id=_ATTEMPT_ID,
        acquisition_id=_ACQ_ID,
        fencing_token=FencingToken(7),
        launch_id=_LAUNCH_ID,
        runner_nonce=_NONCE_1,
        cause=oversize_aborted.cause,
        revocation_proof=huge_proof,
        sealed_by_instance_id=_INSTANCE_ID,
        created_at=_TIMESTAMP,
    )
    other_attempt = AttemptId(_TASK_ID, 2)
    other_record = LaunchAbortedRecord(
        status="REVOKED",
        project_id=_PROJECT_ID,
        task_id=_TASK_ID,
        attempt_id=other_attempt,
        acquisition_id=_ACQ_ID,
        fencing_token=FencingToken(7),
        launch_id=_LAUNCH_ID,
        runner_nonce=_NONCE_1,
        cause="too_big",
        revocation_proof=oversize_record.revocation_proof,
        sealed_by_instance_id=_INSTANCE_ID,
        created_at=_TIMESTAMP,
    )
    with pytest.raises(RecordSizeError):
        write_launch_aborted(tmp_path, other_record)

    # Reject bool in nested ProcessIdentity fields and unknown proof keys.
    reg_bad = _make_registration().to_dict()
    reg_bad["process_identity"]["pid_ns"] = True
    reg_file.write_text(json.dumps(reg_bad), encoding="utf-8")
    with pytest.raises(EvidenceCorruptError):
        read_registration(tmp_path, _PROJECT_ID, _ATTEMPT_ID)

    # Reject mutating revocation_proof after construction.
    proof_src: dict[str, Any] = {"nested": {"flag": True}}
    aborted_rec = LaunchAbortedRecord(
        status="REVOKED",
        project_id=_PROJECT_ID,
        task_id=_TASK_ID,
        attempt_id=_ATTEMPT_ID,
        acquisition_id=_ACQ_ID,
        fencing_token=FencingToken(7),
        launch_id=_LAUNCH_ID,
        runner_nonce=_NONCE_1,
        cause="revoked",
        revocation_proof=proof_src,
        sealed_by_instance_id=_INSTANCE_ID,
        created_at=_TIMESTAMP,
    )
    proof_src["nested"]["flag"] = False
    assert aborted_rec.revocation_proof is not None
    assert aborted_rec.revocation_proof["nested"]["flag"] is True


def test_launch_gate_dual_runner_competition_and_idempotency(tmp_path: Path) -> None:
    assert LocalLaunchGateLockRank.LAUNCH_GATE == 50
    lock_path = launch_gate_lock_path(tmp_path, _PROJECT_ID, _ATTEMPT_ID)
    assert lock_path == tmp_path / "locks" / f"launch-{_PROJECT_ID.value}-{_ATTEMPT_ID.value}.lock"
    key = launch_gate_lock_key(tmp_path, _PROJECT_ID, _ATTEMPT_ID)
    assert key.domain == "local"
    assert key.rank == 50
    assert key.path == lock_path

    runner1 = _make_intent_pending(nonce=_NONCE_1, wrapper_pid=1001)
    runner2 = _make_intent_pending(nonce=_NONCE_2, wrapper_pid=1002)

    won = claim_intent_pending(machine_root=tmp_path, record=runner1)
    assert won == runner1
    assert_lock_stack_empty()

    # Same claimant is idempotent.
    assert claim_intent_pending(machine_root=tmp_path, record=runner1) == runner1
    assert_lock_stack_empty()

    # Runner 2 with different runner_nonce loses.
    with pytest.raises(AlreadyClaimedByOtherError):
        claim_intent_pending(machine_root=tmp_path, record=runner2)
    assert_lock_stack_empty()

    # Commit with mismatched runner_nonce fails.
    with pytest.raises(AlreadyClaimedByOtherError):
        commit_launch_intent(machine_root=tmp_path, record=_make_launch_intent(nonce=_NONCE_2, wrapper_pid=1002))
    assert_lock_stack_empty()

    # Non-blocking acquisition while another thread holds the lock yields retryable LaunchGateError.
    held = threading.Event()
    release = threading.Event()
    holder_errors: list[BaseException] = []

    def _hold_lock() -> None:
        try:
            with LaunchGateLock(tmp_path, _PROJECT_ID, _ATTEMPT_ID, blocking=True) as acq:
                assert acq.acquired
                held.set()
                release.wait(timeout=5.0)
            assert_lock_stack_empty()
        except BaseException as exc:  # pragma: no cover - surfaced on main thread
            holder_errors.append(exc)
            held.set()

    holder = threading.Thread(target=_hold_lock)
    holder.start()
    try:
        assert held.wait(timeout=5.0)
        assert holder_errors == []
        with pytest.raises(LaunchGateError) as exc_info:
            claim_intent_pending(machine_root=tmp_path, record=runner1, blocking=False)
        assert exc_info.value.code == "launch_gate_busy"
        assert exc_info.value.retryable is True
    finally:
        release.set()
        holder.join(timeout=5.0)
    assert holder_errors == []
    assert_lock_stack_empty()


def test_launch_gate_physical_mutual_exclusion_aborted_vs_intent(tmp_path: Path) -> None:
    # Scenario A: seal_launch_aborted wins -> commit_launch_intent and claim_intent_pending fail.
    aborted = _make_launch_aborted(status="COMPENSATED_CLOSED")
    sealed = seal_launch_aborted(machine_root=tmp_path, record=aborted)
    assert sealed == aborted
    assert_lock_stack_empty()

    # Idempotent re-seal with matching (status, attempt_id, launch_id).
    assert seal_launch_aborted(machine_root=tmp_path, record=aborted) == aborted
    assert_lock_stack_empty()

    # Conflicting status fails.
    with pytest.raises(LaunchGateError):
        seal_launch_aborted(machine_root=tmp_path, record=_make_launch_aborted(status="REVOKED"))
    assert_lock_stack_empty()

    with pytest.raises(LaunchGateError, match="launch_already_aborted"):
        claim_intent_pending(machine_root=tmp_path, record=_make_intent_pending())
    assert_lock_stack_empty()

    with pytest.raises(LaunchGateError, match="launch_aborted"):
        commit_launch_intent(machine_root=tmp_path, record=_make_launch_intent())
    assert_lock_stack_empty()

    # Scenario B: claim + commit_launch_intent wins -> seal_launch_aborted fails.
    root_b = tmp_path / "case-b"
    pending = _make_intent_pending()
    claim_intent_pending(machine_root=root_b, record=pending)
    assert_lock_stack_empty()

    intent = _make_launch_intent()
    committed = commit_launch_intent(machine_root=root_b, record=intent)
    assert committed == intent
    assert_lock_stack_empty()

    # Idempotent re-commit with identical record.
    assert commit_launch_intent(machine_root=root_b, record=intent) == intent
    assert_lock_stack_empty()

    with pytest.raises(LaunchGateError, match="launch_intent_already_committed"):
        seal_launch_aborted(machine_root=root_b, record=_make_launch_aborted(status="REVOKED"))
    assert_lock_stack_empty()

    # Scenario C: commit_launch_intent without intent_pending.json fails.
    root_c = tmp_path / "case-c"
    with pytest.raises(LaunchGateError) as missing_exc:
        commit_launch_intent(machine_root=root_c, record=_make_launch_intent())
    assert missing_exc.value.code == "intent_pending_missing"
    assert_lock_stack_empty()


def test_evidence_readers_reject_cross_project_and_cross_attempt_copies(tmp_path: Path) -> None:
    other_project = ProjectId("proj-beta")
    other_attempt = AttemptId(_TASK_ID, 2)

    records = (
        ("intent_pending", _make_intent_pending(), write_intent_pending, read_intent_pending),
        ("launch_aborted", _make_launch_aborted(status="REVOKED"), write_launch_aborted, read_launch_aborted),
        ("intent", _make_launch_intent(), write_launch_intent, read_launch_intent),
        ("registration", _make_registration(), write_registration, read_registration),
        ("exit", _make_exit(exit_code=0), write_exit, read_exit),
    )

    for label, record, writer, reader in records:
        src_file = writer(tmp_path, record)
        raw_bytes = src_file.read_bytes()

        # Copy into another project with the same attempt_id.
        cross_proj_dir = attempt_evidence_dir(tmp_path, other_project, _ATTEMPT_ID)
        cross_proj_dir.mkdir(parents=True, exist_ok=True)
        (cross_proj_dir / src_file.name).write_bytes(raw_bytes)
        with pytest.raises(EvidenceCorruptError, match="does not match requested path"):
            reader(tmp_path, other_project, _ATTEMPT_ID)

        # Copy into another attempt_id within the same project.
        cross_att_dir = attempt_evidence_dir(tmp_path, _PROJECT_ID, other_attempt)
        cross_att_dir.mkdir(parents=True, exist_ok=True)
        (cross_att_dir / src_file.name).write_bytes(raw_bytes)
        with pytest.raises(EvidenceCorruptError, match="does not match requested path"):
            reader(tmp_path, _PROJECT_ID, other_attempt)

        # Original location continues to read cleanly.
        assert reader(tmp_path, _PROJECT_ID, _ATTEMPT_ID) == record, label


def test_seal_launch_aborted_validates_pending_claimant_replay_and_no_pending(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import qqtools.plugins.qexp.execution.launch_gate as launch_gate_mod

    def _aborted(
        *,
        status: str = "COMPENSATED_CLOSED",
        fencing_token: int = 7,
        acq_id: AcquisitionId = _ACQ_ID,
        launch_id: LaunchId = _LAUNCH_ID,
        nonce: Nonce | None = _NONCE_1,
    ) -> LaunchAbortedRecord:
        return LaunchAbortedRecord(
            status=status,  # type: ignore[arg-type]
            project_id=_PROJECT_ID,
            task_id=_TASK_ID,
            attempt_id=_ATTEMPT_ID,
            acquisition_id=acq_id,
            fencing_token=FencingToken(fencing_token),
            launch_id=launch_id,
            runner_nonce=nonce,
            cause="abort_check",
            revocation_proof={"release_due": True} if status == "REVOKED" else None,
            sealed_by_instance_id=_INSTANCE_ID,
            created_at=_TIMESTAMP,
        )

    # Case 1: With intent_pending at fence 7, fence 999 and mismatched nonce are rejected.
    pending_root = tmp_path / "with-pending"
    claim_intent_pending(machine_root=pending_root, record=_make_intent_pending(nonce=_NONCE_1))
    with pytest.raises(LaunchGateError) as fence_exc:
        seal_launch_aborted(machine_root=pending_root, record=_aborted(fencing_token=999))
    assert fence_exc.value.code == "launch_aborted_claimant_mismatch"
    assert read_launch_aborted(pending_root, _PROJECT_ID, _ATTEMPT_ID) is None

    with pytest.raises(LaunchGateError) as nonce_exc:
        seal_launch_aborted(machine_root=pending_root, record=_aborted(nonce=_NONCE_2))
    assert nonce_exc.value.code == "launch_aborted_claimant_mismatch"
    assert read_launch_aborted(pending_root, _PROJECT_ID, _ATTEMPT_ID) is None

    # Matching fence-7 seal succeeds and accepts matching replay (including runner_nonce=None).
    winner = _aborted(fencing_token=7, nonce=_NONCE_1)
    assert seal_launch_aborted(machine_root=pending_root, record=winner) == winner
    assert seal_launch_aborted(machine_root=pending_root, record=_aborted(fencing_token=7, nonce=None)) == winner

    # Case 2: Legitimate no-pending compensation succeeds and rejects mismatched replays.
    no_pending_root = tmp_path / "no-pending"
    comp = _aborted(fencing_token=7, nonce=None)
    assert read_intent_pending(no_pending_root, _PROJECT_ID, _ATTEMPT_ID) is None
    assert seal_launch_aborted(machine_root=no_pending_root, record=comp) == comp
    assert seal_launch_aborted(machine_root=no_pending_root, record=comp) == comp
    assert seal_launch_aborted(machine_root=no_pending_root, record=_aborted(fencing_token=7, nonce=_NONCE_1)) == comp

    for bad_replay in (
        _aborted(fencing_token=999, nonce=None),
        _aborted(acq_id=AcquisitionId("acq-other"), nonce=None),
        _aborted(launch_id=LaunchId("9" * 32), nonce=None),
        _aborted(status="REVOKED", nonce=None),
    ):
        with pytest.raises(LaunchGateError) as conflict_exc:
            seal_launch_aborted(machine_root=no_pending_root, record=bad_replay)
        assert conflict_exc.value.code == "launch_aborted_conflict"

    # Nonce mismatch on replay when both existing and candidate set runner_nonce.
    nonce_replay_root = tmp_path / "nonce-replay"
    sealed_nonce = _aborted(fencing_token=7, nonce=_NONCE_1)
    assert seal_launch_aborted(machine_root=nonce_replay_root, record=sealed_nonce) == sealed_nonce
    with pytest.raises(LaunchGateError) as nonce_conflict:
        seal_launch_aborted(machine_root=nonce_replay_root, record=_aborted(fencing_token=7, nonce=_NONCE_2))
    assert nonce_conflict.value.code == "launch_aborted_conflict"

    # AlreadyExistsError race path enforces the same full replay match check.
    race_root = tmp_path / "race-replay"
    write_launch_aborted(race_root, sealed_nonce)
    orig_read = launch_gate_mod.read_launch_aborted
    seen_calls = 0

    def _racy_read(root: Path, project_id: ProjectId, attempt_id: AttemptId) -> LaunchAbortedRecord | None:
        nonlocal seen_calls
        seen_calls += 1
        if seen_calls == 1:
            return None
        return orig_read(root, project_id, attempt_id)

    monkeypatch.setattr(launch_gate_mod, "read_launch_aborted", _racy_read)
    with pytest.raises(LaunchGateError) as race_conflict:
        seal_launch_aborted(machine_root=race_root, record=_aborted(fencing_token=999, nonce=_NONCE_1))
    assert race_conflict.value.code == "launch_aborted_conflict"
    assert_lock_stack_empty()


def test_seal_launch_aborted_rejects_conflicting_revocation_proof_and_cause(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import qqtools.plugins.qexp.execution.launch_gate as launch_gate_mod

    def _revoked(
        *,
        tx_id: str = "tx-rev-1",
        release_due: Any = True,
        cause: str = "revoked:project:superseded",
        nonce: Nonce | None = _NONCE_1,
        proof: dict[str, Any] | None = None,
        omit_proof: bool = False,
        sealed_by: InstanceId | None = _INSTANCE_ID,
        created_at: str = _TIMESTAMP,
    ) -> LaunchAbortedRecord:
        effective_proof = (
            None if omit_proof else ({"release_due": release_due, "tx_id": tx_id} if proof is None else proof)
        )
        return LaunchAbortedRecord(
            status="REVOKED",
            project_id=_PROJECT_ID,
            task_id=_TASK_ID,
            attempt_id=_ATTEMPT_ID,
            acquisition_id=_ACQ_ID,
            fencing_token=FencingToken(7),
            launch_id=_LAUNCH_ID,
            runner_nonce=nonce,
            cause=cause,
            revocation_proof=effective_proof,
            sealed_by_instance_id=sealed_by,
            created_at=created_at,
        )

    pending_root = tmp_path / "revoked-pending"
    claim_intent_pending(machine_root=pending_root, record=_make_intent_pending(nonce=_NONCE_1))
    original = _revoked()
    assert seal_launch_aborted(machine_root=pending_root, record=original) == original
    aborted_file = launch_aborted_path(pending_root, _PROJECT_ID, _ATTEMPT_ID)
    original_bytes = aborted_file.read_bytes()

    # Identical authoritative fields replay cleanly even when diagnostic fields differ
    # or runner_nonce is omitted on replay.
    alt_instance = InstanceId("0" * 32)
    later_ts = "2026-12-21T01:00:00.000000Z"
    assert (
        seal_launch_aborted(machine_root=pending_root, record=_revoked(sealed_by=alt_instance, created_at=later_ts))
        == original
    )
    assert seal_launch_aborted(machine_root=pending_root, record=_revoked(nonce=None, created_at=later_ts)) == original
    assert aborted_file.read_bytes() == original_bytes

    # Conflicting revocation proof transaction, cause, shape, or bool/int type must fail.
    for conflicting in (
        _revoked(tx_id="tx-rev-2"),
        _revoked(cause="revoked:project:other_reason"),
        _revoked(omit_proof=True),
        _revoked(proof={"release_due": True, "tx_id": "tx-rev-1", "extra": "x"}),
        _revoked(release_due=1),
    ):
        with pytest.raises(LaunchGateError) as conflict_exc:
            seal_launch_aborted(machine_root=pending_root, record=conflicting)
        assert conflict_exc.value.code == "launch_aborted_conflict"
        assert aborted_file.read_bytes() == original_bytes

    # No-pending compensation preserves matching replay and rejects conflicting proof/cause.
    no_pending_root = tmp_path / "revoked-no-pending"
    no_pending_orig = _revoked(nonce=None)
    assert seal_launch_aborted(machine_root=no_pending_root, record=no_pending_orig) == no_pending_orig
    assert (
        seal_launch_aborted(machine_root=no_pending_root, record=_revoked(nonce=_NONCE_1, created_at=later_ts))
        == no_pending_orig
    )
    with pytest.raises(LaunchGateError) as np_conflict:
        seal_launch_aborted(machine_root=no_pending_root, record=_revoked(tx_id="tx-rev-2", nonce=None))
    assert np_conflict.value.code == "launch_aborted_conflict"

    # AlreadyExistsError race branch enforces the same authoritative replay equivalence.
    race_root = tmp_path / "revoked-race"
    write_launch_aborted(race_root, original)
    orig_read = launch_gate_mod.read_launch_aborted

    for candidate, should_match in (
        (_revoked(sealed_by=alt_instance, created_at=later_ts), True),
        (_revoked(tx_id="tx-rev-2"), False),
        (_revoked(cause="revoked:project:other_reason"), False),
        (_revoked(release_due=1), False),
    ):
        calls = 0

        def _racy_read(root: Path, project_id: ProjectId, attempt_id: AttemptId) -> LaunchAbortedRecord | None:
            nonlocal calls
            calls += 1
            if calls == 1:
                return None
            return orig_read(root, project_id, attempt_id)

        monkeypatch.setattr(launch_gate_mod, "read_launch_aborted", _racy_read)
        if should_match:
            assert seal_launch_aborted(machine_root=race_root, record=candidate) == original
        else:
            with pytest.raises(LaunchGateError) as race_exc:
                seal_launch_aborted(machine_root=race_root, record=candidate)
            assert race_exc.value.code == "launch_aborted_conflict"
    assert_lock_stack_empty()


def test_task_env_digest_inheritance_smuggling_and_guardian_roundtrip() -> None:
    assert len(TOOLCHAIN_ENV_KEYS) == 8
    assert len(PORTABLE_ENV_KEYS) == 7
    assert TASK_ENV_CURATED_KEYS == TOOLCHAIN_ENV_KEYS | PORTABLE_ENV_KEYS
    assert len(TASK_ENV_CURATED_KEYS) == 15

    base_env = {
        "PATH": "/host/bin",
        "PYTHONPATH": "/host/py",
        "HF_ENDPOINT": "https://host.hf",
        "VIRTUAL_ENV": "/host/venv",
        "KEEP_ME": "1",
        "QEXP_PROGRESS_PATH": "/stale/progress.json",
        "QEXP_GUARDIAN_TARGET_FOO": "stale",
    }

    doc_auto = _make_task_env_doc(
        inherit_mode="auto",
        captured_present={"PATH": "/submit/bin", "HF_ENDPOINT": "https://submit.hf", "WANDB_MODE": "offline"},
        captured_unset=["VIRTUAL_ENV"],
        explicit_env={"MY_FLAG": "yes"},
    )
    assert verify_task_env_digest(doc_auto) == Digest(doc_auto["env_digest"])

    # Tampered doc fails digest check.
    tampered = dict(doc_auto)
    tampered["captured_present"] = {"PATH": "/evil/bin"}
    with pytest.raises(TaskEnvResolutionError):
        verify_task_env_digest(tampered)
    with pytest.raises(TaskEnvResolutionError):
        resolve_task_env(
            tampered,
            base_env=base_env,
            assigned_gpus=(1,),
            is_cpu_only=False,
        )

    # auto on same machine applies full curated env and pops captured_unset (except PATH).
    same_machine_env = resolve_task_env(
        doc_auto,
        base_env=base_env,
        assigned_gpus=(0, 3),
        is_cpu_only=False,
        progress_env={"QEXP_PROGRESS_PATH": "/new/progress.json"},
        executing_runtime_id=_RUNTIME_A.value,
    )
    assert same_machine_env["PATH"] == "/submit/bin"
    assert same_machine_env["HF_ENDPOINT"] == "https://submit.hf"
    assert same_machine_env["WANDB_MODE"] == "offline"
    assert "VIRTUAL_ENV" not in same_machine_env
    assert same_machine_env["MY_FLAG"] == "yes"
    assert same_machine_env["CUDA_VISIBLE_DEVICES"] == "0,3"
    assert same_machine_env["QEXP_PROGRESS_PATH"] == "/new/progress.json"
    assert "QEXP_GUARDIAN_TARGET_FOO" not in same_machine_env

    # auto across machines keeps host toolchain while applying portable keys.
    cross_machine_env = resolve_task_env(
        doc_auto,
        base_env=base_env,
        assigned_gpus=(),
        is_cpu_only=True,
        executing_runtime_id=_RUNTIME_B.value,
    )
    assert cross_machine_env["PATH"] == "/host/bin"
    assert cross_machine_env["VIRTUAL_ENV"] == "/host/venv"
    assert cross_machine_env["HF_ENDPOINT"] == "https://submit.hf"
    assert cross_machine_env["WANDB_MODE"] == "offline"
    assert cross_machine_env["CUDA_VISIBLE_DEVICES"] == ""

    # local forces full curated env even across different runtime IDs.
    doc_local = _make_task_env_doc(
        inherit_mode="local",
        captured_present={"PATH": "/submit/bin", "CUDA_HOME": "/submit/cuda"},
        captured_unset=["VIRTUAL_ENV"],
    )
    local_env = resolve_task_env(
        doc_local,
        base_env=base_env,
        assigned_gpus=(2,),
        is_cpu_only=False,
        executing_runtime_id=_RUNTIME_B.value,
    )
    assert local_env["PATH"] == "/submit/bin"
    assert local_env["CUDA_HOME"] == "/submit/cuda"
    assert "VIRTUAL_ENV" not in local_env

    # none ignores captured_present and captured_unset completely.
    doc_none = _make_task_env_doc(
        inherit_mode="none",
        captured_present={"PATH": "/submit/bin", "WANDB_MODE": "offline"},
        captured_unset=["VIRTUAL_ENV"],
        explicit_env={"ONLY_EXPLICIT": "ok"},
    )
    none_env = resolve_task_env(
        doc_none,
        base_env=base_env,
        assigned_gpus=(),
        is_cpu_only=True,
        executing_runtime_id=_RUNTIME_A.value,
    )
    assert none_env["PATH"] == "/host/bin"
    assert none_env["VIRTUAL_ENV"] == "/host/venv"
    assert "WANDB_MODE" not in none_env
    assert none_env["ONLY_EXPLICIT"] == "ok"
    assert none_env["CUDA_VISIBLE_DEVICES"] == ""

    # Reserved-key smuggling is rejected in explicit_env.
    for smuggled_key in (
        "QEXP_GUARDIAN_TARGET_PATH",
        "QEXP_PROGRESS_PATH",
        "QEXP_TASK_ID",
        "CUDA_VISIBLE_DEVICES",
        "NVIDIA_VISIBLE_DEVICES",
    ):
        smuggled_doc = _make_task_env_doc(explicit_env={smuggled_key: "evil"})
        with pytest.raises(TaskEnvResolutionError):
            resolve_task_env(
                smuggled_doc,
                base_env=base_env,
                assigned_gpus=(0,),
                is_cpu_only=False,
            )

    # Non-progress keys are rejected in progress_env.
    with pytest.raises(TaskEnvResolutionError):
        resolve_task_env(
            None,
            base_env=base_env,
            assigned_gpus=(0,),
            is_cpu_only=False,
            progress_env={"QEXP_GUARDIAN_TARGET_PATH": "/evil"},
        )

    # Lossless guardian target env round-trip (including empty string & sentinel-like values).
    target_env = {
        "PATH": "/submit/bin",
        "PYTHONPATH": "/submit/py",
        "CUDA_VISIBLE_DEVICES": "",
        "QEXP_PROGRESS_PATH": "/var/run/progress.json",
        "LITERAL_SENTINEL": "__QEXP_GUARDIAN_UNSET__",
        "MULTILINE": "a=1\nb=2",
    }
    encoded = encode_guardian_target_env(target_env)
    assert all(k.startswith(GUARDIAN_TARGET_ENV_PREFIX) for k in encoded)
    guardian_proc_env = {
        "PATH": "/runner/bin",
        "PYTHONPATH": "/runner/py",
        "HOME": "/root",
        **encoded,
    }
    assert decode_guardian_target_env(guardian_proc_env) == target_env

    # Encoding rejects keys already using the guardian prefix.
    with pytest.raises(TaskEnvResolutionError):
        encode_guardian_target_env({f"{GUARDIAN_TARGET_ENV_PREFIX}FOO": "bar"})
    with pytest.raises(TaskEnvResolutionError):
        decode_guardian_target_env({f"{GUARDIAN_TARGET_ENV_PREFIX}{GUARDIAN_TARGET_ENV_PREFIX}FOO": "bar"})


def test_resolve_task_env_strips_and_injects_run_metadata_env() -> None:
    base_env = {
        "PATH": "/host/bin",
        "NVIDIA_VISIBLE_DEVICES": "GPU-uuid-0",
        "QEXP_TASK_ID": "stale-task-id",
        "QEXP_GROUP_NAME": "stale-group",
        "QEXP_ATTEMPT_NUMBER": "99",
    }

    # Ungrouped launch overwrites stale metadata and sets QEXP_GROUP_NAME="" while preserving NVIDIA_VISIBLE_DEVICES.
    ungrouped = resolve_task_env(
        None,
        base_env=base_env,
        assigned_gpus=(0,),
        is_cpu_only=False,
        task_id=_TASK_ID.value,
        group_name=None,
        attempt_number=1,
    )
    assert ungrouped["QEXP_TASK_ID"] == _TASK_ID.value
    assert ungrouped["QEXP_GROUP_NAME"] == ""
    assert ungrouped["QEXP_ATTEMPT_NUMBER"] == "1"
    assert ungrouped["NVIDIA_VISIBLE_DEVICES"] == "GPU-uuid-0"

    # Grouped retry launch injects group name and incremented attempt number.
    grouped_retry = resolve_task_env(
        _make_task_env_doc(explicit_env={"USER_FLAG": "v1"}),
        base_env=base_env,
        assigned_gpus=(),
        is_cpu_only=True,
        task_id=_TASK_ID.value,
        group_name="sweep-lr",
        attempt_number=3,
        executing_runtime_id=_RUNTIME_A.value,
    )
    assert grouped_retry["QEXP_TASK_ID"] == _TASK_ID.value
    assert grouped_retry["QEXP_GROUP_NAME"] == "sweep-lr"
    assert grouped_retry["QEXP_ATTEMPT_NUMBER"] == "3"
    assert grouped_retry["USER_FLAG"] == "v1"

    # Without task context, stale run metadata keys are still stripped.
    stripped = resolve_task_env(None, base_env=base_env, assigned_gpus=(), is_cpu_only=True)
    assert "QEXP_TASK_ID" not in stripped
    assert "QEXP_GROUP_NAME" not in stripped
    assert "QEXP_ATTEMPT_NUMBER" not in stripped

    # Invalid metadata inputs fail closed.
    with pytest.raises(TaskEnvResolutionError):
        resolve_task_env(None, base_env=base_env, assigned_gpus=(), is_cpu_only=True, task_id="bad/task")
    with pytest.raises(TaskEnvResolutionError):
        resolve_task_env(None, base_env=base_env, assigned_gpus=(), is_cpu_only=True, group_name="bad/group")
    with pytest.raises(TaskEnvResolutionError):
        resolve_task_env(None, base_env=base_env, assigned_gpus=(), is_cpu_only=True, attempt_number=0)


def test_fresh_python_I_evidence_env_launch_gate_load_zero_machine_modules() -> None:
    script = """
import sys
sys.path.insert(0, sys.argv[1])

import qqtools.plugins.qexp.execution.evidence
import qqtools.plugins.qexp.execution.env
import qqtools.plugins.qexp.execution.launch_gate

forbidden = sorted(
    name
    for name in sys.modules
    if any(
        name == f"qqtools.plugins.qexp.{sub}" or name.startswith(f"qqtools.plugins.qexp.{sub}.")
        for sub in ("machine", "project", "isolation", "projections", "agent", "app")
    )
    or name == "qqtools.plugins.qexp_v2"
    or name.startswith("qqtools.plugins.qexp_v2.")
)
assert forbidden == [], f"forbidden modules loaded: {forbidden}"
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-c", script, str(SRC_ROOT)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert completed.returncode == 0, f"{completed.stdout}\n{completed.stderr}"
