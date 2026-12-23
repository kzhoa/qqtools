"""Per-attempt local ``LAUNCH_GATE(50)`` serialization and mutual exclusion.

Pure runner leaf: imports only stdlib, L0 ``kernel/``, L0 ``storage/``,
``.errors``, and ``.evidence`` (zero ``machine/`` imports).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from enum import IntEnum
from pathlib import Path

from ..kernel import AttemptId, ProjectId, ValidationError
from ..storage.codec import canonical_json_bytes
from ..storage.errors import AlreadyExistsError, InvalidFileTypeError, RecordSizeError, SymlinkRejectedError
from ..storage.locks import LockAcquisition, LockHierarchy, LockKey
from ..storage.store import ensure_directory, fsync_directory
from .errors import AlreadyClaimedByOtherError, ExecutionReasonCode, LaunchGateError
from .evidence import (
    IntentPendingRecord,
    LaunchAbortedRecord,
    LaunchIntentRecord,
    attempt_evidence_dir,
    read_exit,
    read_intent_pending,
    read_launch_aborted,
    read_launch_intent,
    read_registration,
    write_intent_pending,
    write_launch_aborted,
    write_launch_intent,
)


class LocalLaunchGateLockRank(IntEnum):
    """Authoritative local lock-rank declaration for per-attempt launch gates."""

    LAUNCH_GATE = 50


def _require_machine_root(machine_root: Path) -> Path:
    if not isinstance(machine_root, Path):
        raise ValidationError(
            "invalid_machine_root",
            f"machine_root must be a Path, got {type(machine_root).__name__}.",
        )
    return machine_root


def _require_exact_type(value: object, expected_type: type[object], field_name: str) -> None:
    if type(value) is not expected_type:
        raise ValidationError(
            "type_mismatch",
            f"{field_name} must be a {expected_type.__name__}, got {type(value).__name__}.",
        )


def launch_gate_lock_path(machine_root: Path, project_id: ProjectId, attempt_id: AttemptId) -> Path:
    """Return ``<machine_root>/locks/launch-<project_id>-<attempt_id>.lock``."""
    root = _require_machine_root(machine_root)
    _require_exact_type(project_id, ProjectId, "project_id")
    _require_exact_type(attempt_id, AttemptId, "attempt_id")
    return root / "locks" / f"launch-{project_id.value}-{attempt_id.value}.lock"


def launch_gate_lock_key(machine_root: Path, project_id: ProjectId, attempt_id: AttemptId) -> LockKey:
    """Return the local ``LockKey`` at rank ``LAUNCH_GATE(50)``."""
    return LockKey(
        domain="local",
        rank=int(LocalLaunchGateLockRank.LAUNCH_GATE),
        path=launch_gate_lock_path(machine_root, project_id, attempt_id),
    )


class LaunchGateLock:
    """Exclusive context manager acquiring ``LAUNCH_GATE(50)`` via ``LockHierarchy``."""

    def __init__(
        self,
        machine_root: Path,
        project_id: ProjectId,
        attempt_id: AttemptId,
        *,
        blocking: bool = True,
    ) -> None:
        self._key: LockKey = launch_gate_lock_key(machine_root, project_id, attempt_id)
        self._blocking: bool = blocking
        self._cm: object | None = None

    @property
    def key(self) -> LockKey:
        """Return the underlying ``LockKey``."""
        return self._key

    def __enter__(self) -> LockAcquisition:
        cm = LockHierarchy().exclusive(self._key, blocking=self._blocking, create=True)
        self._cm = cm
        return cm.__enter__()

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        cm = self._cm
        self._cm = None
        if cm is None:
            return False
        return bool(cm.__exit__(exc_type, exc, tb))  # type: ignore[union-attr]


@contextmanager
def _acquire_gate_exclusive(
    machine_root: Path,
    project_id: ProjectId,
    attempt_id: AttemptId,
    *,
    blocking: bool,
) -> Iterator[None]:
    with LaunchGateLock(machine_root, project_id, attempt_id, blocking=blocking) as acq:
        if not acq.acquired:
            raise LaunchGateError(
                "launch_gate_busy",
                f"launch gate lock is contended for {project_id.value}/{attempt_id.value} ({acq.reason})",
                retryable=True,
            )
        yield


def _ensure_attempt_dir_durable(machine_root: Path, project_id: ProjectId, attempt_id: AttemptId) -> None:
    attempt_dir = attempt_evidence_dir(machine_root, project_id, attempt_id)
    project_dir = attempt_dir.parent
    evidence_root = project_dir.parent
    try:
        ensure_directory(attempt_dir, sync_parent=True)
        fsync_directory(evidence_root)
        fsync_directory(project_dir)
        fsync_directory(attempt_dir)
    except (SymlinkRejectedError, InvalidFileTypeError) as exc:
        raise LaunchGateError(
            "evidence_dir_invalid",
            f"evidence directory invalid for {project_id.value}/{attempt_id.value}: {exc}",
        ) from exc


def claim_intent_pending(
    *,
    machine_root: Path,
    record: IntentPendingRecord,
    blocking: bool = True,
) -> IntentPendingRecord:
    """Exclusively claim ``intent_pending.json`` under ``LAUNCH_GATE(50)`` and release immediately."""
    _require_exact_type(record, IntentPendingRecord, "record")
    project_id = record.claimant.project_id
    attempt_id = record.claimant.attempt_id

    with _acquire_gate_exclusive(machine_root, project_id, attempt_id, blocking=blocking):
        _ensure_attempt_dir_durable(machine_root, project_id, attempt_id)
        existing_aborted = read_launch_aborted(machine_root, project_id, attempt_id)
        if existing_aborted is not None:
            raise LaunchGateError(
                ExecutionReasonCode.LAUNCH_ABORTED.value,
                f"launch_already_aborted for {project_id.value}/{attempt_id.value} (status={existing_aborted.status})",
                reason=ExecutionReasonCode.LAUNCH_ABORTED.to_ref(),
            )
        existing_pending = read_intent_pending(machine_root, project_id, attempt_id)
        if existing_pending is not None:
            if existing_pending.claimant == record.claimant:
                return existing_pending
            raise AlreadyClaimedByOtherError(
                message=f"intent_pending already claimed by another runner for {project_id.value}/{attempt_id.value}",
            )
        try:
            write_intent_pending(machine_root, record)
        except AlreadyExistsError as exc:
            raced = read_intent_pending(machine_root, project_id, attempt_id)
            if raced is not None and raced.claimant == record.claimant:
                return raced
            raise AlreadyClaimedByOtherError(
                message=f"intent_pending already exists for {project_id.value}/{attempt_id.value}",
            ) from exc
        except (SymlinkRejectedError, InvalidFileTypeError, RecordSizeError) as exc:
            raise LaunchGateError(
                "intent_pending_write_failed",
                f"failed to write intent_pending.json: {exc}",
            ) from exc
    return record


def commit_launch_intent(
    *,
    machine_root: Path,
    record: LaunchIntentRecord,
    blocking: bool = True,
) -> LaunchIntentRecord:
    """Commit ``intent.json`` under ``LAUNCH_GATE(50)``, mutually exclusive with ``launch_aborted.json``."""
    _require_exact_type(record, LaunchIntentRecord, "record")
    project_id = record.claimant.project_id
    attempt_id = record.claimant.attempt_id

    with _acquire_gate_exclusive(machine_root, project_id, attempt_id, blocking=blocking):
        existing_aborted = read_launch_aborted(machine_root, project_id, attempt_id)
        if existing_aborted is not None:
            raise LaunchGateError(
                ExecutionReasonCode.LAUNCH_ABORTED.value,
                f"launch_aborted for {project_id.value}/{attempt_id.value} (status={existing_aborted.status})",
                reason=ExecutionReasonCode.LAUNCH_ABORTED.to_ref(),
            )
        existing_pending = read_intent_pending(machine_root, project_id, attempt_id)
        if existing_pending is None:
            raise LaunchGateError(
                "intent_pending_missing",
                f"intent_pending.json is required before committing intent.json for {project_id.value}/{attempt_id.value}",
            )
        if existing_pending.claimant != record.claimant:
            raise AlreadyClaimedByOtherError(
                message=f"intent_pending claimant mismatch for {project_id.value}/{attempt_id.value}",
            )
        existing_intent = read_launch_intent(machine_root, project_id, attempt_id)
        if existing_intent is not None:
            if existing_intent == record:
                return existing_intent
            raise LaunchGateError(
                "launch_intent_conflict",
                f"intent.json already exists with different payload for {project_id.value}/{attempt_id.value}",
            )
        try:
            write_launch_intent(machine_root, record)
        except AlreadyExistsError as exc:
            raced = read_launch_intent(machine_root, project_id, attempt_id)
            if raced is not None and raced == record:
                return raced
            raise LaunchGateError(
                "launch_intent_conflict",
                f"intent.json already exists for {project_id.value}/{attempt_id.value}",
            ) from exc
        except (SymlinkRejectedError, InvalidFileTypeError, RecordSizeError) as exc:
            raise LaunchGateError(
                "launch_intent_write_failed",
                f"failed to write intent.json: {exc}",
            ) from exc
    return record


def _launch_aborted_matches_replay(existing: LaunchAbortedRecord, candidate: LaunchAbortedRecord) -> bool:
    """Return True when ``candidate`` is an idempotent replay of ``existing``.

    Authoritative fields that must match exactly:
    - ``status``, ``project_id``, ``task_id``, ``attempt_id``,
      ``acquisition_id``, ``fencing_token``, ``launch_id``, and ``cause``.
    - ``revocation_proof``: ``None`` matches only ``None``; non-``None`` proofs
      must have identical canonical JSON bytes (preserving ``bool`` vs ``int``
      vs ``float`` distinctions and nested structure).

    ``runner_nonce`` policy:
    - When both records specify ``runner_nonce``, they must be equal.
    - When either record omits ``runner_nonce`` (``None``), it does not
      conflict with the other side, preserving external no-pending compensation
      and nonce-omitting replays.

    Intentionally ignored diagnostic fields:
    - ``sealed_by_instance_id`` (a retry/takeover sealer may differ).
    - ``created_at`` (retries carry later timestamps).
    """
    if (
        existing.status,
        existing.project_id,
        existing.task_id,
        existing.attempt_id,
        existing.acquisition_id,
        existing.fencing_token,
        existing.launch_id,
        existing.cause,
    ) != (
        candidate.status,
        candidate.project_id,
        candidate.task_id,
        candidate.attempt_id,
        candidate.acquisition_id,
        candidate.fencing_token,
        candidate.launch_id,
        candidate.cause,
    ):
        return False
    if (existing.revocation_proof is None) != (candidate.revocation_proof is None):
        return False
    if existing.revocation_proof is not None and candidate.revocation_proof is not None:
        if canonical_json_bytes(existing.revocation_proof, record_type="revocation_proof") != canonical_json_bytes(
            candidate.revocation_proof, record_type="revocation_proof"
        ):
            return False
    if existing.runner_nonce is not None and candidate.runner_nonce is not None:
        return existing.runner_nonce == candidate.runner_nonce
    return True


def _launch_aborted_matches_pending(pending: IntentPendingRecord, candidate: LaunchAbortedRecord) -> bool:
    claimant = pending.claimant
    if (
        candidate.project_id,
        candidate.task_id,
        candidate.attempt_id,
        candidate.acquisition_id,
        candidate.fencing_token,
        candidate.launch_id,
    ) != (
        claimant.project_id,
        pending.task_id,
        claimant.attempt_id,
        claimant.acquisition_id,
        claimant.fencing_token,
        claimant.launch_id,
    ):
        return False
    if candidate.runner_nonce is not None:
        return candidate.runner_nonce == claimant.runner_nonce
    return True


def seal_launch_aborted(
    *,
    machine_root: Path,
    record: LaunchAbortedRecord,
    blocking: bool = True,
) -> LaunchAbortedRecord:
    """Seal ``launch_aborted.json`` under ``LAUNCH_GATE(50)``, mutually exclusive with ``intent.json``."""
    _require_exact_type(record, LaunchAbortedRecord, "record")
    project_id = record.project_id
    attempt_id = record.attempt_id

    with _acquire_gate_exclusive(machine_root, project_id, attempt_id, blocking=blocking):
        if read_launch_intent(machine_root, project_id, attempt_id) is not None:
            raise LaunchGateError(
                "launch_intent_already_committed",
                f"launch_intent_already_committed for {project_id.value}/{attempt_id.value}",
            )
        if read_registration(machine_root, project_id, attempt_id) is not None:
            raise LaunchGateError(
                "registration_already_exists",
                f"registration.json already exists for {project_id.value}/{attempt_id.value}",
            )
        if read_exit(machine_root, project_id, attempt_id) is not None:
            raise LaunchGateError(
                "exit_already_exists",
                f"exit.json already exists for {project_id.value}/{attempt_id.value}",
            )
        existing_pending = read_intent_pending(machine_root, project_id, attempt_id)
        if existing_pending is not None and not _launch_aborted_matches_pending(existing_pending, record):
            raise LaunchGateError(
                "launch_aborted_claimant_mismatch",
                f"launch_aborted metadata does not match intent_pending.json for {project_id.value}/{attempt_id.value}",
            )
        existing_aborted = read_launch_aborted(machine_root, project_id, attempt_id)
        if existing_aborted is not None:
            if _launch_aborted_matches_replay(existing_aborted, record):
                return existing_aborted
            raise LaunchGateError(
                "launch_aborted_conflict",
                f"launch_aborted.json already exists with conflicting metadata for {project_id.value}/{attempt_id.value}",
            )
        try:
            write_launch_aborted(machine_root, record)
        except AlreadyExistsError as exc:
            raced = read_launch_aborted(machine_root, project_id, attempt_id)
            if raced is not None and _launch_aborted_matches_replay(raced, record):
                return raced
            raise LaunchGateError(
                "launch_aborted_conflict",
                f"launch_aborted.json already exists for {project_id.value}/{attempt_id.value}",
            ) from exc
        except (SymlinkRejectedError, InvalidFileTypeError, RecordSizeError) as exc:
            raise LaunchGateError(
                "launch_aborted_write_failed",
                f"failed to write launch_aborted.json: {exc}",
            ) from exc
    return record


__all__ = (
    "LaunchGateLock",
    "LocalLaunchGateLockRank",
    "claim_intent_pending",
    "commit_launch_intent",
    "launch_gate_lock_key",
    "launch_gate_lock_path",
    "seal_launch_aborted",
)
