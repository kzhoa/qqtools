"""Worker ``#12 PublishProgress`` handler owning ``SHARED:75 PROGRESS_PROJECTION``."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import IntEnum
from typing import Any, Final

from ... import kernel as _k
from ... import storage as _s
from ...isolation.contracts import PublishProgressRequestPayload, PublishProgressResponsePayload
from ...project.layout import TASK_MAX_BYTES, TOMBSTONE_MAX_BYTES, ProjectLayout
from ...project.registration import RegistrationStore
from ...project.store import ProjectStore
from ...project.task_cell import TaskAggregate
from .reader import (
    MAX_METRICS,
    MAX_PAYLOAD_V3_BYTES,
    MAX_SNAPSHOT_V3_BYTES,
    PROTOCOL_VERSION_V3,
    advancement_key_v3,
    progress_snapshot_path,
    semantic_key_v3,
    validate_payload_v3,
    validate_snapshot_v3,
)

_INT64_MAX: Final[int] = (1 << 63) - 1
_CODEC: Final[_s.StrictJsonCodec] = _s.StrictJsonCodec(max_depth=16)
_FATAL_ERRORS = (
    _s.ReadOnlyViolationError,
    _s.IoBoundaryViolationError,
    _s.MutationFenceError,
    _s.SymlinkRejectedError,
)


class SharedProgressProjectionLockRank(IntEnum):
    """Shared lock rank owned exclusively by ``app/progress/projector.py``."""

    PROGRESS_PROJECTION = 75


def progress_projection_lock_key(layout: ProjectLayout, task_id: _k.TaskId) -> _s.LockKey:
    """Return the canonical ``SHARED:75 PROGRESS_PROJECTION`` lock key for ``task_id``."""
    if type(task_id) is not _k.TaskId:
        raise _k.ValidationError("invalid_task_id", f"Expected TaskId, got {type(task_id).__name__}.")
    return _s.LockKey(
        domain="shared",
        rank=SharedProgressProjectionLockRank.PROGRESS_PROJECTION.value,
        path=layout.progress_lock_file(task_id),
    )


def _check_request(
    req: PublishProgressRequestPayload,
    actor: _k.VerifiedActor,
    reg_gen: _k.Incarnation,
    now_utc: str | None,
) -> tuple[dict[str, Any], str]:
    if not isinstance(actor, _k.VerifiedActor):
        raise _k.ValidationError("invalid_actor", f"Expected VerifiedActor, got {type(actor).__name__}.")
    if (actor.capabilities & _k.PrincipalCapabilities.PUBLISH_EXECUTION_STATE) == _k.PrincipalCapabilities(0):
        raise _k.CapabilityDeniedError(
            principal=actor.principal,
            delegator=actor.delegator,
            required=_k.PrincipalCapabilities.PUBLISH_EXECUTION_STATE,
            granted=actor.capabilities,
            operation="PublishProgress",
        )
    if type(reg_gen) is not _k.Incarnation:
        raise _k.ValidationError("invalid_registration_generation", "Expected kernel.Incarnation.")
    if req.attempt_id.task_id != req.task_id:
        raise _k.ValidationError("attempt_task_mismatch", "req.attempt_id must belong to req.task_id.")
    _k.require_bounded_utf8(req.producer_context_id, "producer_context_id", max_bytes=128, allow_empty=False)
    if type(req.progress_seq) is not int or not 0 <= req.progress_seq <= _INT64_MAX:
        raise _k.ValidationError("invalid_progress_seq", "progress_seq must be a non-negative int64.")
    if type(req.payload_json) is not str:
        raise _k.ValidationError("invalid_progress_v3", "payload_json must be a string.")
    try:
        raw = req.payload_json.encode("utf-8", errors="strict")
        decoded = _CODEC.decode_object(raw, max_bytes=MAX_PAYLOAD_V3_BYTES, record_type="progress_v3.payload")
    except (UnicodeEncodeError, _s.RecordSizeError, _s.StrictJsonError) as exc:
        raise _k.ValidationError("invalid_progress_v3", str(exc)) from exc
    validated = validate_payload_v3(decoded)
    if _k.Digest(_CODEC.digest(validated)) != req.payload_digest:
        raise _k.ValidationError("payload_digest_mismatch", "payload_digest does not match canonical payload digest.")
    accepted_ts = req.observed_at if req.observed_at is not None else now_utc
    stamp = _k.format_utc_seconds(datetime.now(timezone.utc)) if accepted_ts is None else accepted_ts
    if not _k.is_valid_utc_timestamp(stamp):
        raise _k.ValidationError("invalid_utc_timestamp", f"Invalid now_utc: {stamp!r}.")
    return validated, stamp


def _verify_task_eligible(
    task: TaskAggregate | None,
    req: PublishProgressRequestPayload,
    registration_generation: _k.Incarnation,
) -> TaskAggregate:
    if task is None or task.control.cleanup_pending or task.phase != "running":
        raise _k.ConflictError("attempt_not_eligible", f"Task {req.task_id.value!r} is not eligible for progress.")
    claim, attempt = task.active_claim, task.current_attempt
    if claim is None or attempt is None or attempt.phase not in {"starting", "running"}:
        raise _k.ConflictError("attempt_not_live", f"Task {req.task_id.value!r} has no live attempt.")
    if claim.attempt_id != req.attempt_id or attempt.attempt_id != req.attempt_id:
        raise _k.AuthorityStaleError("attempt_mismatch", f"Attempt {req.attempt_id.value!r} is not current.")
    if claim.fencing_token != req.fencing_token:
        raise _k.AuthorityStaleError("fencing_token_mismatch", "Stale fencing_token for PublishProgress.")
    if claim.registration_generation != registration_generation:
        raise _k.AuthorityStaleError("registration_generation_mismatch", "Stale registration_generation.")
    return task


def _revalidate_task_lock_free(
    project_store: ProjectStore,
    durable: _s.DurableStore,
    req: PublishProgressRequestPayload,
    registration_generation: _k.Incarnation,
) -> TaskAggregate:
    """Revalidate tombstone and task cell lock-free while holding ``SHARED:75`` (never acquire 10/50)."""
    layout = project_store.layout
    tombstone_path = layout.tombstone_file(req.task_id)
    try:
        durable.read_bytes_limited(tombstone_path, max_bytes=TOMBSTONE_MAX_BYTES, record_type="task_tombstone")
    except FileNotFoundError:
        pass
    except _FATAL_ERRORS:
        raise
    except (OSError, _s.RecordSizeError, _s.InvalidFileTypeError) as exc:
        raise _k.FailClosedError("tombstone_check_failed", f"Unable to verify tombstone: {exc}") from exc
    else:
        raise _k.ConflictError("task_cleaned", f"Task {req.task_id.value!r} has been cleaned up.")

    cell = _s.VersionedCasCell(
        layout.task_dir(req.task_id),
        _s.StagingArea(layout.tmp_dir, "progress", "reader"),
        max_bytes=TASK_MAX_BYTES,
        lock_key=project_store.locks.task_key(req.task_id),
    )
    res = cell.read_latest(ensure_durable=False)
    if isinstance(res, _s.CellReadEmpty):
        raise _k.ConflictError("attempt_not_eligible", f"Task cell {req.task_id.value!r} is missing.")
    if isinstance(res, _s.CellReadIndeterminate):
        raise _k.FailClosedError("task_cell_indeterminate", f"Task cell read indeterminate: {res.reason}.")
    task = TaskAggregate.from_cell_snapshot(res.snapshot)
    if task.task_id != req.task_id:
        raise _k.FailClosedError("corrupt_task_cell", f"Task cell {req.task_id.value!r} holds {task.task_id.value!r}.")
    return _verify_task_eligible(task, req, registration_generation)


def publish_v3_snapshot(
    project_store: ProjectStore,
    req: PublishProgressRequestPayload,
    *,
    actor: _k.VerifiedActor,
    registration_generation: _k.Incarnation,
    project_id: _k.ProjectId | None = None,
    now_utc: str | None = None,
    fence: _s.MutationFence | None = None,
) -> PublishProgressResponsePayload:
    """Validate and atomically publish a monotonic wire v3 snapshot under ``10 -> 67 -> 75``."""
    payload, stamp = _check_request(req, actor, registration_generation, now_utc)
    if actor.runtime_id is None:
        raise _k.AuthorityStaleError(
            "registration_runtime_mismatch",
            "PublishProgress actor is missing runtime_id for shared registration verification.",
        )
    # Eligibility read runs strictly BEFORE acquiring SCHEMA(10)/MACHINE(67)/PROGRESS_PROJECTION(75).
    pre_task = _verify_task_eligible(project_store.reader.read_task(req.task_id), req, registration_generation)
    pre_claim = pre_task.active_claim
    assert pre_claim is not None
    if pre_claim.machine_name != actor.machine_name:
        raise _k.AuthorityStaleError(
            "registration_machine_mismatch",
            f"Claim machine {pre_claim.machine_name.value!r} does not match actor {actor.machine_name.value!r}.",
        )
    if pre_claim.runtime_id != actor.runtime_id:
        raise _k.AuthorityStaleError(
            "registration_runtime_mismatch",
            "Claim runtime_id does not match actor runtime_id.",
        )

    expected_project_id = (
        project_id if project_id is not None else project_store.reader.read_project_identity().project_id
    )
    layout = project_store.layout
    snap_path = progress_snapshot_path(layout, req.task_id, req.attempt_id)
    lock_key = progress_projection_lock_key(layout, req.task_id)
    durable = _s.DurableStore(codec=_CODEC)
    reg_store = RegistrationStore(layout, storage=durable, locks=project_store.locks)
    with (
        _s.fenced_mutations(fence),
        reg_store.verify_and_hold_eligible_registration_shared(
            actor.machine_name,
            runtime_id=actor.runtime_id,
            registration_generation=registration_generation,
            project_id=expected_project_id,
        ),
        project_store.locks.exclusive(lock_key, create=True),
    ):
        # Lock-free revalidation closes cleanup (50 -> 75) race without inverting lock ranks.
        live_task = _revalidate_task_lock_free(project_store, durable, req, registration_generation)
        claim = live_task.active_claim
        assert claim is not None
        if claim.machine_name != actor.machine_name or claim.runtime_id != actor.runtime_id:
            raise _k.AuthorityStaleError(
                "registration_runtime_mismatch",
                "Live claim machine/runtime changed before progress publication.",
            )
        existing: dict[str, Any] | None = None
        try:
            raw = durable.read_json_limited(
                snap_path, max_bytes=MAX_SNAPSHOT_V3_BYTES, record_type="progress_v3.snapshot"
            )
            existing = validate_snapshot_v3(raw)
        except FileNotFoundError:
            pass
        except _FATAL_ERRORS:
            raise
        except (OSError, _s.RecordSizeError, _s.StrictJsonError, _k.ValidationError, _s.InvalidFileTypeError) as exc:
            raise _k.FailClosedError(
                "existing_progress_unreadable",
                f"Refusing to overwrite unreadable or corrupt progress snapshot: {exc}",
            ) from exc

        same_producer = (
            existing is not None
            and existing["task_id"] == req.task_id.value
            and existing["attempt_id"] == req.attempt_id.value
            and existing["producer_context_id"] == req.producer_context_id
        )
        if same_producer and existing is not None and req.progress_seq <= existing["progress_seq"]:
            return PublishProgressResponsePayload(
                task_id=req.task_id,
                attempt_id=req.attempt_id,
                accepted_progress_seq=existing["progress_seq"],
                superseded=True,
            )
        same_attempt = (
            existing is not None
            and existing["task_id"] == req.task_id.value
            and existing["attempt_id"] == req.attempt_id.value
            and existing["fencing_token"] == req.fencing_token.value
        )
        same_source_update = (
            same_attempt and existing is not None and existing["source_update_id"] == payload["update_id"]
        )
        unchanged_advancement = (
            same_attempt
            and existing is not None
            and advancement_key_v3(existing["progress"]) == advancement_key_v3(payload)
        )
        snapshot = {
            "protocol_version": PROTOCOL_VERSION_V3,
            "schema_version": PROTOCOL_VERSION_V3,
            "task_id": req.task_id.value,
            "attempt_id": req.attempt_id.value,
            "attempt_number": req.attempt_id.attempt_number,
            "fencing_token": req.fencing_token.value,
            "registration_generation": registration_generation.value,
            "machine_name": claim.machine_name.value,
            "producer_context_id": req.producer_context_id,
            "progress_seq": req.progress_seq,
            "source_update_id": payload["update_id"],
            "payload_digest": req.payload_digest.value,
            "reported_at": existing["reported_at"] if same_source_update and existing is not None else stamp,
            "advanced_at": existing["advanced_at"] if unchanged_advancement and existing is not None else stamp,
            "progress": payload,
        }
        encoded = _CODEC.encode_canonical_bytes(
            snapshot, max_bytes=MAX_SNAPSHOT_V3_BYTES, record_type="progress_v3.snapshot"
        )
        durable.atomic_replace_advisory(snap_path, encoded, mode=0o644)
    return PublishProgressResponsePayload(
        task_id=req.task_id,
        attempt_id=req.attempt_id,
        accepted_progress_seq=req.progress_seq,
        superseded=False,
    )


__all__ = (
    "MAX_METRICS",
    "MAX_PAYLOAD_V3_BYTES",
    "MAX_SNAPSHOT_V3_BYTES",
    "PROTOCOL_VERSION_V3",
    "SharedProgressProjectionLockRank",
    "advancement_key_v3",
    "progress_projection_lock_key",
    "progress_snapshot_path",
    "publish_v3_snapshot",
    "semantic_key_v3",
    "validate_payload_v3",
    "validate_snapshot_v3",
)
