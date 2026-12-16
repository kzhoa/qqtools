"""Bounded shared maintenance step execution."""

from __future__ import annotations

import errno
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from ..config_types import RootConfig
from .attempt_recovery import finalize_orphaned_attempt, recover_running_attempt
from .directory_capture import read_directory_entry
from .gather_recovery import DEFAULT_GATHER_RECOVERY_MAX_SLOTS, GatherRecoveryStepResult, reconcile_gather_slots
from .locks import schema_lock
from .observation import event_log
from .observation.maintenance import ObservationMaintenance, request_rebuild
from .observation.projection import inspect_observation
from .paths import shared_paths
from .process_evidence import inspect_group_identity
from .rank_authority import repair_rank_authority
from .ready_v3 import ReadyIndex, ReadyV3StorageError, read_ready_v3_state, ready_v3_dirty_dir
from .records import AttemptRecord, TaskRecord, utc_now
from .store import atomic_replace, check_mutation_fence, read_json_limited
from .submission_control import inspect_submission_control, request_control_rebuild
from .submission_control_maintenance import SubmissionControlMaintenance

SOURCE_RECORD_MAX_BYTES = 1_048_576


@dataclass(frozen=True)
class RankAuthorityStepResult:
    cursor: dict[str, Any]
    completed: bool
    repaired: tuple[str, ...]
    blocked: tuple[str, ...]
    failure: dict[str, str] | None
    meaningful_progress: bool


@dataclass(frozen=True)
class ReadyV3StepResult:
    cursor: dict[str, Any]
    completed: bool
    repaired: tuple[str, ...]
    blocked: tuple[str, ...]
    failure: dict[str, str] | None
    prior_degraded_reasons: tuple[str, ...]
    build_identity: dict[str, str] | None
    meaningful_progress: bool


@dataclass(frozen=True)
class TaskObservationStepResult:
    cursor: dict[str, Any]
    completed: bool
    detail: dict[str, Any]
    failure: dict[str, str] | None
    meaningful_progress: bool


@dataclass(frozen=True)
class SubmissionControlStepResult:
    cursor: dict[str, Any]
    completed: bool
    detail: dict[str, Any]
    failure: dict[str, str] | None
    meaningful_progress: bool


@dataclass(frozen=True)
class OrphanRecoveryStepResult:
    cursor: dict[str, Any]
    completed: bool
    repaired: tuple[str, ...]
    blocked: tuple[str, ...]
    failure: dict[str, str] | None
    meaningful_progress: bool


class ReadyV3StepError(RuntimeError):
    """Carry detected degradation evidence across a failed side effect."""

    def __init__(self, prior_degraded_reasons: tuple[str, ...], cause: BaseException) -> None:
        super().__init__(str(cause))
        self.prior_degraded_reasons = prior_degraded_reasons
        self.cause = cause


def _copy_mapping(value: dict[str, Any] | None) -> dict[str, Any] | None:
    return None if value is None else dict(value)


def is_transient_failure(exception: BaseException) -> bool:
    """Return whether a maintenance failure is safe to retry."""
    if isinstance(exception, (BlockingIOError, TimeoutError)):
        return True
    return isinstance(exception, OSError) and exception.errno in {
        errno.EAGAIN,
        errno.EWOULDBLOCK,
        errno.EBUSY,
        errno.ETIMEDOUT,
        errno.ESTALE,
    }


def _ready_v3_result(
    cursor: dict[str, Any],
    *,
    completed: bool,
    repaired: list[str],
    blocked: list[str],
    failure: dict[str, str] | None,
    prior_degraded_reasons: list[str],
    build_identity: dict[str, str] | None,
    meaningful_progress: bool,
) -> ReadyV3StepResult:
    return ReadyV3StepResult(
        cursor=dict(cursor),
        completed=completed,
        repaired=tuple(repaired),
        blocked=tuple(blocked),
        failure=_copy_mapping(failure),
        prior_degraded_reasons=tuple(prior_degraded_reasons),
        build_identity=_copy_mapping(build_identity),
        meaningful_progress=meaningful_progress,
    )


def advance_rank_authority_step(
    cfg: RootConfig,
    *,
    cursor: dict[str, Any],
) -> RankAuthorityStepResult:
    """Audit and repair scheduling/rank-authority.json against authoritative Tasks and Submissions."""
    current_cursor = dict(cursor)
    findings = ReadyIndex(cfg).inspect_health()
    corrupt_truth = next(
        (item for item in findings if item.code in {"submission_corrupt", "task_record_corrupt"}),
        None,
    )
    if corrupt_truth is not None:
        return RankAuthorityStepResult(
            cursor=current_cursor,
            completed=False,
            repaired=(),
            blocked=("rank_authority",),
            failure={
                "code": corrupt_truth.code,
                "phase": "rank_authority",
                "type": "Intervention",
            },
            meaningful_progress=False,
        )
    needs_repair = any(
        item.code in {"rank_authority_missing", "rank_authority_corrupt", "rank_authority_mismatch"}
        for item in findings
    )
    if not needs_repair:
        return RankAuthorityStepResult(
            cursor={},
            completed=True,
            repaired=(),
            blocked=(),
            failure=None,
            meaningful_progress=True,
        )
    try:
        repair_rank_authority(cfg)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        if is_transient_failure(exc):
            raise
        return RankAuthorityStepResult(
            cursor=current_cursor,
            completed=False,
            repaired=(),
            blocked=("rank_authority",),
            failure={
                "code": "rank_authority_repair_failed",
                "phase": "rank_authority",
                "type": "AuthorityFailure",
            },
            meaningful_progress=False,
        )
    return RankAuthorityStepResult(
        cursor={},
        completed=True,
        repaired=("rank_authority",),
        blocked=(),
        failure=None,
        meaningful_progress=True,
    )


def advance_ready_v3_step(
    cfg: RootConfig,
    *,
    cursor: dict[str, Any],
    prior_degraded_reasons: list[str] | tuple[str, ...],
) -> ReadyV3StepResult:
    """Audit, recover write-ahead dirty markers, or rebuild ready_v3 via ReadyIndex."""
    current_cursor = dict(cursor)
    reasons = list(prior_degraded_reasons)
    index = ReadyIndex(cfg)
    findings = index.inspect_health()
    for finding in findings:
        if finding.code.startswith("ready_v3_"):
            if finding.code not in reasons:
                reasons.append(finding.code)

    corrupt_truth = next(
        (item for item in findings if item.code in {"submission_corrupt", "task_record_corrupt"}),
        None,
    )
    if corrupt_truth is not None:
        return _ready_v3_result(
            current_cursor,
            completed=False,
            repaired=[],
            blocked=["ready_v3"],
            failure={
                "code": corrupt_truth.code,
                "phase": "ready_v3",
                "type": "Intervention",
            },
            prior_degraded_reasons=reasons,
            build_identity=None,
            meaningful_progress=False,
        )

    rv3_findings = [item for item in findings if item.code.startswith("ready_v3_")]
    if not rv3_findings:
        return _ready_v3_result(
            {},
            completed=True,
            repaired=[],
            blocked=[],
            failure=None,
            prior_degraded_reasons=reasons,
            build_identity=None,
            meaningful_progress=True,
        )

    finding_codes = {item.code for item in rv3_findings}
    if finding_codes == {"ready_v3_dirty_markers"} and current_cursor.get("mode") != "build":
        try:
            reconciled = index.recover_dirty(max_markers=16)
        except (OSError, ReadyV3StorageError, RuntimeError, TypeError, ValueError) as exc:
            if is_transient_failure(exc):
                raise ReadyV3StepError(tuple(reasons), exc) from exc
            reconciled = 0
        else:
            post_findings = [item for item in index.inspect_health() if item.code.startswith("ready_v3_")]
            if not post_findings:
                return _ready_v3_result(
                    {},
                    completed=True,
                    repaired=[f"ready_v3_dirty:{reconciled}"],
                    blocked=[],
                    failure=None,
                    prior_degraded_reasons=reasons,
                    build_identity=None,
                    meaningful_progress=True,
                )
            if reconciled > 0 and {item.code for item in post_findings} == {"ready_v3_dirty_markers"}:
                return _ready_v3_result(
                    {"mode": "dirty"},
                    completed=False,
                    repaired=[f"ready_v3_dirty:{reconciled}"],
                    blocked=[],
                    failure=None,
                    prior_degraded_reasons=reasons,
                    build_identity=None,
                    meaningful_progress=True,
                )

    rv3_state = read_ready_v3_state(cfg)
    if (
        isinstance(rv3_state, dict)
        and rv3_state.get("state") == "building"
        and "ready_v3_dirty_marker_corrupt" not in finding_codes
    ):
        try:
            build_res = index.advance_build(max_tasks=16)
        except (OSError, ReadyV3StorageError, RuntimeError, TypeError, ValueError) as exc:
            if is_transient_failure(exc):
                raise ReadyV3StepError(tuple(reasons), exc) from exc
            return _ready_v3_result(
                current_cursor,
                completed=False,
                repaired=[],
                blocked=["ready_v3"],
                failure={
                    "code": "ready_v3_rebuild_failed",
                    "phase": "ready_v3",
                    "type": "ProjectionFailure",
                },
                prior_degraded_reasons=reasons,
                build_identity=None,
                meaningful_progress=False,
            )
        build_id = build_res.get("build_id")
        build_identity = {"kind": "ready_v3", "build_id": build_id} if isinstance(build_id, str) and build_id else None
        if build_res.get("state") == "building":
            next_cursor: dict[str, Any] = {"mode": "build"}
            if isinstance(build_id, str) and build_id:
                next_cursor["build_id"] = build_id
            return _ready_v3_result(
                next_cursor,
                completed=False,
                repaired=[],
                blocked=[],
                failure=None,
                prior_degraded_reasons=reasons,
                build_identity=build_identity,
                meaningful_progress=True,
            )
        if build_res.get("state") == "degraded":
            return _ready_v3_result(
                current_cursor,
                completed=False,
                repaired=[],
                blocked=["ready_v3"],
                failure={
                    "code": "ready_v3_rebuild_failed",
                    "phase": "ready_v3",
                    "type": "ProjectionFailure",
                },
                prior_degraded_reasons=reasons,
                build_identity=build_identity,
                meaningful_progress=False,
            )
        if not [item for item in index.inspect_health() if item.code.startswith("ready_v3_")]:
            return _ready_v3_result(
                {},
                completed=True,
                repaired=["ready_v3"],
                blocked=[],
                failure=None,
                prior_degraded_reasons=reasons,
                build_identity=build_identity,
                meaningful_progress=True,
            )

    corrupt_marker_paths = [
        Path(item.path)
        for item in rv3_findings
        if item.code == "ready_v3_dirty_marker_corrupt" and isinstance(item.path, str)
    ]
    dirty_root = ready_v3_dirty_dir(cfg.shared_root)
    try:
        with schema_lock(cfg.shared_root):
            for marker_path in corrupt_marker_paths:
                if marker_path.parent == dirty_root:
                    check_mutation_fence(marker_path)
                    marker_path.unlink(missing_ok=True)
            final_state = index.rebuild(hold_schema_lock=False)
    except (OSError, ReadyV3StorageError, RuntimeError, TypeError, ValueError) as exc:
        if is_transient_failure(exc):
            raise ReadyV3StepError(tuple(reasons), exc) from exc
        return _ready_v3_result(
            current_cursor,
            completed=False,
            repaired=[],
            blocked=["ready_v3"],
            failure={
                "code": "ready_v3_rebuild_failed",
                "phase": "ready_v3",
                "type": "ProjectionFailure",
            },
            prior_degraded_reasons=reasons,
            build_identity=None,
            meaningful_progress=False,
        )

    if final_state.get("state") != "active":
        return _ready_v3_result(
            current_cursor,
            completed=False,
            repaired=[],
            blocked=["ready_v3"],
            failure={
                "code": "ready_v3_rebuild_failed",
                "phase": "ready_v3",
                "type": "ProjectionFailure",
            },
            prior_degraded_reasons=reasons,
            build_identity=None,
            meaningful_progress=False,
        )

    remaining_errors = [
        item for item in index.inspect_health() if item.code.startswith("ready_v3_") and item.severity == "error"
    ]
    if remaining_errors:
        return _ready_v3_result(
            current_cursor,
            completed=False,
            repaired=[],
            blocked=["ready_v3"],
            failure={
                "code": remaining_errors[0].code,
                "phase": "ready_v3",
                "type": "ProjectionFailure",
            },
            prior_degraded_reasons=reasons,
            build_identity=None,
            meaningful_progress=False,
        )

    return _ready_v3_result(
        {},
        completed=True,
        repaired=["ready_v3"],
        blocked=[],
        failure=None,
        prior_degraded_reasons=reasons,
        build_identity=None,
        meaningful_progress=True,
    )


def _orphan_result(
    cursor: dict[str, Any],
    *,
    completed: bool,
    repaired: list[str],
    blocked: list[str],
    failure: dict[str, str] | None,
    meaningful_progress: bool,
) -> OrphanRecoveryStepResult:
    return OrphanRecoveryStepResult(
        cursor=deepcopy(cursor),
        completed=completed,
        repaired=tuple(repaired),
        blocked=tuple(blocked),
        failure=_copy_mapping(failure),
        meaningful_progress=meaningful_progress,
    )


def advance_orphan_recovery_step(
    cfg: RootConfig,
    *,
    cursor: dict[str, Any],
    reservation_runtime_root: Path | None,
) -> OrphanRecoveryStepResult:
    """Advance one orphan-recovery child or scan step."""
    current_cursor = deepcopy(cursor)
    pending = current_cursor.get("orphan")
    if isinstance(pending, dict):
        stage = pending.get("stage")
        task_id = pending.get("task_id")
        number = pending.get("attempt_number")
        if not isinstance(task_id, str) or type(number) is not int or number < 0:
            raise ValueError("orphan child cursor is invalid.")
        attempt_file = shared_paths(cfg.shared_root)["attempts"] / task_id / f"{number}.json"
        if stage == "attempt":
            if not attempt_file.exists():
                return _orphan_result(
                    current_cursor,
                    completed=False,
                    repaired=[],
                    blocked=[task_id],
                    failure={
                        "code": "attempt_truth_missing",
                        "phase": "orphan_recovery",
                        "type": "Intervention",
                    },
                    meaningful_progress=False,
                )
            attempt = AttemptRecord.from_dict(
                read_json_limited(
                    attempt_file,
                    max_bytes=SOURCE_RECORD_MAX_BYTES,
                    record_type="maintenance_attempt",
                )
            )
            if attempt.task_id != task_id or attempt.attempt_number != number:
                raise ValueError("orphan Attempt identity does not match its Task.")
            if attempt.machine_name != cfg.machine_name:
                return _orphan_result(
                    current_cursor,
                    completed=False,
                    repaired=[],
                    blocked=[task_id],
                    failure={
                        "code": "orphan_attempt_owned_remotely",
                        "phase": "orphan_recovery",
                        "type": "Intervention",
                    },
                    meaningful_progress=False,
                )
            pending.update(
                {
                    "stage": "process",
                    "attempt_id": attempt.attempt_id,
                    "fencing_token": attempt.current_fencing_token,
                    "attempt_process_identity": {
                        key: attempt.process.get(key) for key in ("process_group_id", "process_group_start_time_ticks")
                    },
                }
            )
            return _orphan_result(
                current_cursor,
                completed=False,
                repaired=[],
                blocked=[],
                failure=None,
                meaningful_progress=False,
            )
        if stage == "process":
            attempt_id = pending.get("attempt_id")
            fencing_token = pending.get("fencing_token")
            if not isinstance(attempt_id, str) or type(fencing_token) is not int:
                raise ValueError("orphan Attempt continuation is malformed.")
            manifest_path = cfg.runtime_root / "processes" / f"{attempt_id}.json"
            if not manifest_path.exists():
                return _orphan_result(
                    current_cursor,
                    completed=False,
                    repaired=[],
                    blocked=[task_id],
                    failure={
                        "code": "orphan_process_evidence_missing",
                        "phase": "orphan_recovery",
                        "type": "Intervention",
                    },
                    meaningful_progress=False,
                )
            process = read_json_limited(
                manifest_path,
                max_bytes=SOURCE_RECORD_MAX_BYTES,
                record_type="maintenance_process",
            )
            process_record = process.get("process")
            if (
                not isinstance(process_record, dict)
                or process_record.get("task_id") != task_id
                or process_record.get("attempt_id") != attempt_id
            ):
                return _orphan_result(
                    current_cursor,
                    completed=False,
                    repaired=[],
                    blocked=[task_id],
                    failure={
                        "code": "orphan_process_identity_mismatch",
                        "phase": "orphan_recovery",
                        "type": "Intervention",
                    },
                    meaningful_progress=False,
                )
            evidence = inspect_group_identity(pending["attempt_process_identity"], process_record)
            if evidence.state == "alive":
                token = recover_running_attempt(
                    cfg,
                    task_id,
                    attempt_id,
                    fencing_token,
                    manifest=process_record,
                    reservation_runtime_root=reservation_runtime_root,
                )
                if token is None:
                    return _orphan_result(
                        current_cursor,
                        completed=False,
                        repaired=[],
                        blocked=[task_id],
                        failure={
                            "code": "orphan_recovery_cas_rejected",
                            "phase": "orphan_recovery",
                            "type": "Intervention",
                        },
                        meaningful_progress=False,
                    )
            elif evidence.state == "absent":
                if not finalize_orphaned_attempt(
                    cfg,
                    task_id,
                    attempt_id,
                    fencing_token,
                    exit_code=process_record.get("exit_code"),
                    was_terminated=bool(pending.get("was_terminated")),
                    reservation_runtime_root=reservation_runtime_root,
                ):
                    return _orphan_result(
                        current_cursor,
                        completed=False,
                        repaired=[],
                        blocked=[task_id],
                        failure={
                            "code": "orphan_finalize_cas_rejected",
                            "phase": "orphan_recovery",
                            "type": "Intervention",
                        },
                        meaningful_progress=False,
                    )
                process_record["observed_state"] = "exited"
                process_record["reconciled_at"] = utc_now()
                atomic_replace(manifest_path, {"process": process_record})
            else:
                return _orphan_result(
                    current_cursor,
                    completed=False,
                    repaired=[],
                    blocked=[task_id],
                    failure={
                        "code": "orphan_process_identity_unverifiable",
                        "phase": "orphan_recovery",
                        "type": "Intervention",
                    },
                    meaningful_progress=False,
                )
            del current_cursor["orphan"]
            return _orphan_result(
                current_cursor,
                completed=False,
                repaired=[task_id],
                blocked=[],
                failure=None,
                meaningful_progress=True,
            )
        raise ValueError("orphan child stage is invalid.")

    offset = current_cursor.get("offset", 0)
    if type(offset) is not int or offset < 0:
        raise ValueError("orphan-recovery cursor is invalid.")
    directory = shared_paths(cfg.shared_root)["tasks"]
    name, next_offset = read_directory_entry(directory, offset)
    if name is None:
        return _orphan_result(
            {"offset": next_offset},
            completed=True,
            repaired=[],
            blocked=[],
            failure=None,
            meaningful_progress=True,
        )
    next_cursor: dict[str, Any] = {"offset": next_offset}
    if not name.endswith(".json"):
        return _orphan_result(
            next_cursor,
            completed=False,
            repaired=[],
            blocked=[],
            failure=None,
            meaningful_progress=next_cursor != current_cursor,
        )
    task = TaskRecord.from_dict(
        read_json_limited(
            directory / name,
            max_bytes=SOURCE_RECORD_MAX_BYTES,
            record_type="maintenance_orphan_task",
        )
    )
    if task.state["projection"] != "blocked":
        return _orphan_result(
            next_cursor,
            completed=False,
            repaired=[],
            blocked=[],
            failure=None,
            meaningful_progress=next_cursor != current_cursor,
        )
    number = task.attempt_control.get("current_attempt_number")
    if type(number) is not int or number < 0:
        return _orphan_result(
            next_cursor,
            completed=False,
            repaired=[],
            blocked=[task.task_id],
            failure={
                "code": "orphan_current_attempt_missing",
                "phase": "orphan_recovery",
                "type": "Intervention",
            },
            meaningful_progress=next_cursor != current_cursor,
        )
    next_cursor["orphan"] = {
        "stage": "attempt",
        "task_id": task.task_id,
        "attempt_number": number,
        "was_terminated": bool(task.control.get("terminate_running")),
    }
    return _orphan_result(
        next_cursor,
        completed=False,
        repaired=[],
        blocked=[],
        failure=None,
        meaningful_progress=True,
    )


def advance_task_observation_step(
    cfg: RootConfig,
    *,
    cursor: dict[str, Any],
) -> TaskObservationStepResult:
    """Advance one bounded Task-observation maintenance step."""
    initial_cursor = dict(cursor)
    current_cursor = dict(initial_cursor)
    observation = inspect_observation(cfg)
    if observation.get("state") in {"degraded", "unavailable"} and not current_cursor.get("requested"):
        requested = request_rebuild(cfg)
        current_cursor["requested"] = requested.get("state") != "waiting"
        return TaskObservationStepResult(
            cursor=current_cursor,
            completed=False,
            detail=dict(requested),
            failure=None,
            meaningful_progress=current_cursor != initial_cursor or requested.get("processed", 0) > 0,
        )
    if observation.get("state") == "active" and observation.get("dirty") is False:
        generation = observation["generation"]
        offset = current_cursor.get("stream_offset", 0) if current_cursor.get("stream_generation") == generation else 0
        machine, following = read_directory_entry(event_log.streams_dir(cfg, generation), offset)
        if machine is not None:
            try:
                event_log.verify_stream_tail(cfg, generation, machine)
            except event_log.CommittedTailError:
                requested = request_rebuild(cfg, damaged_tail=(generation, machine))
                waiting = requested["state"] == "waiting"
                return TaskObservationStepResult(
                    cursor=initial_cursor if waiting else {"requested": True},
                    completed=False,
                    detail=requested,
                    failure=None,
                    meaningful_progress=not waiting,
                )
            return TaskObservationStepResult(
                cursor={**current_cursor, "stream_generation": generation, "stream_offset": following},
                completed=False,
                detail=dict(observation),
                failure=None,
                meaningful_progress=True,
            )
        return TaskObservationStepResult(
            cursor={},
            completed=True,
            detail=dict(observation),
            failure=None,
            meaningful_progress=True,
        )
    maintenance = ObservationMaintenance(cfg)
    try:
        updated = maintenance.advance()
    finally:
        maintenance.close()
    failure = (
        {
            "code": "task_observation_rebuild_failed",
            "phase": "task_observation",
            "type": "ProjectionFailure",
        }
        if updated.get("state") == "degraded"
        else None
    )
    return TaskObservationStepResult(
        cursor=current_cursor,
        completed=False,
        detail=dict(updated),
        failure=failure,
        meaningful_progress=current_cursor != initial_cursor or updated.get("processed", 0) > 0,
    )


def advance_submission_control_step(
    cfg: RootConfig,
    *,
    cursor: dict[str, Any],
) -> SubmissionControlStepResult:
    """Advance one bounded Submission-control maintenance step."""
    initial_cursor = dict(cursor)
    current_cursor = dict(initial_cursor)
    control = inspect_submission_control(cfg)
    if control.get("state") == "active" and not current_cursor.get("requested"):
        return SubmissionControlStepResult(
            cursor={},
            completed=True,
            detail=dict(control),
            failure=None,
            meaningful_progress=True,
        )
    if control.get("state") == "unavailable" and not current_cursor.get("requested"):
        updated = request_control_rebuild(cfg)
        current_cursor["requested"] = updated.get("state") != "waiting"
        return SubmissionControlStepResult(
            cursor=current_cursor,
            completed=False,
            detail=dict(updated),
            failure=None,
            meaningful_progress=current_cursor != initial_cursor,
        )
    maintenance = SubmissionControlMaintenance(cfg)
    try:
        updated = maintenance.advance()
    finally:
        maintenance.close()
    return SubmissionControlStepResult(
        cursor=current_cursor if updated.get("state") != "active" else {},
        completed=updated.get("state") == "active",
        detail=dict(updated),
        failure=None,
        meaningful_progress=(current_cursor if updated.get("state") != "active" else {}) != initial_cursor
        or updated.get("state") == "active",
    )


@dataclass(frozen=True)
class GatherRecoveryMaintenanceResult:
    """Bounded maintenance wrapper around Gather sidecar reconciliation."""

    cursor: dict[str, Any]
    completed: bool
    more: bool
    next_check_at: datetime | None
    recovery: GatherRecoveryStepResult | None
    failure: dict[str, str] | None
    meaningful_progress: bool


def advance_gather_recovery_step(
    cfg: RootConfig,
    *,
    cursor: dict[str, Any] | None = None,
    max_slots: int = DEFAULT_GATHER_RECOVERY_MAX_SLOTS,
    now_utc: datetime | None = None,
) -> GatherRecoveryMaintenanceResult:
    """Run one bounded, fenced Gather sidecar reconciliation slice."""
    current_cursor = dict(cursor or {})
    start_after = current_cursor.get("last_machine")
    if not isinstance(start_after, str) or not start_after:
        start_after = None
    try:
        recovery = reconcile_gather_slots(
            cfg,
            max_slots=max_slots,
            start_after_machine=start_after,
            now_utc=now_utc,
        )
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        if is_transient_failure(exc):
            raise
        return GatherRecoveryMaintenanceResult(
            cursor=current_cursor,
            completed=False,
            more=False,
            next_check_at=None,
            recovery=None,
            failure={
                "code": "gather_recovery_failed",
                "phase": "gather_recovery",
                "type": type(exc).__name__,
            },
            meaningful_progress=False,
        )

    next_cursor_machine = recovery.next_cursor_machine
    wrapped = bool(start_after is not None and next_cursor_machine is not None and next_cursor_machine <= start_after)
    concurrent_skipped = any(o.action == "skipped_concurrent_change" for o in recovery.outcomes)
    rotation_incomplete = (recovery.more and not wrapped) or concurrent_skipped
    next_cursor = {"last_machine": next_cursor_machine} if rotation_incomplete and next_cursor_machine else {}
    return GatherRecoveryMaintenanceResult(
        cursor=next_cursor,
        completed=not rotation_incomplete,
        more=rotation_incomplete,
        next_check_at=recovery.next_check_at,
        recovery=recovery,
        failure=None,
        meaningful_progress=recovery.mutated > 0 or next_cursor != current_cursor,
    )
