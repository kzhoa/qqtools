"""Common single and bulk submission transaction with resumable operations."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .attempt_logs import require_log_admission, submission_log_admission
from .availability import remove_deadline_index, sync_deadline_index
from .dependencies import resolve_affected_dependency_locks, validate_group_dependencies
from .dependency_projection import begin_mutation, complete_mutation, read_projection_state, synchronize_task_edges
from .group_activity import finalize_submission_activity, prepare_submission_activity, require_activity_writer
from .group_namespace import provisional_group_reader
from .group_observation_policy import read_policy_snapshot
from .home_machine_eligibility import home_machine_gap
from .locks import (
    dependency_lock,
    group_lock,
    group_writer_lock,
    idempotency_lock,
    schema_writer_lock,
    sorted_group_locks,
    task_locks,
)
from .observation.projection import publish_new_tasks_batch
from .operation_store import operation_exists
from .paths import group_path, idempotency_path, submission_path, task_path
from .project_activation import project_activation_transaction
from .ready import (
    ReadyMemberPublicationError,
    assert_ready_writer_compatible,
    batch_stage_new_tasks,
    commit_ready_publication,
    delete_ready_marker,
    discard_ready_generation,
    prepare_ready_transition,
    primary_projection_routes_for_group,
    primary_route_update_transaction,
    retire_previous_ready_generation,
    sync_primary_ready_group,
)
from .ready import routes as ready_routes
from .ready.group_members import assert_group_ready_members_writable
from .records import (
    TaskRecord,
    new_group,
    new_id,
    new_worker_member,
    normalize_group_record,
    utc_now,
    validate_identifier,
)
from .store import atomic_replace, create_if_absent, read_json
from .submission_control import publish_submission as _publish_submission
from .submission_plan import (
    SubmissionPlan,
    SubmissionTargetInvalid,
    _planned_worker_set,
    _resolve_submission_plan,
    _task_spec,
    _thaw,
    _validate_group_precondition,
    _validate_placement_against_workers,
    decode_submission_plan,
    encode_submission_plan,
    normalize_submission_request,
    prepare_submission_plan,
    semantic_digest,
    submission_request_matches_existing,
)
from .tasks import delete_task, save_task
from .tasks import save_task as _default_save_task


def _write_group_record(cfg: object, path: Path, data: dict[str, Any]) -> None:
    """Persist a Group through this module's patchable atomic writer."""
    atomic_replace(path, data)


def _submission_atomic_writer(path: Path, value: dict[str, Any], **kwargs: Any) -> Any:
    """Keep Submission publication writes observable through this module's writer."""
    return atomic_replace(path, value, **kwargs)


def _prepare_submission_work(cfg: object, operation: dict[str, Any]) -> dict[str, Any]:
    submission = operation.get("submission") if isinstance(operation, dict) else None
    operation_id = submission.get("operation_id") if isinstance(submission, dict) else None
    if not isinstance(operation_id, str) or not operation_id:
        raise ValueError("Submission operation identity is missing.")
    from .maintenance_outbox import prepare_work

    descriptor = prepare_work(
        cfg,
        kind="submission",
        target_id=operation_id,
        work_generation=operation_id,
        phase="operation",
        cursor={"operation_id": operation_id},
    )
    if descriptor["state"] in {"completed", "intervention", "superseded"}:
        raise RuntimeError("terminal Submission maintenance identity cannot be reopened.")
    return descriptor


def publish_submission(cfg: object, operation: dict[str, Any]) -> None:
    """Publish Submission truth through the control proof protocol."""
    submission = operation.get("submission") if isinstance(operation, dict) else None
    operation_id = submission.get("operation_id") if isinstance(submission, dict) else None
    if not isinstance(operation_id, str) or not operation_id:
        raise ValueError("Submission operation identity is missing.")
    from .maintenance_outbox import activate_work

    descriptor = _prepare_submission_work(cfg, operation)
    is_commit = submission.get("state") == "committed"
    activation = project_activation_transaction(cfg, "submission_commit") if is_commit else nullcontext()
    with activation:
        _publish_submission(cfg, operation, _atomic_writer=_submission_atomic_writer)
        activate_work(cfg, descriptor, publish_activation=not is_commit)


@contextmanager
def _submission_protocol_lock(
    cfg: object,
    mapping_digest: str,
    *,
    dependency_fence: bool = False,
) -> Iterator[None]:
    """Fence submissions through the active member-projection protocol."""
    with schema_writer_lock(cfg, require_narrow=True):
        with idempotency_lock(cfg.shared_root, mapping_digest):
            if dependency_fence:
                with dependency_lock(cfg.shared_root):
                    yield
            else:
                yield


class IdempotencyConflict(ValueError):
    def __init__(self, message: str, *, operation_id: str | None = None, idempotency_key: str | None = None):
        super().__init__(message)
        self.operation_id = operation_id
        self.idempotency_key = idempotency_key


class SubmissionPending(RuntimeError):
    """Submission truth is durable but not yet proven committed."""

    def __init__(self, message: str, *, operation_id: str | None = None, idempotency_key: str | None = None):
        super().__init__(message)
        self.operation_id = operation_id
        self.idempotency_key = idempotency_key


class SubmissionUnknown(RuntimeError):
    """A commit write outcome cannot be proven from bounded durable truth."""

    def __init__(self, message: str, *, operation_id: str | None = None, idempotency_key: str | None = None):
        super().__init__(message)
        self.operation_id = operation_id
        self.idempotency_key = idempotency_key


class SubmissionRejected(ValueError):
    """Submission input or current domain state rejects the request."""


class SubmissionFinalizationError(RuntimeError):
    """Committed submission truth exists but its follow-up finalization failed."""

    def __init__(self, message: str, *, operation_id: str | None = None, idempotency_key: str | None = None):
        super().__init__(message)
        self.operation_id = operation_id
        self.idempotency_key = idempotency_key


class RuntimeSubmissionResult(list[TaskRecord]):
    def __init__(
        self,
        tasks: Iterable[TaskRecord],
        *,
        operation_id: str,
        idempotency_key: str,
        target_group: str | None,
        state: str,
        is_replay: bool = False,
        group_disposition: str | None = None,
        mode: str | None = None,
        project: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(tasks)
        self.operation_id = operation_id
        self.idempotency_key = idempotency_key
        self.target_group = target_group
        self.state = state
        self.is_replay = is_replay
        self.group_disposition = group_disposition
        self.mode = mode
        self.project = project

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "idempotency_key": self.idempotency_key,
            "target_group": self.target_group,
            "task_ids": [task.task_id for task in self],
            "state": self.state,
            "group_disposition": self.group_disposition,
            "mode": self.mode,
            "project": self.project,
        }


def _submission_result(
    tasks: Iterable[TaskRecord], submission: dict[str, Any], *, is_replay: bool = False
) -> RuntimeSubmissionResult:
    context = submission.get("resolved_context") or {}
    return RuntimeSubmissionResult(
        tasks,
        operation_id=submission["operation_id"],
        idempotency_key=submission["idempotency_key"],
        target_group=submission["target_group"],
        state=submission["state"],
        is_replay=is_replay,
        group_disposition=("created" if context.get("create_group") else "reused")
        if submission.get("target_group")
        else "none",
    )


@dataclass(frozen=True, slots=True)
class SubmissionPreview:
    """Read-only normalized submission result used by both input modes."""

    tasks: tuple[dict[str, Any], ...]
    group_action: str
    worker_additions: dict[str, dict[str, Any]]
    evidence_gaps: tuple[str, ...] = ()
    operation_id: str | None = None
    operation_state: str | None = None
    idempotency_key: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tasks": [dict(item) for item in self.tasks],
            "group_action": self.group_action,
            "worker_additions": {machine: dict(value) for machine, value in self.worker_additions.items()},
            "evidence_gaps": list(self.evidence_gaps),
            "operation_id": self.operation_id,
            "operation_state": self.operation_state,
            "idempotency_key": self.idempotency_key,
        }


def _reject_cleanup_tombstones(cfg: Any, resolved: list[dict[str, Any]]) -> None:
    for item in resolved:
        if operation_exists(cfg, "cleanup", item["task_id"]):
            raise SubmissionRejected(f"Task {item['task_id']!r} was cleaned and its id cannot be reused.")


def _validate_submission_model_constraints(
    cfg: Any,
    specs: list[dict[str, Any]],
    *,
    position_intent: str | None = None,
) -> None:
    """Enforce model-specific submission rules before persistence and under schema_writer_lock."""
    from .project_format import is_ranked_queue_project

    ranked_project = is_ranked_queue_project(cfg)
    if not ranked_project:
        if position_intent not in {None, "back"}:
            raise SubmissionRejected("--front requires an activated ranked-queue-v1 Project.")
        for item in specs:
            if "placement_mode" in item or "placement_machines" in item:
                raise SubmissionRejected("Ranked placement (--worker) requires an activated ranked-queue-v1 Project.")
    else:
        for item in specs:
            offer_after = item.get("offer_after_seconds")
            if isinstance(offer_after, int) and offer_after > 0:
                raise SubmissionRejected(
                    "Timed --offer-after > 0 is not supported on ranked-queue-v1 Projects; use --worker or group-pool placement."
                )


def preview_specs(
    cfg: Any,
    specs: list[dict[str, Any]],
    *,
    group_name: str | None = None,
    idempotency_key: str | None = None,
    kind: str = "single",
    worker_set: list[str] | dict[str, Any] | None = None,
    position_intent: str | None = None,
    default_grouped_placement: str | None = None,
) -> SubmissionPreview:
    """Resolve submission semantics without reserving or writing any durable state."""
    from .project_format import is_ranked_queue_project

    ranked_project = is_ranked_queue_project(cfg)
    request = normalize_submission_request(
        specs,
        group_name=group_name,
        kind=kind,
        worker_set=worker_set,
        position_intent=position_intent,
        default_grouped_placement=default_grouped_placement,
    )
    operation_id: str | None = None
    operation_state: str | None = None
    frozen_plan: SubmissionPlan | None = None
    if idempotency_key is not None:
        if not isinstance(idempotency_key, str) or not idempotency_key:
            raise SubmissionRejected("idempotency_key must be a non-empty string or null.")
        mapping_path = idempotency_path(
            cfg.shared_root,
            semantic_digest({"project": str(cfg.shared_root), "key": idempotency_key}),
        )
        if mapping_path.exists():
            mapping = read_json(mapping_path)
            operation_id = mapping.get("operation_id") if isinstance(mapping, dict) else None
            try:
                validate_identifier(operation_id, "idempotency mapping operation_id")
                operation = read_json(submission_path(cfg.shared_root, operation_id))
                submission = operation["submission"]
                _ = submission["raw_request_digest"]
                if not submission_request_matches_existing(submission, request, ranked_project=ranked_project):
                    raise IdempotencyConflict(
                        "idempotency key was already used with different semantic input.",
                        operation_id=operation_id,
                        idempotency_key=idempotency_key,
                    )
                frozen_plan = decode_submission_plan(operation)
                operation_state = submission.get("state")
            except IdempotencyConflict:
                raise
            except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
                raise RuntimeError("idempotency mapping does not identify a readable submission operation.") from exc

    effective_request = request.for_project_model(ranked=ranked_project)
    if frozen_plan is None:
        _validate_submission_model_constraints(cfg, specs, position_intent=position_intent)
        policy_snapshot = None
        if effective_request.group_name and any(item.get("live_progress") is None for item in effective_request.specs):
            policy_snapshot = read_policy_snapshot(cfg.shared_root, effective_request.group_name)
        plan = _resolve_submission_plan(
            cfg,
            effective_request,
            idempotency_key=idempotency_key or "preview",
            operation_id="preview",
            # Validate progress policy against ephemeral IDs; unset IDs are removed
            # from the preview below, and this path never reserves or persists them.
            allocate_task_ids=False,
            persist_clock_evidence=False,
            acquire_group_lock=False,
            policy_snapshot=policy_snapshot,
        )
    else:
        plan = frozen_plan

    tasks: list[dict[str, Any]] = []
    for index, frozen in enumerate(plan.task_specs):
        item = _thaw(frozen)
        if frozen_plan is None and request.specs[index].get("task_id") is None:
            item["task_id"] = None
        raw = request.specs[index]
        if "key" in raw:
            item["key"] = raw["key"]
        if "depends_on_keys" in raw:
            item["depends_on_keys"] = list(raw["depends_on_keys"])
            item["depends_on_task_ids"] = list(raw.get("depends_on_task_ids", ()))
        item["input_index"] = index
        raw_env = raw.get("env")
        if isinstance(raw_env, Mapping) and raw_env:
            item["env_keys"] = sorted(raw_env)
        if raw.get("inherit_env") and raw.get("inherit_env") != "auto":
            item["inherit_env"] = raw["inherit_env"]
        tasks.append(item)
    if plan.target_group is None:
        group_action = "none"
    elif plan.create_group:
        group_action = "create"
    else:
        group_action = "reuse"
    remote_homes = sorted({item["home_machine"] for item in tasks if item.get("home_machine") != cfg.machine_name})
    evidence_gaps = tuple(gap for machine in remote_homes if (gap := home_machine_gap(cfg, machine)) is not None)
    return SubmissionPreview(
        tasks=tuple(tasks),
        group_action=group_action,
        worker_additions=_thaw(plan.worker_set_additions),
        evidence_gaps=evidence_gaps,
        operation_id=operation_id,
        operation_state=operation_state,
        idempotency_key=idempotency_key,
    )


def _task_matches_resolved(
    current: TaskRecord, item: dict[str, Any], operation_id: str, group_name: str | None
) -> bool:
    spec = _task_spec(item, is_canonical=current.spec.lane is not None)
    expected_policy = {
        "home_machine": item["home_machine"],
        "sharing_mode": item["sharing_mode"],
        "fallback_constraint": item["fallback_machines"],
        "offer_after_seconds": item["offer_after_seconds"],
    }
    return (
        current.submission_operation_id == operation_id
        and current.group_name == group_name
        and current.name == item["name"]
        and current.depends_on_task_ids == item["depends_on_task_ids"]
        and current.spec.to_dict() == spec.to_dict()
        and current.placement_policy == expected_policy
    )


def _ranked_placement_from_resolved(
    item: dict[str, Any],
    *,
    group_name: str | None,
    default_grouped_placement: str | None = None,
) -> tuple[str, list[str]]:
    explicit_mode = item.get("placement_mode")
    explicit_machines = item.get("placement_machines")
    if explicit_mode == "group":
        return "group", []
    if explicit_mode == "machines" and isinstance(explicit_machines, list) and explicit_machines:
        return "machines", sorted(set(explicit_machines))
    home = item["home_machine"]
    if group_name is None:
        return "machines", [home]
    if item.get("sharing_mode") == "spillover":
        fallback = item.get("fallback_machines", "group")
        if fallback == "group":
            return "group", []
        if isinstance(fallback, list):
            return "machines", sorted({home, *fallback})
    if default_grouped_placement == "group":
        return "group", []
    return "machines", [home]


def _new_task_from_resolved(
    item: dict[str, Any],
    *,
    group_name: str | None,
    operation_id: str,
    is_canonical: bool,
    ranked_queue: bool = False,
    queue_rank: int | None = None,
    default_grouped_placement: str | None = None,
) -> TaskRecord:
    if ranked_queue:
        mode, machines = _ranked_placement_from_resolved(
            item,
            group_name=group_name,
            default_grouped_placement=default_grouped_placement,
        )
        return TaskRecord.new_ranked(
            task_id=item["task_id"],
            machine=item["home_machine"],
            spec=_task_spec(item, is_canonical=is_canonical),
            queue_rank=0 if queue_rank is None else int(queue_rank),
            group_name=group_name,
            name=item["name"],
            placement_mode=mode,
            placement_machines=machines,
            operation_id=operation_id,
            depends_on_task_ids=item["depends_on_task_ids"],
        )
    return TaskRecord.new(
        task_id=item["task_id"],
        machine=item["home_machine"],
        spec=_task_spec(item, is_canonical=is_canonical),
        group_name=group_name,
        name=item["name"],
        sharing_mode=item["sharing_mode"],
        fallback_machines=item["fallback_machines"],
        offer_after_seconds=item["offer_after_seconds"],
        offer_eligible_at=item.get("offer_eligible_at"),
        offer_clock_evidence=item.get("offer_clock_evidence"),
        operation_id=operation_id,
        depends_on_task_ids=item["depends_on_task_ids"],
    )


def _remove_operation_added_workers(group: dict[str, Any], operation_id: str, plan: SubmissionPlan) -> bool:
    additions = plan.worker_set_additions
    removed_worker = False
    for machine in dict.fromkeys(additions):
        worker = group["group"]["worker_set"].get(machine)
        if worker and worker.get("added_by_operation") == operation_id:
            del group["group"]["worker_set"][machine]
            removed_worker = True
    if removed_worker:
        group["group"]["worker_set_epoch"] += 1
    return removed_worker


def _persist_group_after_submission_rollback(
    cfg: Any,
    group_file: Path,
    group: dict[str, Any],
    previous_workers: dict[str, dict[str, Any]],
    *,
    workers_changed: bool,
) -> None:
    """Commit Submission rollback with the same ready-route fence as worker removal."""
    from .project_format import is_ranked_queue_project

    group_name = group["group"]["name"]
    if not workers_changed or is_ranked_queue_project(cfg):
        _write_group_record(cfg, group_file, group)
        return
    routes = primary_projection_routes_for_group(cfg, group_name)
    with primary_route_update_transaction(cfg, routes):
        _write_group_record(cfg, group_file, group)
        sync_primary_ready_group(cfg, group_name, previous_workers=previous_workers)


def _finalize_submission_group_locked(cfg: Any, submission: dict[str, Any]) -> None:
    """Finalize a committed submission while the Group writer lock is held."""
    from .project_format import is_ranked_queue_project

    group_name = submission.get("target_group")
    if not group_name:
        return
    if not is_ranked_queue_project(cfg):
        assert_group_ready_members_writable(cfg)
    group_file = group_path(cfg.shared_root, group_name)
    if not group_file.exists():
        raise SubmissionFinalizationError(
            f"committed submission {submission['operation_id']!r} has a missing Group {group_name!r}.",
            operation_id=submission["operation_id"],
            idempotency_key=submission.get("idempotency_key"),
        )
    group = read_json(group_file)
    normalize_group_record(group)
    pending = group["group"].get("pending_submission_commit") or {}
    if not pending:
        return
    if pending.get("operation_id") != submission["operation_id"]:
        raise SubmissionFinalizationError(
            f"Group {group_name!r} has pending submission commit {pending.get('operation_id')!r}.",
            operation_id=submission["operation_id"],
            idempotency_key=submission.get("idempotency_key"),
        )
    from .group_discovery.discovery import publish_group_locator_for_transition

    # Publish the membership locator before clearing the pending commit.
    publish_group_locator_for_transition(cfg, group_name, "membership", "submission_finalize")
    sequences = pending.get("membership_sequences")
    if sequences is None:
        sequences = submission["commit_plan"].get("group_membership_sequences")
    if not isinstance(sequences, list):
        raise SubmissionFinalizationError(
            f"submission {submission['operation_id']!r} has no membership sequence plan.",
            operation_id=submission["operation_id"],
            idempotency_key=submission.get("idempotency_key"),
        )
    group["group"]["next_membership_sequence"] = max(
        group["group"]["next_membership_sequence"], max(sequences, default=0) + 1
    )
    from .group_discovery.discovery import publish_submission_debt

    publish_submission_debt(cfg.shared_root, group_name, submission["operation_id"])
    finalize_submission_activity(cfg, group_name, submission)
    group["meta"]["revision"] += 1
    group["meta"]["updated_at"] = utc_now()
    group["group"]["pending_submission_commit"] = None
    _write_group_record(cfg, group_file, group)


def finalize_submission_group(cfg: Any, submission: dict[str, Any]) -> None:
    """Finalize a committed submission's pending Group membership transaction."""
    group_name = submission.get("target_group")
    if not group_name:
        return
    with group_writer_lock(cfg, group_name):
        _finalize_submission_group_locked(cfg, submission)


def _finalize_committed_submission(cfg: Any, submission: dict[str, Any]) -> None:
    """Translate only recognized post-commit I/O into a submission failure."""
    try:
        finalize_submission_group(cfg, submission)
    except SubmissionFinalizationError:
        raise
    except OSError as exc:
        raise SubmissionFinalizationError(
            str(exc),
            operation_id=submission.get("operation_id"),
            idempotency_key=submission.get("idempotency_key"),
        ) from exc


def _plan_specs(plan: SubmissionPlan) -> list[dict[str, Any]]:
    """Return independent mutable task specifications from an immutable plan."""
    return [_thaw(item) for item in plan.task_specs]


def _validate_operation_plan(operation: dict[str, Any], plan: SubmissionPlan) -> None:
    try:
        persisted_plan = decode_submission_plan(operation)
    except (RuntimeError, ValueError, TypeError) as exc:
        raise RuntimeError("submission operation has invalid immutable plan truth.") from exc
    if persisted_plan != plan:
        raise RuntimeError("submission operation immutable context does not match its execution plan.")


def _load_plan_tasks(cfg: Any, plan: SubmissionPlan) -> list[TaskRecord]:
    try:
        return [TaskRecord.from_dict(read_json(task_path(cfg.shared_root, task_id))) for task_id in plan.task_ids]
    except (FileNotFoundError, KeyError, TypeError, ValueError) as exc:
        raise SubmissionFinalizationError(
            "committed submission has missing Task truth; run qexp admin repair.",
            operation_id=plan.operation_id,
            idempotency_key=plan.idempotency_key,
        ) from exc


def _recover_committed_submission_projection(
    cfg: Any,
    plan: SubmissionPlan,
    tasks: list[TaskRecord],
) -> None:
    """Recover an interrupted projection mutation owned by this Submission."""
    projection = read_projection_state(cfg)
    if projection["state"] != "degraded" or projection["failure_reason"] != f"submission commit {plan.operation_id}":
        return
    for task in tasks:
        synchronize_task_edges(cfg, task, task)
    complete_mutation(cfg)


@contextmanager
def _submission_cleanup_task_locks(cfg: Any, task_id: str) -> Iterator[None]:
    """Lock one rollback Task and its dependency identities in global order."""
    try:
        current = TaskRecord.from_dict(read_json(task_path(cfg.shared_root, task_id)))
    except FileNotFoundError:
        groups: list[str] = []
        task_ids = [task_id]
    else:
        groups, task_ids = resolve_affected_dependency_locks(cfg, [current])
    with sorted_group_locks(cfg.shared_root, groups):
        with task_locks(cfg.shared_root, task_ids):
            yield


class _CleanupProjectionBusy(RuntimeError):
    """Another submission owns unfinished reverse-edge publication."""


def _begin_submission_projection_cleanup(cfg: Any, operation_id: str) -> bool:
    """Fence rollback projection writes without concealing prior degradation."""
    state = read_projection_state(cfg)
    reason = f"submission cleanup {operation_id}"
    if state["state"] != "active":
        owner = state.get("failure_reason") or ""
        if state["state"] == "degraded" and owner.startswith(("submission commit ", "submission cleanup ")):
            if owner in {reason, f"submission commit {operation_id}"}:
                return True
            raise _CleanupProjectionBusy(owner)
        return False
    begin_mutation(cfg, reason=reason)
    return True


def _cleanup_aborted_submission(
    cfg: Any,
    operation_id: str,
    plan: SubmissionPlan,
    resolved: list[dict[str, Any]],
    *,
    resume_projection_mutation: bool = False,
) -> None:
    """Remove provisional Group and Task truth after a durable abort."""
    projection_started = resume_projection_mutation or _begin_submission_projection_cleanup(cfg, operation_id)
    group_name = plan.target_group
    if group_name:
        with group_lock(cfg.shared_root, group_name):
            group_file = group_path(cfg.shared_root, group_name)
            if group_file.exists():
                group = read_json(group_file)
                normalize_group_record(group)
                has_pending_commit = (group["group"].get("pending_submission_commit") or {}).get(
                    "operation_id"
                ) == operation_id
                creation_owner = group["group"].get("creation_operation_id")
                if has_pending_commit and plan.create_group and creation_owner == operation_id:
                    group_file.unlink()
                else:
                    previous_workers = {
                        machine: dict(worker) for machine, worker in group["group"]["worker_set"].items()
                    }
                    removed_worker = _remove_operation_added_workers(group, operation_id, plan)
                    if has_pending_commit or removed_worker:
                        group["group"]["pending_submission_commit"] = None
                        group["meta"]["revision"] += 1
                        group["meta"]["updated_at"] = utc_now()
                        _persist_group_after_submission_rollback(
                            cfg,
                            group_file,
                            group,
                            previous_workers,
                            workers_changed=removed_worker,
                        )
    for index in reversed(plan.staging_order):
        item = resolved[index]
        task_id = item["task_id"]
        path = task_path(cfg.shared_root, task_id)
        with _submission_cleanup_task_locks(cfg, task_id):
            try:
                current = TaskRecord.from_dict(read_json(path))
            except FileNotFoundError:
                remove_deadline_index(cfg, task_id)
                continue
            if current.submission_operation_id == operation_id:
                from .project_format import is_ranked_queue_project

                ranked_cleanup = is_ranked_queue_project(cfg)
                if ranked_cleanup:
                    from .ready_v3 import apply_task_ready_v3_update

                    apply_task_ready_v3_update(cfg, previous_task=current, current_task=None)
                else:
                    remove_deadline_index(cfg, task_id)
                    try:
                        delete_ready_marker(cfg, task_id, current.ready_generation)
                    except (OSError, KeyError, TypeError, ValueError):
                        pass
                    assert_ready_writer_compatible(cfg)
                if projection_started:
                    synchronize_task_edges(cfg, current, None)
                delete_task(
                    cfg,
                    current.task_id,
                    permanent=False,
                    submission_operation_id=current.submission_operation_id,
                )
    from .project_format import is_ranked_queue_project

    if is_ranked_queue_project(cfg):
        from .ready_v3 import delete_dirty_marker

        delete_dirty_marker(cfg, f"sub_{operation_id}")
    if projection_started:
        complete_mutation(cfg)


def _is_admission_baseline(submission: dict, operation_id: str) -> bool:
    return (
        submission.get("kind") == "offline_admission_baseline"
        and submission["operation_id"] == operation_id
        and submission["state"] == "committed"
        and "idempotency_key" not in submission
    )


def advance_submission_cleanup_step(cfg: Any, operation_id: str) -> dict[str, Any]:
    """Advance one persisted abort-cleanup stage or one owned Task child."""
    validate_identifier(operation_id, "operation_id")
    operation_file = submission_path(cfg.shared_root, operation_id)
    operation = read_json(operation_file)
    submission = operation.get("submission")
    if not isinstance(submission, dict) or submission.get("operation_id") != operation_id:
        raise RuntimeError("Submission cleanup operation identity is malformed.")
    if _is_admission_baseline(submission, operation_id):
        return {"state": "completed", "operation_id": operation_id}
    key = submission.get("idempotency_key")
    if not isinstance(key, str) or not key:
        raise RuntimeError("Submission cleanup operation has no idempotency key.")
    mapping_digest = semantic_digest({"project": str(cfg.shared_root), "key": key})

    with _submission_protocol_lock(cfg, mapping_digest, dependency_fence=True):
        operation = read_json(operation_file)
        submission = operation.get("submission")
        if not isinstance(submission, dict) or submission.get("operation_id") != operation_id:
            raise RuntimeError("Submission cleanup operation changed identity.")
        if submission.get("state") == "committed":
            _finalize_committed_submission(cfg, submission)
            return {"state": "completed", "operation_id": operation_id}
        if submission.get("state") == "blocked":
            return {
                "state": "intervention",
                "operation_id": operation_id,
                "reason": "submission_authority_blocked",
            }

        progress = submission.get("maintenance_cleanup")
        if progress is None:
            if submission.get("state") not in {"preparing", "committing", "aborted"}:
                return {
                    "state": "intervention",
                    "operation_id": operation_id,
                    "reason": "submission_state_ambiguous",
                }
            submission["state"] = "aborted"
            submission.setdefault("failure_reason", "incomplete Submission truth requires cleanup")
            submission["maintenance_cleanup"] = {
                "state": "pending",
                "stage": "group",
                "task_offset": 0,
                "task_order": "dependents_first",
                "worker_offset": 0,
            }
            publish_submission(cfg, operation)
            return {"state": "in_progress", "operation_id": operation_id, "stage": "group"}

        if (
            not isinstance(progress, dict)
            or progress.get("state") not in {"pending", "completed"}
            or progress.get("stage") not in {"group", "group_workers", "group_finalize", "tasks", "complete"}
            or type(progress.get("task_offset")) is not int
            or progress["task_offset"] < 0
            or type(progress.get("worker_offset")) is not int
            or progress["worker_offset"] < 0
        ):
            return {
                "state": "intervention",
                "operation_id": operation_id,
                "reason": "submission_cleanup_cursor_invalid",
            }
        if progress.get("state") == "completed" or progress.get("stage") == "complete":
            return {"state": "completed", "operation_id": operation_id}

        stage = progress["stage"]
        if stage in {"group", "group_workers", "group_finalize"}:
            plan = decode_submission_plan(operation)
            group_name = plan.target_group
            if not group_name:
                progress["stage"] = "tasks"
                publish_submission(cfg, operation)
                return {"state": "in_progress", "operation_id": operation_id, "stage": "tasks"}
            with group_lock(cfg.shared_root, group_name):
                group_file = group_path(cfg.shared_root, group_name)
                if group_file.exists():
                    group = read_json(group_file)
                    normalize_group_record(group)
                    group_control = group["group"]
                    pending = group_control.get("pending_submission_commit") or {}
                    owns_pending = pending.get("operation_id") == operation_id
                    owns_creation = group_control.get("creation_operation_id") == operation_id
                    if stage == "group":
                        if owns_creation and (not pending or owns_pending):
                            group_file.unlink()
                            progress["stage"] = "tasks"
                        elif plan.worker_set_additions:
                            progress["stage"] = "group_workers"
                        else:
                            progress["stage"] = "group_finalize"
                    elif stage == "group_workers":
                        workers = tuple(dict.fromkeys(plan.worker_set_additions))
                        index = progress["worker_offset"]
                        if index >= len(workers):
                            progress["stage"] = "group_finalize"
                        else:
                            machine = workers[index]
                            worker = group_control.get("worker_set", {}).get(machine)
                            if worker and worker.get("added_by_operation") == operation_id:
                                previous_workers = {
                                    worker_name: dict(worker_record)
                                    for worker_name, worker_record in group_control["worker_set"].items()
                                }
                                del group_control["worker_set"][machine]
                                group_control["worker_set_epoch"] += 1
                                group["meta"]["revision"] += 1
                                group["meta"]["updated_at"] = utc_now()
                                _persist_group_after_submission_rollback(
                                    cfg,
                                    group_file,
                                    group,
                                    previous_workers,
                                    workers_changed=True,
                                )
                            progress["worker_offset"] = index + 1
                            if progress["worker_offset"] >= len(workers):
                                progress["stage"] = "group_finalize"
                    else:
                        if owns_pending:
                            group_control["pending_submission_commit"] = None
                            group["meta"]["revision"] += 1
                            group["meta"]["updated_at"] = utc_now()
                            _write_group_record(cfg, group_file, group)
                        progress["stage"] = "tasks"
                else:
                    progress["stage"] = "tasks"
            publish_submission(cfg, operation)
            return {"state": "in_progress", "operation_id": operation_id, "stage": progress["stage"]}

        if "task_order" not in progress:
            # An interrupted input-order cursor cannot index the dependency-ordered plan.
            progress.update(task_offset=0, task_order="dependents_first")
        if progress["task_order"] != "dependents_first":
            raise RuntimeError("Unknown submission cleanup task order.")
        index = progress["task_offset"]
        if "task_ids" not in progress:
            plan = decode_submission_plan(operation)
            progress["task_ids"] = [plan.task_ids[i] for i in reversed(plan.staging_order)]
            progress["task_ids_digest"] = semantic_digest(
                {"context": plan.resolved_context_digest, "task_ids": progress["task_ids"]}
            )
            publish_submission(cfg, operation)
        task_ids = progress["task_ids"]
        if not isinstance(task_ids, list) or progress.get("task_ids_digest") != semantic_digest(
            {"context": submission["resolved_context_digest"], "task_ids": task_ids}
        ):
            raise RuntimeError("Invalid persisted submission cleanup Task order.")
        if index > len(task_ids):
            raise RuntimeError("Invalid submission cleanup Task offset.")
        if index == len(task_ids):
            projection = read_projection_state(cfg)
            if projection["state"] == "degraded" and projection["failure_reason"] in {
                f"submission commit {operation_id}",
                f"submission cleanup {operation_id}",
            }:
                complete_mutation(cfg)
            del progress["task_ids"], progress["task_ids_digest"]
            progress.update({"state": "completed", "stage": "complete"})
            publish_submission(cfg, operation)
            return {"state": "completed", "operation_id": operation_id}

        task_id = validate_identifier(task_ids[index], "submission cleanup task_id")
        path = task_path(cfg.shared_root, task_id)
        with _submission_cleanup_task_locks(cfg, task_id):
            try:
                current = TaskRecord.from_dict(read_json(path))
            except FileNotFoundError:
                current = None
            if current is not None:
                if current.submission_operation_id != operation_id:
                    return {
                        "state": "intervention",
                        "operation_id": operation_id,
                        "task_id": task_id,
                        "reason": "submission_cleanup_task_owner_mismatch",
                    }
                try:
                    projection_started = _begin_submission_projection_cleanup(cfg, operation_id)
                except _CleanupProjectionBusy:
                    return {"state": "waiting", "operation_id": operation_id, "stage": "dependency_projection"}
                from .project_format import is_ranked_queue_project

                if is_ranked_queue_project(cfg):
                    from .ready_v3 import apply_task_ready_v3_update

                    apply_task_ready_v3_update(cfg, previous_task=current, current_task=None)
                else:
                    remove_deadline_index(cfg, task_id)
                    try:
                        delete_ready_marker(cfg, task_id, current.ready_generation)
                    except (OSError, KeyError, TypeError, ValueError):
                        pass
                    assert_ready_writer_compatible(cfg)
                if projection_started:
                    synchronize_task_edges(cfg, current, None)
                delete_task(
                    cfg,
                    current.task_id,
                    permanent=False,
                    submission_operation_id=current.submission_operation_id,
                )
        progress["task_offset"] = index + 1
        if index + 1 >= len(task_ids):
            from .project_format import is_ranked_queue_project

            if is_ranked_queue_project(cfg):
                from .ready_v3 import delete_dirty_marker

                delete_dirty_marker(cfg, f"sub_{operation_id}")
        publish_submission(cfg, operation)
        return {
            "state": "in_progress",
            "operation_id": operation_id,
            "task_id": task_id,
            "stage": "tasks",
        }


def _execute_submission_locked(
    cfg: Any,
    operation: dict[str, Any],
    plan: SubmissionPlan,
    *,
    on_prepared: Callable[[str, str], None] | None = None,
) -> RuntimeSubmissionResult:
    """Execute a prepared operation while the schema and idempotency fences are held."""
    _validate_operation_plan(operation, plan)
    submission = operation["submission"]
    state = submission["state"]
    is_resuming_commit = state == "committing"
    if state == "committed":
        tasks = _load_plan_tasks(cfg, plan)
        _recover_committed_submission_projection(cfg, plan, tasks)
        _finalize_committed_submission(cfg, submission)
        return _submission_result(tasks, submission, is_replay=True)
    if state == "aborted":
        raise SubmissionRejected(f"submission operation was aborted: {submission['failure_reason']}")
    if state == "blocked":
        raise SubmissionPending(
            f"submission operation is blocked: {submission['failure_reason']}",
            operation_id=plan.operation_id,
            idempotency_key=submission.get("idempotency_key"),
        )

    resolved = _plan_specs(plan)
    operation_id = plan.operation_id
    group_name = plan.target_group
    if group_name:
        require_activity_writer(cfg.shared_root)
    is_canonical = True
    prepared_candidates = [
        _new_task_from_resolved(
            item,
            group_name=group_name,
            operation_id=operation_id,
            is_canonical=is_canonical,
            default_grouped_placement=plan.default_grouped_placement,
        )
        for item in resolved
    ]
    try:
        _validate_prepared_dependencies(cfg, group_name, prepared_candidates)
    except Exception as exc:
        submission["state"] = "aborted"
        submission["failure_reason"] = str(exc)
        publish_submission(cfg, operation)
        raise

    # The operation, mapping, and whole-input preflight are durable/complete.
    # Disclose recovery identifiers before publishing any provisional Group,
    # Worker, ready-index, or Task truth.
    if on_prepared:
        try:
            on_prepared(plan.operation_id, submission["idempotency_key"])
        except Exception as exc:
            submission["state"] = "aborted"
            submission["failure_reason"] = str(exc)
            publish_submission(cfg, operation)
            raise

    if group_name:
        with group_lock(cfg.shared_root, group_name):
            from .group_discovery.discovery import publish_group_locator_for_transition

            # publish before the first Group pending or
            # staged membership write; the submission operation owns recovery.
            publish_group_locator_for_transition(cfg, group_name, "membership", "submission_commit")
            group_file = group_path(cfg.shared_root, group_name)
            group_was_missing = not group_file.exists()
            if group_was_missing:
                if not plan.create_group:
                    raise SubmissionPending(
                        f"Group {group_name!r} disappeared during submission.",
                        operation_id=operation_id,
                        idempotency_key=submission.get("idempotency_key"),
                    )
                group = new_group(
                    group_name,
                    plan.original_submitting_machine,
                    creation_operation_id=operation_id,
                )
            else:
                group = read_json(group_file)
                normalize_group_record(group)
            precondition = plan.group_precondition
            pending = group["group"].get("pending_submission_commit") or {}
            has_own_pending_commit = pending.get("operation_id") == operation_id
            has_own_creation = group["group"].get("creation_operation_id") == operation_id
            if pending and not has_own_pending_commit:
                raise SubmissionPending(
                    f"Group {group_name!r} has pending submission commit {pending['operation_id']!r}.",
                    operation_id=operation_id,
                    idempotency_key=submission.get("idempotency_key"),
                )
            if precondition.get("exists") and not has_own_pending_commit:
                _validate_group_precondition(group, precondition, group_name)
            elif (
                not precondition.get("exists")
                and not group_was_missing
                and not has_own_pending_commit
                and not has_own_creation
            ):
                operation["submission"]["state"] = "aborted"
                operation["submission"]["failure_reason"] = f"Group {group_name!r} changed during submission."
                publish_submission(cfg, operation)
                raise SubmissionRejected(f"Group {group_name!r} changed during submission.")
            additions = _thaw(plan.worker_set_additions)
            planned_workers = _planned_worker_set(group, additions)
            from .project_format import is_ranked_queue_project
            from .rank_authority import allocate_back, allocate_front

            ranked_project_group = is_ranked_queue_project(cfg)
            _validate_placement_against_workers(
                resolved,
                group_name=group_name,
                planned_workers=planned_workers,
                is_ranked=ranked_project_group,
                default_grouped_placement=plan.default_grouped_placement,
            )
            if operation["submission"]["commit_plan"]["group_membership_sequences"] is None:
                start = group["group"]["next_membership_sequence"]
                sequences = list(range(start, start + len(resolved)))
                operation["submission"]["commit_plan"]["group_membership_sequences"] = sequences
                if ranked_project_group and operation["submission"]["commit_plan"].get("allocated_ranks") is None:
                    pos = operation["submission"].get("position_intent")
                    operation["submission"]["commit_plan"]["allocated_ranks"] = (
                        allocate_front(cfg, len(resolved)) if pos == "front" else allocate_back(cfg, len(resolved))
                    )
                operation["submission"]["state"] = "committing"
                publish_submission(cfg, operation)
            else:
                sequences = operation["submission"]["commit_plan"]["group_membership_sequences"]
                if ranked_project_group and operation["submission"]["commit_plan"].get("allocated_ranks") is None:
                    pos = operation["submission"].get("position_intent")
                    operation["submission"]["commit_plan"]["allocated_ranks"] = (
                        allocate_front(cfg, len(resolved)) if pos == "front" else allocate_back(cfg, len(resolved))
                    )
                    publish_submission(cfg, operation)
            group["group"]["pending_submission_commit"] = {
                "operation_id": operation_id,
                "membership_sequences": sequences,
                "worker_set_additions": additions,
            }
            workers = group["group"]["worker_set"]
            previous_workers = {worker_name: dict(worker) for worker_name, worker in workers.items()}
            projection_routes = primary_projection_routes_for_group(cfg, group_name)
            added_workers: list[dict[str, Any]] = []
            added_worker_machines: list[str] = []
            for machine in dict.fromkeys(additions):
                declaration = additions[machine]
                if machine not in workers:
                    worker = new_worker_member(
                        scheduling_role=declaration["scheduling_role"],
                        gpu_limit_gpus=declaration["gpu_limit_gpus"],
                        added_by_operation=operation_id,
                    )
                    workers[machine] = worker
                    added_workers.append(worker)
                    added_worker_machines.append(machine)
            if added_workers:
                group["group"]["worker_set_epoch"] += 1
                for worker in added_workers:
                    worker["state_epoch"] = group["group"]["worker_set_epoch"]
            group["meta"]["revision"] += 1
            group["meta"]["updated_at"] = utc_now()
            if added_worker_machines and not ranked_project_group:
                routes = projection_routes + [
                    (scope, machine) for machine in added_worker_machines for scope in ("shared", "home")
                ]
                with primary_route_update_transaction(cfg, routes):
                    with provisional_group_reader():
                        _write_group_record(cfg, group_file, group)
                        sync_primary_ready_group(cfg, group_name, previous_workers=previous_workers)
            else:
                _write_group_record(cfg, group_file, group)
    else:
        sequences = [None] * len(resolved)

    staged: dict[str, TaskRecord] = {}
    commit_durable = False
    commit_uncertain = False
    projection_started = False
    projection_mutation_reason = f"submission commit {operation_id}"

    def stage_and_commit() -> None:
        """Validate and publish one submission while its Group cannot change."""
        nonlocal commit_durable, commit_uncertain, projection_started
        from .project_format import is_ranked_queue_project
        from .rank_authority import allocate_back, allocate_front
        from .ready_v3 import (
            BucketEntry,
            BucketMutation,
            apply_batch_ready_v3_mutations,
            bucket_address_for_task,
            delete_dirty_marker,
            task_is_ready_v3_indexable,
            validate_and_stage_dirty_mutation,
        )

        ranked_project = is_ranked_queue_project(cfg)
        allocated_ranks: list[int] | None = None
        if ranked_project:
            allocated_ranks = submission["commit_plan"].get("allocated_ranks")
            if allocated_ranks is None:
                pos = submission.get("position_intent")
                allocated_ranks = (
                    allocate_front(cfg, len(resolved)) if pos == "front" else allocate_back(cfg, len(resolved))
                )
                submission["commit_plan"]["allocated_ranks"] = allocated_ranks
        candidates = [
            _new_task_from_resolved(
                item,
                group_name=group_name,
                operation_id=operation_id,
                is_canonical=is_canonical,
                ranked_queue=ranked_project,
                queue_rank=allocated_ranks[idx] if allocated_ranks is not None else None,
                default_grouped_placement=plan.default_grouped_placement,
            )
            for idx, item in enumerate(resolved)
        ]
        validate_group_dependencies(cfg, group_name, candidates)
        sub_dirty_op_id: str | None = None
        if ranked_project:
            indexable_cands = [cand for cand in candidates if task_is_ready_v3_indexable(cand)]
            if submission["state"] != "committing":
                submission["state"] = "committing"
                publish_submission(cfg, operation)
            sub_dirty_op_id = validate_and_stage_dirty_mutation(
                cfg,
                task_ids=[cand.task_id for cand in candidates],
                old_bucket_keys=[],
                new_buckets=[bucket_address_for_task(cand) for cand in indexable_cands],
                expected_ready_gen={cand.task_id: 1 for cand in candidates},
                op_id=f"sub_{operation_id}",
                submission_op_id=operation_id,
            )
        elif submission["state"] != "committing":
            submission["state"] = "committing"
            publish_submission(cfg, operation)
        projection = read_projection_state(cfg)
        is_own_interrupted_mutation = (
            projection["state"] == "degraded"
            and projection["failure_reason"] == projection_mutation_reason
            and is_resuming_commit
        )
        begin_mutation(
            cfg,
            allow_degraded=is_own_interrupted_mutation,
            reason=projection_mutation_reason,
        )
        projection_started = True
        new_tasks: list[TaskRecord] = []
        resumed_tasks: list[TaskRecord] = []
        for index in plan.staging_order:
            item = resolved[index]
            sequence = sequences[index]
            path = task_path(cfg.shared_root, item["task_id"])
            _reject_cleanup_tombstones(cfg, [item])
            if path.exists():
                current = TaskRecord.from_dict(read_json(path))
                if ranked_project:
                    if (
                        current.submission_operation_id != operation_id
                        or current.group_name != group_name
                        or current.name != item["name"]
                        or current.depends_on_task_ids != sorted(item["depends_on_task_ids"])
                    ):
                        raise SubmissionRejected(f"Task {item['task_id']!r} already exists with different truth.")
                    if projection_started:
                        synchronize_task_edges(cfg, current, current)
                    resumed_tasks.append(current)
                    staged[current.task_id] = current
                    continue
                if not _task_matches_resolved(current, item, operation_id, group_name):
                    raise SubmissionRejected(f"Task {item['task_id']!r} already exists with different truth.")
                current_ref = (
                    ready_routes.reference_for_generation(cfg, current.task_id, current.ready_generation)
                    if current.ready_generation > 0
                    else None
                )
                if (
                    current.ready_generation == 0
                    or current_ref is None
                    or not ready_routes.is_reference_indexed(cfg, current_ref)
                ):
                    old_generation, _ = prepare_ready_transition(cfg, current, "submission_resume")
                    current.meta["revision"] += 1
                    current.meta["updated_at"] = utc_now()
                    save_task(cfg, current)
                    retire_previous_ready_generation(cfg, old_generation, current)
                commit_ready_publication(cfg, current)
                if projection_started:
                    synchronize_task_edges(cfg, current, current)
                sync_deadline_index(cfg, current)
                resumed_tasks.append(current)
                staged[current.task_id] = current
                continue
            task = _new_task_from_resolved(
                item,
                group_name=group_name,
                operation_id=operation_id,
                is_canonical=is_canonical,
                ranked_queue=ranked_project,
                queue_rank=allocated_ranks[index] if allocated_ranks is not None else None,
                default_grouped_placement=plan.default_grouped_placement,
            )
            task.group_membership_sequence = sequence
            if ranked_project:
                task.ready_generation = 1
            new_tasks.append(task)
            staged[task.task_id] = task
        if ranked_project:
            for task in new_tasks:
                save_task(cfg, task)
                if projection_started:
                    synchronize_task_edges(cfg, None, task)
        elif new_tasks:
            if save_task is _default_save_task:
                batch_stage_new_tasks(cfg, new_tasks, source_transition="submission_stage")
                publish_new_tasks_batch(cfg, [*resumed_tasks, *new_tasks])
                for task in new_tasks:
                    if projection_started:
                        synchronize_task_edges(cfg, None, task)
                    sync_deadline_index(cfg, task)
            else:
                for task in new_tasks:
                    discard_ready_generation(cfg, task.task_id, 1)
                    old_generation, _ = prepare_ready_transition(
                        cfg,
                        task,
                        "submission_stage",
                        target_revision=task.meta["revision"],
                    )
                    save_task(cfg, task)
                    if projection_started:
                        synchronize_task_edges(cfg, None, task)
                    commit_ready_publication(cfg, task)
                    retire_previous_ready_generation(cfg, old_generation, task)
                    sync_deadline_index(cfg, task)
                if resumed_tasks:
                    publish_new_tasks_batch(cfg, resumed_tasks)
        elif resumed_tasks:
            # Ensure Tasks persisted before a crash prior to publish_new_tasks_batch are indexed.
            publish_new_tasks_batch(cfg, resumed_tasks)
        operation["submission"]["state"] = "committed"
        operation["submission"]["committed_at"] = utc_now()
        if group_name:
            prepare_submission_activity(cfg, group_name, operation["submission"])
        commit_uncertain = True
        try:
            publish_submission(cfg, operation)
        except Exception as publish_exc:
            try:
                persisted = read_json(submission_path(cfg.shared_root, operation_id))
                persisted_sub = persisted.get("submission") if isinstance(persisted, Mapping) else None
                if not isinstance(persisted_sub, Mapping):
                    raise ValueError("submission envelope is missing or not a JSON object")
                persisted_plan = decode_submission_plan(persisted)
                if persisted_plan != plan:
                    raise ValueError("persisted submission plan identity does not match")
                persisted_state = persisted_sub.get("state")
            except Exception as read_exc:
                raise SubmissionUnknown(
                    f"Submission {operation_id!r} commit outcome is unknown after publish failure ({publish_exc}) "
                    f"and verification reread failure ({read_exc}).",
                    operation_id=operation_id,
                    idempotency_key=plan.key,
                ) from publish_exc
            if persisted_state == "committed":
                commit_uncertain = False
            elif persisted_state in {"preparing", "committing"}:
                commit_uncertain = False
                raise
            else:
                raise SubmissionUnknown(
                    f"Submission {operation_id!r} commit outcome is ambiguous in state {persisted_state!r} "
                    f"after publish failure ({publish_exc}).",
                    operation_id=operation_id,
                    idempotency_key=plan.key,
                ) from publish_exc
        else:
            commit_uncertain = False
        # Durable commit boundary (P0-5 / pitch §4.2): once state='committed' is
        # durably published (or positively verified), subsequent sidecar or projection
        # errors MUST NEVER abort or delete committed Tasks.
        commit_durable = True
        if ranked_project:
            all_committed = [*resumed_tasks, *new_tasks]
            mutations: list[BucketMutation] = []
            for task in all_committed:
                if task_is_ready_v3_indexable(task) and task.queue_rank is not None:
                    addr = bucket_address_for_task(task)
                    mutations.append(
                        BucketMutation(
                            task_id=task.task_id,
                            old_bucket_key=None,
                            new_bucket=addr,
                            new_entry=BucketEntry(
                                queue_rank=int(task.queue_rank),
                                task_id=task.task_id,
                                ready_gen=task.ready_generation,
                            ),
                        )
                    )
            if mutations:
                apply_batch_ready_v3_mutations(cfg, mutations, op_id=sub_dirty_op_id, delete_marker=True)
            elif sub_dirty_op_id is not None:
                delete_dirty_marker(cfg, sub_dirty_op_id)
        if projection_started:
            complete_mutation(cfg)
        if group_name:
            # Readers can see committed membership as soon as this lock drops.
            # Complete the prepared activity before entering optional finalization.
            finalize_submission_activity(cfg, group_name, operation["submission"])

    try:
        # Validation and publication must be one Group-linearized operation. Otherwise a
        # prerequisite can begin cleanup between the final check and Task creation.
        lock_candidates = [
            _new_task_from_resolved(
                item,
                group_name=group_name,
                operation_id=operation_id,
                is_canonical=is_canonical,
                default_grouped_placement=plan.default_grouped_placement,
            )
            for item in resolved
        ]
        affected_groups, affected_tasks = resolve_affected_dependency_locks(cfg, lock_candidates)
        with sorted_group_locks(cfg.shared_root, affected_groups):
            with task_locks(cfg.shared_root, affected_tasks):
                with provisional_group_reader():
                    stage_and_commit()
        _finalize_committed_submission(cfg, operation["submission"])
        return _submission_result([staged[task_id] for task_id in plan.task_ids], operation["submission"])
    except ReadyMemberPublicationError as exc:
        if commit_durable or commit_uncertain or operation["submission"].get("state") == "blocked":
            raise
        diagnostic_error = exc
        input_index = next(
            (index for index, item in enumerate(resolved) if item.get("task_id") == exc.diagnostic.task_id),
            None,
        )
        if input_index is not None:
            try:
                diagnostic_error = exc.with_input_index(input_index)
            except (TypeError, ValueError):
                diagnostic_error = exc
        submission["state"] = "aborted"
        submission["failure_reason"] = str(exc)
        if submission.get("failure_diagnostic") is None:
            submission["failure_diagnostic"] = diagnostic_error.diagnostic.to_dict()
        try:
            publish_submission(cfg, operation)
        except Exception:
            diagnostic_error.add_secondary("submission_abort_persistence_failed")
            cause = exc.__cause__ or exc
            raise diagnostic_error from cause
        try:
            _cleanup_aborted_submission(
                cfg,
                operation_id,
                plan,
                resolved,
                resume_projection_mutation=projection_started,
            )
        except Exception:
            diagnostic_error.add_secondary("submission_cleanup_failed")
        cause = exc.__cause__ or exc
        raise diagnostic_error from cause
    except Exception as exc:
        if commit_durable or commit_uncertain or operation["submission"].get("state") == "blocked":
            raise
        operation["submission"]["state"] = "aborted"
        operation["submission"]["failure_reason"] = str(exc)
        publish_submission(cfg, operation)
        _cleanup_aborted_submission(
            cfg,
            operation_id,
            plan,
            resolved,
            resume_projection_mutation=projection_started,
        )
        raise


def _validate_prepared_dependencies(
    cfg: Any,
    group_name: str | None,
    candidates: list[TaskRecord],
) -> None:
    if group_name:
        with group_lock(cfg.shared_root, group_name):
            validate_group_dependencies(cfg, group_name, candidates)
    else:
        validate_group_dependencies(cfg, None, candidates)


def _invoke_prepared_callback(
    cfg: Any,
    operation: dict[str, Any],
    plan: SubmissionPlan,
    callback: Callable[[str, str], None],
) -> None:
    """Validate and invoke the recovery-ID callback before the dependency fence."""
    submission = operation["submission"]
    if submission["state"] in {"committed", "aborted", "blocked"}:
        return
    candidates = [
        _new_task_from_resolved(
            item,
            group_name=plan.target_group,
            operation_id=plan.operation_id,
            is_canonical=True,
            default_grouped_placement=plan.default_grouped_placement,
        )
        for item in _plan_specs(plan)
    ]
    try:
        _validate_prepared_dependencies(cfg, plan.target_group, candidates)
        callback(plan.operation_id, submission["idempotency_key"])
    except Exception as exc:
        submission["state"] = "aborted"
        submission["failure_reason"] = str(exc)
        publish_submission(cfg, operation)
        raise


def _staged_tasks_are_exact(cfg: Any, plan: SubmissionPlan) -> bool:
    """Return whether every Task in a stored plan is exact operation-owned truth."""
    try:
        for item in _plan_specs(plan):
            current = TaskRecord.from_dict(read_json(task_path(cfg.shared_root, item["task_id"])))
            if not _task_matches_resolved(current, item, plan.operation_id, plan.target_group):
                return False
    except (FileNotFoundError, OSError, KeyError, TypeError, ValueError):
        return False
    return True


def _abort_submission_owned(cfg: Any, operation: dict[str, Any], plan: SubmissionPlan, reason: str) -> None:
    """Abort and remove only staged truth owned by one Submission operation."""
    submission = operation["submission"]
    submission["state"] = "aborted"
    submission["failure_reason"] = reason
    publish_submission(cfg, operation)
    group_name = plan.target_group
    if group_name:
        with group_lock(cfg.shared_root, group_name):
            group_file = group_path(cfg.shared_root, group_name)
            if group_file.exists():
                group = read_json(group_file)
                normalize_group_record(group)
                pending = group["group"].get("pending_submission_commit") or {}
                own_pending = pending.get("operation_id") == plan.operation_id
                own_creation = group["group"].get("creation_operation_id") == plan.operation_id
                if own_creation and (not pending or own_pending):
                    group_file.unlink()
                else:
                    previous_workers = {
                        machine: dict(worker) for machine, worker in group["group"]["worker_set"].items()
                    }
                    removed = _remove_operation_added_workers(group, plan.operation_id, plan)
                    if own_pending or removed:
                        group["group"]["pending_submission_commit"] = None
                        group["meta"]["revision"] += 1
                        group["meta"]["updated_at"] = utc_now()
                        _persist_group_after_submission_rollback(
                            cfg,
                            group_file,
                            group,
                            previous_workers,
                            workers_changed=removed,
                        )
    items = _plan_specs(plan)
    projection_started = _begin_submission_projection_cleanup(cfg, plan.operation_id)
    for index in reversed(plan.staging_order):
        item = items[index]
        path = task_path(cfg.shared_root, item["task_id"])
        with _submission_cleanup_task_locks(cfg, item["task_id"]):
            try:
                current = TaskRecord.from_dict(read_json(path))
            except FileNotFoundError:
                continue
            if current.submission_operation_id != plan.operation_id:
                continue
            remove_deadline_index(cfg, item["task_id"])
            try:
                delete_ready_marker(cfg, item["task_id"], current.ready_generation)
            except (OSError, KeyError, TypeError, ValueError):
                pass
            if projection_started:
                synchronize_task_edges(cfg, current, None)
            delete_task(
                cfg,
                current.task_id,
                permanent=False,
                submission_operation_id=current.submission_operation_id,
            )
    if projection_started:
        complete_mutation(cfg)


def reconcile_submission(
    cfg: Any,
    operation_id: str,
    *,
    abort_incomplete: bool = False,
) -> str:
    """Reconcile one Submission operation and its operation-owned Group truth.

    Same-key retry leaves an incomplete operation resumable.  Group control and
    doctor pass ``abort_incomplete=True`` so an occupying provisional Group is
    safely removed instead of being treated as absent.
    """
    validate_identifier(operation_id, "operation_id")
    operation_file = submission_path(cfg.shared_root, operation_id)
    if not operation_file.exists():
        raise RuntimeError(f"Submission operation {operation_id!r} is unavailable.")
    initial = read_json(operation_file)
    initial_submission = initial.get("submission") if isinstance(initial, dict) else None
    if not isinstance(initial_submission, dict):
        raise RuntimeError(f"Submission operation {operation_id!r} is malformed.")
    if _is_admission_baseline(initial_submission, operation_id):
        return "committed"
    key = initial_submission.get("idempotency_key")
    if not isinstance(key, str) or not key:
        raise RuntimeError(f"Submission operation {operation_id!r} has no idempotency key.")
    mapping_digest = semantic_digest({"project": str(cfg.shared_root), "key": key})
    with _submission_protocol_lock(cfg, mapping_digest, dependency_fence=True):
        operation = read_json(operation_file)
        submission = operation["submission"]
        plan = decode_submission_plan(operation)
        if submission["state"] == "committed":
            _finalize_committed_submission(cfg, submission)
            return "committed"
        if submission["state"] == "aborted":
            if abort_incomplete:
                _abort_submission_owned(cfg, operation, plan, submission.get("failure_reason") or "aborted")
            return "aborted"
        if submission["state"] == "blocked":
            return submission["state"]
        group_name = plan.target_group
        if group_name:
            with group_lock(cfg.shared_root, group_name):
                group_file = group_path(cfg.shared_root, group_name)
                if group_file.exists():
                    group = read_json(group_file)
                    normalize_group_record(group)
                    owner = group["group"].get("creation_operation_id")
                    pending = group["group"].get("pending_submission_commit") or {}
                    if owner is not None and owner != operation_id and not plan.group_precondition.get("exists"):
                        submission["state"] = "blocked"
                        submission["failure_reason"] = (
                            f"Group {group_name!r} is occupied by Submission operation {owner!r}."
                        )
                        publish_submission(cfg, operation)
                        return "blocked"
                    if pending and pending.get("operation_id") not in {None, operation_id}:
                        submission["state"] = "blocked"
                        submission["failure_reason"] = (
                            f"Group {group_name!r} has pending Submission operation {pending.get('operation_id')!r}."
                        )
                        publish_submission(cfg, operation)
                        return "blocked"
        if abort_incomplete and not _staged_tasks_are_exact(cfg, plan):
            _abort_submission_owned(cfg, operation, plan, "incomplete staged truth was safely aborted")
            return "aborted"
        _execute_submission_locked(cfg, operation, plan)
        return "committed"


def submit_specs(
    cfg: Any,
    specs: list[dict[str, Any]],
    *,
    group_name: str | None = None,
    idempotency_key: str | None = None,
    kind: str = "single",
    worker_set: list[str] | dict[str, Any] | None = None,
    position_intent: str | None = None,
    default_grouped_placement: str | None = None,
    on_prepared: Callable[[str, str], None] | None = None,
) -> RuntimeSubmissionResult:
    from .project_contract import load_machine_record, load_machine_registration
    from .project_format import is_ranked_queue_project, validate_project_format

    validate_project_format(cfg)
    load_machine_record(cfg)
    load_machine_registration(cfg)
    request = normalize_submission_request(
        specs,
        group_name=group_name,
        kind=kind,
        worker_set=worker_set,
        position_intent=position_intent,
        default_grouped_placement=default_grouped_placement,
    )
    key = idempotency_key or new_id()
    if not isinstance(key, str):
        raise ValueError("idempotency_key must be a string or null.")
    mapping_path = idempotency_path(cfg.shared_root, semantic_digest({"project": str(cfg.shared_root), "key": key}))
    if not mapping_path.exists():
        require_log_admission(cfg.shared_root)
    policy_snapshot = None
    if (
        request.group_name
        and any(item.get("live_progress") is None for item in request.specs)
        and not mapping_path.exists()
    ):
        policy_snapshot = read_policy_snapshot(cfg.shared_root, request.group_name)
    with _submission_protocol_lock(cfg, mapping_path.stem):
        ranked_project = is_ranked_queue_project(cfg)
        work_descriptor = None
        if mapping_path.exists():
            mapping = read_json(mapping_path)
            mapped_operation_id = mapping.get("operation_id") if isinstance(mapping, dict) else None
            try:
                validate_identifier(mapped_operation_id, "idempotency mapping operation_id")
            except (TypeError, ValueError) as exc:
                raise RuntimeError("idempotency mapping has an invalid operation_id.") from exc
            operation = read_json(submission_path(cfg.shared_root, mapped_operation_id))
            submission = operation.get("submission") if isinstance(operation, dict) else None
            if not isinstance(submission, dict):
                raise RuntimeError("mapped submission operation is invalid.")
            if submission.get("operation_id") != mapped_operation_id:
                raise RuntimeError("mapped operation_id does not match persisted submission operation_id.")
            if submission.get("idempotency_key") != key:
                raise RuntimeError("persisted idempotency_key does not match requested key.")
            if "raw_request_digest" not in submission:
                raise RuntimeError("persisted submission raw_request_digest is missing.")
            if not submission_request_matches_existing(submission, request, ranked_project=ranked_project):
                raise IdempotencyConflict(
                    "idempotency key was already used with different semantic input.",
                    operation_id=mapped_operation_id,
                    idempotency_key=key,
                )
            plan = decode_submission_plan(operation)
            if submission.get("state") not in {"committed", "aborted"}:
                if plan.target_group:
                    require_activity_writer(cfg.shared_root)
                work_descriptor = _prepare_submission_work(cfg, operation)
        else:
            validate_project_format(cfg)
            _validate_submission_model_constraints(cfg, specs, position_intent=position_intent)
            require_log_admission(cfg.shared_root)
            effective_request = request.for_project_model(ranked=ranked_project)
            if effective_request.group_name is not None:
                from .group_discovery.activation import validate_group_service_readiness

                validate_group_service_readiness(cfg.shared_root)
            plan = prepare_submission_plan(
                cfg,
                effective_request,
                idempotency_key=key,
                policy_snapshot=policy_snapshot,
            )
            if plan.target_group:
                require_activity_writer(cfg.shared_root)
            operation = encode_submission_plan(plan)
            if ranked_project:
                operation["submission"]["scheduling_model"] = "ranked_queue_v1"
            if effective_request.position_intent == "front":
                operation["submission"]["position_intent"] = "front"
            _reject_cleanup_tombstones(cfg, _plan_specs(plan))
            # The operation outbox is the crash-recovery handoff for this
            # operation. Persist it before the first Submission truth write.
            with submission_log_admission(cfg.shared_root):
                work_descriptor = _prepare_submission_work(cfg, operation)
                create_if_absent(submission_path(cfg.shared_root, plan.operation_id), operation)
                create_if_absent(mapping_path, {"operation_id": plan.operation_id})
        if work_descriptor is not None:
            from .maintenance_outbox import activate_work

            activate_work(cfg, work_descriptor)
        if on_prepared is not None:
            _invoke_prepared_callback(cfg, operation, plan, on_prepared)
        with dependency_lock(cfg.shared_root):
            return _execute_submission_locked(cfg, operation, plan)
