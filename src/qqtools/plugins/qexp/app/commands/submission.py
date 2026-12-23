"""Two-phase ``PREPARED`` submission orchestration and read-only ``clone_task``."""

from __future__ import annotations

import secrets
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Final, Literal, TextIO

from ...kernel import (
    ConflictError,
    ExpectedRevision,
    FailClosedError,
    GroupName,
    Lane,
    MachineName,
    PlacementMode,
    ProjectId,
    ReasonRef,
    RuntimeId,
    TaskEnvSpec,
    TaskId,
    TaskPlacement,
    ValidationError,
    VerifiedActor,
)
from ...machine import MachineIdentity, MachinePaths
from ...project import (
    DomainEvent,
    PreparedSubmission,
    ProjectionSink,
    ProjectStore,
    ProjectTruthReader,
    SubmissionItemInput,
    SubmissionRequest,
)
from ...project.layout import lexical_absolute_path
from ...project.task_env import TaskEnvCapture, capture_submission_env, validate_task_env
from ...projections.coverage import CoverageState
from ...projections.dependencies.index import read_task_depends_on_blob
from ...projections.observation import ObservationQueryStore
from ...projections.sink import ProjectionSinkImpl
from ...storage import DurableStore, MutationFence, StorageError, assert_lock_stack_empty
from ..formatting import encode_display_text
from ..notifications.delivery import CompositeProjectionSink, NotificationEventSink
from ..queries import QueryFacade, inspect_task
from .activation import ActivationResult, ensure_local_agent_active
from .context import save_last_pointer
from .models import UNSET, OperationalError, ProjectResolution, RemediationStep, SubmissionCommandResult, UsageError
from .task_ops import LateBoundProjectionSink

_DISCLOSURE_ABORT_REASON: Final[ReasonRef] = ReasonRef("submission", "disclosure_interrupted")
_COMMIT_UNKNOWN_REASON: Final[ReasonRef] = ReasonRef("submission", "commit_unknown")
_ACTIVATION_REMEDIATION_CMD: Final[str] = "qexp agent start"


def _disp(value: object) -> str:
    return encode_display_text(str(value))


def _resolve_project_id(
    store: ProjectStore,
    project: ProjectResolution | None,
    project_id: ProjectId | str | None,
) -> ProjectId | None:
    if project_id is not None:
        return project_id if type(project_id) is ProjectId else ProjectId(project_id)
    if project is not None and project.project_id is not None:
        return project.project_id
    try:
        return store.reader.read_project_identity().project_id
    except (FailClosedError, StorageError, OSError, ValidationError):
        return None


def _build_wired_project_store(
    shared_root: Path,
    *,
    actor: VerifiedActor,
    runtime_root: Path | None,
    project_id: ProjectId | None,
    storage: DurableStore,
    delivery_fence: Callable[[], None] | None,
    require_class_a_for_multiwriter: bool | None,
) -> ProjectStore:
    effective_class_a = (
        ProjectTruthReader(shared_root, storage=storage).requires_class_a_multiwriter()
        if require_class_a_for_multiwriter is None
        else require_class_a_for_multiwriter
    )
    late_sink = LateBoundProjectionSink()
    store = ProjectStore(
        shared_root,
        storage=storage,
        projection_sink=late_sink,
        require_class_a_for_multiwriter=effective_class_a,
    )
    proj_sink = ProjectionSinkImpl(store, default_actor=actor, storage=storage, locks=store.locks)
    if runtime_root is not None:
        resolved_pid = project_id if project_id is not None else _resolve_project_id(store, None, None)
        obs_store = ObservationQueryStore(
            proj_sink.observation_index,
            reader=store.reader,
            storage=storage,
            locks=store.locks,
        )
        notif_sink = NotificationEventSink(
            store.layout,
            runtime_root,
            project_id=None if resolved_pid is None else resolved_pid.value,
            delivery_fence=delivery_fence,
            storage=storage,
            truth_reader=store.reader,
            query_store=obs_store,
            machine_name=actor.machine_name.value,
        )
        late_sink.bind(CompositeProjectionSink(proj_sink, notif_sink))
    else:
        late_sink.bind(proj_sink)
    return store


def _preview_payload(preview: Any, request: SubmissionRequest | None = None) -> dict[str, Any]:
    req_items = () if request is None else request.items
    tasks_preview: list[dict[str, Any]] = []
    for idx, plan_item in enumerate(preview.items):
        req_item = req_items[idx] if idx < len(req_items) else None
        placement = plan_item.placement
        tasks_preview.append(
            {
                "task_id": plan_item.task_id.value,
                "name": plan_item.name,
                "lane": plan_item.spec_ref.lane.value,
                "requested_gpus": plan_item.spec_ref.requested_gpus,
                "requested_cpus": plan_item.spec_ref.requested_cpus,
                "placement": {
                    "mode": placement.mode.value,
                    "machines": [m.value for m in placement.machines],
                },
                "command": list(req_item.command) if req_item is not None else [],
                "working_directory": req_item.working_directory if req_item is not None else None,
                "depends_on_task_ids": [tid.value for tid in plan_item.depends_on_task_ids],
            }
        )
    return {
        "target_group": None if preview.target_group is None else preview.target_group.value,
        "create_group": preview.create_group,
        "position_intent": preview.position_intent,
        "item_count": len(preview.items),
        "tasks": tasks_preview,
        "estimated_page_count": preview.estimated_page_count,
        "blob_spill_count": preview.blob_spill_count,
        "has_dependency_cycle": preview.has_dependency_cycle,
        "tombstoned_task_ids": [tid.value for tid in preview.tombstoned_task_ids],
        "existing_task_ids": [tid.value for tid in preview.existing_task_ids],
        "semantic_digest": preview.semantic_digest.value,
    }


def _activation_payload(res: ActivationResult) -> tuple[dict[str, Any], list[str]]:
    failed = res.outcome == "failed"
    payload: dict[str, Any] = {
        "outcome": res.outcome,
        "activation_failed": failed,
        "instance_id": res.instance_id,
        "pid": res.pid,
        "reason": None if res.reason is None else {"namespace": res.reason.namespace, "code": res.reason.code},
        "detail": res.detail,
    }
    warnings: list[str] = []
    if failed:
        payload["remediation"] = _ACTIVATION_REMEDIATION_CMD
        detail = f" ({_disp(res.detail)})" if res.detail else ""
        warnings.append(
            f"Submission is committed; local Agent activation failed{detail}. "
            f"Do not resubmit; run '{_ACTIVATION_REMEDIATION_CMD}'."
        )
    return payload, warnings


def _disclose_prepared(
    prepared: PreparedSubmission,
    *,
    disclosure_stream: TextIO,
    on_prepared: Callable[[PreparedSubmission], Any] | None,
) -> None:
    assert_lock_stack_empty()
    if on_prepared is not None:
        on_prepared(prepared)
    disclosure_stream.write(
        f"qexp: prepared operation={prepared.operation_id.value} idempotency_key={prepared.idempotency_key}\n"
    )
    disclosure_stream.flush()


def _raise_commit_unknown(
    prepared: PreparedSubmission,
    *,
    message: str,
    disclosure_error: str | None = None,
    abort_error: str | None = None,
    cause: BaseException | None = None,
) -> None:
    op_val = prepared.operation_id.value
    details: dict[str, Any] = {
        "operation_id": op_val,
        "idempotency_key": prepared.idempotency_key,
        "prepared_rev": prepared.prepared_rev.value,
    }
    if disclosure_error is not None:
        details["disclosure_error"] = disclosure_error
    if abort_error is not None:
        details["abort_error"] = abort_error
    raise OperationalError(
        message,
        code="commit_unknown",
        reason=_COMMIT_UNKNOWN_REASON,
        remediation=(
            RemediationStep("Inspect submission operation", f"qexp admin operation {op_val}"),
            RemediationStep("Re-run with the same idempotency key to reconcile instead of resubmitting blindly"),
        ),
        details=details,
    ) from cause


def _handle_disclosure_failure(
    store: ProjectStore,
    prepared: PreparedSubmission,
    *,
    actor: VerifiedActor,
    mode: Literal["command", "file"],
    project: ProjectResolution | None,
    group_name: str | None,
    disclosure_exc: BaseException,
    fence: MutationFence | None,
) -> SubmissionCommandResult:
    disp_err = f"{type(disclosure_exc).__name__}: {_disp(disclosure_exc)}"
    try:
        abort_res = store.abort_submission(
            prepared.operation_id,
            ExpectedRevision(prepared.prepared_rev),
            reason=_DISCLOSURE_ABORT_REASON,
            actor=actor,
            fence=fence,
        )
    except Exception as abort_exc:
        _raise_commit_unknown(
            prepared,
            message=(
                f"Submission {prepared.operation_id.value} commit outcome is unknown after disclosure failure "
                f"(idempotency_key={prepared.idempotency_key})."
            ),
            disclosure_error=disp_err,
            abort_error=f"{type(abort_exc).__name__}: {_disp(abort_exc)}",
            cause=abort_exc,
        )
        raise AssertionError("unreachable")  # pragma: no cover

    if abort_res.status != "aborted":
        _raise_commit_unknown(
            prepared,
            message=(
                f"Submission {prepared.operation_id.value} could not be confirmed aborted "
                f"(abort_status={abort_res.status}, idempotency_key={prepared.idempotency_key})."
            ),
            disclosure_error=disp_err,
            abort_error=f"abort_status={abort_res.status}",
            cause=disclosure_exc,
        )
    return SubmissionCommandResult(
        mode=mode,
        outcome="rejected",
        project=project,
        operation_id=prepared.operation_id.value,
        idempotency_key=prepared.idempotency_key,
        group_name=group_name,
        task_ids=(),
        prepared_rev=prepared.prepared_rev.value,
        error={
            "code": "submission_aborted",
            "status": "aborted",
            "message": f"Submission {prepared.operation_id.value} aborted after disclosure failure.",
            "disclosure_error": disp_err,
            "reason": {"namespace": _DISCLOSURE_ABORT_REASON.namespace, "code": _DISCLOSURE_ABORT_REASON.code},
        },
    )


def _resolve_submitting_runtime_id(
    runtime_root: Path | None,
    actor: VerifiedActor,
    explicit: RuntimeId | str | None = None,
) -> RuntimeId | None:
    if explicit is not None:
        return explicit if type(explicit) is RuntimeId else RuntimeId(explicit)
    if runtime_root is not None:
        try:
            ident = MachineIdentity(MachinePaths.resolve(runtime_root)).load_readonly()
            if ident is not None:
                return ident.runtime_id
        except (FailClosedError, StorageError, ValidationError, OSError):
            pass
    return actor.runtime_id


def submit_tasks(
    request: SubmissionRequest,
    *,
    shared_root: Path | str,
    actor: VerifiedActor,
    runtime_root: Path | str | None = None,
    project: ProjectResolution | None = None,
    project_id: ProjectId | str | None = None,
    mode: Literal["command", "file"] = "command",
    dry_run: bool = False,
    activate: bool = True,
    activation_timeout_seconds: float = 15.0,
    allow_volatile_for_test: bool = False,
    spawn_agent: Callable[[MachinePaths], subprocess.Popen[Any] | int] | None = None,
    disclosure_stream: TextIO | None = None,
    on_prepared: Callable[[PreparedSubmission], Any] | None = None,
    delivery_fence: Callable[[], None] | None = None,
    require_class_a_for_multiwriter: bool | None = None,
    project_store: ProjectStore | None = None,
    storage: DurableStore | None = None,
    fence: MutationFence | None = None,
    submission_env: Mapping[str, str] | None = None,
    submitting_runtime_id: RuntimeId | str | None = None,
) -> SubmissionCommandResult:
    """Execute the two-phase ``PREPARED`` submission protocol with lock-free disclosure."""
    dur_store = storage if storage is not None else DurableStore()
    root_path = lexical_absolute_path(shared_root)
    rt_path = None if runtime_root is None else lexical_absolute_path(runtime_root)
    if request.env_capture is None and submission_env is not None:
        needs_capture = any(
            (item.env.inherit_mode if type(item.env) is TaskEnvSpec else item.inherit_mode) != "none"
            for item in request.items
        )
        if needs_capture:
            resolved_rid = _resolve_submitting_runtime_id(rt_path, actor, submitting_runtime_id)
            captured = capture_submission_env(
                submission_env,
                submitting_runtime_id=resolved_rid,
                inherit_mode="auto",
            )
            request = replace(request, env_capture=captured)
    hint_pid = (
        project_id
        if type(project_id) is ProjectId
        else (ProjectId(project_id) if project_id is not None else (None if project is None else project.project_id))
    )
    store = (
        project_store
        if project_store is not None
        else _build_wired_project_store(
            root_path,
            actor=actor,
            runtime_root=rt_path,
            project_id=hint_pid,
            storage=dur_store,
            delivery_fence=delivery_fence,
            require_class_a_for_multiwriter=require_class_a_for_multiwriter,
        )
    )
    group_name = None if request.target_group is None else request.target_group.value
    if request.target_group is not None and not request.create_group:
        if store.reader.read_group(request.target_group, ensure_durable=False) is None:
            raise OperationalError(
                f"Target group {_disp(request.target_group.value)!r} does not exist.",
                code="group_not_found",
                remediation=(
                    RemediationStep("Create the group first", f"qexp group create {request.target_group.value}"),
                ),
            )

    if dry_run:
        preview = store.preview_submission(request, actor=actor)
        return SubmissionCommandResult(
            mode=mode,
            outcome="preview",
            project=project,
            operation_id=None,
            idempotency_key=request.idempotency_key,
            group_name=group_name,
            task_ids=(),
            preview=_preview_payload(preview, request),
            warnings=(),
        )

    effective_request = (
        request
        if request.idempotency_key is not None
        else replace(request, idempotency_key=f"submit:{secrets.token_hex(16)}")
    )
    prepared = store.prepare_submission(effective_request, actor=actor, fence=fence)
    stream = sys.stderr if disclosure_stream is None else disclosure_stream
    if prepared.manifest.state == "PREPARED" or not prepared.reused_existing:
        try:
            _disclose_prepared(prepared, disclosure_stream=stream, on_prepared=on_prepared)
        except (BrokenPipeError, KeyboardInterrupt, OSError, Exception) as exc:
            return _handle_disclosure_failure(
                store,
                prepared,
                actor=actor,
                mode=mode,
                project=project,
                group_name=group_name,
                disclosure_exc=exc,
                fence=fence,
            )

    try:
        sub_result = store.continue_submission(
            prepared.operation_id,
            ExpectedRevision(prepared.prepared_rev),
            actor=actor,
            fence=fence,
        )
    except ConflictError as exc:
        if exc.code == "submission_aborted":
            return SubmissionCommandResult(
                mode=mode,
                outcome="rejected",
                project=project,
                operation_id=prepared.operation_id.value,
                idempotency_key=prepared.idempotency_key,
                group_name=group_name,
                task_ids=(),
                prepared_rev=prepared.prepared_rev.value,
                error={"code": "submission_aborted", "status": "aborted", "message": _disp(exc)},
            )
        _raise_commit_unknown(
            prepared,
            message=f"Submission {prepared.operation_id.value} failed during continue: {_disp(exc)}",
            abort_error=f"{type(exc).__name__}: {_disp(exc)}",
            cause=exc,
        )
        raise AssertionError("unreachable")  # pragma: no cover
    except (FailClosedError, StorageError, OSError) as exc:
        _raise_commit_unknown(
            prepared,
            message=f"Submission {prepared.operation_id.value} outcome is unknown after continue error: {_disp(exc)}",
            abort_error=f"{type(exc).__name__}: {_disp(exc)}",
            cause=exc,
        )
        raise AssertionError("unreachable")  # pragma: no cover

    task_ids = tuple(tid.value for tid in sub_result.task_ids)
    eff_group = None if sub_result.group_name is None else sub_result.group_name.value
    warnings: list[str] = []

    if not sub_result.replayed and rt_path is not None and task_ids:
        resolved_pid = _resolve_project_id(store, project, project_id)
        if resolved_pid is not None:
            try:
                save_last_pointer(
                    rt_path,
                    resolved_pid,
                    sub_result.task_ids[-1],
                    group_name=sub_result.group_name,
                    storage=dur_store,
                )
            except Exception as exc:
                msg = f"Failed to update @last pointer: {_disp(exc)}"
                warnings.append(msg)
                try:
                    stream.write(f"qexp: warning: {msg}\n")
                    stream.flush()
                except (OSError, ValueError):
                    pass

    activation_data: dict[str, Any] | None = None
    if activate and rt_path is not None:
        try:
            act_res = ensure_local_agent_active(
                rt_path,
                timeout_seconds=activation_timeout_seconds,
                allow_volatile_for_test=allow_volatile_for_test,
                spawn_agent=spawn_agent,
            )
        except (KeyboardInterrupt, Exception) as exc:
            act_res = ActivationResult(
                outcome="failed",
                reason=ReasonRef("activation", "activation_error"),
                detail=f"{type(exc).__name__}: {exc}",
            )
        activation_data, act_warnings = _activation_payload(act_res)
        warnings.extend(act_warnings)

    return SubmissionCommandResult(
        mode=mode,
        outcome="committed",
        project=project,
        operation_id=sub_result.operation_id.value,
        idempotency_key=prepared.idempotency_key,
        group_name=eff_group,
        task_ids=task_ids,
        prepared_rev=prepared.prepared_rev.value,
        activation=activation_data,
        warnings=tuple(warnings),
    )


def _normalize_priority(value: object) -> Literal["back", "front"]:
    if value is UNSET:
        return "back"
    if value in ("back", "normal"):
        return "back"
    if value in ("front", "high"):
        return "front"
    raise UsageError(f"Invalid priority {value!r}; expected back, normal, front, or high.", code="invalid_priority")


def _parse_placement_override(
    raw: Mapping[str, Any] | TaskPlacement,
    *,
    effective_group: GroupName | None,
    submitting_machine: str | None,
) -> TaskPlacement:
    if isinstance(raw, TaskPlacement):
        return raw
    if not isinstance(raw, Mapping):
        raise UsageError("placement override must be a mapping or TaskPlacement.", code="invalid_placement")
    mode = raw.get("mode")
    machines = raw.get("machines")
    try:
        if mode == "group":
            if effective_group is None:
                raise UsageError("placement mode='group' requires a group.", code="invalid_placement")
            return TaskPlacement(mode=PlacementMode.GROUP, machines=())
        if mode != "machines" or not isinstance(machines, (list, tuple)) or not machines:
            raise UsageError("placement requires mode='group' or non-empty mode='machines'.", code="invalid_placement")
        parsed = {
            MachineName(submitting_machine if m == "current" and submitting_machine else str(m)) for m in machines
        }
        return TaskPlacement(mode=PlacementMode.MACHINES, machines=tuple(sorted(parsed, key=lambda m: m.value)))
    except ValidationError as exc:
        raise UsageError(f"Invalid placement: {exc.message}", code="invalid_placement") from exc


def _read_clone_source(
    source_task_id: TaskId | str,
    *,
    shared_root: Path,
    runtime_root: Path | None,
    storage: DurableStore,
) -> dict[str, Any]:
    try:
        tid = source_task_id if type(source_task_id) is TaskId else TaskId(source_task_id)
    except ValidationError as exc:
        raise UsageError(f"Invalid source task ID: {exc.message}", code="invalid_task_id") from exc

    facade = QueryFacade(runtime_root, shared_root=shared_root, process_wide_guard=False, store=storage)
    with facade.read_only_context():
        view = inspect_task(facade, tid, shared_root=shared_root, enable_pull=False)
        dep_warning = any(
            w == "dependencies_unreadable" or w.startswith("dependency_unreadable:") for w in view.warnings
        )
        if view.observation_state != "available" or view.coverage.state is not CoverageState.VERIFIED or dep_warning:
            raise OperationalError(
                f"Source task {tid.value} is unavailable for cloning.",
                code="clone_source_unavailable",
                reason=view.coverage.reason or view.reason,
                details={
                    "task_id": tid.value,
                    "phase": view.phase,
                    "coverage_state": view.coverage.state.value,
                    "warnings": list(view.warnings),
                },
            )
        reader = facade.project_reader(shared_root)
        try:
            task_agg = reader.read_task(tid, ensure_durable=False)
            if task_agg is None:
                raise OperationalError(
                    f"Source task {tid.value} could not be read.",
                    code="clone_source_unavailable",
                    details={"task_id": tid.value},
                )
            spec_payload = (
                reader.read_blob(task_agg.spec_ref.blob_ref)
                if task_agg.spec_ref.blob_ref is not None
                else task_agg.spec_ref.inline_spec
            )
            env_record = reader.read_task_env_record(tid, ensure_durable=False)
            deps = read_task_depends_on_blob(task_agg, reader)
        except OperationalError:
            raise
        except (FailClosedError, StorageError, ValidationError, OSError, ValueError) as exc:
            raise OperationalError(
                f"Source task {tid.value} metadata could not be read: {_disp(exc)}",
                code="clone_source_unavailable",
                details={"task_id": tid.value},
            ) from exc
        if not isinstance(spec_payload, Mapping):
            raise OperationalError(
                f"Source task {tid.value} has no readable spec payload.",
                code="clone_source_unavailable",
                details={"task_id": tid.value},
            )
        raw_cmd = spec_payload.get("command")
        if not isinstance(raw_cmd, (list, tuple)) or not raw_cmd or any(type(tok) is not str for tok in raw_cmd):
            raise OperationalError(
                f"Source task {tid.value} has an invalid command specification.",
                code="clone_source_unavailable",
                details={"task_id": tid.value},
            )
        extra_spec = {k: v for k, v in spec_payload.items() if k not in {"command", "env", "env_ref", "live_progress"}}
        return {
            "name": task_agg.name,
            "command": tuple(raw_cmd),
            "working_directory": task_agg.spec_ref.working_directory,
            "requested_gpus": task_agg.spec_ref.requested_gpus,
            "requested_cpus": task_agg.spec_ref.requested_cpus,
            "group_name": task_agg.group_name,
            "placement": task_agg.placement,
            "depends_on_task_ids": deps,
            "env": None if env_record is None else env_record.spec,
            "env_capture": None if env_record is None else env_record.capture,
            "live_progress": task_agg.live_progress,
            "extra_spec": extra_spec,
        }


def clone_task(
    source_task_id: TaskId | str,
    *,
    shared_root: Path | str,
    actor: VerifiedActor,
    runtime_root: Path | str | None = None,
    project: ProjectResolution | None = None,
    project_id: ProjectId | str | None = None,
    command: Sequence[str] | object = UNSET,
    requested_gpus: int | object = UNSET,
    requested_cpus: int | None | object = UNSET,
    name: str | None | object = UNSET,
    group: str | None | object = UNSET,
    working_directory: str | Path | object = UNSET,
    env: Mapping[str, str] | None | object = UNSET,
    inherit_mode: Literal["auto", "none", "local"] | object = UNSET,
    live_progress: bool | None | object = UNSET,
    depends_on_task_ids: Sequence[str | TaskId] | object = UNSET,
    priority: Literal["back", "front", "normal", "high"] | object = UNSET,
    placement: Mapping[str, Any] | TaskPlacement | object = UNSET,
    create_group: bool = False,
    worker_delta: Mapping[str, Mapping[str, Any]] | None = None,
    idempotency_key: str | None = None,
    submitting_machine: str | None = None,
    submission_env: Mapping[str, str] | None = None,
    submitting_runtime_id: RuntimeId | str | None = None,
    dry_run: bool = False,
    activate: bool = True,
    activation_timeout_seconds: float = 15.0,
    allow_volatile_for_test: bool = False,
    spawn_agent: Callable[[MachinePaths], subprocess.Popen[Any] | int] | None = None,
    disclosure_stream: TextIO | None = None,
    on_prepared: Callable[[PreparedSubmission], Any] | None = None,
    delivery_fence: Callable[[], None] | None = None,
    require_class_a_for_multiwriter: bool | None = None,
    project_store: ProjectStore | None = None,
    storage: DurableStore | None = None,
    fence: MutationFence | None = None,
) -> SubmissionCommandResult:
    """Read a source task strictly read-only, apply overrides, and delegate to :func:`submit_tasks`."""
    dur_store = storage if storage is not None else DurableStore()
    root_path = lexical_absolute_path(shared_root)
    rt_path = None if runtime_root is None else lexical_absolute_path(runtime_root)
    source = _read_clone_source(source_task_id, shared_root=root_path, runtime_root=rt_path, storage=dur_store)

    try:
        eff_cmd = source["command"] if command is UNSET else tuple(command)  # type: ignore[arg-type]
        eff_wd = (
            source["working_directory"] if working_directory is UNSET else str(lexical_absolute_path(working_directory))  # type: ignore[arg-type]
        )
        eff_gpus = source["requested_gpus"] if requested_gpus is UNSET else requested_gpus
        if type(eff_gpus) is not int or eff_gpus < 0:
            raise UsageError("requested_gpus must be int >= 0.", code="invalid_requested_gpus")
        if requested_cpus is UNSET:
            eff_cpus = source["requested_cpus"] if eff_gpus == 0 else None
        else:
            eff_cpus = requested_cpus
        eff_lane = Lane.GPU if eff_gpus > 0 else Lane.CPU
        eff_name = source["name"] if name is UNSET else name
        if group is UNSET:
            eff_group: GroupName | None = source["group_name"]
        elif group is None:
            eff_group = None
        else:
            eff_group = GroupName(str(group))

        if placement is UNSET:
            src_place: TaskPlacement = source["placement"]
            if eff_group is not None and src_place.mode is PlacementMode.GROUP:
                eff_placement: TaskPlacement | None = src_place
            elif eff_group is None and src_place.mode is PlacementMode.GROUP:
                if submitting_machine is not None:
                    eff_placement = TaskPlacement(
                        mode=PlacementMode.MACHINES, machines=(MachineName(submitting_machine),)
                    )
                else:
                    raise UsageError(
                        "Cloning a grouped task without a group requires explicit placement.",
                        code="placement_required",
                    )
            else:
                eff_placement = src_place
        else:
            eff_placement = _parse_placement_override(
                placement,  # type: ignore[arg-type]
                effective_group=eff_group,
                submitting_machine=submitting_machine,
            )

        if depends_on_task_ids is UNSET:
            eff_deps: tuple[TaskId, ...] = ()
        else:
            eff_deps = tuple(
                dep if type(dep) is TaskId else TaskId(str(dep))
                for dep in depends_on_task_ids  # type: ignore[union-attr]
            )

        src_env: TaskEnvSpec | None = source["env"]
        eff_inherit: Literal["auto", "none", "local"] = (
            (src_env.inherit_mode if src_env is not None else "auto") if inherit_mode is UNSET else inherit_mode  # type: ignore[assignment]
        )
        if env is UNSET:
            eff_env: Mapping[str, str] | None = dict(src_env.explicit_env) if src_env is not None else None
        elif env is None:
            eff_env = None
        else:
            eff_env = validate_task_env(env)  # type: ignore[arg-type]

        if eff_inherit == "none":
            eff_capture: TaskEnvCapture | None = None
        elif submission_env is not None:
            resolved_rid = _resolve_submitting_runtime_id(rt_path, actor, submitting_runtime_id)
            eff_capture = capture_submission_env(
                submission_env,
                submitting_runtime_id=resolved_rid,
                inherit_mode=eff_inherit,
            )
        else:
            eff_capture = None

        eff_live_progress: bool | None = (
            bool(source["live_progress"]) if live_progress is UNSET else live_progress  # type: ignore[assignment]
        )

        item = SubmissionItemInput(
            command=eff_cmd,
            working_directory=eff_wd,
            lane=eff_lane,
            requested_gpus=eff_gpus,
            requested_cpus=eff_cpus,  # type: ignore[arg-type]
            name=eff_name,  # type: ignore[arg-type]
            env=eff_env,
            inherit_mode=eff_inherit,
            placement=eff_placement,
            depends_on_task_ids=eff_deps,
            live_progress=eff_live_progress,
            extra_spec=source["extra_spec"],
        )
        eff_key = idempotency_key if idempotency_key is not None else f"clone:{secrets.token_hex(12)}"
        request = SubmissionRequest(
            items=(item,),
            target_group=eff_group,
            create_group=create_group,
            worker_delta=worker_delta or {},
            position_intent=_normalize_priority(priority),
            idempotency_key=eff_key,
            env_capture=eff_capture,
        )
    except UsageError:
        raise
    except (ValidationError, TypeError, ValueError) as exc:
        raise UsageError(f"Invalid clone request: {exc}", code="invalid_clone_request") from exc

    return submit_tasks(
        request,
        shared_root=root_path,
        actor=actor,
        runtime_root=rt_path,
        project=project,
        project_id=project_id,
        mode="command",
        dry_run=dry_run,
        activate=activate,
        activation_timeout_seconds=activation_timeout_seconds,
        allow_volatile_for_test=allow_volatile_for_test,
        spawn_agent=spawn_agent,
        disclosure_stream=disclosure_stream,
        on_prepared=on_prepared,
        delivery_fence=delivery_fence,
        require_class_a_for_multiwriter=require_class_a_for_multiwriter,
        project_store=project_store,
        storage=dur_store,
        fence=fence,
    )


__all__ = (
    "clone_task",
    "submit_tasks",
)
