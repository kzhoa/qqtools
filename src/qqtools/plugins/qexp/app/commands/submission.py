"""Two-phase ``PREPARED`` submission orchestration and read-only ``clone_task``."""

from __future__ import annotations

import os
import secrets
import shlex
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
    QexpError,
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
from ...storage.codec import thaw_json_value
from ..formatting import encode_display_text
from ..notifications.delivery import CompositeProjectionSink, NotificationEventSink
from ..queries import QueryFacade, inspect_task
from .activation import ActivationResult, ensure_local_agent_active
from .context import runtime_root_flag, save_last_pointer
from .manifest import _parse_workdir
from .models import (
    UNSET,
    CommandError,
    OperationalError,
    ProjectResolution,
    RemediationStep,
    SubmissionCommandResult,
    UsageError,
)
from .task_ops import LateBoundProjectionSink

_DISCLOSURE_ABORT_REASON: Final[ReasonRef] = ReasonRef("submission", "disclosure_interrupted")
_COMMIT_UNKNOWN_REASON: Final[ReasonRef] = ReasonRef("submission", "commit_unknown")
_ACTIVATION_REMEDIATION_CMD: Final[str] = "qexp agent start"


def _load_frozen_plan_items(
    store: ProjectStore,
    prepared: PreparedSubmission,
    *,
    limit: int = 20,
) -> tuple[Any, ...]:
    """Load bounded frozen ``SubmissionTaskPlanItem`` entries from persisted submission pages."""
    page_count = int(prepared.manifest.page_count)
    if page_count <= 0 or limit <= 0:
        return ()
    collected: list[Any] = []
    for page_idx in range(page_count):
        try:
            page = store.reader.read_submission_page(prepared.operation_id, page_idx, ensure_durable=False)
        except Exception:
            break
        for item in page.items:
            collected.append(item)
            if len(collected) >= limit:
                return tuple(collected)
    return tuple(collected)


def _build_submitted_tasks_meta(
    request: SubmissionRequest,
    task_ids: tuple[str, ...],
    *,
    plan_items: tuple[Any, ...] = (),
) -> tuple[dict[str, Any], ...]:
    items = getattr(request, "items", ())
    rows: list[dict[str, Any]] = []
    for idx, tid in enumerate(task_ids[: len(plan_items)] if plan_items else task_ids):
        req_item = items[idx] if idx < len(items) else None
        plan_item = plan_items[idx] if idx < len(plan_items) else None
        if req_item is None and plan_item is None:
            rows.append({"key": None, "task_id": tid, "name": None, "resources": "", "placement": None})
            continue
        placement = plan_item.placement if plan_item is not None else getattr(req_item, "placement", None)
        place_obj = (
            None
            if placement is None
            else {
                "mode": placement.mode.value,
                "machines": [m.value for m in placement.machines],
            }
        )
        name = plan_item.name if plan_item is not None else getattr(req_item, "name", None)
        res_src = plan_item if plan_item is not None else req_item
        spec = getattr(res_src, "spec_ref", None)
        gpus = getattr(spec, "requested_gpus", None) if spec is not None else getattr(res_src, "requested_gpus", None)
        cpus = getattr(spec, "requested_cpus", None) if spec is not None else getattr(res_src, "requested_cpus", None)
        parts: list[str] = []
        if gpus is not None:
            parts.append(f"{gpus} GPU" if gpus == 1 else f"{gpus} GPUs")
        if cpus is not None:
            parts.append(f"{cpus} CPU" if cpus == 1 else f"{cpus} CPUs")
        rows.append(
            {
                "key": None if req_item is None else getattr(req_item, "manifest_key", None),
                "task_id": tid,
                "name": name,
                "resources": ", ".join(parts),
                "placement": place_obj,
            }
        )
    return tuple(rows)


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


def _submission_error_context(
    *,
    project: ProjectResolution | None,
    group_name: str | None,
    group_source: str | None,
    operation_id: str | None = None,
    operation_state: str | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Build submission error receipt context with committed-only ``group.disposition`` set to ``None``."""
    return {
        "project": None if project is None else {"path": str(project.project_root), "source": project.source},
        "group": {"name": group_name, "source": group_source, "disposition": None},
        "operation": None if operation_id is None else {"id": operation_id, "state": operation_state},
        "idempotency_key": idempotency_key,
    }


def _wrap_submission_error(
    exc: BaseException,
    *,
    project: ProjectResolution | None,
    group_name: str | None,
    group_source: str,
    operation_id: str | None = None,
    operation_state: str | None = None,
    idempotency_key: str | None = None,
) -> CommandError:
    """Wrap an error with frozen submission receipt context without mutating immutable mappings."""
    if isinstance(exc, CommandError):
        code = exc.code
        message = exc.message
        exit_code = exc.exit_code
        reason = exc.reason
        remediation = exc.remediation
        merged = thaw_json_value(exc.details, field_name="details") if exc.details else {}
        err_cls: type[CommandError] = UsageError if isinstance(exc, UsageError) else OperationalError
    elif isinstance(exc, QexpError):
        code = exc.code
        message = exc.message
        exit_code = 1
        reason = exc.reason
        remediation = ()
        merged = {}
        if exc.details:
            try:
                merged = thaw_json_value(exc.details, field_name="details")
            except Exception:
                merged = {k: str(v) for k, v in exc.details.items()}
        err_cls = OperationalError
    else:
        code = "internal_error"
        message = str(exc) or type(exc).__name__
        exit_code = 1
        reason = None
        remediation = ()
        merged = {}
        err_cls = OperationalError

    merged["submission_context"] = _submission_error_context(
        project=project,
        group_name=group_name,
        group_source=group_source,
        operation_id=operation_id,
        operation_state=operation_state,
        idempotency_key=idempotency_key,
    )
    if operation_id is not None and "operation_id" not in merged:
        merged["operation_id"] = operation_id
    if idempotency_key is not None and "idempotency_key" not in merged:
        merged["idempotency_key"] = idempotency_key

    return err_cls(
        message,
        code=code,
        exit_code=exit_code,
        reason=reason,
        remediation=remediation,
        details=merged,
    )


def _preview_payload(
    preview: Any,
    request: SubmissionRequest,
    *,
    existing_group: Any = None,
    actor_machine: str | None = None,
) -> dict[str, Any]:
    req_items = request.items
    tasks_preview: list[dict[str, Any]] = []
    for idx, plan_item in enumerate(preview.items):
        req_item = req_items[idx]
        placement = plan_item.placement
        is_generated = req_item.task_id is None or req_item.manifest_key is not None
        display_tid = None if is_generated or req_item.task_id is None else req_item.task_id.value
        if req_item.explicit_depends_on_task_ids is not None:
            dep_ids = sorted({tid.value for tid in req_item.explicit_depends_on_task_ids})
        else:
            dep_ids = sorted({tid.value for tid in req_item.depends_on_task_ids})
        tasks_preview.append(
            {
                "index": idx,
                "task_id": display_tid,
                "key": req_item.manifest_key,
                "name": plan_item.name,
                "lane": plan_item.spec_ref.lane.value,
                "requested_gpus": plan_item.spec_ref.requested_gpus,
                "requested_cpus": plan_item.spec_ref.requested_cpus,
                "placement": {
                    "mode": placement.mode.value,
                    "machines": [m.value for m in placement.machines],
                },
                "command": list(req_item.command),
                "working_directory": req_item.working_directory,
                "depends_on_task_ids": dep_ids,
                "depends_on_keys": list(req_item.depends_on_keys),
                "sources": {
                    "task_id": "generated" if is_generated else "input",
                },
            }
        )
    if preview.target_group is None:
        group_action = "none"
        worker_additions: dict[str, dict[str, Any]] = {}
    elif existing_group is None:
        group_action = "create"
        if preview.worker_delta:
            worker_additions = {m: dict(spec) for m, spec in preview.worker_delta.items()}
        elif request.expected_active_workers is not None:
            worker_additions = {
                m: {"scheduling_role": "primary", "gpu_limit_gpus": None} for m in request.expected_active_workers
            }
        elif actor_machine is not None:
            worker_additions = {actor_machine: {"scheduling_role": "primary", "gpu_limit_gpus": None}}
        else:
            worker_additions = {}
    else:
        group_action = "attach"
        worker_additions = {
            m: dict(spec) for m, spec in preview.worker_delta.items() if m not in existing_group.worker_set
        }
    return {
        "target_group": None if preview.target_group is None else preview.target_group.value,
        "create_group": preview.create_group,
        "group_action": group_action,
        "worker_additions": worker_additions,
        # O1=A enforces strict target registration admission before preview/commit.
        "evidence_gaps": [],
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


def _activation_remediation_cmd(runtime_root: Path | str | None) -> str:
    return f"qexp {runtime_root_flag(runtime_root)}agent start"


def _activation_payload(
    res: ActivationResult,
    *,
    runtime_root: Path | str | None = None,
) -> tuple[dict[str, Any], list[str]]:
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
        remediation_cmd = _activation_remediation_cmd(runtime_root)
        payload["remediation"] = remediation_cmd
        detail = f" ({_disp(res.detail)})" if res.detail else ""
        warnings.append(
            f"Submission is committed; local Agent activation failed{detail}. Do not resubmit; run '{remediation_cmd}'."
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
    project: ProjectResolution | None = None,
    group_name: str | None = None,
    group_source: str | None = None,
    disclosure_error: str | None = None,
    abort_error: str | None = None,
    cause: BaseException | None = None,
) -> None:
    op_val = prepared.operation_id.value
    details: dict[str, Any] = {
        "operation_id": op_val,
        "idempotency_key": prepared.idempotency_key,
        "prepared_rev": prepared.prepared_rev.value,
        "submission_context": _submission_error_context(
            project=project,
            group_name=group_name,
            group_source=group_source,
            operation_id=op_val,
            operation_state=prepared.manifest.state,
            idempotency_key=prepared.idempotency_key,
        ),
    }
    if disclosure_error is not None:
        details["disclosure_error"] = disclosure_error
    if abort_error is not None:
        details["abort_error"] = abort_error
    op_cmd = (
        f"qexp admin operation {op_val} --project {shlex.quote(str(project.project_root))}"
        if project is not None
        else f"qexp admin operation {op_val}"
    )
    raise OperationalError(
        message,
        code="commit_unknown",
        reason=_COMMIT_UNKNOWN_REASON,
        remediation=(
            RemediationStep("Inspect submission operation", op_cmd),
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
    group_source: Literal["cli", "manifest", "inherited", "none"] | None,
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
            project=project,
            group_name=group_name,
            group_source=group_source,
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
            project=project,
            group_name=group_name,
            group_source=group_source,
            disclosure_error=disp_err,
            abort_error=f"abort_status={abort_res.status}",
            cause=disclosure_exc,
        )
    error_payload: dict[str, Any] = {
        "code": "submission_aborted",
        "status": "aborted",
        "message": f"Submission {prepared.operation_id.value} aborted after disclosure failure.",
        "disclosure_error": disp_err,
        "reason": {"namespace": _DISCLOSURE_ABORT_REASON.namespace, "code": _DISCLOSURE_ABORT_REASON.code},
    }
    if isinstance(disclosure_exc, KeyboardInterrupt):
        error_payload["details"] = {"interrupted": True}
    return SubmissionCommandResult(
        mode=mode,
        outcome="rejected",
        project=project,
        operation_id=prepared.operation_id.value,
        idempotency_key=prepared.idempotency_key,
        group_name=group_name,
        task_ids=(),
        prepared_rev=prepared.prepared_rev.value,
        group_source=group_source,
        error=error_payload,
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


def _find_ineligible_target_machines(
    reader: Any,
    req: SubmissionRequest,
    *,
    actor: VerifiedActor,
    require_registered_actor: bool = False,
) -> tuple[dict[str, str], ...]:
    """Return explicit target machines lacking an eligible project registration.

    Checks durable registration status only (``missing`` when absent, otherwise
    ``reg.status``). Never inspects agent liveness or heartbeat timestamps: an
    ``eligible`` registration with an offline agent must be admitted.
    """
    checked_machines: set[MachineName] = set()
    for item in req.items:
        if item.placement is not None:
            checked_machines.update(item.placement.machines)
    invalid: list[dict[str, str]] = []
    for machine in sorted(checked_machines, key=lambda x: x.value):
        reg = reader.read_machine_registration(machine, ensure_durable=True)
        if machine != actor.machine_name or require_registered_actor:
            if reg is None or reg.status != "eligible":
                invalid.append(
                    {
                        "machine_name": machine.value,
                        "registration_status": "missing" if reg is None else str(reg.status),
                    }
                )
        elif reg is not None and reg.status != "eligible":
            invalid.append(
                {
                    "machine_name": machine.value,
                    "registration_status": str(reg.status),
                }
            )
    return tuple(invalid)


def _validate_submission_targets_cmd(
    store: ProjectStore,
    req: SubmissionRequest,
    *,
    actor: VerifiedActor,
    existing_group: Any,
    require_registered_actor: bool = False,
    project_root: Path | str | None = None,
) -> None:
    invalid_targets = _find_ineligible_target_machines(
        store.reader,
        req,
        actor=actor,
        require_registered_actor=require_registered_actor,
    )
    if invalid_targets:
        missing_hosts = [e["machine_name"] for e in invalid_targets if e["registration_status"] == "missing"]
        ineligible_hosts = [e["machine_name"] for e in invalid_targets if e["registration_status"] != "missing"]
        first = invalid_targets[0]
        if len(invalid_targets) == 1:
            machine_name = first["machine_name"]
            status = first["registration_status"]
            if status == "missing":
                message = (
                    f"Target machine {machine_name!r} does not have an eligible registration "
                    f"in this project (status: missing)."
                )
            else:
                message = f"Target machine {machine_name!r} registration is {status!r}, not eligible."
        else:
            summary = ", ".join(f"{e['machine_name']} ({e['registration_status']})" for e in invalid_targets)
            message = f"Target machines do not have eligible registrations in this project: {summary}."
        quoted_proj = shlex.quote(str(project_root)) if project_root is not None else ""
        if not quoted_proj:
            layout_shared = getattr(getattr(store, "layout", None), "shared_root", None)
            if layout_shared is not None:
                sr_path = Path(layout_shared)
                quoted_proj = shlex.quote(str(sr_path.parent if sr_path.name == ".qexp" else sr_path))
        remediation_steps: list[RemediationStep] = [
            RemediationStep(
                "Inspect registered machines for this project",
                f"qexp machine list -p {quoted_proj}" if quoted_proj else "qexp machine list",
            )
        ]
        if missing_hosts:
            host_label = ", ".join(missing_hosts)
            remediation_steps.append(
                RemediationStep(
                    f"On host {host_label}, register with this project",
                    f"qexp project register {quoted_proj}" if quoted_proj else "qexp project register",
                )
            )
        if ineligible_hosts:
            host_label = ", ".join(ineligible_hosts)
            remediation_steps.append(
                RemediationStep(
                    f"On host {host_label}, adopt the existing registration for this project",
                    f"qexp project register --adopt-existing {quoted_proj}"
                    if quoted_proj
                    else "qexp project register --adopt-existing",
                )
            )
        raise OperationalError(
            message,
            code="unregistered_target_machine",
            remediation=tuple(remediation_steps),
            details={
                "machine_name": first["machine_name"],
                "registration_status": first["registration_status"],
                "invalid_targets": [dict(entry) for entry in invalid_targets],
            },
        )

    if req.target_group is None:
        return

    if existing_group is None:
        if req.expected_active_workers is not None:
            effective_active = set(req.expected_active_workers)
        elif req.worker_delta:
            effective_active = set(req.worker_delta.keys())
        else:
            effective_active = {actor.machine_name.value}
    else:
        active_set = {m for m, w in existing_group.worker_set.items() if w.state == "active"}
        if req.expected_active_workers is not None and active_set != set(req.expected_active_workers):
            raise OperationalError(
                f"Group {req.target_group.value!r} active worker set {sorted(active_set)} "
                f"does not match --workers {sorted(req.expected_active_workers)}.",
                code="worker_set_mismatch",
            )
        for m in req.worker_delta:
            entry = existing_group.worker_set.get(m)
            if entry is not None and entry.state in ("draining", "removing"):
                raise OperationalError(
                    f"Worker {m!r} in group {req.target_group.value!r} is {entry.state!r} and cannot be added.",
                    code="worker_not_active",
                )
        effective_active = active_set | {m for m in req.worker_delta if m not in existing_group.worker_set}

    for item in req.items:
        place = item.placement
        if place is None or place.mode is PlacementMode.GROUP:
            if not effective_active:
                raise OperationalError(
                    f"Group {req.target_group.value!r} has no active claimable workers.",
                    code="no_claimable_group_workers",
                )
        else:
            for m in place.machines:
                if m.value not in effective_active:
                    raise OperationalError(
                        f"Machine {m.value!r} is not an active worker of group {req.target_group.value!r}.",
                        code="placement_machine_not_in_group",
                    )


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
    group_source: Literal["cli", "manifest", "inherited", "none"] | None = None,
    resolve_deferred_workers: Callable[[Any, SubmissionRequest], SubmissionRequest] | None = None,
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
    group_name = None if request.target_group is None else request.target_group.value
    eff_group_source: Literal["cli", "manifest", "inherited", "none"] = (
        group_source if group_source is not None else ("none" if group_name is None else "cli")
    )
    eff_idempotency_key = request.idempotency_key
    existing_group: Any = None
    try:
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
        if request.target_group is not None:
            existing_group = store.reader.read_group(request.target_group, ensure_durable=False)

        # Preliminary read-only lookup skips machine-relative target checks on cross-machine replay.
        # Replay remains authoritative under the locked store.prepare_submission() call below.
        existing_prepared: PreparedSubmission | None = None
        if not dry_run and request.idempotency_key is not None:
            existing_prepared = store.lookup_existing_submission(
                request,
                actor=actor,
                strict_raw_idempotency=True,
            )

        if existing_prepared is None:
            if resolve_deferred_workers is not None:
                request = resolve_deferred_workers(store, request)
            if request.target_group is not None and not request.create_group:
                if existing_group is None:
                    raise OperationalError(
                        f"Target group {_disp(request.target_group.value)!r} does not exist.",
                        code="group_not_found",
                        remediation=(
                            RemediationStep(
                                "Create the group first", f"qexp group create {request.target_group.value}"
                            ),
                        ),
                    )

            _validate_submission_targets_cmd(
                store,
                request,
                actor=actor,
                existing_group=existing_group,
                require_registered_actor=False,
            )
            if not dry_run:
                raw_wd = getattr(request, "raw_worker_delta", None)
                if raw_wd and "@all" in raw_wd and not getattr(request, "worker_delta", None):
                    raise OperationalError(
                        "No eligible registered machines found for --workers @all.",
                        code="no_eligible_machines",
                    )
                store.validate_submission_prerequisites(request, actor=actor)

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
                preview=_preview_payload(
                    preview,
                    request,
                    existing_group=existing_group,
                    actor_machine=actor.machine_name.value,
                ),
                warnings=(),
                group_source=eff_group_source,
            )

        effective_request = (
            request
            if request.idempotency_key is not None
            else replace(request, idempotency_key=f"submit:{secrets.token_hex(16)}")
        )
        eff_idempotency_key = effective_request.idempotency_key
        prepared = store.prepare_submission(
            effective_request,
            actor=actor,
            fence=fence,
            strict_raw_idempotency=True,
        )
    except Exception as exc:
        raise _wrap_submission_error(
            exc,
            project=project,
            group_name=group_name,
            group_source=eff_group_source,
            idempotency_key=eff_idempotency_key,
        ) from exc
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
                group_source=eff_group_source,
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
                group_source=eff_group_source,
                error={"code": "submission_aborted", "status": "aborted", "message": _disp(exc)},
            )
        if exc.code in {"unregistered_target_machine", "worker_not_active"}:
            try:
                manifest = store.reader.read_submission_manifest(prepared.operation_id, ensure_durable=True)
            except Exception:
                manifest = None
            if manifest is not None and manifest.state == "ABORTED":
                return SubmissionCommandResult(
                    mode=mode,
                    outcome="rejected",
                    project=project,
                    operation_id=prepared.operation_id.value,
                    idempotency_key=prepared.idempotency_key,
                    group_name=group_name,
                    task_ids=(),
                    prepared_rev=prepared.prepared_rev.value,
                    group_source=eff_group_source,
                    operation_state="ABORTED",
                    error={"code": exc.code, "status": "aborted", "message": _disp(exc)},
                )
        _raise_commit_unknown(
            prepared,
            message=f"Submission {prepared.operation_id.value} failed during continue: {_disp(exc)}",
            project=project,
            group_name=group_name,
            group_source=eff_group_source,
            abort_error=f"{type(exc).__name__}: {_disp(exc)}",
            cause=exc,
        )
        raise AssertionError("unreachable")  # pragma: no cover
    except KeyboardInterrupt as exc:
        _raise_commit_unknown(
            prepared,
            message=f"Submission {prepared.operation_id.value} interrupted during continue; outcome is unknown.",
            project=project,
            group_name=group_name,
            group_source=eff_group_source,
            abort_error=f"{type(exc).__name__}: interrupted",
            cause=exc,
        )
        raise AssertionError("unreachable")  # pragma: no cover
    except (FailClosedError, StorageError, OSError) as exc:
        _raise_commit_unknown(
            prepared,
            message=f"Submission {prepared.operation_id.value} outcome is unknown after continue error: {_disp(exc)}",
            project=project,
            group_name=group_name,
            group_source=eff_group_source,
            abort_error=f"{type(exc).__name__}: {_disp(exc)}",
            cause=exc,
        )
        raise AssertionError("unreachable")  # pragma: no cover
    except Exception as exc:
        raise _wrap_submission_error(
            exc,
            project=project,
            group_name=group_name,
            group_source=eff_group_source,
            operation_id=prepared.operation_id.value,
            operation_state=prepared.manifest.state,
            idempotency_key=prepared.idempotency_key,
        ) from exc

    task_ids = tuple(tid.value for tid in sub_result.task_ids)
    eff_group = None if sub_result.group_name is None else sub_result.group_name.value
    warnings: list[str] = []
    interrupted_post_commit = False

    if not sub_result.replayed and rt_path is not None and task_ids:
        try:
            resolved_pid = _resolve_project_id(store, project, project_id)
            if resolved_pid is not None:
                save_last_pointer(
                    rt_path,
                    resolved_pid,
                    sub_result.task_ids[-1],
                    group_name=sub_result.group_name,
                    storage=dur_store,
                )
        except KeyboardInterrupt:
            interrupted_post_commit = True
            msg = "Interrupted after submission commit while updating @last pointer; task(s) are already committed."
            warnings.append(msg)
        except Exception as exc:
            msg = f"Failed to update @last pointer: {_disp(exc)}"
            warnings.append(msg)

    activation_data: dict[str, Any] | None = None
    post_commit_error: dict[str, Any] | None = None
    if activate and rt_path is not None and not interrupted_post_commit:
        try:
            act_res = ensure_local_agent_active(
                rt_path,
                timeout_seconds=activation_timeout_seconds,
                allow_volatile_for_test=allow_volatile_for_test,
                spawn_agent=spawn_agent,
            )
        except KeyboardInterrupt:
            interrupted_post_commit = True
            act_res = ActivationResult(
                outcome="failed",
                reason=ReasonRef("activation", "interrupted"),
                detail="Interrupted after submission commit during agent activation.",
            )
        except Exception as exc:
            act_res = ActivationResult(
                outcome="failed",
                reason=ReasonRef("activation", "activation_error"),
                detail=f"{type(exc).__name__}: {exc}",
            )
        activation_data, act_warnings = _activation_payload(act_res, runtime_root=rt_path)
        warnings.extend(act_warnings)
        if activation_data.get("activation_failed"):
            reason_obj = activation_data.get("reason")
            err_code = (
                reason_obj["code"]
                if isinstance(reason_obj, Mapping) and reason_obj.get("code")
                else "activation_failed"
            )
            post_commit_error = {
                "code": err_code,
                "message": activation_data.get("detail") or "Local Agent activation failed after submission commit.",
            }

    if interrupted_post_commit:
        plan_items: tuple[Any, ...] = ()
        post_commit_error = {
            "code": "interrupted",
            "message": "Interrupted after submission commit; task(s) are already committed.",
        }
    else:
        try:
            plan_items = _load_frozen_plan_items(store, prepared, limit=min(len(task_ids), 20))
        except KeyboardInterrupt:
            plan_items = ()
            post_commit_error = {
                "code": "interrupted",
                "message": "Interrupted after submission commit; task(s) are already committed.",
            }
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
        error=post_commit_error,
        group_source=eff_group_source,
        group_disposition="none" if eff_group is None else ("created" if existing_group is None else "existing"),
        operation_state="COMMITTED",
        submitted_tasks=_build_submitted_tasks_meta(request, task_ids, plan_items=plan_items),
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
        parsed: set[MachineName] = set()
        for m in machines:
            if m == "current":
                if not submitting_machine:
                    raise UsageError(
                        "placement 'current' requires a known submitting machine.", code="placement_required"
                    )
                parsed.add(MachineName(submitting_machine))
            else:
                parsed.add(MachineName(str(m)))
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
    cwd: str | Path | None = None,
    env: Mapping[str, str] | None | object = UNSET,
    inherit_mode: Literal["auto", "none", "local"] | object = UNSET,
    live_progress: bool | None | object = UNSET,
    depends_on_task_ids: Sequence[str | TaskId] | object = UNSET,
    priority: Literal["back", "front", "normal", "high"] | object = UNSET,
    placement: Mapping[str, Any] | TaskPlacement | object = UNSET,
    create_group: bool = False,
    worker_delta: Mapping[str, Mapping[str, Any]] | None = None,
    raw_worker_delta: Mapping[str, Mapping[str, Any]] | None = None,
    raw_expected_active_workers: tuple[str, ...] | None = None,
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
    resolve_deferred_workers: Callable[[Any, SubmissionRequest], SubmissionRequest] | None = None,
) -> SubmissionCommandResult:
    """Read a source task strictly read-only, apply overrides, and delegate to :func:`submit_tasks`."""
    dur_store = storage if storage is not None else DurableStore()
    root_path = lexical_absolute_path(shared_root)
    rt_path = None if runtime_root is None else lexical_absolute_path(runtime_root)
    source = _read_clone_source(source_task_id, shared_root=root_path, runtime_root=rt_path, storage=dur_store)

    try:
        eff_cmd = source["command"] if command is UNSET else tuple(command)  # type: ignore[arg-type]
        if working_directory is UNSET:
            eff_wd = source["working_directory"]
        else:
            raw_wd = os.fspath(working_directory) if isinstance(working_directory, Path) else working_directory
            if isinstance(raw_wd, str) and "\x00" in raw_wd:
                raise UsageError("working_directory must not contain NUL bytes.", code="invalid_working_directory")
            base_dir = Path.cwd() if cwd is None else Path(cwd)
            eff_wd = _parse_workdir(raw_wd, base_dir=base_dir, label="working_directory")
        eff_gpus = source["requested_gpus"] if requested_gpus is UNSET else requested_gpus
        if type(eff_gpus) is not int or eff_gpus < 0:
            raise UsageError("requested_gpus must be int >= 0.", code="invalid_requested_gpus")
        if requested_cpus is UNSET:
            eff_cpus = (
                None
                if (requested_gpus is not UNSET and eff_gpus > 0)
                else (source["requested_cpus"] if eff_gpus == 0 else None)
            )
        else:
            if requested_gpus is UNSET and requested_cpus is not None:
                eff_gpus = 0
            eff_cpus = requested_cpus
        eff_lane = Lane.GPU if eff_gpus > 0 else Lane.CPU
        eff_name = source["name"] if name is UNSET else name
        if group is UNSET:
            eff_group: GroupName | None = source["group_name"]
        elif group is None:
            eff_group = None
        else:
            eff_group = GroupName(str(group))

        raw_placement_intent: Any = None
        if placement is UNSET:
            src_place: TaskPlacement = source["placement"]
            if eff_group is not None and src_place.mode is PlacementMode.GROUP:
                eff_placement: TaskPlacement | None = src_place
                raw_placement_intent = {"mode": "group", "machines": []}
            elif eff_group is None and src_place.mode is PlacementMode.GROUP:
                if submitting_machine is not None:
                    eff_placement = TaskPlacement(
                        mode=PlacementMode.MACHINES, machines=(MachineName(submitting_machine),)
                    )
                    raw_placement_intent = {"mode": "machines", "machines": ["current"]}
                else:
                    raise UsageError(
                        "Cloning a grouped task without a group requires explicit placement.",
                        code="placement_required",
                    )
            else:
                eff_placement = src_place
                raw_placement_intent = {
                    "mode": src_place.mode.value,
                    "machines": [m.value for m in src_place.machines],
                }
        else:
            eff_placement = _parse_placement_override(
                placement,  # type: ignore[arg-type]
                effective_group=eff_group,
                submitting_machine=submitting_machine,
            )
            if isinstance(placement, Mapping):
                if placement.get("mode") == "group":
                    raw_placement_intent = {"mode": "group", "machines": []}
                elif placement.get("mode") == "machines" and isinstance(placement.get("machines"), (list, tuple)):
                    raw_placement_intent = {
                        "mode": "machines",
                        "machines": sorted(str(m) for m in placement["machines"]),
                    }
            else:
                raw_placement_intent = {
                    "mode": eff_placement.mode.value,
                    "machines": [m.value for m in eff_placement.machines],
                }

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
            raw_placement_intents=(raw_placement_intent,),
            raw_worker_delta=raw_worker_delta,
            raw_expected_active_workers=raw_expected_active_workers,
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
        group_source="none" if eff_group is None else ("inherited" if group is UNSET else "cli"),
        resolve_deferred_workers=resolve_deferred_workers,
    )


__all__ = (
    "clone_task",
    "submit_tasks",
)
