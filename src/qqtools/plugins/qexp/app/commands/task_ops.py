"""Task lifecycle and queue-control command orchestration for ``qexp.app.commands``.

Provides read-only pre-collection of :class:`FrozenTaskTarget` snapshots,
CAS-checked batch mutations (cancel, retry, move, pause, resume, placement,
gather/ungather with strict zero-write ``dry_run``, and L1 dependency editing),
and post-lock projection + notification fan-out via ``CompositeProjectionSink``.
"""

from __future__ import annotations

import logging
import secrets
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ... import kernel, project
from ... import storage as _st
from ...project.dependency_graph import DependencyCycleError, DependencyEditRequest, DependencyGraphStore
from ...project.events import ProjectionSink
from ...project.gather import ArmGatherRequest, check_gather_eligibility
from ...project.queue_controls import validate_placement_for_task
from ...projections.coverage.vector import CoverageState
from ...projections.dependencies.index import read_task_depends_on_blob
from ...projections.observation import ObservationQueryStore
from ...projections.sink import ProjectionSinkImpl
from ..notifications.delivery import CompositeProjectionSink, NotificationEventSink
from ..queries._task_io import assess_claim_ownership, is_supersede_attempt_eligible
from ..queries.facade import QueryFacade
from .context import PHASE_HANDLES, resolve_target
from .models import (
    BatchMutationItem,
    BatchMutationResult,
    BatchMutationStatus,
    FrozenTaskTarget,
    OperationalError,
    RemediationStep,
    UsageError,
)

_LOG = logging.getLogger(__name__)
_GUARD_ERRORS = (
    _st.IoBoundaryViolationError,
    _st.ReadOnlyViolationError,
    _st.LockOrderViolationError,
    _st.MutationFenceError,
)
_PHASE_FILTERS: Mapping[str, str] = {
    "@queued": "queued",
    "@running": "running",
    "@blocked": "blocked",
    "@failed": "failed",
}
ALLOWED_PHASE_HANDLES_BY_COMMAND: Mapping[str, frozenset[str]] = {
    "cancel": frozenset({"@active", "@queued", "@running", "@blocked"}),
    "retry": frozenset({"@failed"}),
    "move": frozenset({"@queued"}),
    "pause": frozenset({"@queued"}),
    "resume": frozenset({"@queued"}),
    "placement_set": frozenset({"@queued"}),
    "expedite": frozenset(),
}
_DEFAULT_SCAN_LIMIT = 200


def _require_allowed_phase_handle(handle: str, operation: str, allowed: frozenset[str] | None) -> None:
    if allowed is not None and handle not in allowed:
        raise UsageError(
            f"Phase handle {handle!r} is not allowed for {operation}; allowed: {', '.join(sorted(allowed))}.",
            code="phase_handle_not_allowed",
        )


def _validate_phase_handle_allowlist(targets: Sequence[FrozenTaskTarget | kernel.TaskId | str], operation: str) -> None:
    allowed = ALLOWED_PHASE_HANDLES_BY_COMMAND.get(operation)
    for raw in targets:
        if type(raw) is str:
            trimmed = raw.strip()
            if trimmed in PHASE_HANDLES:
                _require_allowed_phase_handle(trimmed, operation, allowed)


def _no_delivery_fence() -> None:
    return None


class LateBoundProjectionSink:
    """Late-bound sink breaking the ``ProjectStore <-> ProjectionSinkImpl`` cycle."""

    __slots__ = ("_delegate",)

    def __init__(self) -> None:
        self._delegate: ProjectionSink | None = None

    def bind(self, delegate: ProjectionSink) -> None:
        self._delegate = delegate

    def on_committed_events(self, events: tuple[project.DomainEvent, ...]) -> None:
        if self._delegate is not None:
            self._delegate.on_committed_events(events)


@dataclass(frozen=True, slots=True)
class CommandStoreOptions:
    """Optional collaborator overrides shared by task and group command orchestrators."""

    actor: kernel.VerifiedActor | None = None
    runtime_root: Path | str | None = None
    project_id: kernel.ProjectId | str | None = None
    store: project.ProjectStore | None = None
    projection_sink: ProjectionSink | None = None
    delivery_fence: Callable[[], None] | None = None
    storage: _st.DurableStore | None = None


def default_cli_actor(machine_name: kernel.MachineName | str | None = None) -> kernel.VerifiedActor:
    """Build the default ``PrincipalKind.CLI`` actor for command mutations."""
    if machine_name is None:
        mach = kernel.MachineName("cli")
    elif type(machine_name) is kernel.MachineName:
        mach = machine_name
    else:
        mach = kernel.MachineName(machine_name)
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=mach)


def coerce_task_id(value: kernel.TaskId | str) -> kernel.TaskId:
    if type(value) is kernel.TaskId:
        return value
    if type(value) is str:
        try:
            return kernel.TaskId(value)
        except kernel.ValidationError as exc:
            raise UsageError(f"Invalid task ID {value!r}: {exc.message}", code="invalid_task_id") from exc
    raise UsageError(f"task_id must be TaskId or str, got {type(value).__name__}.", code="invalid_task_id")


def coerce_machine_name(value: kernel.MachineName | str) -> kernel.MachineName:
    if type(value) is kernel.MachineName:
        return value
    if type(value) is str:
        try:
            return kernel.MachineName(value)
        except kernel.ValidationError as exc:
            raise UsageError(f"Invalid machine name {value!r}: {exc.message}", code="invalid_machine_name") from exc
    raise UsageError(
        f"machine_name must be MachineName or str, got {type(value).__name__}.", code="invalid_machine_name"
    )


def _resolve_project_id_str(store: project.ProjectStore, project_id: kernel.ProjectId | str | None) -> str | None:
    if project_id is not None:
        return project_id.value if type(project_id) is kernel.ProjectId else str(project_id)
    try:
        return store.reader.read_project_identity().project_id.value
    except _GUARD_ERRORS:
        raise
    except (kernel.FailClosedError, _st.StorageError, OSError):
        return None


def build_project_store(
    shared_root: Path | str,
    *,
    actor: kernel.VerifiedActor | None = None,
    runtime_root: Path | str | None = None,
    project_id: kernel.ProjectId | str | None = None,
    storage: _st.DurableStore | None = None,
    projection_sink: ProjectionSink | None = None,
    delivery_fence: Callable[[], None] | None = None,
) -> project.ProjectStore:
    """Build a ``ProjectStore`` wired with ``CompositeProjectionSink`` for post-lock fan-out."""
    durable = _st.DurableStore() if storage is None else storage
    eff_actor = default_cli_actor() if actor is None else actor
    root_path = Path(shared_root)
    forwarder = LateBoundProjectionSink()
    store = project.ProjectStore(
        root_path,
        storage=durable,
        projection_sink=forwarder,
    )
    primary = ProjectionSinkImpl(store, default_actor=eff_actor, storage=durable, locks=store.locks)
    if projection_sink is not None:
        secondary: ProjectionSink | None = projection_sink
    elif runtime_root is not None:
        pid_str = _resolve_project_id_str(store, project_id)
        obs_store = ObservationQueryStore(
            primary.observation_index,
            reader=store.reader,
            storage=durable,
            locks=store.locks,
        )
        secondary = NotificationEventSink(
            root_path,
            Path(runtime_root),
            project_id=pid_str,
            delivery_fence=_no_delivery_fence if delivery_fence is None else delivery_fence,
            truth_reader=store.reader,
            query_store=obs_store,
            machine_name=eff_actor.machine_name.value,
        )
    else:
        secondary = None
    forwarder.bind(CompositeProjectionSink(primary, secondary) if secondary is not None else primary)
    return store


def resolve_project_store(
    shared_root: Path | str,
    opts: CommandStoreOptions,
    *,
    default_machine: kernel.MachineName | str | None = None,
) -> tuple[project.ProjectStore, kernel.VerifiedActor, _st.DurableStore]:
    """Return ``(store, actor, durable_store)`` applying defaults cleanly."""
    durable = _st.DurableStore() if opts.storage is None else opts.storage
    actor = default_cli_actor(default_machine) if opts.actor is None else opts.actor
    if opts.store is not None:
        return opts.store, actor, durable
    store = build_project_store(
        shared_root,
        actor=actor,
        runtime_root=opts.runtime_root,
        project_id=opts.project_id,
        storage=durable,
        projection_sink=opts.projection_sink,
        delivery_fence=opts.delivery_fence,
    )
    return store, actor, durable


_ACTIVATION_OK_OUTCOMES = frozenset({"started", "already_running", "handed_over"})


def invoke_post_mutation_activation(
    runtime_root: Path | str | None,
    *,
    activate: bool = True,
    activate_cb: Callable[[Path], Any] | None = None,
    allow_volatile_for_test: bool = False,
) -> tuple[bool, str | None]:
    """Trigger optional local agent activation without failing committed mutations."""
    if not activate or (activate_cb is None and runtime_root is None):
        return False, None
    rt_path = Path(runtime_root) if runtime_root is not None else Path(".")
    try:
        if activate_cb is not None:
            result = activate_cb(rt_path)
        else:
            from .activation import ensure_local_agent_active

            result = ensure_local_agent_active(rt_path, allow_volatile_for_test=allow_volatile_for_test)
        outcome = getattr(result, "outcome", None)
        if isinstance(outcome, str) and outcome not in _ACTIVATION_OK_OUTCOMES:
            err_msg = getattr(result, "error", None) or getattr(result, "message", None) or outcome
            warning = f"post-mutation activation failed: outcome={outcome} ({err_msg})"
            _LOG.warning("%s", warning)
            return False, warning
        return True, None
    except _GUARD_ERRORS:
        raise
    except Exception as exc:
        warning = f"post-mutation activation failed: {type(exc).__name__}: {exc}"
        _LOG.warning("%s", warning)
        return False, warning


def _freeze_task(
    task: project.TaskAggregate,
    *,
    shared_root: Path | None = None,
    store: Any = None,
) -> FrozenTaskTarget:
    rev = task.rev if task.rev is not None else kernel.Revision(0)
    att_id = task.current_attempt.attempt_id if task.current_attempt is not None else None
    ftok = task.active_claim.fencing_token if task.active_claim is not None else None
    group_name = task.group_name.value if task.group_name is not None else None
    failed_att_id: kernel.AttemptId | None = None
    if (
        task.phase == "failed"
        and task.current_attempt is None
        and task.last_archive_ref is not None
        and shared_root is not None
        and store is not None
    ):
        try:
            verified = project.TaskCellStore(shared_root, storage=store).verify_winning_archive_pair(
                task, ensure_durable=False
            )
            raw_aid = verified.attempt_data.get("attempt_id")
            if type(raw_aid) is str and raw_aid:
                failed_att_id = kernel.AttemptId.parse(raw_aid)
        except _GUARD_ERRORS:
            raise
        except (kernel.FailClosedError, kernel.ValidationError, _st.StorageError, OSError, ValueError, TypeError):
            # Defer authoritative fail-closed error to lock-time retry validation.
            failed_att_id = None
    summary = f"{task.name} (group={group_name})" if group_name is not None else task.name
    return FrozenTaskTarget(
        task_id=task.task_id,
        expected_task_rev=kernel.ExpectedRevision(rev),
        phase=task.phase,
        attempt_id=att_id,
        fencing_token=ftok,
        summary=summary,
        failed_attempt_id=failed_att_id,
        group_name=group_name,
    )


def _expand_phase_handle(
    handle: str, facade: QueryFacade, shared_root: Path, *, scan_limit: int
) -> tuple[FrozenTaskTarget, ...]:
    obs = facade.observation_query_store(shared_root)
    reader = facade.project_reader(shared_root)
    phases = ("queued", "running", "blocked") if handle == "@active" else (_PHASE_FILTERS[handle],)
    collected: list[FrozenTaskTarget] = []
    seen: set[kernel.TaskId] = set()
    for phase in phases:
        phase_tasks: list[project.TaskAggregate] = []
        cursor: str | None = None
        while True:
            page = obs.list_tasks(phase=phase, page_size=scan_limit, cursor=cursor)
            if page.coverage.state is not CoverageState.VERIFIED:
                raise OperationalError(
                    f"Cannot expand {handle!r} while observation coverage is {page.coverage.state.value}.",
                    code="coverage_unverified",
                    reason=page.coverage.reason,
                )
            for row in page.items:
                tid = kernel.TaskId(row.task_id)
                if tid in seen:
                    continue
                task = reader.read_task(tid, ensure_durable=False)
                if task is not None and task.phase == phase:
                    seen.add(tid)
                    phase_tasks.append(task)
            if not page.has_more:
                break
            if not page.next_cursor or page.next_cursor == cursor:
                raise OperationalError(
                    f"Pagination cursor stalled expanding {handle!r}.",
                    code="coverage_unverified",
                )
            cursor = page.next_cursor
        if phase == "queued":
            phase_tasks.sort(
                key=lambda t: (
                    t.scheduling.queue_rank if t.scheduling.queue_rank is not None else 0,
                    t.task_id.value,
                )
            )
        collected.extend(_freeze_task(task, shared_root=shared_root, store=facade.store) for task in phase_tasks)
    return tuple(collected)


def collect_frozen_targets(
    shared_root: Path | str,
    selectors: Sequence[str | kernel.TaskId],
    *,
    runtime_root: Path | str | None = None,
    project_id: kernel.ProjectId | str | None = None,
    facade: QueryFacade | None = None,
    allow_phase_handle: bool = True,
    allowed_phase_handles: frozenset[str] | None = None,
    scan_limit: int = _DEFAULT_SCAN_LIMIT,
) -> tuple[FrozenTaskTarget, ...]:
    """Read-only pre-collection of frozen task snapshots for confirmation and CAS checks."""
    if not selectors:
        raise UsageError("At least one task target selector is required.", code="empty_targets")
    root_path = Path(shared_root)
    rt_path = None if runtime_root is None else Path(runtime_root)
    qf = facade if facade is not None else QueryFacade(rt_path, shared_root=root_path, process_wide_guard=False)

    def _collect() -> tuple[FrozenTaskTarget, ...]:
        obs = qf.observation_query_store(root_path)
        reader = qf.project_reader(root_path)
        frozen: list[FrozenTaskTarget] = []
        seen: set[kernel.TaskId] = set()
        for raw_sel in selectors:
            if type(raw_sel) is kernel.TaskId:
                resolved_ids: tuple[kernel.TaskId, ...] = (raw_sel,)
            else:
                res = resolve_target(
                    raw_sel,
                    shared_root=root_path,
                    runtime_root=rt_path,
                    project_id=project_id,
                    query_store=obs,
                    storage=qf.store,
                    mode="write",
                    allow_phase_handle=allow_phase_handle,
                    allowed_phase_handles=allowed_phase_handles,
                    scan_limit=scan_limit,
                )
                if res.kind == "phase_handle" and res.phase_handle in PHASE_HANDLES:
                    for item in _expand_phase_handle(res.phase_handle, qf, root_path, scan_limit=scan_limit):
                        if item.task_id not in seen:
                            seen.add(item.task_id)
                            frozen.append(item)
                    continue
                resolved_ids = res.task_ids
            for tid in resolved_ids:
                if tid in seen:
                    continue
                task = reader.read_task(tid, ensure_durable=False)
                if task is None:
                    raise OperationalError(f"Task {tid.value} does not exist.", code="task_not_found")
                seen.add(tid)
                frozen.append(_freeze_task(task, shared_root=root_path, store=qf.store))
        return tuple(frozen)

    return qf.run_read_only(_collect)


def _normalize_targets(
    targets: Sequence[FrozenTaskTarget | kernel.TaskId | str],
) -> tuple[tuple[kernel.TaskId, FrozenTaskTarget | None], ...]:
    if not targets:
        raise UsageError("At least one task target is required.", code="empty_targets")
    out: list[tuple[kernel.TaskId, FrozenTaskTarget | None]] = []
    seen: set[kernel.TaskId] = set()
    for item in targets:
        tid, frozen = (item.task_id, item) if isinstance(item, FrozenTaskTarget) else (coerce_task_id(item), None)
        if tid not in seen:
            seen.add(tid)
            out.append((tid, frozen))
    return tuple(out)


def _check_frozen_drift(
    store: project.ProjectStore, tid: kernel.TaskId, frozen: FrozenTaskTarget | None
) -> tuple[project.TaskAggregate | None, BatchMutationItem | None]:
    current = store.reader.read_task(tid, ensure_durable=True)
    if current is None:
        return None, BatchMutationItem(
            tid,
            "not_found",
            f"Task {tid.value} does not exist.",
            kernel.ReasonRef("task", "not_found"),
            None if frozen is None else frozen.expected_task_rev,
        )
    if frozen is not None:
        cur_rev = current.rev if current.rev is not None else kernel.Revision(0)
        if cur_rev != frozen.expected_task_rev.value or current.phase != frozen.phase:
            return current, BatchMutationItem(
                tid,
                "conflict",
                f"Task {tid.value} changed since freeze (expected rev={frozen.expected_task_rev.value.value} phase={frozen.phase}, actual rev={cur_rev.value} phase={current.phase}).",
                kernel.ReasonRef("task", "concurrent_state_drift"),
                frozen.expected_task_rev,
                cur_rev,
            )
        if frozen.attempt_id is not None or current.current_attempt is not None:
            actual_aid = None if current.current_attempt is None else current.current_attempt.attempt_id
            if actual_aid != frozen.attempt_id:
                exp_label = None if frozen.attempt_id is None else frozen.attempt_id.value
                act_label = None if actual_aid is None else actual_aid.value
                return current, BatchMutationItem(
                    tid,
                    "conflict",
                    f"Task {tid.value} attempt changed since freeze (expected {exp_label}, actual {act_label}).",
                    kernel.ReasonRef("task", "concurrent_state_drift"),
                    frozen.expected_task_rev,
                    cur_rev,
                )
    return current, None


def _summarize_batch(
    operation: str, items: Sequence[BatchMutationItem], *, warning: str | None = None, aborted: bool = False
) -> BatchMutationResult:
    applied = sum(1 for item in items if item.status == "applied")
    skipped = sum(1 for item in items if item.status == "skipped")
    conflict = sum(1 for item in items if item.status == "conflict")
    failed = sum(1 for item in items if item.status in {"failed", "not_found"})
    summary = f"{operation}: applied={applied} skipped={skipped} conflict={conflict} failed={failed}"
    if warning:
        summary = f"{summary} ({warning})"
    return BatchMutationResult(
        operation, tuple(items), len(items), applied, skipped, failed, conflict, aborted, summary
    )


def _error_item(
    tid: kernel.TaskId, exc: BaseException, default_code: str, exp_rev: kernel.ExpectedRevision | None
) -> BatchMutationItem:
    status: BatchMutationStatus = (
        "conflict"
        if isinstance(exc, kernel.ConflictError)
        else ("not_found" if getattr(exc, "code", "") in {"task_not_found", "task_cleaned"} else "failed")
    )
    raw_reason = getattr(exc, "reason", None)
    if isinstance(raw_reason, kernel.ReasonRef):
        reason = raw_reason
    else:
        code = getattr(exc, "code", None)
        reason = kernel.ReasonRef("task", code.lower() if type(code) is str and code else default_code)
    return BatchMutationItem(tid, status, str(exc), reason, exp_rev)


def _run_item_batch(
    operation: str,
    shared_root: Path | str,
    targets: Sequence[FrozenTaskTarget | kernel.TaskId | str],
    step_fn: Callable[
        [project.ProjectStore, kernel.VerifiedActor, kernel.TaskId, FrozenTaskTarget | None, project.TaskAggregate],
        BatchMutationItem,
    ],
    *,
    options: CommandStoreOptions,
    check_drift: bool = True,
    default_error_code: str = "mutation_failed",
    default_machine: kernel.MachineName | str | None = None,
    activate: bool = False,
    activate_cb: Callable[[Path], Any] | None = None,
    allow_volatile_for_test: bool = False,
) -> BatchMutationResult:
    pstore, actor, _ = resolve_project_store(shared_root, options, default_machine=default_machine)
    items: list[BatchMutationItem] = []
    for tid, frozen in _normalize_targets(targets):
        exp_rev = None if frozen is None else frozen.expected_task_rev
        try:
            if check_drift:
                current, drift = _check_frozen_drift(pstore, tid, frozen)
                if drift is not None or current is None:
                    if drift is not None:
                        items.append(drift)
                    continue
            else:
                current = pstore.reader.read_task(tid, ensure_durable=True)
                if current is None:
                    items.append(
                        BatchMutationItem(
                            tid,
                            "not_found",
                            f"Task {tid.value} does not exist.",
                            kernel.ReasonRef("task", "not_found"),
                            exp_rev,
                        )
                    )
                    continue
            items.append(step_fn(pstore, actor, tid, frozen, current))
        except _GUARD_ERRORS:
            raise
        except (kernel.QexpError, _st.StorageError, OSError) as exc:
            items.append(_error_item(tid, exc, default_error_code, exp_rev))
    warning: str | None = None
    if activate and any(item.status == "applied" for item in items):
        _, warning = invoke_post_mutation_activation(
            options.runtime_root,
            activate=True,
            activate_cb=activate_cb,
            allow_volatile_for_test=allow_volatile_for_test,
        )
    return _summarize_batch(operation, items, warning=warning)


def _coerce_optional_attempt_id(value: kernel.AttemptId | str | None) -> kernel.AttemptId | None:
    if value is None:
        return None
    if type(value) is kernel.AttemptId:
        return value
    try:
        return kernel.AttemptId.parse(value)
    except kernel.ValidationError as exc:
        raise UsageError(
            f"Invalid --supersede-attempt ID {value!r}: {exc.message}",
            code="invalid_attempt_id",
        ) from exc


def _check_expected_active_attempt(
    tid: kernel.TaskId,
    cur: project.TaskAggregate,
    expected_aid: kernel.AttemptId,
    exp_rev: kernel.ExpectedRevision | None,
) -> BatchMutationItem | None:
    if cur.current_attempt is None or cur.active_claim is None:
        return BatchMutationItem(
            tid,
            "conflict",
            f"Task {tid.value} has no active claim matching attempt {expected_aid.value}.",
            kernel.ReasonRef("task", "attempt_mismatch"),
            exp_rev,
            cur.rev,
        )
    if cur.current_attempt.attempt_id != expected_aid:
        return BatchMutationItem(
            tid,
            "conflict",
            f"Active attempt {cur.current_attempt.attempt_id.value} does not match expected {expected_aid.value}.",
            kernel.ReasonRef("task", "attempt_mismatch"),
            exp_rev,
            cur.rev,
        )
    return None


SUPERSEDE_DUPLICATE_WARNING: Mapping[str, str] = {
    "code": "duplicate_execution_warning",
    "message": (
        "Superseding an active attempt may leave the previous execution running "
        "and writing external outputs (duplicate execution risk)."
    ),
}


def _execute_supersede_step(
    ps: project.ProjectStore,
    act: kernel.VerifiedActor,
    tid: kernel.TaskId,
    cur: project.TaskAggregate,
    *,
    target_aid: kernel.AttemptId,
    exp_rev: kernel.ExpectedRevision | None,
    target_phase: Literal["queued", "cancelled"],
    reason: str,
    applied_message: Callable[[str], str],
    include_reason_detail: bool = False,
) -> BatchMutationItem:
    assert cur.active_claim is not None
    outcome = ps.supersede_active_attempt(
        project.SupersedeRequest(
            task_id=tid,
            expected_attempt_id=target_aid,
            expected_fencing_token=cur.active_claim.fencing_token,
            expected_rev=exp_rev,
            target_phase=target_phase,
            reason=reason,
        ),
        actor=act,
    )
    if outcome.status in {"superseded", "replayed"}:
        details: dict[str, Any] = {
            "mode": "supersede_attempt",
            "attempt_id": target_aid.value,
            "status": outcome.status,
            "duplicate_execution_warning": True,
            "warning": SUPERSEDE_DUPLICATE_WARNING["message"],
        }
        if include_reason_detail:
            details["reason"] = reason
        return BatchMutationItem(
            tid,
            "applied",
            applied_message(outcome.status),
            None,
            exp_rev,
            outcome.task.rev if outcome.task is not None else None,
            details,
        )
    return BatchMutationItem(
        tid,
        "conflict" if outcome.status == "lost" else "failed",
        f"Supersede for {tid.value} returned {outcome.status}.",
        outcome.reason or kernel.ReasonRef("task", f"supersede_{outcome.status}"),
        exp_rev,
    )


def cancel_tasks(
    shared_root: Path | str,
    targets: Sequence[FrozenTaskTarget | kernel.TaskId | str],
    *,
    supersede_attempt: bool = False,
    supersede_attempt_id: kernel.AttemptId | str | None = None,
    terminate_running: bool = True,
    reason: str = "cancelled_by_cli",
    options: CommandStoreOptions | None = None,
    actor: kernel.VerifiedActor | None = None,
    runtime_root: Path | str | None = None,
    store: project.ProjectStore | None = None,
    projection_sink: ProjectionSink | None = None,
) -> BatchMutationResult:
    """Cancel frozen targets via ``ProjectStore.cancel_task`` or ``supersede_active_attempt``."""
    _validate_phase_handle_allowlist(targets, "cancel")
    opts = options or CommandStoreOptions(
        actor=actor, runtime_root=runtime_root, store=store, projection_sink=projection_sink
    )
    expected_aid = _coerce_optional_attempt_id(supersede_attempt_id)

    def _step(
        ps: project.ProjectStore,
        act: kernel.VerifiedActor,
        tid: kernel.TaskId,
        frozen: FrozenTaskTarget | None,
        cur: project.TaskAggregate,
    ) -> BatchMutationItem:
        exp_rev = None if frozen is None else frozen.expected_task_rev
        if cur.phase in kernel.TERMINAL_TASK_PHASES:
            return BatchMutationItem(
                tid,
                "skipped",
                f"Task {tid.value} is already terminal ({cur.phase}).",
                kernel.ReasonRef("task", "already_terminal"),
                exp_rev,
                cur.rev,
            )
        if expected_aid is not None:
            mismatch = _check_expected_active_attempt(tid, cur, expected_aid, exp_rev)
            if mismatch is not None:
                return mismatch
        if (
            (expected_aid is not None or supersede_attempt)
            and cur.current_attempt is not None
            and cur.active_claim is not None
        ):
            target_aid = expected_aid if expected_aid is not None else cur.current_attempt.attempt_id
            return _execute_supersede_step(
                ps,
                act,
                tid,
                cur,
                target_aid=target_aid,
                exp_rev=exp_rev,
                target_phase="cancelled",
                reason=reason,
                applied_message=lambda st: f"Superseded attempt {target_aid.value} for {tid.value} ({st}).",
                include_reason_detail=True,
            )
        updated = ps.cancel_task(
            tid,
            terminate_running=terminate_running,
            actor=act,
            expected_rev=exp_rev,
            expected_phase=None if frozen is None else frozen.phase,
        )
        pending_termination = updated.phase != "cancelled"
        details: dict[str, Any] = {
            "phase": updated.phase,
            "terminate_running": terminate_running,
            "reason": reason,
            "pending_termination": pending_termination,
        }
        if pending_termination:
            ownership = assess_claim_ownership(ps.reader, updated)
            if ownership is not None:
                details["ownership_observation"] = ownership.to_dict()
                if ownership.unsupervised:
                    details["unsupervised_claim"] = True
                    if is_supersede_attempt_eligible(updated, ownership) and ownership.attempt_id is not None:
                        details["unsupervised_attempt_id"] = ownership.attempt_id
            msg = f"Pending termination: {tid.value} ({updated.phase})."
        else:
            msg = f"Cancelled {tid.value} (phase={updated.phase})."
        return BatchMutationItem(
            tid,
            "applied",
            msg,
            None,
            exp_rev,
            updated.rev,
            details,
        )

    return _run_item_batch("cancel", shared_root, targets, _step, options=opts, default_error_code="cancel_failed")


def retry_tasks(
    shared_root: Path | str,
    targets: Sequence[FrozenTaskTarget | kernel.TaskId | str],
    *,
    supersede_attempt_id: kernel.AttemptId | str | None = None,
    activate: bool = True,
    activate_cb: Callable[[Path], Any] | None = None,
    allow_volatile_for_test: bool = False,
    options: CommandStoreOptions | None = None,
    actor: kernel.VerifiedActor | None = None,
    runtime_root: Path | str | None = None,
    store: project.ProjectStore | None = None,
    projection_sink: ProjectionSink | None = None,
) -> BatchMutationResult:
    """Retry terminal failed tasks (or supersede one exact active attempt) and optionally activate."""
    _validate_phase_handle_allowlist(targets, "retry")
    opts = options or CommandStoreOptions(
        actor=actor, runtime_root=runtime_root, store=store, projection_sink=projection_sink
    )
    expected_aid = _coerce_optional_attempt_id(supersede_attempt_id)

    def _step(
        ps: project.ProjectStore,
        act: kernel.VerifiedActor,
        tid: kernel.TaskId,
        frozen: FrozenTaskTarget | None,
        cur: project.TaskAggregate,
    ) -> BatchMutationItem:
        exp_rev = None if frozen is None else frozen.expected_task_rev
        if expected_aid is not None:
            mismatch = _check_expected_active_attempt(tid, cur, expected_aid, exp_rev)
            if mismatch is not None:
                return mismatch
            return _execute_supersede_step(
                ps,
                act,
                tid,
                cur,
                target_aid=expected_aid,
                exp_rev=exp_rev,
                target_phase="queued",
                reason="retry_supersede",
                applied_message=lambda st: f"Superseded attempt {expected_aid.value} and requeued {tid.value} ({st}).",
            )
        updated = ps.retry_task(
            tid,
            actor=act,
            expected_rev=exp_rev,
            expected_phase=None if frozen is None else frozen.phase,
            expected_failed_attempt_id=None if frozen is None else frozen.failed_attempt_id,
            expected_group_name=None if frozen is None else frozen.group_name,
        )
        return BatchMutationItem(
            tid,
            "applied",
            f"Retried {tid.value} (phase={updated.phase}).",
            None,
            exp_rev,
            updated.rev,
            {"phase": updated.phase},
        )

    return _run_item_batch(
        "retry",
        shared_root,
        targets,
        _step,
        options=opts,
        default_error_code="retry_failed",
        activate=activate,
        activate_cb=activate_cb,
        allow_volatile_for_test=allow_volatile_for_test,
    )


def _run_queue_control(
    operation: str,
    shared_root: Path | str,
    targets: Sequence[FrozenTaskTarget | kernel.TaskId | str],
    invoke: Callable[
        [
            project.ProjectStore,
            tuple[kernel.TaskId, ...],
            kernel.VerifiedActor,
            Mapping[kernel.TaskId, kernel.ExpectedRevision],
        ],
        project.QueueControlEnvelope,
    ],
    *,
    options: CommandStoreOptions,
    activate: bool = False,
    activate_cb: Callable[[Path], Any] | None = None,
    allow_volatile_for_test: bool = False,
) -> BatchMutationResult:
    pstore, actor, _ = resolve_project_store(shared_root, options)
    normalized = _normalize_targets(targets)
    frozen_by_id = dict(normalized)
    expected_revs = {tid: frozen.expected_task_rev for tid, frozen in normalized if frozen is not None}
    envelope = invoke(pstore, tuple(tid for tid, _ in normalized), actor, expected_revs)
    warning: str | None = None
    if activate and envelope.updated_count > 0:
        _, warning = invoke_post_mutation_activation(
            options.runtime_root,
            activate=True,
            activate_cb=activate_cb,
            allow_volatile_for_test=allow_volatile_for_test,
        )
    items: list[BatchMutationItem] = []
    for entry in envelope.items:
        if entry.status == "updated":
            status: BatchMutationStatus = "applied"
        elif entry.status == "unchanged":
            status = "skipped"
        elif entry.detail == "concurrent_state_drift":
            status = "conflict"
        else:
            status = "failed"
        details: dict[str, Any] = {}
        if entry.queue_rank is not None:
            details["queue_rank"] = entry.queue_rank
        if entry.paused is not None:
            details["paused"] = entry.paused
        if entry.expedited is not None:
            details["expedited"] = entry.expedited
        if entry.placement is not None:
            details["placement_mode"] = entry.placement.mode.value
            details["placement_machines"] = [m.value for m in entry.placement.machines]
        frozen = frozen_by_id.get(entry.task_id)
        items.append(
            BatchMutationItem(
                entry.task_id,
                status,
                entry.detail or entry.status,
                entry.reason,
                None if frozen is None else frozen.expected_task_rev,
                entry.task_rev,
                details,
            )
        )
    return _summarize_batch(operation, items, warning=warning)


def _dry_run_queue_control(
    operation: str,
    shared_root: Path | str,
    targets: Sequence[FrozenTaskTarget | kernel.TaskId | str],
    *,
    opts: CommandStoreOptions,
    placement: kernel.TaskPlacement | None = None,
    expedited: bool | None = None,
) -> BatchMutationResult:
    rt = None if opts.runtime_root is None else Path(opts.runtime_root)
    root = Path(shared_root)
    with _st.read_only_guard(f"{operation}_dry_run", process_wide=False):
        reader = QueryFacade(rt, shared_root=root, process_wide_guard=False, store=opts.storage).project_reader(root)
        items: list[BatchMutationItem] = []
        for raw in targets:
            tid = raw.task_id if isinstance(raw, FrozenTaskTarget) else coerce_task_id(raw)
            task = reader.read_task(tid, ensure_durable=False)
            if task is None:
                items.append(BatchMutationItem(tid.value, "failed", message="Task not found (dry-run)."))
                continue
            if task.phase != "queued" or task.active_claim is not None:
                items.append(
                    BatchMutationItem(
                        tid.value,
                        "skipped",
                        message=f"Task is in phase {task.phase!r} (dry-run).",
                    )
                )
                continue
            if operation == "pause" and task.scheduling.paused:
                items.append(BatchMutationItem(tid.value, "skipped", message="Task is already paused (dry-run)."))
                continue
            if operation == "resume" and not task.scheduling.paused:
                items.append(BatchMutationItem(tid.value, "skipped", message="Task is not paused (dry-run)."))
                continue
            if operation == "expedite" and expedited is not None:
                if task.submission_op_id is not None:
                    manifest = reader.read_submission_manifest(task.submission_op_id, ensure_durable=False)
                    if manifest is None or manifest.state != "COMMITTED":
                        items.append(
                            BatchMutationItem(
                                tid.value,
                                "skipped",
                                message="Submission is not committed (dry-run).",
                                reason=kernel.ReasonRef("task", "submission_uncommitted"),
                            )
                        )
                        continue
                if task.scheduling.expedited is expedited:
                    msg = "Task is already expedited (dry-run)." if expedited else "Task is not expedited (dry-run)."
                    items.append(BatchMutationItem(tid.value, "skipped", message=msg))
                    continue
            if operation == "placement_set" and placement is not None:
                group = (
                    reader.read_group(task.group_name, ensure_durable=False) if task.group_name is not None else None
                )
                placement_rej = validate_placement_for_task(
                    task,
                    placement,
                    group,
                    registration_reader=lambda m: reader.read_machine_registration(m, ensure_durable=False),
                )
                if placement_rej is not None:
                    items.append(
                        BatchMutationItem(
                            tid.value,
                            "failed",
                            reason=placement_rej.reason,
                            message=f"{placement_rej.detail or 'invalid_placement'} (dry-run).",
                        )
                    )
                    continue
                if task.placement == placement:
                    items.append(BatchMutationItem(tid.value, "skipped", message="Placement unchanged (dry-run)."))
                    continue
            msg = f"Would apply {operation} (dry-run)."
            details: dict[str, Any] = {"dry_run": True}
            if operation == "expedite" and expedited is not None:
                msg = f"Would {'set' if expedited else 'clear'} expedited flag (dry-run)."
                details["expedited"] = expedited
            items.append(BatchMutationItem(tid.value, "dry_run", message=msg, details=details))
    return _summarize_batch(operation, items)


def move_tasks(
    shared_root: Path | str,
    targets: Sequence[FrozenTaskTarget | kernel.TaskId | str],
    *,
    position: Literal["front", "back"],
    dry_run: bool = False,
    options: CommandStoreOptions | None = None,
    actor: kernel.VerifiedActor | None = None,
    store: project.ProjectStore | None = None,
) -> BatchMutationResult:
    """Move queued unclaimed tasks to the ``front`` or ``back`` of the queue."""
    _validate_phase_handle_allowlist(targets, "move")
    if position not in {"front", "back"}:
        raise UsageError(f"position must be 'front' or 'back', got {position!r}.", code="invalid_position")
    opts = options or CommandStoreOptions(actor=actor, store=store)
    if dry_run:
        return _dry_run_queue_control(f"move:{position}", shared_root, targets, opts=opts)
    return _run_queue_control(
        f"move:{position}",
        shared_root,
        targets,
        lambda ps, tids, act, revs: ps.move_tasks(tids, position=position, actor=act, expected_revs=revs or None),
        options=opts,
    )


def pause_tasks(
    shared_root: Path | str,
    targets: Sequence[FrozenTaskTarget | kernel.TaskId | str],
    *,
    dry_run: bool = False,
    options: CommandStoreOptions | None = None,
    actor: kernel.VerifiedActor | None = None,
    store: project.ProjectStore | None = None,
) -> BatchMutationResult:
    """Pause eligible queued unclaimed tasks."""
    _validate_phase_handle_allowlist(targets, "pause")
    opts = options or CommandStoreOptions(actor=actor, store=store)
    if dry_run:
        return _dry_run_queue_control("pause", shared_root, targets, opts=opts)
    return _run_queue_control(
        "pause",
        shared_root,
        targets,
        lambda ps, tids, act, revs: ps.pause_tasks(tids, actor=act, expected_revs=revs or None),
        options=opts,
    )


def resume_tasks(
    shared_root: Path | str,
    targets: Sequence[FrozenTaskTarget | kernel.TaskId | str],
    *,
    dry_run: bool = False,
    activate: bool = True,
    activate_cb: Callable[[Path], Any] | None = None,
    allow_volatile_for_test: bool = False,
    options: CommandStoreOptions | None = None,
    actor: kernel.VerifiedActor | None = None,
    runtime_root: Path | str | None = None,
    store: project.ProjectStore | None = None,
) -> BatchMutationResult:
    """Resume paused queued tasks and optionally activate the local agent."""
    _validate_phase_handle_allowlist(targets, "resume")
    opts = options or CommandStoreOptions(actor=actor, runtime_root=runtime_root, store=store)
    if dry_run:
        return _dry_run_queue_control("resume", shared_root, targets, opts=opts)
    return _run_queue_control(
        "resume",
        shared_root,
        targets,
        lambda ps, tids, act, revs: ps.resume_tasks(tids, actor=act, expected_revs=revs or None),
        options=opts,
        activate=activate,
        activate_cb=activate_cb,
        allow_volatile_for_test=allow_volatile_for_test,
    )


def expedite_tasks(
    shared_root: Path | str,
    targets: Sequence[FrozenTaskTarget | kernel.TaskId | str],
    *,
    expedited: bool = True,
    dry_run: bool = False,
    activate: bool = True,
    activate_cb: Callable[[Path], Any] | None = None,
    allow_volatile_for_test: bool = False,
    options: CommandStoreOptions | None = None,
    actor: kernel.VerifiedActor | None = None,
    runtime_root: Path | str | None = None,
    store: project.ProjectStore | None = None,
) -> BatchMutationResult:
    """Set or clear the single-task ``expedited`` flag on queued committed tasks."""
    _validate_phase_handle_allowlist(targets, "expedite")
    try:
        flag = kernel.require_strict_bool(expedited, "expedited")
    except kernel.ValidationError as exc:
        raise UsageError(exc.message, code=exc.code) from exc
    opts = options or CommandStoreOptions(actor=actor, runtime_root=runtime_root, store=store)
    if dry_run:
        return _dry_run_queue_control("expedite", shared_root, targets, opts=opts, expedited=flag)
    return _run_queue_control(
        "expedite",
        shared_root,
        targets,
        lambda ps, tids, act, revs: ps.expedite_tasks(tids, expedited=flag, actor=act, expected_revs=revs or None),
        options=opts,
        activate=activate and flag,
        activate_cb=activate_cb,
        allow_volatile_for_test=allow_volatile_for_test,
    )


def set_task_placement(
    shared_root: Path | str,
    target: FrozenTaskTarget | kernel.TaskId | str,
    placement: kernel.TaskPlacement,
    *,
    dry_run: bool = False,
    options: CommandStoreOptions | None = None,
    actor: kernel.VerifiedActor | None = None,
    store: project.ProjectStore | None = None,
) -> BatchMutationResult:
    """Update placement constraints for one queued unclaimed task."""
    _validate_phase_handle_allowlist((target,), "placement_set")
    if not isinstance(placement, kernel.TaskPlacement):
        raise UsageError("placement must be a kernel.TaskPlacement.", code="invalid_placement")
    opts = options or CommandStoreOptions(actor=actor, store=store)
    if dry_run:
        return _dry_run_queue_control("placement_set", shared_root, (target,), opts=opts, placement=placement)
    return _run_queue_control(
        "placement_set",
        shared_root,
        (target,),
        lambda ps, tids, act, revs: ps.set_task_placement(
            tids[0], placement, actor=act, expected_rev=revs.get(tids[0])
        ),
        options=opts,
    )


def _preserved_placement_details(task: project.TaskAggregate) -> dict[str, Any]:
    return {
        "preserved_placement_mode": task.placement.mode.value,
        "preserved_placement_machines": [m.value for m in task.placement.machines],
    }


def _gather_dry_run_details(
    machine: kernel.MachineName,
    slot_phase: str | None,
    placement_details: Mapping[str, Any],
    **extra: Any,
) -> dict[str, Any]:
    return {
        "dry_run": True,
        "machine_name": machine.value,
        "target_machine": machine.value,
        "worker": machine.value,
        "slot_phase": slot_phase,
        **placement_details,
        **extra,
    }


def _dry_run_gather(
    operation: str,
    shared_root: Path,
    targets: Sequence[FrozenTaskTarget | kernel.TaskId | str],
    *,
    opts: CommandStoreOptions,
    machine: kernel.MachineName | None = None,
    replace_existing: bool = False,
) -> BatchMutationResult:
    rt = None if opts.runtime_root is None else Path(opts.runtime_root)
    with _st.read_only_guard(f"{operation}_dry_run", process_wide=False):
        reader = QueryFacade(rt, shared_root=shared_root, process_wide_guard=False, store=opts.storage).project_reader(
            shared_root
        )
        slot = reader.read_gather_slot(machine, ensure_durable=False) if machine is not None else None
        slot_phase = slot.phase if slot is not None else None
        reg = reader.read_machine_registration(machine, ensure_durable=False) if machine is not None else None
        reg_ok = reg is not None and reg.status == "eligible"
        items: list[BatchMutationItem] = []
        for raw in targets:
            tid = raw.task_id if isinstance(raw, FrozenTaskTarget) else coerce_task_id(raw)
            task = reader.read_task(tid, ensure_durable=False)
            if task is None:
                items.append(
                    BatchMutationItem(
                        tid,
                        "not_found",
                        f"Task {tid.value} does not exist.",
                        kernel.ReasonRef("task", "not_found"),
                        details={"dry_run": True},
                    )
                )
            elif machine is not None:
                assert slot is not None
                placement_details = _preserved_placement_details(task)
                same_active = (
                    slot.phase == "ACTIVE"
                    and slot.active_target is not None
                    and slot.active_target.task_id == tid
                    and not replace_existing
                )
                slot_conflict = slot.phase == "ARMING" or (
                    slot.phase == "ACTIVE" and not replace_existing and not same_active
                )
                if not reg_ok:
                    items.append(
                        BatchMutationItem(
                            tid,
                            "failed",
                            f"Machine {machine.value} is not eligible for gather.",
                            kernel.ReasonRef("gather", "machine_not_eligible"),
                            expected_rev=kernel.ExpectedRevision(task.rev) if task.rev is not None else None,
                            details=_gather_dry_run_details(machine, slot_phase, placement_details, eligible=False),
                        )
                    )
                elif slot_conflict:
                    items.append(
                        BatchMutationItem(
                            tid,
                            "conflict",
                            f"Gather slot on {machine.value} is already occupied (phase={slot_phase}).",
                            kernel.ReasonRef("gather", "slot_occupied"),
                            expected_rev=kernel.ExpectedRevision(task.rev) if task.rev is not None else None,
                            details=_gather_dry_run_details(machine, slot_phase, placement_details, eligible=False),
                        )
                    )
                elif same_active:
                    items.append(
                        BatchMutationItem(
                            tid,
                            "skipped",
                            f"Gather noop on {machine.value} (already active for {tid.value}).",
                            expected_rev=kernel.ExpectedRevision(task.rev) if task.rev is not None else None,
                            details=_gather_dry_run_details(
                                machine, slot_phase, placement_details, gather_status="noop"
                            ),
                        )
                    )
                else:
                    group = (
                        reader.read_group(task.group_name, ensure_durable=False)
                        if task.group_name is not None
                        else None
                    )
                    eligible, rej_reason = check_gather_eligibility(
                        task, has_tombstone=False, machine_name=machine, group=group
                    )
                    if not eligible:
                        items.append(
                            BatchMutationItem(
                                tid,
                                "failed",
                                f"Task {tid.value} is not eligible for gather on {machine.value}.",
                                rej_reason,
                                expected_rev=kernel.ExpectedRevision(task.rev) if task.rev is not None else None,
                                details=_gather_dry_run_details(machine, slot_phase, placement_details, eligible=False),
                            )
                        )
                    else:
                        items.append(
                            BatchMutationItem(
                                tid,
                                "skipped",
                                f"Would arm gather on {machine.value} (slot_phase={slot_phase}).",
                                expected_rev=kernel.ExpectedRevision(task.rev) if task.rev is not None else None,
                                details=_gather_dry_run_details(
                                    machine,
                                    slot_phase,
                                    placement_details,
                                    replace_existing=replace_existing,
                                    eligible=True,
                                ),
                            )
                        )
            else:
                cur_mach = task.scheduling.gather.target_machine.value if task.scheduling.gather is not None else None
                ungather_details: dict[str, Any] = {
                    "dry_run": True,
                    "current_target_machine": cur_mach,
                    "eligible": cur_mach is not None,
                    **_preserved_placement_details(task),
                }
                if cur_mach is not None:
                    ungather_details["target_machine"] = cur_mach
                    ungather_details["worker"] = cur_mach
                items.append(
                    BatchMutationItem(
                        tid,
                        "skipped",
                        f"Would ungather {tid.value} (current={cur_mach}).",
                        expected_rev=kernel.ExpectedRevision(task.rev) if task.rev is not None else None,
                        details=ungather_details,
                    )
                )
        return _summarize_batch(f"{operation}:dry_run", items)


def _gather_outcome_status(raw_status: str, *, applied_values: frozenset[str]) -> BatchMutationStatus:
    if raw_status in applied_values:
        return "applied"
    if raw_status == "noop":
        return "skipped"
    if raw_status in {"conflict", "not_found"}:
        return raw_status  # type: ignore[return-value]
    return "failed"


def gather_tasks(
    shared_root: Path | str,
    targets: Sequence[FrozenTaskTarget | kernel.TaskId | str],
    *,
    machine_name: kernel.MachineName | str,
    dry_run: bool = False,
    replace_existing: bool = False,
    options: CommandStoreOptions | None = None,
    actor: kernel.VerifiedActor | None = None,
    store: project.ProjectStore | None = None,
) -> BatchMutationResult:
    """Arm gather reservation for target tasks; ``dry_run=True`` has zero write side effects."""
    mach = coerce_machine_name(machine_name)
    opts = options or CommandStoreOptions(actor=actor, store=store)
    if dry_run:
        return _dry_run_gather(
            "gather", Path(shared_root), targets, opts=opts, machine=mach, replace_existing=replace_existing
        )

    def _step(
        ps: project.ProjectStore,
        act: kernel.VerifiedActor,
        tid: kernel.TaskId,
        frozen: FrozenTaskTarget | None,
        cur: project.TaskAggregate,
    ) -> BatchMutationItem:
        exp_rev = None if frozen is None else frozen.expected_task_rev
        out = ps.arm_gather(
            ArmGatherRequest(
                machine_name=mach,
                task_id=tid,
                replace_existing=replace_existing,
                expected_rev=exp_rev,
            ),
            actor=act,
        )
        src_task = out.task if out.task is not None else cur
        return BatchMutationItem(
            tid,
            _gather_outcome_status(out.status, applied_values=frozenset({"armed"})),
            f"Gather {out.status} on {mach.value}.",
            out.reason,
            exp_rev,
            out.task.rev if out.task else None,
            {
                "machine_name": mach.value,
                "target_machine": mach.value,
                "worker": mach.value,
                "gather_status": out.status,
                **_preserved_placement_details(src_task),
            },
        )

    return _run_item_batch(
        "gather",
        shared_root,
        targets,
        _step,
        options=opts,
        check_drift=False,
        default_error_code="gather_failed",
        default_machine=mach,
    )


def ungather_tasks(
    shared_root: Path | str,
    targets: Sequence[FrozenTaskTarget | kernel.TaskId | str],
    *,
    dry_run: bool = False,
    options: CommandStoreOptions | None = None,
    actor: kernel.VerifiedActor | None = None,
    store: project.ProjectStore | None = None,
) -> BatchMutationResult:
    """Release gather reservation for target tasks; ``dry_run=True`` has zero write side effects."""
    opts = options or CommandStoreOptions(actor=actor, store=store)
    if dry_run:
        return _dry_run_gather("ungather", Path(shared_root), targets, opts=opts)

    def _step(
        ps: project.ProjectStore,
        act: kernel.VerifiedActor,
        tid: kernel.TaskId,
        frozen: FrozenTaskTarget | None,
        cur: project.TaskAggregate,
    ) -> BatchMutationItem:
        exp_rev = None if frozen is None else frozen.expected_task_rev
        out = ps.ungather(tid, actor=act, expected_rev=exp_rev)
        src_task = out.task if out.task is not None else cur
        prev_mach = cur.scheduling.gather.target_machine.value if cur.scheduling.gather is not None else None
        details: dict[str, Any] = {
            "gather_status": out.status,
            **_preserved_placement_details(src_task),
        }
        if prev_mach is not None:
            details["target_machine"] = prev_mach
            details["worker"] = prev_mach
        return BatchMutationItem(
            tid,
            _gather_outcome_status(out.status, applied_values=frozenset({"ungathered", "cleared"})),
            f"Ungather {out.status} for {tid.value}.",
            out.reason,
            exp_rev,
            out.task.rev if out.task else None,
            details,
        )

    return _run_item_batch(
        "ungather", shared_root, targets, _step, options=opts, check_drift=False, default_error_code="ungather_failed"
    )


def edit_task_dependencies(
    shared_root: Path | str,
    task_id: kernel.TaskId | str,
    dependency_ids: Sequence[kernel.TaskId | str],
    *,
    mode: Literal["replace", "add", "remove"] = "replace",
    expected_graph_rev: kernel.ExpectedRevision | None = None,
    options: CommandStoreOptions | None = None,
    actor: kernel.VerifiedActor | None = None,
    store: project.ProjectStore | None = None,
) -> project.DependencyGraphDecision:
    """Edit prerequisites via L1 ``ProjectStore.edit_dependencies`` (CAS-enforced DAG)."""
    if mode not in {"replace", "add", "remove"}:
        raise UsageError(f"mode must be 'replace', 'add', or 'remove', got {mode!r}.", code="invalid_dep_mode")
    tid = coerce_task_id(task_id)
    delta_ids = tuple(coerce_task_id(dep) for dep in dependency_ids)
    opts = options or CommandStoreOptions(actor=actor, store=store)
    pstore, eff_actor, durable = resolve_project_store(shared_root, opts)
    identity = pstore.reader.read_project_identity()
    dep_store = DependencyGraphStore(
        pstore.layout, project_id=identity.project_id, storage_store=durable, locks=pstore.locks
    )
    max_attempts = 1 if (mode == "replace" or expected_graph_rev is not None) else 4
    last_conflict: Exception | None = None
    for _ in range(max_attempts):
        if mode == "replace":
            next_deps = tuple(sorted(set(delta_ids)))
            eff_exp_rev = expected_graph_rev
        else:
            if pstore.reader.read_task(tid, ensure_durable=True) is None:
                raise OperationalError(f"Task {tid.value} does not exist.", code="task_not_found")
            graph_snap = dep_store.read_dependency_graph(ensure_durable=True)
            all_edges = dep_store.read_all_edges(graph_snap, ensure_durable=True)
            current_deps = set(all_edges.get(tid.value, ()))
            if mode == "add":
                current_deps.update(delta_ids)
            else:
                current_deps.difference_update(delta_ids)
            next_deps = tuple(sorted(current_deps))
            eff_exp_rev = (
                expected_graph_rev
                if expected_graph_rev is not None
                else kernel.ExpectedRevision(kernel.Revision(graph_snap.graph_rev))
            )
        tx_id = kernel.TxId(f"cli-deps-{mode}-{secrets.token_hex(8)}")
        try:
            return pstore.edit_dependencies(
                DependencyEditRequest(
                    task_id=tid,
                    depends_on_task_ids=next_deps,
                    tx_id=tx_id,
                    expected_graph_rev=eff_exp_rev,
                    op_kind=f"edit_dependencies_{mode}",
                ),
                actor=eff_actor,
            )
        except DependencyCycleError as exc:
            raise OperationalError(
                f"Dependency edit rejected: {exc.message}",
                code="dependency_cycle",
                reason=exc.reason,
                remediation=(
                    RemediationStep("Inspect existing dependencies", f"qexp task dependencies show {tid.value}"),
                ),
                details={"task_id": tid.value, "mode": mode},
            ) from exc
        except kernel.ConflictError as exc:
            last_conflict = exc
            if expected_graph_rev is not None:
                break
    raise OperationalError(
        f"Dependency edit conflicted for {tid.value}: {last_conflict}",
        code="dependency_cas_conflict",
        reason=getattr(last_conflict, "reason", None),
        details={"task_id": tid.value, "mode": mode},
    ) from last_conflict


__all__ = (
    "CommandStoreOptions",
    "LateBoundProjectionSink",
    "build_project_store",
    "cancel_tasks",
    "coerce_machine_name",
    "coerce_task_id",
    "collect_frozen_targets",
    "default_cli_actor",
    "edit_task_dependencies",
    "expedite_tasks",
    "gather_tasks",
    "invoke_post_mutation_activation",
    "move_tasks",
    "pause_tasks",
    "resolve_project_store",
    "resume_tasks",
    "retry_tasks",
    "set_task_placement",
    "ungather_tasks",
)
