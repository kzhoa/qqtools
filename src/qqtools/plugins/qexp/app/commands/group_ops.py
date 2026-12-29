"""Group lifecycle and worker-membership command orchestration for ``qexp.app.commands``.

Delegates every group state transition, cancellation barrier, and worker removal
lifecycle directly to public L1 ``ProjectStore`` methods (zero private ``store._*``
access, zero duplicated ``ProjectTx`` logic) and wires ``CompositeProjectionSink``
for post-lock projection and notification fan-out.
"""

from __future__ import annotations

import secrets
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ... import kernel, project
from ... import storage as _st
from ...project.events import GroupUpdatedEvent, ProjectionSink, write_activity_hint_monotonic
from ...project.group_cell import GroupAggregate, GroupObservationPolicy, GroupWorkerEntry
from ...project.group_control import (
    GroupCancelStepRequest,
    GroupWorkerUpdateRequest,
    WorkerRemovalStarted,
    WorkerRemovalStepRequest,
    classify_worker_removal_stale_outcome,
)
from ...project.obligations import CommitObligationStepRequest, ObligationStore
from ...projections.coverage.vector import CoverageState
from ..queries.facade import QueryFacade
from .models import UNSET, BatchMutationResult, FrozenTaskTarget, OperationalError, UsageError
from .task_ops import (
    CommandStoreOptions,
    _freeze_task,
    coerce_machine_name,
    invoke_post_mutation_activation,
    resolve_project_store,
    retry_tasks,
)

_DEFAULT_OBLIGATION_BUDGET_ITEMS = 32
_DEFAULT_MAX_STEPS = 64


@dataclass(frozen=True, slots=True)
class GroupWakeResult:
    """Outcome of nudging local agent activation for a group."""

    group_name: str
    dispatch_state: str
    activated: bool
    warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_name": self.group_name,
            "dispatch_state": self.dispatch_state,
            "activated": self.activated,
            "warning": self.warning,
        }


def _coerce_group_name(value: kernel.GroupName | str) -> kernel.GroupName:
    if type(value) is kernel.GroupName:
        return value
    if type(value) is str:
        try:
            return kernel.GroupName(value)
        except kernel.ValidationError as exc:
            raise UsageError(f"Invalid group name {value!r}: {exc.message}", code="invalid_group_name") from exc
    raise UsageError(f"group_name must be GroupName or str, got {type(value).__name__}.", code="invalid_group_name")


def _new_budget(items_limit: int = _DEFAULT_OBLIGATION_BUDGET_ITEMS) -> kernel.WorkBudget:
    return kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=items_limit,
            initial_batch_size=min(4, items_limit),
            operations_limit=512,
            bytes_limit=524_288,
        ),
        clock_ns=time.monotonic_ns,
    )


def _normalize_initial_workers(
    workers: Mapping[str, Mapping[str, Any] | GroupWorkerEntry] | None,
) -> dict[str, GroupWorkerEntry]:
    if not workers:
        return {}
    result: dict[str, GroupWorkerEntry] = {}
    for raw_name, spec in sorted(workers.items()):
        mach = coerce_machine_name(raw_name)
        if type(spec) is GroupWorkerEntry:
            result[mach.value] = spec
            continue
        if not isinstance(spec, Mapping):
            raise UsageError(f"Worker spec for {mach.value!r} must be a mapping.", code="invalid_worker_spec")
        role = spec.get("scheduling_role", spec.get("role", "primary"))
        if role not in {"primary", "borrow"}:
            raise UsageError(f"Invalid scheduling role {role!r} for {mach.value!r}.", code="invalid_worker_role")
        gpu_limit = spec.get("gpu_limit_gpus")
        if gpu_limit is not None and (type(gpu_limit) is not int or gpu_limit < 1):
            raise UsageError(
                f"gpu_limit_gpus must be positive int or None for {mach.value!r}.", code="invalid_gpu_limit"
            )
        result[mach.value] = GroupWorkerEntry(
            state="active", scheduling_role=role, gpu_limit_gpus=gpu_limit, state_epoch=0
        )
    return result


def _run_obligation_loop(
    pstore: project.ProjectStore,
    durable: _st.DurableStore,
    obligation_id: kernel.OperationId,
    step_fn: Callable[[dict[str, Any], kernel.WorkBudget], project.ObligationBusinessStepResult],
    *,
    actor: kernel.VerifiedActor,
    max_steps: int,
    budget_items: int = _DEFAULT_OBLIGATION_BUDGET_ITEMS,
    noop_stale_stays_pending: bool = False,
    on_retirement_proof: Callable[[Mapping[str, Any]], None] | None = None,
) -> tuple[str, int, int]:
    """Advance an obligation step-by-step, durably committing EVERY step via CAS."""
    obligations = ObligationStore(pstore.layout, storage=durable, locks=pstore.locks)
    record = pstore.reader.read_obligation_item(obligation_id, ensure_durable=True)
    cursor: dict[str, Any] = dict(record.cursor) if record is not None else {}
    last_status = "progressed"
    steps_run = 0
    cancelled_total = 0
    for _ in range(max_steps):
        if record is None:
            break
        if record.state == "COMPLETED":
            last_status = "completed"
            break
        if record.state in {"SUPERSEDED", "CANCELLED"}:
            last_status = record.state.lower() if noop_stale_stays_pending else "completed"
            break
        steps_run += 1
        step = step_fn(cursor, _new_budget(budget_items))
        last_status = step.status
        next_cursor = dict(step.next_cursor or {})
        next_due = step.next_due_at or record.due_at
        if step.status == "noop_stale" and noop_stale_stays_pending:
            # Insufficient authority proof to classify completion or supersession: keep obligation pending.
            return "waiting", steps_run, cancelled_total
        if step.status == "completed":
            next_state, next_phase = "COMPLETED", "done"
        elif step.status == "waiting":
            next_state, next_phase = "WAITING", step.next_phase or record.phase
        elif step.status == "intervention":
            next_state, next_phase = "INTERVENTION", step.next_phase or record.phase
        elif step.status == "noop_stale":
            next_state, next_phase = "SUPERSEDED", "done"
        else:
            next_state, next_phase = "PENDING", step.next_phase or record.phase
        commit = obligations.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=record.key,
                tx_id=kernel.TxId(f"cli-obl-{secrets.token_hex(8)}"),
                next_state=next_state,
                next_phase=next_phase,
                next_cursor=next_cursor,
                next_due_at=next_due,
                payload_updates=step.payload_updates,
                retirement_proof=step.retirement_proof,
            ),
            actor=actor,
        )
        step_cancelled = None
        if isinstance(step.payload_updates, Mapping):
            step_cancelled = step.payload_updates.get("cancelled_tasks")
        if step_cancelled is None and isinstance(step.retirement_proof, Mapping):
            step_cancelled = step.retirement_proof.get("cancelled_tasks")
        if type(step_cancelled) is int and step_cancelled >= 0:
            cancelled_total += step_cancelled
        if commit.status in {"conflict", "lost"}:
            last_status = "progressed"
            record = pstore.reader.read_obligation_item(obligation_id, ensure_durable=True)
            cursor = dict(record.cursor) if record is not None else {}
            continue
        if commit.status != "committed":
            return "intervention", steps_run, cancelled_total
        if (
            step.status == "completed"
            and on_retirement_proof is not None
            and isinstance(step.retirement_proof, Mapping)
        ):
            on_retirement_proof(step.retirement_proof)
        record = commit.record
        cursor = dict(record.cursor) if record is not None else next_cursor
        if step.status != "progressed":
            break
    return last_status, steps_run, cancelled_total


def _list_group_failed_targets(
    qf: QueryFacade, root_path: Path, grp: kernel.GroupName, *, scan_limit: int
) -> tuple[FrozenTaskTarget, ...]:
    obs = qf.observation_query_store(root_path)
    reader = qf.project_reader(root_path)
    collected: list[FrozenTaskTarget] = []
    seen: set[kernel.TaskId] = set()
    cursor: str | None = None
    while True:
        page = obs.list_group_members(
            group=grp.value, phase="failed", page_size=scan_limit, cursor=cursor, allow_short_page=True
        )
        if page.coverage.state is not CoverageState.VERIFIED:
            raise OperationalError(
                f"Cannot list tasks for group {grp.value!r} while coverage is {page.coverage.state.value}.",
                code="coverage_unverified",
                reason=page.coverage.reason,
            )
        for row in page.items:
            tid = kernel.TaskId(row.task_id)
            if tid in seen:
                continue
            seen.add(tid)
            task = reader.read_task(tid, ensure_durable=False)
            if task is None or task.phase != "failed" or task.group_name != grp:
                continue
            collected.append(_freeze_task(task))
        if not page.has_more:
            break
        if not page.next_cursor or page.next_cursor == cursor:
            raise OperationalError(
                f"Pagination cursor stalled listing group {grp.value!r}.",
                code="coverage_unverified",
            )
        cursor = page.next_cursor
    return tuple(collected)


def _coerce_group_priority(value: kernel.GroupPriority | str) -> kernel.GroupPriority:
    if type(value) is kernel.GroupPriority:
        return value
    if type(value) is str:
        try:
            return kernel.GroupPriority(value)
        except ValueError as exc:
            raise UsageError(
                f"Invalid group priority {value!r}; expected low, normal, or high.",
                code="invalid_priority",
            ) from exc
    raise UsageError(
        f"priority must be GroupPriority or str, got {type(value).__name__}.",
        code="invalid_priority",
    )


def create_group(
    shared_root: Path | str,
    group_name: kernel.GroupName | str,
    *,
    workers: Mapping[str, Mapping[str, Any] | GroupWorkerEntry] | None = None,
    live_progress_mode: str = "off",
    priority: kernel.GroupPriority | str = kernel.GroupPriority.NORMAL,
    options: CommandStoreOptions | None = None,
    actor: kernel.VerifiedActor | None = None,
    store: project.ProjectStore | None = None,
) -> GroupAggregate:
    """Create a new Format-7 group cell via public ``ProjectStore.create_group``."""
    grp = _coerce_group_name(group_name)
    norm_priority = _coerce_group_priority(priority)
    worker_map = None if workers is None else _normalize_initial_workers(workers)
    source = "configured" if live_progress_mode == "on" else "default"
    policy = GroupObservationPolicy(live_progress_mode=live_progress_mode, source=source)  # type: ignore[arg-type]
    opts = options or CommandStoreOptions(actor=actor, store=store)
    pstore, eff_actor, _ = resolve_project_store(shared_root, opts)
    return pstore.create_group(
        grp, worker_set=worker_map, observation_policy=policy, priority=norm_priority, actor=eff_actor
    )


def set_group_config(
    shared_root: Path | str,
    group_name: kernel.GroupName | str,
    *,
    live_progress_mode: str | None = None,
    priority: kernel.GroupPriority | str | None = None,
    options: CommandStoreOptions | None = None,
    actor: kernel.VerifiedActor | None = None,
    store: project.ProjectStore | None = None,
) -> GroupAggregate:
    """Update group observation configuration and/or priority atomically via ``ProjectStore.update_group_config``."""
    grp = _coerce_group_name(group_name)
    if live_progress_mode is None and priority is None:
        raise UsageError(
            "set_group_config requires live_progress_mode or priority.",
            code="empty_group_config_update",
        )
    norm_priority = None if priority is None else _coerce_group_priority(priority)
    opts = options or CommandStoreOptions(actor=actor, store=store)
    pstore, eff_actor, _ = resolve_project_store(shared_root, opts)
    next_policy = (
        None
        if live_progress_mode is None
        else GroupObservationPolicy(live_progress_mode=live_progress_mode, source="configured")  # type: ignore[arg-type]
    )
    try:
        return pstore.update_group_config(grp, observation_policy=next_policy, priority=norm_priority, actor=eff_actor)
    except kernel.ConflictError as exc:
        if exc.code == "group_not_found":
            raise OperationalError(f"Group {grp.value!r} does not exist.", code="group_not_found") from exc
        raise


def pause_group(
    shared_root: Path | str,
    group_name: kernel.GroupName | str,
    *,
    options: CommandStoreOptions | None = None,
    actor: kernel.VerifiedActor | None = None,
    store: project.ProjectStore | None = None,
) -> GroupAggregate:
    """Pause dispatch for ``group_name`` via ``ProjectStore.pause_group``."""
    grp = _coerce_group_name(group_name)
    pstore, eff_actor, _ = resolve_project_store(shared_root, options or CommandStoreOptions(actor=actor, store=store))
    return pstore.pause_group(grp, actor=eff_actor)


def resume_group(
    shared_root: Path | str,
    group_name: kernel.GroupName | str,
    *,
    activate: bool = True,
    activate_cb: Callable[[Path], Any] | None = None,
    allow_volatile_for_test: bool = False,
    options: CommandStoreOptions | None = None,
    actor: kernel.VerifiedActor | None = None,
    runtime_root: Path | str | None = None,
    store: project.ProjectStore | None = None,
) -> GroupAggregate:
    """Resume dispatch for ``group_name`` and optionally activate the local agent."""
    grp = _coerce_group_name(group_name)
    opts = options or CommandStoreOptions(actor=actor, runtime_root=runtime_root, store=store)
    pstore, eff_actor, _ = resolve_project_store(shared_root, opts)
    updated = pstore.resume_group(grp, actor=eff_actor)
    invoke_post_mutation_activation(
        opts.runtime_root, activate=activate, activate_cb=activate_cb, allow_volatile_for_test=allow_volatile_for_test
    )
    return updated


def cancel_group_with_outcome(
    shared_root: Path | str,
    group_name: kernel.GroupName | str,
    *,
    terminate_running: bool = True,
    activate: bool = True,
    activate_cb: Callable[[Path], Any] | None = None,
    allow_volatile_for_test: bool = False,
    max_steps: int = _DEFAULT_MAX_STEPS,
    budget_items: int = _DEFAULT_OBLIGATION_BUDGET_ITEMS,
    options: CommandStoreOptions | None = None,
    actor: kernel.VerifiedActor | None = None,
    runtime_root: Path | str | None = None,
    store: project.ProjectStore | None = None,
    projection_sink: ProjectionSink | None = None,
) -> tuple[BatchMutationResult, str, str]:
    """Open a group cancellation barrier and return ``(result, completion_state, obligation_id)``."""
    grp = _coerce_group_name(group_name)
    opts = options or CommandStoreOptions(
        actor=actor, runtime_root=runtime_root, store=store, projection_sink=projection_sink
    )
    pstore, eff_actor, durable = resolve_project_store(shared_root, opts)
    started = pstore.begin_group_cancel(grp, terminate_running=terminate_running, actor=eff_actor)
    last_status, steps_run, cancelled_count = _run_obligation_loop(
        pstore,
        durable,
        started.obligation_id,
        lambda cur, budget: pstore.advance_group_cancel_step(
            GroupCancelStepRequest(group_name=grp, obligation_id=started.obligation_id, cursor=cur),
            budget=budget,
            actor=eff_actor,
        ),
        actor=eff_actor,
        max_steps=max_steps,
        budget_items=budget_items,
    )
    if last_status in {"progressed", "waiting"}:
        invoke_post_mutation_activation(
            opts.runtime_root,
            activate=activate,
            activate_cb=activate_cb,
            allow_volatile_for_test=allow_volatile_for_test,
        )
    if last_status in {"completed", "noop_stale"}:
        completion_state = "completed"
    elif last_status == "progressed":
        completion_state = "progressed"
    elif last_status == "waiting":
        completion_state = "waiting"
    else:
        completion_state = "intervention"
    incomplete = completion_state == "progressed"
    failed = 0 if completion_state in {"completed", "progressed", "waiting"} else 1
    suffix = " (incomplete: step budget exhausted)" if incomplete else ""
    summary = (
        f"group cancel {grp.value}: status={last_status} "
        f"high_watermark={started.high_watermark} cancelled={cancelled_count} steps={steps_run}{suffix}"
    )
    res = BatchMutationResult(
        operation="group_cancel",
        items=(),
        requested_count=started.high_watermark,
        applied_count=cancelled_count,
        skipped_count=0,
        failed_count=failed,
        aborted=(completion_state in {"intervention", "waiting"}),
        summary=summary,
    )
    return res, completion_state, started.obligation_id.value


def cancel_group(
    shared_root: Path | str,
    group_name: kernel.GroupName | str,
    *,
    terminate_running: bool = True,
    activate: bool = True,
    activate_cb: Callable[[Path], Any] | None = None,
    allow_volatile_for_test: bool = False,
    max_steps: int = _DEFAULT_MAX_STEPS,
    budget_items: int = _DEFAULT_OBLIGATION_BUDGET_ITEMS,
    options: CommandStoreOptions | None = None,
    actor: kernel.VerifiedActor | None = None,
    runtime_root: Path | str | None = None,
    store: project.ProjectStore | None = None,
    projection_sink: ProjectionSink | None = None,
) -> BatchMutationResult:
    """Open a group cancellation barrier and durably advance every step through L1."""
    res, _, _ = cancel_group_with_outcome(
        shared_root,
        group_name,
        terminate_running=terminate_running,
        activate=activate,
        activate_cb=activate_cb,
        allow_volatile_for_test=allow_volatile_for_test,
        max_steps=max_steps,
        budget_items=budget_items,
        options=options,
        actor=actor,
        runtime_root=runtime_root,
        store=store,
        projection_sink=projection_sink,
    )
    return res


def retry_group(
    shared_root: Path | str,
    group_name: kernel.GroupName | str,
    *,
    activate: bool = True,
    activate_cb: Callable[[Path], Any] | None = None,
    allow_volatile_for_test: bool = False,
    scan_limit: int = 200,
    options: CommandStoreOptions | None = None,
    actor: kernel.VerifiedActor | None = None,
    runtime_root: Path | str | None = None,
    store: project.ProjectStore | None = None,
    projection_sink: ProjectionSink | None = None,
) -> BatchMutationResult:
    """Retry all failed or cancelled members of ``group_name`` and optionally activate."""
    grp = _coerce_group_name(group_name)
    opts = options or CommandStoreOptions(
        actor=actor, runtime_root=runtime_root, store=store, projection_sink=projection_sink
    )
    root_path = Path(shared_root)
    rt_path = None if opts.runtime_root is None else Path(opts.runtime_root)
    qf = QueryFacade(rt_path, shared_root=root_path, process_wide_guard=False, store=opts.storage)
    retry_targets = qf.run_read_only(lambda: _list_group_failed_targets(qf, root_path, grp, scan_limit=scan_limit))
    if not retry_targets:
        _, warning = invoke_post_mutation_activation(
            opts.runtime_root,
            activate=activate,
            activate_cb=activate_cb,
            allow_volatile_for_test=allow_volatile_for_test,
        )
        note = f"group retry {grp.value}: no failed tasks"
        return BatchMutationResult("group_retry", (), 0, 0, 0, 0, summary=f"{note} ({warning})" if warning else note)
    res = retry_tasks(
        root_path,
        retry_targets,
        activate=activate,
        activate_cb=activate_cb,
        allow_volatile_for_test=allow_volatile_for_test,
        options=opts,
    )
    return BatchMutationResult(
        "group_retry",
        res.items,
        res.requested_count,
        res.applied_count,
        res.skipped_count,
        res.failed_count,
        res.conflict_count,
        res.aborted,
        res.summary,
    )


def wake_group(
    shared_root: Path | str,
    group_name: kernel.GroupName | str,
    *,
    activate_cb: Callable[[Path], Any] | None = None,
    allow_volatile_for_test: bool = False,
    runtime_root: Path | str | None = None,
    storage: _st.DurableStore | None = None,
) -> GroupWakeResult:
    """Verify ``group_name`` exists, emit a monotonic activity hint, and nudge local agent activation.

    Per Owner Decision O3=A, all published groups remain visible regardless of age or
    inactivity (no 7-day eviction or visibility TTL); wake only records an activity hint
    and attempts local agent activation.
    """
    grp = _coerce_group_name(group_name)
    root_path = Path(shared_root)
    rt_path = None if runtime_root is None else Path(runtime_root)
    durable = _st.DurableStore() if storage is None else storage
    qf = QueryFacade(rt_path, shared_root=root_path, process_wide_guard=False, store=durable)
    group = qf.run_read_only(lambda: qf.project_reader(root_path).read_group(grp, ensure_durable=False))
    if group is None:
        raise OperationalError(f"Group {grp.value!r} does not exist.", code="group_not_found")
    now_utc = datetime.now(timezone.utc)
    if group.rev is not None:
        tx_id = kernel.TxId(f"gwake-{secrets.token_hex(6)}")
        epoch_digest = kernel.Digest(
            _st.canonical_json_digest(
                {
                    "dispatch_state": group.dispatch_state,
                    "worker_set_epoch": group.worker_set_epoch,
                }
            )
        )
        write_activity_hint_monotonic(
            root_path,
            storage=durable,
            tx_id=tx_id,
            updated_at=now_utc,
            domain_events=(
                GroupUpdatedEvent(
                    group_name=grp,
                    group_rev=group.rev,
                    group_epoch_digest=epoch_digest,
                    tx_id=tx_id,
                ),
            ),
        )
    activated, warning = invoke_post_mutation_activation(
        runtime_root, activate=True, activate_cb=activate_cb, allow_volatile_for_test=allow_volatile_for_test
    )
    return GroupWakeResult(grp.value, group.dispatch_state, activated, warning)


def set_group_worker(
    shared_root: Path | str,
    group_name: kernel.GroupName | str,
    machine_name: kernel.MachineName | str,
    *,
    role: str | None = None,
    gpu_limit_gpus: Any = UNSET,
    state: str | None = None,
    options: CommandStoreOptions | None = None,
    actor: kernel.VerifiedActor | None = None,
    store: project.ProjectStore | None = None,
) -> GroupAggregate:
    """Add or update a worker entry via ``ProjectStore.update_group_workers``."""
    grp, mach = _coerce_group_name(group_name), coerce_machine_name(machine_name)
    spec: dict[str, Any] = {}
    if role is not None:
        spec["scheduling_role"] = role
    if gpu_limit_gpus is not UNSET:
        spec["gpu_limit_gpus"] = gpu_limit_gpus
    if state is not None:
        spec["state"] = state
    opts = options or CommandStoreOptions(actor=actor, store=store)
    pstore, eff_actor, _ = resolve_project_store(shared_root, opts, default_machine=mach)
    return pstore.update_group_workers(
        GroupWorkerUpdateRequest(group_name=grp, worker_updates={mach.value: spec}), actor=eff_actor
    )


def drain_group_worker(
    shared_root: Path | str,
    group_name: kernel.GroupName | str,
    machine_name: kernel.MachineName | str,
    *,
    terminate_running: bool = False,
    options: CommandStoreOptions | None = None,
    actor: kernel.VerifiedActor | None = None,
    store: project.ProjectStore | None = None,
) -> WorkerRemovalStarted:
    """Transition an active worker to ``draining`` via ``ProjectStore.begin_worker_removal``."""
    grp, mach = _coerce_group_name(group_name), coerce_machine_name(machine_name)
    opts = options or CommandStoreOptions(actor=actor, store=store)
    pstore, eff_actor, _ = resolve_project_store(shared_root, opts, default_machine=mach)
    return pstore.begin_worker_removal(grp, mach, terminate_running=terminate_running, actor=eff_actor)


def resume_group_worker(
    shared_root: Path | str,
    group_name: kernel.GroupName | str,
    machine_name: kernel.MachineName | str,
    *,
    options: CommandStoreOptions | None = None,
    actor: kernel.VerifiedActor | None = None,
    store: project.ProjectStore | None = None,
) -> GroupAggregate:
    """Re-activate a ``removing`` worker via ``ProjectStore.update_group_workers``."""
    grp, mach = _coerce_group_name(group_name), coerce_machine_name(machine_name)
    opts = options or CommandStoreOptions(actor=actor, store=store)
    pstore, eff_actor, _ = resolve_project_store(shared_root, opts, default_machine=mach)
    current = pstore.reader.read_group(grp, ensure_durable=True)
    if current is None:
        raise OperationalError(f"Group {grp.value!r} does not exist.", code="group_not_found")
    entry = current.worker_set.get(mach.value)
    if entry is None:
        raise OperationalError(f"Worker {mach.value!r} is not in group {grp.value!r}.", code="worker_not_found")
    if entry.state == "draining":
        raise OperationalError(
            f"Worker {mach.value!r} is draining and cannot be resumed until removal completes.",
            code="worker_draining",
        )
    if entry.state == "active":
        return current
    return pstore.update_group_workers(
        GroupWorkerUpdateRequest(group_name=grp, worker_updates={mach.value: {"state": "active"}}), actor=eff_actor
    )


def remove_group_worker(
    shared_root: Path | str,
    group_name: kernel.GroupName | str,
    machine_name: kernel.MachineName | str,
    *,
    terminate_running: bool = False,
    purge: bool = False,
    activate: bool = True,
    activate_cb: Callable[[Path], Any] | None = None,
    allow_volatile_for_test: bool = False,
    max_steps: int = _DEFAULT_MAX_STEPS,
    budget_items: int = _DEFAULT_OBLIGATION_BUDGET_ITEMS,
    options: CommandStoreOptions | None = None,
    actor: kernel.VerifiedActor | None = None,
    runtime_root: Path | str | None = None,
    store: project.ProjectStore | None = None,
) -> GroupAggregate:
    """Run L1 generational worker removal and purge only after confirmed completion."""
    grp, mach = _coerce_group_name(group_name), coerce_machine_name(machine_name)
    opts = options or CommandStoreOptions(actor=actor, runtime_root=runtime_root, store=store)
    pstore, eff_actor, durable = resolve_project_store(shared_root, opts, default_machine=mach)
    current = pstore.reader.read_group(grp, ensure_durable=True)
    if current is None:
        raise OperationalError(f"Group {grp.value!r} does not exist.", code="group_not_found")
    entry = current.worker_set.get(mach.value)
    if entry is None:
        raise OperationalError(f"Worker {mach.value!r} is not in group {grp.value!r}.", code="worker_not_found")
    removal_status = "completed"
    started: WorkerRemovalStarted | None = None
    if entry.state in {"active", "draining"}:
        started = pstore.begin_worker_removal(grp, mach, terminate_running=terminate_running, actor=eff_actor)
        adopted_terminate = started.terminate_running
        if terminate_running:
            obl_rec = pstore.reader.read_obligation_item(started.obligation_id, ensure_durable=True)
            if not adopted_terminate or (obl_rec is not None and obl_rec.payload.get("terminate_running") is False):
                escalated = pstore.escalate_worker_removal_terminate(
                    grp,
                    mach,
                    started.obligation_id,
                    expected_worker_state_epoch=started.expected_worker_state_epoch,
                    actor=eff_actor,
                )
                if escalated:
                    adopted_terminate = True

        def _worker_removal_step(
            cur: dict[str, Any], budget: kernel.WorkBudget
        ) -> project.ObligationBusinessStepResult:
            assert started is not None
            res = pstore.complete_worker_removal_step(
                WorkerRemovalStepRequest(
                    group_name=grp,
                    machine_name=mach,
                    obligation_id=started.obligation_id,
                    expected_worker_state_epoch=started.expected_worker_state_epoch,
                    terminate_running=adopted_terminate,
                    cursor=cur,
                ),
                budget=budget,
                actor=eff_actor,
            )
            if res.status != "noop_stale":
                return res
            grp_snap = pstore.reader.read_group(grp, ensure_durable=True)
            return classify_worker_removal_stale_outcome(
                group=grp_snap,
                read_durable_obligation=lambda: pstore.reader.read_obligation_item(
                    started.obligation_id, ensure_durable=True
                ),
                obligation_id=started.obligation_id,
                group_name=grp,
                machine_name=mach,
                expected_worker_state_epoch=started.expected_worker_state_epoch,
                terminate_running=adopted_terminate,
                verify_binding=lambda obl_cur: pstore.verify_worker_removal_obligation_binding(
                    obligation_id=started.obligation_id,
                    group_name=grp,
                    machine_name=mach,
                    expected_worker_state_epoch=started.expected_worker_state_epoch,
                    terminate_running=adopted_terminate,
                    cursor=obl_cur,
                ),
                raw_result=res,
            )

        captured_proof: list[Mapping[str, Any]] = []
        removal_status, _, _ = _run_obligation_loop(
            pstore,
            durable,
            started.obligation_id,
            _worker_removal_step,
            actor=eff_actor,
            max_steps=max_steps,
            budget_items=budget_items,
            noop_stale_stays_pending=True,
            on_retirement_proof=captured_proof.append,
        )
    if removal_status != "completed" and started is not None:
        obl = pstore.reader.read_obligation_item(started.obligation_id, ensure_durable=True)
        raw_blocking = None if obl is None else obl.payload.get("blocking_task_ids")
        blocking_ids = tuple(str(x) for x in raw_blocking) if isinstance(raw_blocking, (list, tuple)) else ()
        if blocking_ids:
            raise OperationalError(
                f"Cannot remove worker {mach.value!r} from group {grp.value!r}: queued tasks would be stranded: {', '.join(blocking_ids)}.",
                code="worker_removal_blocked",
                details={
                    "group_name": grp.value,
                    "machine_name": mach.value,
                    "status": removal_status,
                    "blocking_task_ids": list(blocking_ids),
                },
            )
    if removal_status in {"progressed", "waiting"}:
        invoke_post_mutation_activation(
            opts.runtime_root,
            activate=activate,
            activate_cb=activate_cb,
            allow_volatile_for_test=allow_volatile_for_test,
        )
    if purge:
        if removal_status != "completed":
            raise OperationalError(
                f"Worker {mach.value!r} removal is not completed (status={removal_status}); refusing purge.",
                code="worker_removal_pending",
                details={"group_name": grp.value, "machine_name": mach.value, "status": removal_status},
            )
        if started is not None:
            expected_purge_epoch = started.expected_worker_state_epoch + 1
            raw_ws_epoch = captured_proof[-1].get("worker_set_epoch") if captured_proof else None
            if raw_ws_epoch is None:
                retired_path = pstore.layout.obligation_retired_dir / f"{started.obligation_id.value}.1.json"
                if retired_path.exists():
                    retired_doc = durable.read_json_limited(
                        retired_path,
                        max_bytes=project.layout.OBLIGATION_ITEM_MAX_BYTES,
                        record_type="obligation_retired",
                    )
                    rp = retired_doc.get("retirement_proof")
                    if isinstance(rp, Mapping):
                        raw_ws_epoch = rp.get("worker_set_epoch")
            if type(raw_ws_epoch) is not int or raw_ws_epoch < 0:
                raise OperationalError(
                    f"Missing completed retirement_proof.worker_set_epoch for worker {mach.value!r}; refusing purge.",
                    code="worker_removal_pending",
                    details={"group_name": grp.value, "machine_name": mach.value, "status": removal_status},
                )
            expected_ws_epoch = raw_ws_epoch
        else:
            expected_purge_epoch = entry.state_epoch
            expected_ws_epoch = current.worker_set_epoch
        return pstore.update_group_workers(
            GroupWorkerUpdateRequest(
                group_name=grp,
                worker_updates={mach.value: None},
                expected_worker_state_epochs={mach.value: expected_purge_epoch},
                expected_worker_set_epoch=expected_ws_epoch,
            ),
            actor=eff_actor,
        )
    refreshed = pstore.reader.read_group(grp, ensure_durable=True)
    if refreshed is None:
        raise OperationalError(f"Group {grp.value!r} unreadable after worker removal.", code="group_unreadable")
    return refreshed


__all__ = (
    "GroupWakeResult",
    "cancel_group",
    "create_group",
    "drain_group_worker",
    "pause_group",
    "remove_group_worker",
    "resume_group",
    "resume_group_worker",
    "retry_group",
    "set_group_config",
    "set_group_worker",
    "wake_group",
)
