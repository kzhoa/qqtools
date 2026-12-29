"""Group dispatch controls, cancellation barriers, and generational worker removal.

Tier 3D-3 public facade: unidirectionally reuses ``SubmissionService.reconcile_group_pending_submission``
and ``ExecutionLifecycleService.cancel_task_in_tx``. Declares zero lock ranks and is never
imported by Tier 0-3C modules.
"""

from __future__ import annotations

import hmac
import secrets
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from .. import storage as storage_mod
from ..kernel import (
    ConflictError,
    Digest,
    FailClosedError,
    GroupName,
    GroupPriority,
    MachineName,
    OperationId,
    PrincipalCapabilities,
    ProjectId,
    TxId,
    TxSubjectKind,
    ValidationError,
    VerifiedActor,
    WorkBudget,
    require_strict_int,
)
from . import _group_control_cancel as _gc_cancel
from . import _group_control_worker_removal as _gc_worker_removal
from ._group_control_scan import _GroupIntervalScanner
from ._group_control_tx import _GroupControlDeps, _GroupControlRuntime
from ._group_control_types import (
    GroupCancelStarted,
    GroupCancelStepRequest,
    WorkerRemovalStarted,
    WorkerRemovalStepRequest,
    _empty_mapping,
    _ensure_tx_error,
    _generate_tx_id,
    _group_scope_key,
    _normalize_utc,
    _parse_scan_cursor,
    _require_type,
    _sign_cursor_dict,
)
from ._group_control_worker_removal import classify_worker_removal_stale_outcome
from .events import (
    NULL_PROJECTION_SINK,
    DomainEvent,
    GroupUpdatedEvent,
    ProjectionSink,
    ProjectReasonCode,
    project_reason,
)
from .execution_lifecycle import ExecutionLifecycleService
from .group_cell import (
    GroupAggregate,
    GroupCellStore,
    GroupDispatchStateLiteral,
    GroupWorkerEntry,
    _normalize_group_priority,
)
from .layout import ProjectLayout
from .locks import LockSpec, ProjectLockManager
from .obligations import ObligationBusinessStepResult, ObligationStore
from .scope_fence import ScopeFenceStore, ScopeTouch
from .submission import SubmissionService
from .submission_pages import SubmissionPagesStore
from .task_cell import TaskCellStore
from .tx import ProjectTx, TxCommitResult

_VALID_WORKER_ROLES: Final[frozenset[str]] = frozenset({"primary", "borrow"})
_VALID_WORKER_STATES: Final[frozenset[str]] = frozenset({"active", "draining", "removing"})
_ALLOWED_WORKER_UPDATE_KEYS: Final[frozenset[str]] = frozenset({"role", "scheduling_role", "gpu_limit_gpus", "state"})


def _normalize_worker_update_spec(machine_name: str, spec: object) -> Mapping[str, Any] | None:
    MachineName(machine_name)
    if spec is None:
        return None
    if type(spec) is GroupWorkerEntry:
        return MappingProxyType(
            {
                "state": spec.state,
                "scheduling_role": spec.scheduling_role,
                "gpu_limit_gpus": spec.gpu_limit_gpus,
            }
        )
    if not isinstance(spec, Mapping):
        raise ValidationError(
            "invalid_worker_update",
            f"worker_updates[{machine_name!r}] must be a Mapping, GroupWorkerEntry, or None.",
        )
    unknown = set(spec) - _ALLOWED_WORKER_UPDATE_KEYS
    if unknown:
        raise ValidationError(
            "invalid_worker_update",
            f"Unsupported keys in worker_updates[{machine_name!r}]: {sorted(unknown)}.",
        )
    if "role" in spec and "scheduling_role" in spec and spec["role"] != spec["scheduling_role"]:
        raise ValidationError("invalid_worker_update", f"Conflicting role/scheduling_role for {machine_name!r}.")
    normalized: dict[str, Any] = {}
    if "role" in spec or "scheduling_role" in spec:
        role = spec.get("scheduling_role", spec.get("role"))
        if type(role) is not str or role not in _VALID_WORKER_ROLES:
            raise ValidationError("invalid_scheduling_role", f"Invalid scheduling_role for {machine_name!r}: {role!r}.")
        normalized["scheduling_role"] = role
    if "state" in spec:
        state = spec["state"]
        if type(state) is not str or state not in _VALID_WORKER_STATES:
            raise ValidationError("invalid_worker_state", f"Invalid worker state for {machine_name!r}: {state!r}.")
        normalized["state"] = state
    if "gpu_limit_gpus" in spec:
        gpu_limit = spec["gpu_limit_gpus"]
        if gpu_limit is not None:
            require_strict_int(gpu_limit, f"worker_updates.{machine_name}.gpu_limit_gpus", min_value=1)
        normalized["gpu_limit_gpus"] = gpu_limit
    return MappingProxyType(normalized)


def _apply_worker_updates(
    group_name: GroupName,
    current_workers: Mapping[str, GroupWorkerEntry],
    updates: Mapping[str, Mapping[str, Any] | None],
    *,
    expected_worker_state_epochs: Mapping[str, int] = MappingProxyType({}),
) -> tuple[dict[str, GroupWorkerEntry], bool]:
    updated = dict(current_workers)
    changed = False
    for machine, spec in sorted(updates.items()):
        existing = updated.get(machine)
        if spec is None:
            if existing is None:
                continue
            expected_epoch = expected_worker_state_epochs.get(machine)
            if expected_epoch is not None and (existing.state != "removing" or existing.state_epoch != expected_epoch):
                raise ConflictError(
                    "worker_epoch_mismatch",
                    f"Cannot purge worker {machine!r} from group {group_name.value!r}: "
                    f"expected removing at state_epoch={expected_epoch}, "
                    f"got state={existing.state!r} at state_epoch={existing.state_epoch}.",
                    reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                )
            if existing.state == "draining":
                raise ConflictError(
                    "worker_draining_immutable",
                    f"Cannot remove worker {machine!r} from group {group_name.value!r} while state is 'draining'.",
                    reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                )
            if existing.state == "active":
                raise ConflictError(
                    "active_worker_requires_removal_lifecycle",
                    f"Cannot directly delete active worker {machine!r} from group {group_name.value!r}; "
                    "use begin_worker_removal / complete_worker_removal_step.",
                    reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                )
            del updated[machine]
            changed = True
            continue

        if existing is None:
            state = spec.get("state", "active")
            role = spec.get("scheduling_role", "primary")
            gpu_limit = spec.get("gpu_limit_gpus")
            if state != "active":
                raise ConflictError(
                    "invalid_worker_transition",
                    f"Cannot add new worker {machine!r} directly in state {state!r}.",
                )
            updated[machine] = GroupWorkerEntry(
                state="active",
                scheduling_role=role,
                gpu_limit_gpus=gpu_limit,
                state_epoch=0,
                removal_obligation_id=None,
            )
            changed = True
            continue

        if existing.state == "draining":
            raise ConflictError(
                "worker_draining_immutable",
                f"Cannot modify draining worker {machine!r} in group {group_name.value!r} "
                f"(bound removal_obligation_id={None if existing.removal_obligation_id is None else existing.removal_obligation_id.value!r}).",
                reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
            )

        next_state = spec.get("state", "active" if existing.state == "removing" else existing.state)
        next_role = spec.get("scheduling_role", existing.scheduling_role)
        next_gpu_limit = spec["gpu_limit_gpus"] if "gpu_limit_gpus" in spec else existing.gpu_limit_gpus

        if existing.state == "active" and next_state in {"draining", "removing"}:
            raise ConflictError(
                "active_worker_requires_removal_lifecycle",
                f"Cannot transition active worker {machine!r} to {next_state!r} via update_group_workers; "
                "use begin_worker_removal.",
                reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
            )
        if existing.state == "removing" and next_state == "draining":
            raise ConflictError(
                "invalid_worker_transition",
                f"Cannot transition removing worker {machine!r} directly to 'draining'; re-add to 'active' first.",
            )

        next_obl_id: OperationId | None = None if next_state == "active" else existing.removal_obligation_id
        if (next_state, next_role, next_gpu_limit, next_obl_id) != (
            existing.state,
            existing.scheduling_role,
            existing.gpu_limit_gpus,
            existing.removal_obligation_id,
        ):
            updated[machine] = GroupWorkerEntry(
                state=next_state,
                scheduling_role=next_role,
                gpu_limit_gpus=next_gpu_limit,
                state_epoch=existing.state_epoch + 1,
                removal_obligation_id=next_obl_id,
            )
            changed = True
    return updated, changed


@dataclass(frozen=True, slots=True)
class GroupWorkerUpdateRequest:
    """Request to add, update, or purge removing workers on a Group."""

    group_name: GroupName
    worker_updates: Mapping[str, Mapping[str, Any] | None] = field(default_factory=_empty_mapping)
    tx_id: TxId | None = None
    expected_worker_state_epochs: Mapping[str, int] = field(default_factory=_empty_mapping)
    expected_worker_set_epoch: int | None = None

    def __post_init__(self) -> None:
        _require_type("group_name", self.group_name, GroupName)
        _require_type("tx_id", self.tx_id, TxId, optional=True)
        if not isinstance(self.worker_updates, Mapping):
            raise ValidationError("invalid_worker_updates", "worker_updates must be a Mapping.")
        normalized: dict[str, Mapping[str, Any] | None] = {}
        for raw_machine, raw_spec in sorted(self.worker_updates.items(), key=lambda pair: str(pair[0])):
            if type(raw_machine) is MachineName:
                machine_key = raw_machine.value
            elif type(raw_machine) is str:
                machine_key = MachineName(raw_machine).value
            else:
                raise ValidationError("invalid_machine_name", "worker_updates keys must be MachineName or str.")
            normalized[machine_key] = _normalize_worker_update_spec(machine_key, raw_spec)
        object.__setattr__(self, "worker_updates", MappingProxyType(normalized))
        if not isinstance(self.expected_worker_state_epochs, Mapping):
            raise ValidationError("invalid_worker_updates", "expected_worker_state_epochs must be a Mapping.")
        norm_epochs: dict[str, int] = {}
        for raw_machine, raw_epoch in sorted(self.expected_worker_state_epochs.items(), key=lambda pair: str(pair[0])):
            if type(raw_machine) is MachineName:
                m_key = raw_machine.value
            elif type(raw_machine) is str:
                m_key = MachineName(raw_machine).value
            else:
                raise ValidationError(
                    "invalid_machine_name", "expected_worker_state_epochs keys must be MachineName or str."
                )
            norm_epochs[m_key] = require_strict_int(raw_epoch, f"expected_worker_state_epochs.{m_key}", min_value=0)
        object.__setattr__(self, "expected_worker_state_epochs", MappingProxyType(norm_epochs))
        if self.expected_worker_set_epoch is not None:
            require_strict_int(self.expected_worker_set_epoch, "expected_worker_set_epoch", min_value=0)


class GroupControlService:
    """Tier 3D group dispatch, cancellation barrier, and worker removal orchestrator."""

    def __init__(
        self,
        layout: ProjectLayout | Path,
        *,
        project_id: ProjectId | str,
        storage: storage_mod.DurableStore,
        locks: ProjectLockManager | None = None,
        scope_fences: ScopeFenceStore | None = None,
        group_store: GroupCellStore | None = None,
        task_store: TaskCellStore | None = None,
        obligation_store: ObligationStore | None = None,
        pages_store: SubmissionPagesStore | None = None,
        submission_service: SubmissionService | None = None,
        lifecycle_service: ExecutionLifecycleService | None = None,
        project_tx: ProjectTx | None = None,
        projection_sink: ProjectionSink = NULL_PROJECTION_SINK,
    ) -> None:
        resolved_layout = layout if type(layout) is ProjectLayout else ProjectLayout(layout)
        resolved_project_id = project_id if type(project_id) is ProjectId else ProjectId(project_id)
        if not isinstance(storage, storage_mod.DurableStore):
            raise ValidationError("invalid_storage", f"storage must be DurableStore, got {type(storage).__name__}.")
        resolved_locks = (
            locks
            if locks is not None
            else (project_tx.locks if project_tx is not None else ProjectLockManager(resolved_layout))
        )
        resolved_scope_fences = (
            scope_fences
            if scope_fences is not None
            else (
                project_tx.scope_fences
                if project_tx is not None
                else ScopeFenceStore(
                    resolved_layout, project_id=resolved_project_id, storage=storage, locks=resolved_locks
                )
            )
        )
        resolved_groups = (
            group_store
            if group_store is not None
            else GroupCellStore(resolved_layout, storage=storage, locks=resolved_locks)
        )
        resolved_tasks = (
            task_store
            if task_store is not None
            else TaskCellStore(resolved_layout, storage=storage, locks=resolved_locks)
        )
        resolved_obligations = (
            obligation_store
            if obligation_store is not None
            else ObligationStore(resolved_layout, storage=storage, locks=resolved_locks)
        )
        resolved_pages = (
            pages_store
            if pages_store is not None
            else SubmissionPagesStore(resolved_layout, storage=storage, locks=resolved_locks)
        )
        resolved_tx = (
            project_tx
            if project_tx is not None
            else ProjectTx(
                resolved_layout,
                project_id=resolved_project_id,
                storage=storage,
                locks=resolved_locks,
                scope_fences=resolved_scope_fences,
                projection_sink=projection_sink,
            )
        )
        resolved_submission = (
            submission_service
            if submission_service is not None
            else SubmissionService(
                resolved_layout,
                project_id=resolved_project_id,
                storage=storage,
                locks=resolved_locks,
                scope_fences=resolved_scope_fences,
                task_store=resolved_tasks,
                group_store=resolved_groups,
                obligation_store=resolved_obligations,
                pages_store=resolved_pages,
                project_tx=resolved_tx,
            )
        )
        resolved_lifecycle = (
            lifecycle_service
            if lifecycle_service is not None
            else ExecutionLifecycleService(
                resolved_layout,
                project_id=resolved_project_id,
                storage=storage,
                locks=resolved_locks,
                task_store=resolved_tasks,
                project_tx=resolved_tx,
            )
        )
        deps = _GroupControlDeps(
            layout=resolved_layout,
            project_id=resolved_project_id,
            storage=storage,
            locks=resolved_locks,
            scope_fences=resolved_scope_fences,
            groups=resolved_groups,
            tasks=resolved_tasks,
            obligations=resolved_obligations,
            pages=resolved_pages,
            tx=resolved_tx,
            submission=resolved_submission,
            lifecycle=resolved_lifecycle,
        )
        self._rt = _GroupControlRuntime(deps)
        self._scanner = _GroupIntervalScanner(
            layout=deps.layout,
            locks=deps.locks,
            scope_fences=deps.scope_fences,
            groups=deps.groups,
            tasks=deps.tasks,
            pages=deps.pages,
            tx=deps.tx,
            lifecycle=deps.lifecycle,
        )

    def _set_dispatch_state(
        self,
        group_name: GroupName,
        target_state: GroupDispatchStateLiteral,
        *,
        op_kind: str,
        actor: VerifiedActor,
        tx_id: TxId | None,
        updated_at: datetime | str | None,
        fence: storage_mod.MutationFence | None,
    ) -> GroupAggregate:
        _require_type("group_name", group_name, GroupName)
        _require_type("actor", actor, VerifiedActor)
        _require_type("tx_id", tx_id, TxId, optional=True)
        _require_type("fence", fence, storage_mod.MutationFence, optional=True)
        actor.require(PrincipalCapabilities.MUTATE_QUEUE_CONTROL, operation=op_kind)
        resolved_tx_id = tx_id if tx_id is not None else _generate_tx_id(op_kind)
        now_str = _normalize_utc(updated_at)

        def _plan(current: GroupAggregate) -> Mapping[str, Any] | None:
            if current.dispatch_state == target_state:
                return None
            return {
                "dispatch_state": target_state,
                "dispatch_epoch": current.dispatch_epoch + 1,
            }

        return self._rt.run_group_mutation(
            group_name,
            base_tx_id=resolved_tx_id,
            op_kind=op_kind,
            actor=actor,
            updated_at=now_str,
            fence=fence,
            plan=_plan,
        )

    def pause_group(
        self,
        group_name: GroupName,
        *,
        actor: VerifiedActor,
        tx_id: TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: storage_mod.MutationFence | None = None,
    ) -> GroupAggregate:
        """Pause dispatch on ``group_name`` (idempotent if already paused)."""
        return self._set_dispatch_state(
            group_name,
            "paused",
            op_kind="pause_group",
            actor=actor,
            tx_id=tx_id,
            updated_at=updated_at,
            fence=fence,
        )

    def resume_group(
        self,
        group_name: GroupName,
        *,
        actor: VerifiedActor,
        tx_id: TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: storage_mod.MutationFence | None = None,
    ) -> GroupAggregate:
        """Resume dispatch on ``group_name`` (idempotent if already active)."""
        return self._set_dispatch_state(
            group_name,
            "active",
            op_kind="resume_group",
            actor=actor,
            tx_id=tx_id,
            updated_at=updated_at,
            fence=fence,
        )

    def create_group(
        self,
        group_name: GroupName,
        *,
        worker_set: Mapping[str, GroupWorkerEntry] | None = None,
        observation_policy: Any | None = None,
        priority: GroupPriority | str = GroupPriority.NORMAL,
        actor: VerifiedActor,
        tx_id: TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: storage_mod.MutationFence | None = None,
    ) -> GroupAggregate:
        """Create a new Format-7 group cell atomically under ``ProjectTx`` CAS."""
        _require_type("group_name", group_name, GroupName)
        norm_priority = _normalize_group_priority(priority)
        _require_type("actor", actor, VerifiedActor)
        _require_type("tx_id", tx_id, TxId, optional=True)
        _require_type("fence", fence, storage_mod.MutationFence, optional=True)
        actor.require(PrincipalCapabilities.MUTATE_QUEUE_CONTROL, operation="create_group")
        resolved_tx_id = tx_id if tx_id is not None else _generate_tx_id("create_group")
        now_str = _normalize_utc(updated_at)
        initial_workers = (
            dict(worker_set)
            if worker_set is not None
            else {
                actor.machine_name.value: GroupWorkerEntry(
                    state="active",
                    scheduling_role="primary",
                    gpu_limit_gpus=None,
                    state_epoch=0,
                )
            }
        )
        group_scope = _group_scope_key(group_name)
        deps = self._rt.deps
        locks = (
            LockSpec(deps.locks.group_key(group_name), mode="exclusive"),
            LockSpec(deps.locks.scope_key(group_scope), mode="exclusive"),
        )

        def _action() -> tuple[GroupAggregate | None, list[DomainEvent]] | TxCommitResult[GroupAggregate | None]:
            if deps.groups.read_group(group_name, ensure_durable=True) is not None:
                raise ConflictError("group_already_exists", f"Group {group_name.value!r} already exists.")
            payload = deps.groups.prepare_group_write(
                group_name=group_name,
                tx_id=resolved_tx_id,
                dispatch_state="active",
                dispatch_epoch=0,
                worker_set_epoch=1 if initial_workers else 0,
                next_seq=1,
                worker_set=initial_workers,
                observation_policy=observation_policy,
                priority=norm_priority,
                updated_at=now_str,
                actor=actor,
                mutation_fence=fence,
            )
            new_digest = Digest(payload["group_epoch_digest"])
            touch = ScopeTouch(
                scope_key=group_scope,
                entity_kind="group",
                subject_kind=TxSubjectKind.TASK_WORKLOAD_MUTATION,
                subject_id=group_name.value,
                min_source_rev=1,
                op_kind="create_group",
                domain_meta_updates={"group_epoch_digest": new_digest.value},
            )
            deps.scope_fences.mark_pending_pre_write(
                touch,
                tx_id=resolved_tx_id,
                updated_at=now_str,
                actor=actor,
                mutation_fence=fence,
                bump_on_existing=True,
            )
            cell = deps.groups.cell(group_name)
            cas_outcome = cell.cas_publish(
                0,
                payload,
                tx_id=resolved_tx_id.value,
                commit_nonce=secrets.token_hex(16),
                causal_chain_verifier=lambda head_rev, _tx, nonce: cell.verify_hash_chain_membership(
                    head_rev, 1, nonce
                ),
                expected_incarnation=None,
            )
            if isinstance(cas_outcome, storage_mod.Lost):
                return TxCommitResult(outcome="lost", value=None)
            if isinstance(cas_outcome, storage_mod.Unknown):
                _ensure_tx_error("group_cas_unknown", f"Group creation indeterminate for {group_name.value!r}.")
            published = deps.groups.read_group(group_name, ensure_durable=True)
            if published is None:
                _ensure_tx_error("group_missing_after_won", f"Group {group_name.value!r} disappeared after creation.")
            event = GroupUpdatedEvent(
                group_name=published.name,
                group_rev=published.rev,
                group_epoch_digest=published.group_epoch_digest,
                tx_id=resolved_tx_id,
            )
            return published, [event]

        result = deps.tx.run_locked_tx(
            locks=locks,
            scope_touches=(),
            tx_id=resolved_tx_id,
            action=_action,
            actor=actor,
            updated_at=now_str,
            mutation_fence=fence,
        )
        if result.value is None:
            raise ConflictError("group_already_exists", f"Group {group_name.value!r} was created concurrently.")
        return result.value

    def update_group_config(
        self,
        group_name: GroupName,
        *,
        observation_policy: Any | None = None,
        priority: GroupPriority | str | None = None,
        actor: VerifiedActor,
        tx_id: TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: storage_mod.MutationFence | None = None,
    ) -> GroupAggregate:
        """Update group observation policy and/or priority atomically under ``ProjectTx`` CAS."""
        _require_type("group_name", group_name, GroupName)
        _require_type("actor", actor, VerifiedActor)
        _require_type("tx_id", tx_id, TxId, optional=True)
        _require_type("fence", fence, storage_mod.MutationFence, optional=True)
        if observation_policy is None and priority is None:
            raise ValidationError(
                "empty_group_config_update",
                "update_group_config requires observation_policy or priority.",
            )
        norm_priority = None if priority is None else _normalize_group_priority(priority)
        actor.require(PrincipalCapabilities.MUTATE_QUEUE_CONTROL, operation="update_group_config")
        resolved_tx_id = tx_id if tx_id is not None else _generate_tx_id("update_group_config")
        now_str = _normalize_utc(updated_at)

        def _plan(current: GroupAggregate) -> Mapping[str, Any] | None:
            updates: dict[str, Any] = {}
            if observation_policy is not None and current.observation_policy != observation_policy:
                updates["observation_policy"] = observation_policy
            if norm_priority is not None and current.priority is not norm_priority:
                updates["priority"] = norm_priority
            return updates or None

        return self._rt.run_group_mutation(
            group_name,
            base_tx_id=resolved_tx_id,
            op_kind="update_group_config",
            actor=actor,
            updated_at=now_str,
            fence=fence,
            plan=_plan,
        )

    def update_group_workers(
        self,
        req: GroupWorkerUpdateRequest,
        *,
        actor: VerifiedActor,
        updated_at: datetime | str | None = None,
        fence: storage_mod.MutationFence | None = None,
    ) -> GroupAggregate:
        """Update Group worker membership, ``gpu_limit_gpus``, or valid lifecycle states."""
        _require_type("req", req, GroupWorkerUpdateRequest)
        _require_type("actor", actor, VerifiedActor)
        _require_type("fence", fence, storage_mod.MutationFence, optional=True)
        actor.require(PrincipalCapabilities.MUTATE_GROUP_WORKERS, operation="update_group_workers")
        resolved_tx_id = req.tx_id if req.tx_id is not None else _generate_tx_id("grp-workers")
        now_str = _normalize_utc(updated_at)

        def _plan(current: GroupAggregate) -> Mapping[str, Any] | None:
            if req.expected_worker_set_epoch is not None and current.worker_set_epoch != req.expected_worker_set_epoch:
                raise ConflictError(
                    "worker_epoch_mismatch",
                    f"Group {current.name.value!r} worker_set_epoch changed: "
                    f"expected {req.expected_worker_set_epoch}, got {current.worker_set_epoch}.",
                    reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                )
            next_workers, changed = _apply_worker_updates(
                current.name,
                current.worker_set,
                req.worker_updates,
                expected_worker_state_epochs=req.expected_worker_state_epochs,
            )
            if not changed:
                return None
            return {
                "worker_set": next_workers,
                "worker_set_epoch": current.worker_set_epoch + 1,
            }

        return self._rt.run_group_mutation(
            req.group_name,
            base_tx_id=resolved_tx_id,
            op_kind="update_group_workers",
            actor=actor,
            updated_at=now_str,
            fence=fence,
            plan=_plan,
        )

    def begin_group_cancel(
        self,
        group_name: GroupName,
        *,
        terminate_running: bool,
        actor: VerifiedActor,
        obligation_id: OperationId | None = None,
        tx_id: TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: storage_mod.MutationFence | None = None,
        failpoint: Callable[[str], None] | None = None,
    ) -> GroupCancelStarted:
        """Reconcile any pinned ``pending_submission`` (Breakpoint 1B), open barrier ``H``, and enqueue."""
        return _gc_cancel.begin_group_cancel(
            self._rt,
            group_name,
            terminate_running=terminate_running,
            actor=actor,
            obligation_id=obligation_id,
            tx_id=tx_id,
            updated_at=updated_at,
            fence=fence,
            failpoint=failpoint,
        )

    def advance_group_cancel_step(
        self,
        req: GroupCancelStepRequest,
        *,
        budget: WorkBudget,
        actor: VerifiedActor,
        fence: storage_mod.MutationFence | None = None,
    ) -> ObligationBusinessStepResult:
        """Advance a ``group_cancel`` barrier lazily over ``member_intervals`` within ``WorkBudget``."""
        return _gc_cancel.advance_group_cancel_step(
            self._rt,
            self._scanner,
            req,
            budget=budget,
            actor=actor,
            fence=fence,
        )

    def begin_worker_removal(
        self,
        group_name: GroupName,
        machine_name: MachineName,
        *,
        terminate_running: bool,
        actor: VerifiedActor,
        obligation_id: OperationId | None = None,
        tx_id: TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: storage_mod.MutationFence | None = None,
        failpoint: Callable[[str], None] | None = None,
    ) -> WorkerRemovalStarted:
        """Transition ``machine_name`` to ``draining``, bind ``removal_obligation_id``, and enqueue obligation."""
        return _gc_worker_removal.begin_worker_removal(
            self._rt,
            group_name,
            machine_name,
            terminate_running=terminate_running,
            actor=actor,
            obligation_id=obligation_id,
            tx_id=tx_id,
            updated_at=updated_at,
            fence=fence,
            failpoint=failpoint,
        )

    def complete_worker_removal_step(
        self,
        req: WorkerRemovalStepRequest,
        *,
        budget: WorkBudget,
        actor: VerifiedActor,
        fence: storage_mod.MutationFence | None = None,
    ) -> ObligationBusinessStepResult:
        """Verify draining worker has zero live attempts, then transition it to ``removing``."""
        return _gc_worker_removal.complete_worker_removal_step(
            self._rt,
            self._scanner,
            req,
            budget=budget,
            actor=actor,
            fence=fence,
        )

    def escalate_worker_removal_terminate(
        self,
        group_name: GroupName,
        machine_name: MachineName,
        obligation_id: OperationId,
        *,
        expected_worker_state_epoch: int,
        actor: VerifiedActor,
        tx_id: TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: storage_mod.MutationFence | None = None,
    ) -> bool:
        """Monotonically escalate an active ``worker_remove`` obligation from drain to ``terminate_running=True``."""
        return _gc_worker_removal.escalate_worker_removal_terminate(
            self._rt,
            group_name,
            machine_name,
            obligation_id,
            expected_worker_state_epoch=expected_worker_state_epoch,
            actor=actor,
            tx_id=tx_id,
            updated_at=updated_at,
            fence=fence,
        )

    def verify_worker_removal_obligation_binding(
        self,
        *,
        obligation_id: OperationId,
        group_name: GroupName,
        machine_name: MachineName,
        expected_worker_state_epoch: int,
        terminate_running: bool,
        cursor: Mapping[str, Any],
    ) -> bool:
        """Verify durable intent and HMAC-signed cursor prove this obligation owns the removal."""
        parsed_intent = self._rt.read_obligation_intent(obligation_id, ensure_durable=True)
        if parsed_intent is None:
            return False
        raw_obl_id, raw_kind, raw_group, raw_machine, auth_terminate, hmac_key = parsed_intent
        if (
            raw_obl_id != obligation_id.value
            or raw_kind != "worker_remove"
            or raw_group != group_name.value
            or raw_machine != machine_name.value
            or auth_terminate != terminate_running
        ):
            return False
        if not cursor:
            return False
        try:
            auth_cursor = _parse_scan_cursor(cursor)
        except (ValidationError, FailClosedError):
            return False
        if (
            auth_cursor.obligation_id != obligation_id.value
            or auth_cursor.group_name != group_name.value
            or auth_cursor.generation != expected_worker_state_epoch
            or auth_cursor.cursor_mac is None
        ):
            return False
        expected_mac = _sign_cursor_dict(auth_cursor.to_dict(), hmac_key)
        return hmac.compare_digest(auth_cursor.cursor_mac.encode("utf-8"), expected_mac.encode("utf-8"))


__all__ = (
    "GroupCancelStarted",
    "GroupCancelStepRequest",
    "GroupControlService",
    "GroupWorkerUpdateRequest",
    "WorkerRemovalStarted",
    "WorkerRemovalStepRequest",
    "classify_worker_removal_stale_outcome",
)
