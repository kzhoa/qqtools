"""Format-7 queue control service for eligible queued, unclaimed Tasks.

Supports ``move_tasks(position="front"|"back")``, ``pause_tasks``,
``resume_tasks``, and ``set_task_placement`` under ``MUTATE_QUEUE_CONTROL``.

Hard invariants:
- ``move_tasks`` allocates monotonic ranks under ``SCHEMA(10, SH) ->
  RANK_AUTHORITY(65, EX)`` and completely releases Rank 65 (asserting an empty
  lock stack) before acquiring ``10(SH) -> sorted 40(EX) -> sorted 50(EX) ->
  sorted 80/81(EX)``.
- Every Task mutation records ``TxDecisionRecord(TASK_WORKLOAD_MUTATION, ...)``,
  marks affected scopes dirty pre-write, and emits ``TaskUpsertedEvent``.
- Cross-owner ``set_task_placement`` marks ``ready:catalog`` (Rank 80), both old
  and new ready-owner scopes (Rank 81), and ``obs:<shard>`` (Rank 81) dirty
  before Task CAS commit, and emits ``ScopeCatalogChangedEvent`` alongside
  ``TaskUpsertedEvent``.
"""

from __future__ import annotations

import secrets
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal

from .. import kernel
from .. import storage as storage_mod
from ._common import empty_mapping as _empty_mapping
from ._common import fail_closed as _fail
from ._common import normalize_utc as _normalize_utc
from .events import (
    NULL_PROJECTION_SINK,
    DomainEvent,
    ProjectionSink,
    ProjectReasonCode,
    ScopeCatalogChangedEvent,
    TaskUpsertedEvent,
    project_reason,
)
from .gather import GatherStore
from .group_cell import GroupAggregate, GroupCellStore
from .layout import ProjectLayout, observation_shard_scope_key, ready_owner_scope_key
from .locks import LockSpec, ProjectLockManager
from .rank_authority import RankAuthorityStore
from .registration import RegistrationRecord, RegistrationStore
from .scope_fence import ScopeFenceStore, ScopeTouch
from .submission_pages import SubmissionPagesStore
from .task_cell import TaskActor, TaskAggregate, TaskCellStore, TxDecisionRecord
from .tx import ProjectTx, TxCommitResult

QueueControlItemStatus = Literal["updated", "unchanged", "rejected"]

_VALID_ITEM_STATUSES: Final[frozenset[str]] = frozenset({"updated", "unchanged", "rejected"})
_VALID_MOVE_POSITIONS: Final[frozenset[str]] = frozenset({"front", "back"})
_READY_CATALOG_SCOPE: Final[kernel.ScopeKey] = kernel.ScopeKey("ready:catalog")
_MAX_PLAN_RETRIES: Final[int] = 4


class _PlanChanged(Exception):
    """Raised inside a locked transaction when pre-planned locks or scopes became stale."""


def _freeze_mapping(value: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise kernel.ValidationError("invalid_metadata", "metadata must be a Mapping.")
    if any(type(key) is not str for key in value):
        raise kernel.ValidationError("invalid_metadata", "metadata keys must be strings.")
    return MappingProxyType(dict(value))


def _require_actor(actor: kernel.VerifiedActor, *, operation: str) -> None:
    if type(actor) is not kernel.VerifiedActor:
        raise kernel.ValidationError("invalid_actor", f"actor must be VerifiedActor, got {type(actor).__name__}.")
    actor.require(kernel.PrincipalCapabilities.MUTATE_QUEUE_CONTROL, operation=operation)


def _validate_task_ids(task_ids: Sequence[kernel.TaskId]) -> tuple[kernel.TaskId, ...]:
    if isinstance(task_ids, (str, bytes, bytearray, Mapping)) or not isinstance(task_ids, Sequence):
        raise kernel.ValidationError("invalid_task_ids", "task_ids must be a sequence of TaskId.")
    items = tuple(task_ids)
    if not items:
        raise kernel.ValidationError("empty_task_ids", "task_ids must be non-empty.")
    seen: set[kernel.TaskId] = set()
    for tid in items:
        if type(tid) is not kernel.TaskId:
            raise kernel.ValidationError("invalid_task_id", f"Expected TaskId, got {type(tid).__name__}.")
        if tid in seen:
            raise kernel.ValidationError("duplicate_task_ids", f"Duplicate task_id in request: {tid.value!r}.")
        seen.add(tid)
    return items


def _resolve_tx_id(tx_id: kernel.TxId | None, prefix: str) -> kernel.TxId:
    if tx_id is None:
        return kernel.TxId(f"{prefix}-{secrets.token_hex(8)}")
    if type(tx_id) is not kernel.TxId:
        raise kernel.ValidationError("invalid_tx_id", f"tx_id must be TxId or None, got {type(tx_id).__name__}.")
    return tx_id


def _attempt_tx_id(base: kernel.TxId, attempt: int) -> kernel.TxId:
    if attempt == 0:
        return base
    return kernel.TxId(f"{base.value[:110]}-r{attempt}-{secrets.token_hex(4)}")


def _derive_task_tx_id(batch_tx_id: kernel.TxId, task_id: kernel.TaskId) -> kernel.TxId:
    """Derive a unique, deterministic, bounded (<= 128 chars) per-task ``TxId``."""
    candidate = f"{batch_tx_id.value}-{task_id.value}"
    if len(candidate) <= kernel.ProtocolBounds.MAX_IDENTIFIER_LENGTH:
        return kernel.TxId(candidate)
    digest = storage_mod.sha256_bytes(f"{batch_tx_id.value}:{task_id.value}".encode("utf-8"))[:12]
    prefix_len = kernel.ProtocolBounds.MAX_IDENTIFIER_LENGTH - len(task_id.value) - len(digest) - 2
    return kernel.TxId(f"{batch_tx_id.value[:prefix_len]}-{digest}-{task_id.value}")


def _validate_fence(fence: storage_mod.MutationFence | None) -> None:
    if fence is not None and type(fence) is not storage_mod.MutationFence:
        raise kernel.ValidationError(
            "invalid_mutation_fence", f"fence must be MutationFence or None, got {type(fence).__name__}."
        )


def _owner_keys_digest(old_owner: kernel.ScopeKey, new_owner: kernel.ScopeKey) -> kernel.Digest:
    return kernel.Digest(storage_mod.canonical_json_digest({"owners": sorted({old_owner.value, new_owner.value})}))


def _rejected_item(
    task_id: kernel.TaskId,
    *,
    reason_code: ProjectReasonCode,
    detail: str,
    task_rev: kernel.Revision | None = None,
) -> QueueControlItemResult:
    return QueueControlItemResult(
        task_id=task_id,
        status="rejected",
        task_rev=task_rev,
        reason=project_reason(reason_code),
        detail=detail,
    )


def _normalize_expected_rev(value: kernel.ExpectedRevision | int | None) -> int | None:
    if value is None:
        return None
    if type(value) is kernel.ExpectedRevision:
        return value.value.value
    return kernel.require_strict_int(value, "expected_rev", min_value=0)


def _check_expected_rev(
    task_id: kernel.TaskId,
    current: TaskAggregate,
    expected_rev: int | None,
) -> QueueControlItemResult | None:
    if expected_rev is None:
        return None
    actual = None if current.rev is None else current.rev.value
    if actual != expected_rev:
        return _rejected_item(
            task_id,
            reason_code=ProjectReasonCode.CAS_CONFLICT,
            detail="concurrent_state_drift",
            task_rev=current.rev,
        )
    return None


def _check_queued_unclaimed(
    task_id: kernel.TaskId,
    task: TaskAggregate | None,
    *,
    has_tombstone: bool,
) -> QueueControlItemResult | None:
    if has_tombstone:
        return _rejected_item(task_id, reason_code=ProjectReasonCode.TASK_CLEANED, detail="task_tombstoned")
    if task is None:
        return _rejected_item(task_id, reason_code=ProjectReasonCode.TASK_NOT_FOUND, detail="task_not_found")
    if task.phase != "queued":
        return _rejected_item(
            task_id,
            reason_code=ProjectReasonCode.VALIDATION_FAILED,
            detail=f"task_phase_{task.phase}",
            task_rev=task.rev,
        )
    if task.active_claim is not None or task.current_attempt is not None:
        return _rejected_item(
            task_id,
            reason_code=ProjectReasonCode.VALIDATION_FAILED,
            detail="task_claimed",
            task_rev=task.rev,
        )
    if task.control.cleanup_pending:
        return _rejected_item(
            task_id,
            reason_code=ProjectReasonCode.VALIDATION_FAILED,
            detail="task_cleanup_pending",
            task_rev=task.rev,
        )
    return None


def validate_placement_for_task(
    task: TaskAggregate,
    placement: kernel.TaskPlacement,
    group: GroupAggregate | None,
    *,
    registration_reader: Callable[[kernel.MachineName], RegistrationRecord | None] | None = None,
) -> QueueControlItemResult | None:
    """Validate placement eligibility for a queued task without mutating state."""
    return _validate_placement_for_task(task, placement, group, registration_reader=registration_reader)


def _validate_placement_for_task(
    task: TaskAggregate,
    placement: kernel.TaskPlacement,
    group: GroupAggregate | None,
    *,
    registration_reader: Callable[[kernel.MachineName], RegistrationRecord | None] | None = None,
) -> QueueControlItemResult | None:
    if task.group_name is None:
        if placement.mode is kernel.PlacementMode.GROUP:
            return _rejected_item(
                task.task_id,
                reason_code=ProjectReasonCode.VALIDATION_FAILED,
                detail="group_placement_requires_group",
                task_rev=task.rev,
            )
        if placement.mode is kernel.PlacementMode.MACHINES and registration_reader is not None:
            for machine in placement.machines:
                reg = registration_reader(machine)
                if reg is None:
                    return _rejected_item(
                        task.task_id,
                        reason_code=ProjectReasonCode.VALIDATION_FAILED,
                        detail=f"machine_not_registered:{machine.value}",
                        task_rev=task.rev,
                    )
                if reg.status != "eligible":
                    return _rejected_item(
                        task.task_id,
                        reason_code=ProjectReasonCode.VALIDATION_FAILED,
                        detail=f"machine_not_eligible:{machine.value}:{reg.status}",
                        task_rev=task.rev,
                    )
    else:
        if group is None or group.name != task.group_name:
            return _rejected_item(
                task.task_id,
                reason_code=ProjectReasonCode.VALIDATION_FAILED,
                detail="group_not_found",
                task_rev=task.rev,
            )
        if placement.mode is kernel.PlacementMode.MACHINES:
            for machine in placement.machines:
                worker = group.worker_set.get(machine.value)
                if worker is None:
                    return _rejected_item(
                        task.task_id,
                        reason_code=ProjectReasonCode.VALIDATION_FAILED,
                        detail=f"machine_not_in_group:{machine.value}",
                        task_rev=task.rev,
                    )
                if worker.state != "active":
                    return _rejected_item(
                        task.task_id,
                        reason_code=ProjectReasonCode.VALIDATION_FAILED,
                        detail=f"worker_not_active:{machine.value}:{worker.state}",
                        task_rev=task.rev,
                    )
                if task.spec_ref.lane is kernel.Lane.GPU and not kernel.fits_worker_gpu_limit(
                    task.spec_ref.requested_gpus, worker.gpu_limit_gpus
                ):
                    return _rejected_item(
                        task.task_id,
                        reason_code=ProjectReasonCode.VALIDATION_FAILED,
                        detail=f"worker_gpu_limit_exceeded:{machine.value}",
                        task_rev=task.rev,
                    )

    return None


def _build_lock_specs(
    locks: ProjectLockManager,
    *,
    groups: set[kernel.GroupName],
    tasks: set[kernel.TaskId],
    scopes: set[kernel.ScopeKey] | None = None,
) -> tuple[LockSpec, ...]:
    scope_specs = (
        ()
        if not scopes
        else tuple(LockSpec(locks.scope_key(scope_key), mode="exclusive") for scope_key in sorted(scopes))
    )
    return (
        LockSpec(locks.schema_key(), mode="shared", create=False),
        *(LockSpec(locks.group_key(group_name), mode="exclusive") for group_name in sorted(groups)),
        *(LockSpec(locks.task_key(task_id), mode="exclusive") for task_id in sorted(tasks)),
        *scope_specs,
    )


def _task_event(
    task: TaskAggregate,
    tx_id: kernel.TxId,
    *,
    previous_ready_owner: kernel.ScopeKey,
    current_ready_owner: kernel.ScopeKey,
) -> TaskUpsertedEvent:
    assert task.rev is not None
    return TaskUpsertedEvent(
        task_id=task.task_id,
        task_rev=task.rev,
        tx_id=tx_id,
        previous_ready_owner=previous_ready_owner,
        current_ready_owner=current_ready_owner,
        entered_terminal=False,
        snapshot=task,
    )


@dataclass(frozen=True, slots=True)
class QueueControlItemResult:
    """Per-task outcome within a ``QueueControlEnvelope``."""

    task_id: kernel.TaskId
    status: QueueControlItemStatus
    task_rev: kernel.Revision | None = None
    previous_queue_rank: int | None = None
    queue_rank: int | None = None
    previous_paused: bool | None = None
    paused: bool | None = None
    previous_placement: kernel.TaskPlacement | None = None
    placement: kernel.TaskPlacement | None = None
    reason: kernel.ReasonRef | None = None
    detail: str | None = None
    tx_id: kernel.TxId | None = None
    previous_expedited: bool | None = None
    expedited: bool | None = None

    def __post_init__(self) -> None:
        if type(self.task_id) is not kernel.TaskId:
            raise kernel.ValidationError("invalid_task_id", "task_id must be a TaskId.")
        if type(self.status) is not str or self.status not in _VALID_ITEM_STATUSES:
            raise kernel.ValidationError("invalid_item_status", f"Invalid status: {self.status!r}.")
        if self.task_rev is not None and type(self.task_rev) is not kernel.Revision:
            raise kernel.ValidationError("invalid_task_rev", "task_rev must be Revision or None.")
        for name in ("previous_queue_rank", "queue_rank"):
            val = getattr(self, name)
            if val is not None:
                kernel.require_strict_int(val, name)
        for name in ("previous_paused", "paused", "previous_expedited", "expedited"):
            val = getattr(self, name)
            if val is not None:
                kernel.require_strict_bool(val, name)
        for name in ("previous_placement", "placement"):
            val = getattr(self, name)
            if val is not None and type(val) is not kernel.TaskPlacement:
                raise kernel.ValidationError(f"invalid_{name}", f"{name} must be TaskPlacement or None.")
        if self.reason is not None and type(self.reason) is not kernel.ReasonRef:
            raise kernel.ValidationError("invalid_reason", "reason must be ReasonRef or None.")
        if self.detail is not None:
            kernel.require_bounded_utf8(self.detail, "detail", max_bytes=256)
        if self.tx_id is not None and type(self.tx_id) is not kernel.TxId:
            raise kernel.ValidationError("invalid_tx_id", "tx_id must be TxId or None.")


@dataclass(frozen=True, slots=True)
class QueueControlEnvelope:
    """Aggregated outcome returned by all ``QueueControlService`` operations."""

    operation: str
    tx_id: kernel.TxId
    items: tuple[QueueControlItemResult, ...]
    updated_count: int = 0
    unchanged_count: int = 0
    rejected_count: int = 0
    events: tuple[DomainEvent, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=_empty_mapping)

    def __post_init__(self) -> None:
        kernel.require_bounded_utf8(self.operation, "operation", max_bytes=128)
        if type(self.tx_id) is not kernel.TxId:
            raise kernel.ValidationError("invalid_tx_id", "tx_id must be a TxId.")
        if isinstance(self.items, (str, bytes, bytearray)) or not isinstance(self.items, Sequence):
            raise kernel.ValidationError("invalid_items", "items must be a sequence of QueueControlItemResult.")
        items = tuple(self.items)
        if any(type(item) is not QueueControlItemResult for item in items):
            raise kernel.ValidationError("invalid_items", "All items must be QueueControlItemResult instances.")
        object.__setattr__(self, "items", items)
        kernel.require_strict_int(self.updated_count, "updated_count", min_value=0)
        kernel.require_strict_int(self.unchanged_count, "unchanged_count", min_value=0)
        kernel.require_strict_int(self.rejected_count, "rejected_count", min_value=0)
        if isinstance(self.events, (str, bytes, bytearray)) or not isinstance(self.events, Sequence):
            raise kernel.ValidationError("invalid_events", "events must be a sequence of DomainEvent.")
        object.__setattr__(self, "events", tuple(self.events))
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))

    @classmethod
    def from_items(
        cls,
        *,
        operation: str,
        tx_id: kernel.TxId,
        items: Sequence[QueueControlItemResult],
        events: Sequence[DomainEvent] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> QueueControlEnvelope:
        item_tuple = tuple(items)
        return cls(
            operation=operation,
            tx_id=tx_id,
            items=item_tuple,
            updated_count=sum(1 for item in item_tuple if item.status == "updated"),
            unchanged_count=sum(1 for item in item_tuple if item.status == "unchanged"),
            rejected_count=sum(1 for item in item_tuple if item.status == "rejected"),
            events=tuple(events),
            metadata=_freeze_mapping(metadata),
        )


class QueueControlService:
    """Authoritative queue control operations for queued, unclaimed Format-7 Tasks."""

    def __init__(
        self,
        layout: ProjectLayout | Path,
        *,
        project_id: kernel.ProjectId | str,
        storage: storage_mod.DurableStore,
        locks: ProjectLockManager | None = None,
        task_store: TaskCellStore | None = None,
        group_store: GroupCellStore | None = None,
        rank_authority: RankAuthorityStore | None = None,
        scope_fences: ScopeFenceStore | None = None,
        pages_store: SubmissionPagesStore | None = None,
        project_tx: ProjectTx | None = None,
        projection_sink: ProjectionSink = NULL_PROJECTION_SINK,
        staging: storage_mod.StagingArea | None = None,
    ) -> None:
        self._layout = layout if type(layout) is ProjectLayout else ProjectLayout(layout)
        self._project_id = project_id if type(project_id) is kernel.ProjectId else kernel.ProjectId(project_id)
        self._storage = storage
        self._locks = locks if locks is not None else ProjectLockManager(self._layout)
        self._staging = (
            staging
            if staging is not None
            else storage_mod.StagingArea(self._layout.tmp_dir, "project", "queue-controls")
        )
        self._tasks = (
            task_store
            if task_store is not None
            else TaskCellStore(self._layout, storage=self._storage, locks=self._locks, staging=self._staging)
        )
        self._groups = (
            group_store
            if group_store is not None
            else GroupCellStore(self._layout, storage=self._storage, locks=self._locks, staging=self._staging)
        )
        self._ranks = (
            rank_authority
            if rank_authority is not None
            else RankAuthorityStore(self._layout, storage=self._storage, locks=self._locks, staging=self._staging)
        )
        self._scope_fences = (
            scope_fences
            if scope_fences is not None
            else ScopeFenceStore(self._layout, project_id=self._project_id, storage=self._storage, locks=self._locks)
        )
        self._registrations = RegistrationStore(self._layout, storage=self._storage, locks=self._locks)
        self._pages = (
            pages_store
            if pages_store is not None
            else SubmissionPagesStore(self._layout, storage=self._storage, locks=self._locks)
        )
        self._tx = (
            project_tx
            if project_tx is not None
            else ProjectTx(
                self._layout,
                project_id=self._project_id,
                storage=self._storage,
                locks=self._locks,
                scope_fences=self._scope_fences,
                projection_sink=projection_sink,
            )
        )
        self._gathers = GatherStore(
            self._layout,
            project_id=self._project_id,
            storage=self._storage,
            locks=self._locks,
            task_store=self._tasks,
            group_store=self._groups,
            registration_store=self._registrations,
            scope_fences=self._scope_fences,
            project_tx=self._tx,
        )

    def _read_task_optimistic(self, task_id: kernel.TaskId) -> tuple[TaskAggregate | None, bool]:
        if self._tasks.has_tombstone(task_id):
            return None, True
        return self._tasks.read_task(task_id, ensure_durable=False), False

    def _read_task_under_lock(self, task_id: kernel.TaskId) -> tuple[TaskAggregate | None, bool]:
        if self._tasks.has_tombstone(task_id):
            return None, True
        return self._tasks.read_task(task_id, ensure_durable=True), False

    def _prepare_and_publish_task(
        self,
        current: TaskAggregate,
        *,
        tx_id: kernel.TxId,
        op_kind: str,
        summary: Mapping[str, Any],
        actor: kernel.VerifiedActor,
        updated_at: str,
        new_scheduling: Any = None,
        new_placement: kernel.TaskPlacement | None = None,
    ) -> TaskAggregate:
        if current.rev is None or current.cell_incarnation is None:
            _fail("corrupt_task_cell", f"Task {current.task_id.value!r} missing rev or cell_incarnation.")
        assert current.rev is not None and current.cell_incarnation is not None
        nonce = secrets.token_hex(16)
        target_rev = current.rev.value + 1
        digest = kernel.Digest(
            storage_mod.canonical_json_digest(
                {"task_id": current.task_id.value, "tx_id": tx_id.value, "op_kind": op_kind, **dict(summary)}
            )
        )
        decision = TxDecisionRecord(
            tx_id=tx_id,
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            op_kind=op_kind,
            outcome="committed",
            commit_nonce=nonce,
            input_digest=digest,
            rev=target_rev,
            summary=summary,
        )
        updates: dict[str, Any] = {
            "updated_at": updated_at,
            "actor": TaskActor.from_verified(actor),
        }
        if new_scheduling is not None:
            updates["scheduling"] = new_scheduling
        if new_placement is not None:
            updates["placement"] = new_placement
        bounded, pre_commit = self._tasks.prepare_overflows(
            current,
            tx_id=tx_id,
            add_decisions=(decision,),
            **updates,
        )
        pre_commit()
        cell = self._tasks.cell(current.task_id)
        outcome = cell.cas_publish(
            current.rev.value,
            bounded.to_payload(),
            tx_id=tx_id.value,
            commit_nonce=nonce,
            causal_chain_verifier=self._tasks.build_causal_chain_verifier(current.task_id),
            expected_incarnation=current.cell_incarnation.value,
        )
        if isinstance(outcome, storage_mod.Lost):
            raise kernel.ConflictError(
                "task_cas_lost",
                f"Lost Task CAS for {current.task_id.value!r} at rev {current.rev.value} "
                f"to winner rev {outcome.winner_rev}.",
                reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
            )
        if isinstance(outcome, storage_mod.Unknown):
            raise kernel.FailClosedError(
                "task_cas_unknown",
                f"{outcome.stage}: {outcome.reason}",
                reason=project_reason(ProjectReasonCode.TX_INDETERMINATE),
            )
        readback = cell.read_version(outcome.proof.rev, ensure_durable=False)
        if isinstance(readback, storage_mod.CellReadPresent):
            return TaskAggregate.from_cell_snapshot(readback.snapshot)
        return replace(
            bounded,
            rev=kernel.Revision(outcome.proof.rev),
            cell_incarnation=kernel.Incarnation(outcome.proof.cell_incarnation),
        )

    def _plan_batch_locked(
        self,
        task_ids: tuple[kernel.TaskId, ...],
        *,
        candidate_filter: Any = None,
    ) -> tuple[
        dict[kernel.TaskId, QueueControlItemResult],
        set[kernel.TaskId],
        set[kernel.GroupName],
        dict[kernel.TaskId, tuple[kernel.ScopeKey, int]],
    ]:
        pre_results: dict[kernel.TaskId, QueueControlItemResult] = {}
        planned_tasks: set[kernel.TaskId] = set()
        planned_groups: set[kernel.GroupName] = set()
        scope_map: dict[kernel.TaskId, tuple[kernel.ScopeKey, int]] = {}
        for tid in task_ids:
            agg, tombstoned = self._read_task_optimistic(tid)
            rej = _check_queued_unclaimed(tid, agg, has_tombstone=tombstoned)
            if rej is not None:
                pre_results[tid] = rej
                continue
            assert agg is not None
            if candidate_filter is not None:
                unchanged = candidate_filter(agg)
                if unchanged is not None:
                    pre_results[tid] = unchanged
                    continue
            owner = ready_owner_scope_key(agg.placement, group_name=agg.group_name)
            min_rev = 1 if agg.rev is None else agg.rev.value + 1
            planned_tasks.add(tid)
            if agg.group_name is not None:
                planned_groups.add(agg.group_name)
            scope_map[tid] = (owner, min_rev)
        return pre_results, planned_tasks, planned_groups, scope_map

    def _verify_task_coverage(
        self,
        agg: TaskAggregate,
        *,
        planned_groups: set[kernel.GroupName],
        planned_scopes: set[kernel.ScopeKey],
    ) -> tuple[kernel.ScopeKey, kernel.ScopeKey]:
        if agg.group_name is not None and agg.group_name not in planned_groups:
            raise _PlanChanged()
        owner = ready_owner_scope_key(agg.placement, group_name=agg.group_name)
        obs = observation_shard_scope_key(agg.task_id)
        if owner not in planned_scopes or obs not in planned_scopes:
            raise _PlanChanged()
        return owner, obs

    def _mark_task_scopes_pre_write(
        self,
        task: TaskAggregate,
        *,
        task_tx_id: kernel.TxId,
        owner: kernel.ScopeKey,
        obs: kernel.ScopeKey,
        op_kind: str,
        updated_at: str,
        actor: kernel.VerifiedActor,
        fence: storage_mod.MutationFence | None,
    ) -> None:
        target_min_rev = 1 if task.rev is None else task.rev.value + 1
        for scope_key in sorted({owner, obs}):
            touch = ScopeTouch(
                scope_key=scope_key,
                entity_kind="task",
                subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                subject_id=task.task_id.value,
                min_source_rev=target_min_rev,
                op_kind=op_kind,
            )
            self._scope_fences.mark_pending_pre_write(
                touch,
                tx_id=task_tx_id,
                updated_at=updated_at,
                actor=actor,
                mutation_fence=fence,
                bump_on_existing=True,
            )

    def _run_batch_queued_task_mutation(
        self,
        *,
        ordered_ids: tuple[kernel.TaskId, ...],
        op_kind: str,
        base_tx_id: kernel.TxId,
        actor: kernel.VerifiedActor,
        expected_revs: Mapping[kernel.TaskId, kernel.ExpectedRevision | int] | None,
        resolved_updated_at: str,
        fence: storage_mod.MutationFence | None,
        build_update: Callable[
            [TaskAggregate, kernel.TxId],
            tuple[Any, dict[str, Any], Callable[[TaskAggregate], QueueControlItemResult]],
        ],
        candidate_filter: Callable[[TaskAggregate], QueueControlItemResult | None] | None = None,
        locked_filter: Callable[[TaskAggregate], QueueControlItemResult | None] | None = None,
        eligible_subset: frozenset[kernel.TaskId] | None = None,
        fallback_pre_results: Mapping[kernel.TaskId, QueueControlItemResult] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> QueueControlEnvelope:
        for attempt in range(_MAX_PLAN_RETRIES):
            attempt_tx = _attempt_tx_id(base_tx_id, attempt)
            refreshed_pre, planned_tasks, planned_groups, scope_map = self._plan_batch_locked(
                ordered_ids, candidate_filter=candidate_filter
            )
            if eligible_subset is not None:
                active_ids = [tid for tid in ordered_ids if tid in eligible_subset]
                for tid in active_ids:
                    if tid not in refreshed_pre:
                        planned_tasks.add(tid)
                lock_task_ids = {tid for tid in active_ids if tid in scope_map}
                if not lock_task_ids:
                    items = [refreshed_pre.get(tid) or (fallback_pre_results or {})[tid] for tid in ordered_ids]
                    return QueueControlEnvelope.from_items(
                        operation=op_kind,
                        tx_id=attempt_tx,
                        items=items,
                        metadata=metadata,
                    )
                planned_scopes: set[kernel.ScopeKey] = set()
                for tid, (owner, _min_rev) in scope_map.items():
                    if tid in eligible_subset:
                        planned_scopes.add(owner)
                        planned_scopes.add(observation_shard_scope_key(tid))
                iter_ids = [tid for tid in active_ids if tid in scope_map]
                initial_results = {
                    tid: refreshed_pre.get(tid) or (fallback_pre_results or {})[tid]
                    for tid in ordered_ids
                    if tid in refreshed_pre or tid not in eligible_subset
                }
            else:
                if not planned_tasks:
                    return QueueControlEnvelope.from_items(
                        operation=op_kind,
                        tx_id=attempt_tx,
                        items=[refreshed_pre[tid] for tid in ordered_ids],
                        metadata=metadata,
                    )
                lock_task_ids = planned_tasks
                planned_scopes = set()
                for tid, (owner, _min_rev) in scope_map.items():
                    planned_scopes.add(owner)
                    planned_scopes.add(observation_shard_scope_key(tid))
                iter_ids = sorted(planned_tasks)
                initial_results = dict(refreshed_pre)

            lock_specs = _build_lock_specs(
                self._locks,
                groups=planned_groups,
                tasks=lock_task_ids,
                scopes=planned_scopes,
            )

            def _action() -> TxCommitResult[QueueControlEnvelope]:
                results_by_id: dict[kernel.TaskId, QueueControlItemResult] = dict(initial_results)
                to_update: list[tuple[TaskAggregate, kernel.ScopeKey, kernel.ScopeKey, kernel.TxId]] = []
                for tid in iter_ids:
                    current, tombstoned = self._read_task_under_lock(tid)
                    rej = _check_queued_unclaimed(tid, current, has_tombstone=tombstoned)
                    if rej is not None:
                        results_by_id[tid] = rej
                        continue
                    assert current is not None
                    exp_rev = _normalize_expected_rev(expected_revs.get(tid) if expected_revs else None)
                    drift_rej = _check_expected_rev(tid, current, exp_rev)
                    if drift_rej is not None:
                        results_by_id[tid] = drift_rej
                        continue
                    if locked_filter is not None:
                        filtered = locked_filter(current)
                        if filtered is not None:
                            results_by_id[tid] = filtered
                            continue
                    owner, obs = self._verify_task_coverage(
                        current, planned_groups=planned_groups, planned_scopes=planned_scopes
                    )
                    task_tx_id = _derive_task_tx_id(attempt_tx, current.task_id)
                    to_update.append((current, owner, obs, task_tx_id))

                # Phase 1: mark every task's own (task_tx_id, subject_id=task_id)
                # pending intent on its owner and observation scopes BEFORE any CAS.
                for current, owner, obs, task_tx_id in to_update:
                    self._mark_task_scopes_pre_write(
                        current,
                        task_tx_id=task_tx_id,
                        owner=owner,
                        obs=obs,
                        op_kind=op_kind,
                        updated_at=resolved_updated_at,
                        actor=actor,
                        fence=fence,
                    )

                # Phase 2: commit each Task cell with its matching per-task tx_id.
                events: list[DomainEvent] = []
                for current, owner, _obs, task_tx_id in to_update:
                    new_scheduling, summary, make_result = build_update(current, task_tx_id)
                    updated = self._prepare_and_publish_task(
                        current,
                        tx_id=task_tx_id,
                        op_kind=op_kind,
                        summary=summary,
                        actor=actor,
                        updated_at=resolved_updated_at,
                        new_scheduling=new_scheduling,
                    )
                    events.append(
                        _task_event(
                            updated,
                            task_tx_id,
                            previous_ready_owner=owner,
                            current_ready_owner=owner,
                        )
                    )
                    results_by_id[current.task_id] = make_result(updated)

                envelope = QueueControlEnvelope.from_items(
                    operation=op_kind,
                    tx_id=attempt_tx,
                    items=[results_by_id[tid] for tid in ordered_ids],
                    events=events,
                    metadata=metadata,
                )
                return TxCommitResult(
                    outcome="won",
                    value=envelope,
                    winner_tx_id=attempt_tx,
                    events=tuple(events),
                )

            try:
                tx_result = self._tx.run_locked_tx(
                    locks=lock_specs,
                    scope_touches=(),
                    tx_id=attempt_tx,
                    action=_action,
                    actor=actor,
                    updated_at=resolved_updated_at,
                    mutation_fence=fence,
                )
                assert tx_result.value is not None
                return tx_result.value
            except _PlanChanged:
                self._locks.assert_stack_empty()
                continue

        raise kernel.ConflictError(
            "queue_control_plan_churn",
            f"Exceeded {_MAX_PLAN_RETRIES} replan attempts for {op_kind}.",
            reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
        )

    def move_tasks(
        self,
        task_ids: Sequence[kernel.TaskId],
        *,
        position: Literal["front", "back"],
        actor: kernel.VerifiedActor,
        expected_revs: Mapping[kernel.TaskId, kernel.ExpectedRevision | int] | None = None,
        tx_id: kernel.TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: storage_mod.MutationFence | None = None,
    ) -> QueueControlEnvelope:
        """Move eligible queued, unclaimed Tasks to the front or back of the queue.

        Strictly allocates monotonic ranks under ``SCHEMA(10, SH) ->
        RANK_AUTHORITY(65, EX)`` and completely releases Rank 65 before acquiring
        ``10(SH) -> sorted 40(EX) -> sorted 50(EX) -> sorted 81(EX)``.
        """
        _require_actor(actor, operation="move_tasks")
        if type(position) is not str or position not in _VALID_MOVE_POSITIONS:
            raise kernel.ValidationError(
                "invalid_move_position", f"position must be 'front' or 'back', got {position!r}."
            )
        ordered_ids = _validate_task_ids(task_ids)
        _validate_fence(fence)
        resolved_updated_at = _normalize_utc(updated_at)
        op_kind = f"move_tasks_{position}"
        base_tx_id = _resolve_tx_id(tx_id, f"mv-{position}")

        self._locks.assert_stack_empty()
        pre_results, planned_tasks, _planned_groups, _scope_map = self._plan_batch_locked(ordered_ids)
        if not planned_tasks:
            return QueueControlEnvelope.from_items(
                operation=op_kind,
                tx_id=base_tx_id,
                items=[pre_results[tid] for tid in ordered_ids],
                metadata={"position": position},
            )

        # Allocate strictly in caller order for currently eligible tasks, then
        # completely release Rank 65 before entering the task/scope transaction.
        eligible_in_order = [tid for tid in ordered_ids if tid in planned_tasks]
        rank_tx_id = kernel.TxId(f"{base_tx_id.value[:110]}-rank")
        if position == "front":
            allocated = self._ranks.allocate_front(
                len(eligible_in_order), tx_id=rank_tx_id, actor=actor, mutation_fence=fence
            )
        else:
            allocated = self._ranks.allocate_back(
                len(eligible_in_order), tx_id=rank_tx_id, actor=actor, mutation_fence=fence
            )
        self._locks.assert_stack_empty()

        rank_by_task: dict[kernel.TaskId, int] = {
            tid: allocated.start + offset for offset, tid in enumerate(eligible_in_order)
        }

        def _build_move(
            current: TaskAggregate, task_tx_id: kernel.TxId
        ) -> tuple[Any, dict[str, Any], Callable[[TaskAggregate], QueueControlItemResult]]:
            prev_rank = current.scheduling.queue_rank
            new_rank = rank_by_task[current.task_id]
            new_scheduling = replace(
                current.scheduling,
                queue_rank=new_rank,
                ready_generation=current.scheduling.ready_generation + 1,
            )
            summary = {"position": position, "previous_queue_rank": prev_rank, "queue_rank": new_rank}
            return (
                new_scheduling,
                summary,
                lambda updated: QueueControlItemResult(
                    task_id=current.task_id,
                    status="updated",
                    task_rev=updated.rev,
                    previous_queue_rank=prev_rank,
                    queue_rank=new_rank,
                    tx_id=task_tx_id,
                ),
            )

        return self._run_batch_queued_task_mutation(
            ordered_ids=ordered_ids,
            op_kind=op_kind,
            base_tx_id=base_tx_id,
            actor=actor,
            expected_revs=expected_revs,
            resolved_updated_at=resolved_updated_at,
            fence=fence,
            build_update=_build_move,
            eligible_subset=frozenset(rank_by_task),
            fallback_pre_results=pre_results,
            metadata={"position": position, "rank_range": [allocated.start, allocated.end]},
        )

    def _toggle_pause_tasks(
        self,
        task_ids: Sequence[kernel.TaskId],
        *,
        target_paused: bool,
        op_kind: str,
        tx_prefix: str,
        actor: kernel.VerifiedActor,
        expected_revs: Mapping[kernel.TaskId, kernel.ExpectedRevision | int] | None = None,
        tx_id: kernel.TxId | None,
        updated_at: datetime | str | None,
        fence: storage_mod.MutationFence | None,
    ) -> QueueControlEnvelope:
        _require_actor(actor, operation=op_kind)
        ordered_ids = _validate_task_ids(task_ids)
        _validate_fence(fence)
        resolved_updated_at = _normalize_utc(updated_at)
        base_tx_id = _resolve_tx_id(tx_id, tx_prefix)

        def _unchanged_if_already_target(agg: TaskAggregate) -> QueueControlItemResult | None:
            if agg.scheduling.paused is target_paused:
                return QueueControlItemResult(
                    task_id=agg.task_id,
                    status="unchanged",
                    task_rev=agg.rev,
                    previous_paused=agg.scheduling.paused,
                    paused=agg.scheduling.paused,
                )
            return None

        released_gathers: dict[kernel.TaskId, kernel.GatherBinding] = {}

        def _build_pause(
            current: TaskAggregate, task_tx_id: kernel.TxId
        ) -> tuple[Any, dict[str, Any], Callable[[TaskAggregate], QueueControlItemResult]]:
            prev_paused = current.scheduling.paused
            release_binding = current.scheduling.gather if target_paused else None
            if release_binding is not None:
                released_gathers[current.task_id] = release_binding
            new_scheduling = replace(
                current.scheduling,
                paused=target_paused,
                paused_at=resolved_updated_at if target_paused else None,
                gather=None if target_paused else current.scheduling.gather,
                ready_generation=current.scheduling.ready_generation + 1,
            )
            summary = {"previous_paused": prev_paused, "paused": target_paused}
            return (
                new_scheduling,
                summary,
                lambda updated: QueueControlItemResult(
                    task_id=current.task_id,
                    status="updated",
                    task_rev=updated.rev,
                    previous_paused=prev_paused,
                    paused=target_paused,
                    tx_id=task_tx_id,
                ),
            )

        self._locks.assert_stack_empty()
        env = self._run_batch_queued_task_mutation(
            ordered_ids=ordered_ids,
            op_kind=op_kind,
            base_tx_id=base_tx_id,
            actor=actor,
            expected_revs=expected_revs,
            resolved_updated_at=resolved_updated_at,
            fence=fence,
            build_update=_build_pause,
            candidate_filter=_unchanged_if_already_target,
            locked_filter=_unchanged_if_already_target,
        )
        if target_paused and released_gathers:
            updated_ids = {item.task_id for item in env.items if item.status == "updated"}
            for tid in updated_ids:
                binding = released_gathers.get(tid)
                if binding is not None:
                    self._gathers.release_task_gather_binding(
                        tid,
                        binding,
                        actor=actor,
                        updated_at=resolved_updated_at,
                        mutation_fence=fence,
                    )
        return env

    def expedite_tasks(
        self,
        task_ids: Sequence[kernel.TaskId],
        *,
        expedited: bool,
        actor: kernel.VerifiedActor,
        expected_revs: Mapping[kernel.TaskId, kernel.ExpectedRevision | int] | None = None,
        tx_id: kernel.TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: storage_mod.MutationFence | None = None,
    ) -> QueueControlEnvelope:
        """Set or clear ``expedited`` on eligible queued, unclaimed, committed Tasks."""
        _require_actor(actor, operation="expedite_tasks")
        kernel.require_strict_bool(expedited, "expedited")
        ordered_ids = _validate_task_ids(task_ids)
        _validate_fence(fence)
        resolved_updated_at = _normalize_utc(updated_at)
        base_tx_id = _resolve_tx_id(tx_id, "expedite")

        def _locked_filter(current: TaskAggregate) -> QueueControlItemResult | None:
            if current.submission_op_id is not None:
                manifest = self._pages.read_manifest(current.submission_op_id, ensure_durable=True)
                if manifest is None or manifest.state != "COMMITTED":
                    return _rejected_item(
                        current.task_id,
                        reason_code=ProjectReasonCode.VALIDATION_FAILED,
                        detail="submission_uncommitted",
                        task_rev=current.rev,
                    )
            if current.scheduling.expedited is expedited:
                return QueueControlItemResult(
                    task_id=current.task_id,
                    status="unchanged",
                    task_rev=current.rev,
                    previous_expedited=current.scheduling.expedited,
                    expedited=current.scheduling.expedited,
                )
            return None

        def _build_expedite(
            current: TaskAggregate, task_tx_id: kernel.TxId
        ) -> tuple[Any, dict[str, Any], Callable[[TaskAggregate], QueueControlItemResult]]:
            prev_expedited = current.scheduling.expedited
            new_scheduling = replace(
                current.scheduling,
                expedited=expedited,
                ready_generation=current.scheduling.ready_generation + 1,
            )
            summary = {"previous_expedited": prev_expedited, "expedited": expedited}
            return (
                new_scheduling,
                summary,
                lambda updated: QueueControlItemResult(
                    task_id=current.task_id,
                    status="updated",
                    task_rev=updated.rev,
                    previous_expedited=prev_expedited,
                    expedited=expedited,
                    tx_id=task_tx_id,
                ),
            )

        self._locks.assert_stack_empty()
        return self._run_batch_queued_task_mutation(
            ordered_ids=ordered_ids,
            op_kind="expedite",
            base_tx_id=base_tx_id,
            actor=actor,
            expected_revs=expected_revs,
            resolved_updated_at=resolved_updated_at,
            fence=fence,
            locked_filter=_locked_filter,
            build_update=_build_expedite,
            metadata={"expedited": expedited},
        )

    def pause_tasks(
        self,
        task_ids: Sequence[kernel.TaskId],
        *,
        actor: kernel.VerifiedActor,
        expected_revs: Mapping[kernel.TaskId, kernel.ExpectedRevision | int] | None = None,
        tx_id: kernel.TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: storage_mod.MutationFence | None = None,
    ) -> QueueControlEnvelope:
        """Pause eligible queued, unclaimed Tasks (idempotent ``unchanged`` if already paused)."""
        return self._toggle_pause_tasks(
            task_ids,
            target_paused=True,
            op_kind="pause_task",
            tx_prefix="pause",
            actor=actor,
            expected_revs=expected_revs,
            tx_id=tx_id,
            updated_at=updated_at,
            fence=fence,
        )

    def resume_tasks(
        self,
        task_ids: Sequence[kernel.TaskId],
        *,
        actor: kernel.VerifiedActor,
        expected_revs: Mapping[kernel.TaskId, kernel.ExpectedRevision | int] | None = None,
        tx_id: kernel.TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: storage_mod.MutationFence | None = None,
    ) -> QueueControlEnvelope:
        """Resume eligible paused queued, unclaimed Tasks (idempotent ``unchanged`` if already active)."""
        return self._toggle_pause_tasks(
            task_ids,
            target_paused=False,
            op_kind="resume_task",
            tx_prefix="resume",
            actor=actor,
            expected_revs=expected_revs,
            tx_id=tx_id,
            updated_at=updated_at,
            fence=fence,
        )

    def set_task_placement(
        self,
        task_id: kernel.TaskId,
        placement: kernel.TaskPlacement,
        *,
        actor: kernel.VerifiedActor,
        expected_rev: kernel.ExpectedRevision | int | None = None,
        tx_id: kernel.TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: storage_mod.MutationFence | None = None,
    ) -> QueueControlEnvelope:
        """Update placement of an eligible queued, unclaimed Task.

        When the ready-owner scope changes (``old_owner != new_owner``), marks
        ``ready:catalog`` (Rank 80), ``old_owner`` (Rank 81), ``new_owner``
        (Rank 81), and ``obs:<shard>`` (Rank 81) dirty before Task CAS commit,
        and emits both ``TaskUpsertedEvent`` and ``ScopeCatalogChangedEvent``.
        """
        _require_actor(actor, operation="set_task_placement")
        if type(task_id) is not kernel.TaskId:
            raise kernel.ValidationError("invalid_task_id", f"Expected TaskId, got {type(task_id).__name__}.")
        if type(placement) is not kernel.TaskPlacement:
            raise kernel.ValidationError(
                "invalid_task_placement", f"Expected TaskPlacement, got {type(placement).__name__}."
            )
        _validate_fence(fence)
        resolved_updated_at = _normalize_utc(updated_at)
        op_kind = "set_task_placement"
        base_tx_id = _resolve_tx_id(tx_id, "place")

        self._locks.assert_stack_empty()
        for attempt in range(_MAX_PLAN_RETRIES):
            attempt_tx = _attempt_tx_id(base_tx_id, attempt)
            opt_task, opt_tombstoned = self._read_task_optimistic(task_id)
            rej = _check_queued_unclaimed(task_id, opt_task, has_tombstone=opt_tombstoned)
            if rej is not None:
                return QueueControlEnvelope.from_items(operation=op_kind, tx_id=attempt_tx, items=(rej,))
            assert opt_task is not None

            opt_group = (
                self._groups.read_group(opt_task.group_name, ensure_durable=False)
                if opt_task.group_name is not None
                else None
            )
            placement_rej = _validate_placement_for_task(
                opt_task,
                placement,
                opt_group,
                registration_reader=lambda m: self._registrations.read_machine_registration(m, ensure_durable=False),
            )
            if placement_rej is not None:
                return QueueControlEnvelope.from_items(operation=op_kind, tx_id=attempt_tx, items=(placement_rej,))

            if opt_task.placement == placement:
                return QueueControlEnvelope.from_items(
                    operation=op_kind,
                    tx_id=attempt_tx,
                    items=(
                        QueueControlItemResult(
                            task_id=task_id,
                            status="unchanged",
                            task_rev=opt_task.rev,
                            previous_placement=opt_task.placement,
                            placement=opt_task.placement,
                        ),
                    ),
                )

            planned_groups: set[kernel.GroupName] = {opt_task.group_name} if opt_task.group_name is not None else set()
            old_owner = ready_owner_scope_key(opt_task.placement, group_name=opt_task.group_name)
            new_owner = ready_owner_scope_key(placement, group_name=opt_task.group_name)
            target_min_rev = 1 if opt_task.rev is None else opt_task.rev.value + 1
            obs_scope = observation_shard_scope_key(task_id)
            planned_scopes: dict[kernel.ScopeKey, int] = {
                old_owner: target_min_rev,
                new_owner: target_min_rev,
                obs_scope: target_min_rev,
            }
            if old_owner != new_owner:
                planned_scopes[_READY_CATALOG_SCOPE] = target_min_rev
            lock_specs = _build_lock_specs(
                self._locks,
                groups=planned_groups,
                tasks={task_id},
                scopes=set(planned_scopes),
            )
            if opt_task.group_name is None and placement.mode is kernel.PlacementMode.MACHINES:
                machine_specs = tuple(
                    LockSpec(self._locks.machine_key(m), mode="shared", create=False)
                    for m in sorted(placement.machines, key=lambda x: x.value)
                    if self._layout.machine_lock_file(m).exists()
                )
                lock_specs = (*lock_specs, *machine_specs)

            released_gather: kernel.GatherBinding | None = None

            def _action() -> TxCommitResult[QueueControlEnvelope]:
                nonlocal released_gather
                current, tombstoned = self._read_task_under_lock(task_id)
                cur_rej = _check_queued_unclaimed(task_id, current, has_tombstone=tombstoned)
                if cur_rej is not None:
                    return TxCommitResult(
                        outcome="won",
                        value=QueueControlEnvelope.from_items(operation=op_kind, tx_id=attempt_tx, items=(cur_rej,)),
                        winner_tx_id=attempt_tx,
                        events=(),
                    )
                assert current is not None
                drift_rej = _check_expected_rev(task_id, current, _normalize_expected_rev(expected_rev))
                if drift_rej is not None:
                    return TxCommitResult(
                        outcome="won",
                        value=QueueControlEnvelope.from_items(operation=op_kind, tx_id=attempt_tx, items=(drift_rej,)),
                        winner_tx_id=attempt_tx,
                        events=(),
                    )
                if current.group_name is not None and current.group_name not in planned_groups:
                    raise _PlanChanged()
                cur_group = (
                    self._groups.read_group(current.group_name, ensure_durable=True)
                    if current.group_name is not None
                    else None
                )
                cur_place_rej = _validate_placement_for_task(
                    current,
                    placement,
                    cur_group,
                    registration_reader=lambda m: self._registrations._read_cell(m, durable=True),
                )
                if cur_place_rej is not None:
                    return TxCommitResult(
                        outcome="won",
                        value=QueueControlEnvelope.from_items(
                            operation=op_kind, tx_id=attempt_tx, items=(cur_place_rej,)
                        ),
                        winner_tx_id=attempt_tx,
                        events=(),
                    )
                if current.placement == placement:
                    unchanged_item = QueueControlItemResult(
                        task_id=task_id,
                        status="unchanged",
                        task_rev=current.rev,
                        previous_placement=current.placement,
                        placement=current.placement,
                    )
                    return TxCommitResult(
                        outcome="won",
                        value=QueueControlEnvelope.from_items(
                            operation=op_kind, tx_id=attempt_tx, items=(unchanged_item,)
                        ),
                        winner_tx_id=attempt_tx,
                        events=(),
                    )

                cur_old_owner = ready_owner_scope_key(current.placement, group_name=current.group_name)
                cur_new_owner = ready_owner_scope_key(placement, group_name=current.group_name)
                cur_cross_owner = cur_old_owner != cur_new_owner
                cur_min_rev = 1 if current.rev is None else current.rev.value + 1
                required_scopes = {cur_old_owner, cur_new_owner, obs_scope}
                if cur_cross_owner:
                    required_scopes.add(_READY_CATALOG_SCOPE)
                for sk in required_scopes:
                    covered = planned_scopes.get(sk)
                    if covered is None or cur_min_rev > covered:
                        raise _PlanChanged()

                prev_placement = current.placement
                cur_gather = current.scheduling.gather
                release_gather = cur_gather is not None and (
                    placement.mode is kernel.PlacementMode.MACHINES
                    and cur_gather.target_machine not in placement.machines
                )
                if release_gather:
                    released_gather = cur_gather
                new_scheduling = replace(
                    current.scheduling,
                    gather=None if release_gather else current.scheduling.gather,
                    ready_generation=current.scheduling.ready_generation + 1,
                )
                summary = {
                    "previous_placement": {
                        "mode": prev_placement.mode.value,
                        "machines": [m.value for m in prev_placement.machines],
                    },
                    "placement": {
                        "mode": placement.mode.value,
                        "machines": [m.value for m in placement.machines],
                    },
                    "previous_ready_owner": cur_old_owner.value,
                    "current_ready_owner": cur_new_owner.value,
                }
                cur_owner_digest = _owner_keys_digest(cur_old_owner, cur_new_owner) if cur_cross_owner else None
                cur_touches: list[ScopeTouch] = []
                if cur_cross_owner:
                    assert cur_owner_digest is not None
                    cur_touches.append(
                        ScopeTouch(
                            scope_key=_READY_CATALOG_SCOPE,
                            entity_kind="task",
                            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                            subject_id=task_id.value,
                            min_source_rev=cur_min_rev,
                            op_kind=op_kind,
                            domain_meta_updates={"owner_keys_digest": cur_owner_digest.value},
                        )
                    )
                for owner_scope in sorted({cur_old_owner, cur_new_owner}):
                    cur_touches.append(
                        ScopeTouch(
                            scope_key=owner_scope,
                            entity_kind="task",
                            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                            subject_id=task_id.value,
                            min_source_rev=cur_min_rev,
                            op_kind=op_kind,
                        )
                    )
                cur_touches.append(
                    ScopeTouch(
                        scope_key=obs_scope,
                        entity_kind="task",
                        subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                        subject_id=task_id.value,
                        min_source_rev=cur_min_rev,
                        op_kind=op_kind,
                    )
                )
                for touch in cur_touches:
                    self._scope_fences.mark_pending_pre_write(
                        touch,
                        tx_id=attempt_tx,
                        updated_at=resolved_updated_at,
                        actor=actor,
                        bump_on_existing=True,
                    )
                updated = self._prepare_and_publish_task(
                    current,
                    tx_id=attempt_tx,
                    op_kind=op_kind,
                    summary=summary,
                    actor=actor,
                    updated_at=resolved_updated_at,
                    new_scheduling=new_scheduling,
                    new_placement=placement,
                )
                events: list[DomainEvent] = [
                    _task_event(
                        updated,
                        attempt_tx,
                        previous_ready_owner=cur_old_owner,
                        current_ready_owner=cur_new_owner,
                    )
                ]
                metadata: dict[str, Any] = {
                    "previous_ready_owner": cur_old_owner.value,
                    "current_ready_owner": cur_new_owner.value,
                }
                if cur_cross_owner:
                    assert cur_owner_digest is not None
                    catalog_snap = self._scope_fences.read_scope_fence(_READY_CATALOG_SCOPE, ensure_durable=False)
                    if catalog_snap is None:
                        _fail(
                            "catalog_scope_missing",
                            "ready:catalog ScopeFence missing after pre-write mark.",
                            ProjectReasonCode.TX_INDETERMINATE,
                        )
                    assert catalog_snap is not None
                    digest_value = cur_owner_digest
                    events.append(
                        ScopeCatalogChangedEvent(
                            catalog_rev=catalog_snap.rev,
                            owner_keys_digest=digest_value,
                            tx_id=attempt_tx,
                        )
                    )
                    metadata["catalog_rev"] = catalog_snap.rev.value
                    metadata["owner_keys_digest"] = digest_value.value

                envelope = QueueControlEnvelope.from_items(
                    operation=op_kind,
                    tx_id=attempt_tx,
                    items=(
                        QueueControlItemResult(
                            task_id=task_id,
                            status="updated",
                            task_rev=updated.rev,
                            previous_placement=prev_placement,
                            placement=placement,
                            tx_id=attempt_tx,
                        ),
                    ),
                    events=events,
                    metadata=metadata,
                )
                return TxCommitResult(
                    outcome="won",
                    value=envelope,
                    winner_tx_id=attempt_tx,
                    events=tuple(events),
                )

            try:
                tx_result = self._tx.run_locked_tx(
                    locks=lock_specs,
                    scope_touches=(),
                    tx_id=attempt_tx,
                    action=_action,
                    actor=actor,
                    updated_at=resolved_updated_at,
                    mutation_fence=fence,
                )
                assert tx_result.value is not None
                if (
                    released_gather is not None
                    and tx_result.value.items
                    and tx_result.value.items[0].status == "updated"
                ):
                    self._gathers.release_task_gather_binding(
                        task_id,
                        released_gather,
                        actor=actor,
                        updated_at=resolved_updated_at,
                        mutation_fence=fence,
                    )
                return tx_result.value
            except _PlanChanged:
                self._locks.assert_stack_empty()
                continue

        raise kernel.ConflictError(
            "queue_control_plan_churn",
            f"Exceeded {_MAX_PLAN_RETRIES} replan attempts for {op_kind}.",
            reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
        )


__all__ = (
    "QueueControlEnvelope",
    "QueueControlItemResult",
    "QueueControlItemStatus",
    "QueueControlService",
)
