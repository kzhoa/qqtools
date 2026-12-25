"""Fail-closed sizing, WorkBudget accounting, and bounded Group interval scanning.

Tier 3D-1 module: disjoint sibling of ``_group_control_tx.py`` (zero imports between them).
Declares zero lock ranks and is never imported by Tier 0-3C modules.
"""

from __future__ import annotations

import os
import secrets
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from .. import storage as storage_mod
from ..kernel import (
    AttemptId,
    ConflictError,
    FailClosedError,
    FencingToken,
    GroupName,
    InvariantViolationError,
    MachineName,
    OperationId,
    ScopeKey,
    TaskId,
    TxId,
    TxSubjectKind,
    ValidationError,
    VerifiedActor,
    WaitScope,
    WorkBudget,
)
from ._group_control_types import (
    _TERMINAL_TASK_PHASES,
    _CancelMemberOutcome,
    _ensure_tx_error,
    _fail,
    _hash_tx_id,
    _interval_from_cached_dict,
    _interval_to_cached_dict,
    _make_step_yield_result,
    _noop_stale_result,
    _ScanCursor,
    _ScanStepState,
)
from .events import DomainEvent, ProjectReasonCode, project_reason
from .execution_lifecycle import ExecutionLifecycleService
from .group_cell import GroupAggregate, GroupCellStore, GroupMemberInterval
from .layout import ProjectLayout, observation_shard_scope_key, ready_owner_scope_key
from .locks import LockSpec, ProjectLockManager
from .obligations import ObligationBusinessStepResult
from .scope_fence import ScopeFenceStore, ScopeTouch
from .submission_pages import SubmissionPageRef, SubmissionPagesStore, compute_plan_root_digest
from .task_cell import TaskAggregate, TaskCellStore
from .tx import ProjectTx, TxCommitResult


def _task_cancel_tx_id(
    prefix: str,
    obligation_id: OperationId,
    task_id: TaskId,
    expected_rev: int | None,
    expected_incarnation: str | None,
) -> TxId:
    """Derive a revision-and-incarnation-bound publication tx_id."""
    rev_part = "none" if expected_rev is None else str(expected_rev)
    inc_part = "none" if expected_incarnation is None else expected_incarnation
    return _hash_tx_id(prefix, obligation_id.value, task_id.value, rev_part, inc_part)


class _LockedBudgetExceeded(Exception):
    """Internal abort raised under TASK(50, EX) before mutation when locked read exceeds remaining bytes."""

    def __init__(self, locked_bytes: int) -> None:
        super().__init__(f"Locked task read of {locked_bytes} bytes exceeds remaining WorkBudget.")
        self.locked_bytes = locked_bytes


def _file_size_or_zero(path: Path) -> int:
    try:
        return int(os.lstat(path).st_size)
    except FileNotFoundError:
        return 0
    except OSError as exc:
        raise FailClosedError(
            "file_stat_failed",
            f"Failed to stat {path}: {exc}",
            reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
        ) from exc


def _latest_version_file_size(cell_dir: Path) -> int:
    latest_rev = -1
    latest_size = 0
    try:
        entries = list(os.scandir(cell_dir))
    except FileNotFoundError:
        return 0
    except OSError as exc:
        raise FailClosedError(
            "cell_stat_failed",
            f"Failed to scan cell directory {cell_dir}: {exc}",
            reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
        ) from exc
    for entry in entries:
        name = entry.name
        if name.startswith("v") and name.endswith(".json"):
            digits = name[1:-5]
            if digits.isdigit():
                rev = int(digits)
                if rev > latest_rev:
                    try:
                        size = int(entry.stat(follow_symlinks=False).st_size)
                    except FileNotFoundError:
                        continue
                    except OSError as exc:
                        raise FailClosedError(
                            "cell_stat_failed",
                            f"Failed to stat version file {entry.path}: {exc}",
                            reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
                        ) from exc
                    latest_size = size
                    latest_rev = rev
    return latest_size


def _require_min_step_budget(budget: WorkBudget) -> None:
    snap = budget.snapshot()
    if snap.items_consumed == 0 and snap.operations_consumed == 0 and snap.operations_reserved == 0:
        if not budget.can_admit(max_operations=2, allow_first_overrun=True):
            raise ValidationError(
                "insufficient_work_budget",
                "Step requires WorkBudget with operations_limit >= 2.",
            )


def _reserve_read(budget: WorkBudget, byte_cost: int, *, allow_first_overrun: bool) -> Any:
    cost = max(0, int(byte_cost))
    res = budget.reserve(max_operations=1, max_bytes=cost, allow_first_overrun=allow_first_overrun)
    if res is None and cost > 0:
        snap = budget.snapshot()
        if (
            snap.items_consumed == 0
            and snap.operations_consumed == 0
            and snap.operations_reserved == 0
            and snap.bytes_consumed == 0
            and snap.bytes_reserved == 0
            and snap.exhaustion_reason is not None
            and snap.exhaustion_reason.value == "bytes"
        ):
            raise ValidationError(
                "insufficient_work_budget",
                f"Atomic read of {cost} bytes exceeds WorkBudget bytes_limit.",
            )
    return res


def _commit_read(budget: WorkBudget, reservation: Any, actual_bytes: int) -> None:
    if not reservation.active:
        return
    measured = max(0, int(actual_bytes))
    if measured <= reservation.bytes:
        reservation.commit(actual_operations=1, actual_bytes=measured)
        return
    # Never conceal underestimated bytes: commit reserved, then charge excess explicitly.
    excess = measured - reservation.bytes
    reservation.commit(actual_operations=1, actual_bytes=reservation.bytes)
    budget.charge_unreserved(bytes_amount=excess)


class _GroupIntervalScanner:
    """Bounded B-tree index traversal, interval scan, budgeted task read, and locked task cancellation."""

    def __init__(
        self,
        *,
        layout: ProjectLayout,
        locks: ProjectLockManager,
        scope_fences: ScopeFenceStore,
        groups: GroupCellStore,
        tasks: TaskCellStore,
        pages: SubmissionPagesStore,
        tx: ProjectTx,
        lifecycle: ExecutionLifecycleService,
    ) -> None:
        self._layout = layout
        self._locks = locks
        self._scope_fences = scope_fences
        self._groups = groups
        self._tasks = tasks
        self._pages = pages
        self._tx = tx
        self._lifecycle = lifecycle

    # --- Authoritative bounded submission page resolution ---

    def resolve_page_ref_step(
        self,
        interval: GroupMemberInterval,
        cursor: _ScanCursor,
        *,
        budget: WorkBudget,
        allow_first_overrun: bool,
    ) -> tuple[Literal["resolved", "stepped", "budget"], _ScanCursor, SubmissionPageRef | None]:
        """Advance staged manifest/index verification by at most ONE atomic read."""
        pg_idx = cursor.page_index
        if cursor.resolved_page_ref is not None and cursor.resolved_page_ref["page_index"] == pg_idx:
            return "resolved", cursor, SubmissionPageRef.from_dict(cursor.resolved_page_ref)

        if (
            cursor.index_leaf_ref is not None
            and cursor.index_leaf_start_page <= pg_idx < cursor.index_leaf_start_page + cursor.index_leaf_count
        ):
            shard_path = self._layout.submission_dir(interval.op_id) / cursor.index_leaf_ref
            shard_bytes = _file_size_or_zero(shard_path)
            res = _reserve_read(budget, shard_bytes, allow_first_overrun=allow_first_overrun)
            if res is None:
                return "budget", cursor, None
            actual_bytes = shard_bytes
            try:
                node = self._pages.read_index_node(
                    interval.op_id,
                    cursor.index_leaf_ref,
                    expected_digest=cursor.index_leaf_digest,
                    expected_level=0,
                    expected_total_pages=interval.page_count,
                    expected_plan_root_digest=interval.plan_root_digest,
                    expected_item_count=cursor.index_leaf_count,
                    ensure_durable=True,
                )
                actual_bytes = max(shard_bytes, int(node.get("byte_size", 0)))
            finally:
                _commit_read(budget, res, actual_bytes)
            leaf_ref = SubmissionPageRef.from_dict(node["items"][pg_idx - cursor.index_leaf_start_page])
            return "resolved", replace(cursor, resolved_page_ref=MappingProxyType(leaf_ref.to_dict())), leaf_ref

        if not cursor.manifest_verified:
            manifest_dir = self._layout.submission_manifest_dir(interval.op_id)
            manifest_bytes = _latest_version_file_size(manifest_dir)
            res = _reserve_read(budget, manifest_bytes, allow_first_overrun=allow_first_overrun)
            if res is None:
                return "budget", cursor, None
            actual_bytes = manifest_bytes
            try:
                manifest = self._pages.read_manifest(interval.op_id, ensure_durable=True)
                actual_bytes = max(manifest_bytes, _latest_version_file_size(manifest_dir))
            finally:
                _commit_read(budget, res, actual_bytes)
            if manifest is None:
                _fail("submission_manifest_missing", f"Missing manifest for {interval.op_id.value!r}.")
            if manifest.operation_id != interval.op_id:
                _fail("submission_manifest_mismatch", f"Manifest op_id mismatch for {interval.op_id.value!r}.")
            if manifest.state != "COMMITTED":
                _fail(
                    "submission_manifest_not_committed",
                    f"Interval manifest {interval.op_id.value!r} has state {manifest.state!r}.",
                )
            if manifest.page_count != interval.page_count:
                _fail(
                    "submission_manifest_mismatch",
                    f"Manifest page_count {manifest.page_count} != interval {interval.page_count}.",
                )
            if manifest.plan_root_digest != interval.plan_root_digest:
                _fail(
                    "submission_manifest_mismatch",
                    f"Manifest plan_root_digest mismatch for {interval.op_id.value!r}.",
                )
            if manifest.pages_index_ref is None:
                if len(manifest.pages) != manifest.page_count:
                    _fail("submission_manifest_mismatch", "Inline manifest.pages count mismatch.")
                if compute_plan_root_digest(manifest.pages) != manifest.plan_root_digest:
                    _fail("plan_root_digest_mismatch", f"Plan root digest mismatch for {interval.op_id.value!r}.")
                leaf_ref = manifest.pages[pg_idx]
                updated = replace(
                    cursor,
                    manifest_verified=True,
                    resolved_page_ref=MappingProxyType(leaf_ref.to_dict()),
                )
                return "resolved", updated, leaf_ref
            assert manifest.pages_index_digest is not None
            updated = replace(
                cursor,
                manifest_verified=True,
                manifest_index_ref=manifest.pages_index_ref,
                manifest_index_digest=manifest.pages_index_digest.value,
                index_stack=(),
                index_leaves_seen=0,
                index_leaf_ref=None,
                index_leaf_digest=None,
                index_leaf_start_page=0,
                index_leaf_count=0,
            )
            return "stepped", updated, None

        if cursor.manifest_index_ref is None:
            manifest_dir = self._layout.submission_manifest_dir(interval.op_id)
            manifest_bytes = _latest_version_file_size(manifest_dir)
            res = _reserve_read(budget, manifest_bytes, allow_first_overrun=allow_first_overrun)
            if res is None:
                return "budget", cursor, None
            actual_bytes = manifest_bytes
            try:
                manifest = self._pages.read_manifest(interval.op_id, ensure_durable=True)
                actual_bytes = max(manifest_bytes, _latest_version_file_size(manifest_dir))
            finally:
                _commit_read(budget, res, actual_bytes)
            if manifest is None or manifest.state != "COMMITTED" or manifest.page_count != interval.page_count:
                _fail("submission_manifest_mismatch", f"Manifest mismatch for {interval.op_id.value!r}.")
            if compute_plan_root_digest(manifest.pages) != interval.plan_root_digest:
                _fail("plan_root_digest_mismatch", f"Plan root digest mismatch for {interval.op_id.value!r}.")
            leaf_ref = manifest.pages[pg_idx]
            return "resolved", replace(cursor, resolved_page_ref=MappingProxyType(leaf_ref.to_dict())), leaf_ref

        stack = [dict(frame) for frame in cursor.index_stack]
        leaves_seen = cursor.index_leaves_seen
        if not stack:
            node_ref = cursor.manifest_index_ref
            node_path = self._layout.submission_dir(interval.op_id) / node_ref
            node_bytes = _file_size_or_zero(node_path)
            res = _reserve_read(budget, node_bytes, allow_first_overrun=allow_first_overrun)
            if res is None:
                return "budget", cursor, None
            actual_bytes = node_bytes
            try:
                node = self._pages.read_index_node(
                    interval.op_id,
                    node_ref,
                    expected_digest=cursor.manifest_index_digest,
                    expected_total_pages=interval.page_count,
                    expected_plan_root_digest=interval.plan_root_digest,
                    ensure_durable=True,
                )
                actual_bytes = max(node_bytes, int(node.get("byte_size", 0)))
            finally:
                _commit_read(budget, res, actual_bytes)
            if node["level"] == 0:
                if pg_idx >= node["item_count"]:
                    _fail("corrupt_submission_index", f"Root index leaf cannot satisfy page_index={pg_idx}.")
                leaf_ref = SubmissionPageRef.from_dict(node["items"][pg_idx])
                updated = replace(
                    cursor,
                    resolved_page_ref=MappingProxyType(leaf_ref.to_dict()),
                    index_leaf_ref=node_ref,
                    index_leaf_digest=node["digest"],
                    index_leaf_start_page=0,
                    index_leaf_count=node["item_count"],
                )
                return "resolved", updated, leaf_ref
            stack.append(
                {
                    "ref": node_ref,
                    "digest": node["digest"],
                    "level": node["level"],
                    "item_count": node["item_count"],
                    "child_idx": 0,
                }
            )
            return "stepped", replace(cursor, index_stack=tuple(MappingProxyType(f) for f in stack)), None

        top = stack[-1]
        if top["child_idx"] >= top["item_count"]:
            stack.pop()
            if not stack:
                _fail("corrupt_submission_index", f"Index exhausted before reaching page_index={pg_idx}.")
            return (
                "stepped",
                replace(cursor, index_stack=tuple(MappingProxyType(f) for f in stack), index_leaves_seen=leaves_seen),
                None,
            )

        if "next_child_ref" not in top:
            parent_path = self._layout.submission_dir(interval.op_id) / top["ref"]
            parent_bytes = _file_size_or_zero(parent_path)
            res = _reserve_read(budget, parent_bytes, allow_first_overrun=allow_first_overrun)
            if res is None:
                return "budget", cursor, None
            actual_bytes = parent_bytes
            try:
                parent_node = self._pages.read_index_node(
                    interval.op_id,
                    top["ref"],
                    expected_digest=top["digest"],
                    expected_level=top["level"],
                    expected_total_pages=interval.page_count,
                    expected_plan_root_digest=interval.plan_root_digest,
                    expected_item_count=top["item_count"],
                    ensure_durable=True,
                )
                actual_bytes = max(parent_bytes, int(parent_node.get("byte_size", 0)))
            finally:
                _commit_read(budget, res, actual_bytes)
            child_entry = parent_node["items"][top["child_idx"]]
            if child_entry.get("shard_index") != top["child_idx"]:
                _fail("corrupt_submission_index", "Index shard_index sequence mismatch.")
            top["next_child_ref"] = child_entry["ref"]
            top["next_child_digest"] = child_entry["digest"]
            top["next_child_item_count"] = child_entry["item_count"]
            return (
                "stepped",
                replace(cursor, index_stack=tuple(MappingProxyType(f) for f in stack), index_leaves_seen=leaves_seen),
                None,
            )

        child_ref = str(top.pop("next_child_ref"))
        child_digest = str(top.pop("next_child_digest"))
        child_item_count = int(top.pop("next_child_item_count"))
        child_level = int(top["level"]) - 1
        top["child_idx"] = int(top["child_idx"]) + 1

        child_path = self._layout.submission_dir(interval.op_id) / child_ref
        child_bytes = _file_size_or_zero(child_path)
        res = _reserve_read(budget, child_bytes, allow_first_overrun=allow_first_overrun)
        if res is None:
            return "budget", cursor, None
        actual_bytes = child_bytes
        try:
            child_node = self._pages.read_index_node(
                interval.op_id,
                child_ref,
                expected_digest=child_digest,
                expected_level=child_level,
                expected_total_pages=interval.page_count,
                expected_plan_root_digest=interval.plan_root_digest,
                expected_item_count=child_item_count,
                ensure_durable=True,
            )
            actual_bytes = max(child_bytes, int(child_node.get("byte_size", 0)))
        finally:
            _commit_read(budget, res, actual_bytes)

        if child_level == 0:
            span_start = leaves_seen
            span_end = leaves_seen + child_item_count
            if span_start <= pg_idx < span_end:
                leaf_ref = SubmissionPageRef.from_dict(child_node["items"][pg_idx - span_start])
                updated = replace(
                    cursor,
                    index_stack=tuple(MappingProxyType(f) for f in stack),
                    index_leaves_seen=span_end,
                    index_leaf_ref=child_ref,
                    index_leaf_digest=child_digest,
                    index_leaf_start_page=span_start,
                    index_leaf_count=child_item_count,
                    resolved_page_ref=MappingProxyType(leaf_ref.to_dict()),
                )
                return "resolved", updated, leaf_ref
            updated = replace(
                cursor,
                index_stack=tuple(MappingProxyType(f) for f in stack),
                index_leaves_seen=span_end,
            )
            return "stepped", updated, None

        stack.append(
            {
                "ref": child_ref,
                "digest": child_digest,
                "level": child_level,
                "item_count": child_item_count,
                "child_idx": 0,
            }
        )
        updated = replace(
            cursor,
            index_stack=tuple(MappingProxyType(f) for f in stack),
            index_leaves_seen=leaves_seen,
        )
        return "stepped", updated, None

    # --- Guarded task cancellation (with budgeted retries) ---

    def assert_task_membership(
        self,
        t: TaskAggregate,
        *,
        task_id: TaskId,
        group_name: GroupName,
        expected_interval: GroupMemberInterval | None,
        expected_high_watermark: int | None,
    ) -> None:
        if t.group_name != group_name:
            raise ConflictError(
                "cursor_task_membership_mismatch",
                f"Task {task_id.value!r} belongs to group {t.group_name!r}, not {group_name.value!r}.",
            )
        if t.group_seq is None:
            raise ConflictError(
                "cursor_task_membership_mismatch",
                f"Task {task_id.value!r} has no group_seq.",
            )
        if expected_interval is not None:
            if not (expected_interval.seq_start <= t.group_seq <= expected_interval.seq_end):
                raise ConflictError(
                    "cursor_task_membership_mismatch",
                    f"Task {task_id.value!r} seq {t.group_seq} outside interval "
                    f"[{expected_interval.seq_start}, {expected_interval.seq_end}].",
                )
            if t.submission_op_id is not None and t.submission_op_id != expected_interval.op_id:
                raise ConflictError(
                    "cursor_task_membership_mismatch",
                    f"Task {task_id.value!r} submission {t.submission_op_id.value!r} != "
                    f"{expected_interval.op_id.value!r}.",
                )
        if expected_high_watermark is not None and t.group_seq > expected_high_watermark:
            raise ConflictError(
                "cursor_task_membership_mismatch",
                f"Task {task_id.value!r} seq {t.group_seq} exceeds high_watermark {expected_high_watermark}.",
            )

    def read_task_budgeted(
        self,
        task_id: TaskId,
        *,
        budget: WorkBudget,
        allow_first_overrun: bool,
    ) -> tuple[Literal["ok", "budget"], TaskAggregate | None]:
        """Read one task head under ``10(SH) -> 50(EX)`` so sizing, admission, and read are atomic."""
        task_dir = self._layout.task_dir(task_id)
        snap_before = budget.snapshot()
        pre_bytes = _latest_version_file_size(task_dir)
        res = _reserve_read(budget, pre_bytes, allow_first_overrun=allow_first_overrun)
        if res is None:
            return "budget", None
        covered = res.bytes
        try:
            locks = (
                LockSpec(self._locks.schema_key(), mode="shared", create=False),
                LockSpec(self._locks.task_key(task_id), mode="exclusive", create=True),
            )
            with self._locks.acquire_specs(locks) as acquisitions:
                if not acquisitions or any(not acq.acquired for acq in acquisitions):
                    _ensure_tx_error(
                        "task_lock_unavailable",
                        f"Failed to acquire task lock for {task_id.value!r}.",
                    )
                if self._tasks.has_tombstone(task_id):
                    res.commit(actual_operations=1, actual_bytes=0)
                    return "ok", None
                # Authoritative sizing under TASK(50, EX): no writer can publish a larger rev before read_task().
                locked_bytes = _latest_version_file_size(task_dir)
                if locked_bytes > covered:
                    delta = locked_bytes - covered
                    try:
                        budget.charge_unreserved(bytes_amount=delta)
                    except InvariantViolationError as exc:
                        if exc.code == "bytes_limit_exceeded":
                            if res.active:
                                res.release()
                            if snap_before.bytes_consumed == 0 and snap_before.operations_consumed == 0:
                                raise ValidationError(
                                    "insufficient_work_budget",
                                    f"Atomic read of {locked_bytes} bytes exceeds WorkBudget bytes_limit.",
                                ) from exc
                            return "budget", None
                        raise
                    covered = locked_bytes
                task = self._tasks.read_task(task_id, ensure_durable=True)
                to_commit = min(locked_bytes, res.bytes) if covered == res.bytes else res.bytes
                res.commit(actual_operations=1, actual_bytes=to_commit)
                return "ok", task
        finally:
            if res.active:
                res.release()

    def cancel_staged_task_locked(
        self,
        *,
        group_name: GroupName,
        task_id: TaskId,
        obligation_id: OperationId,
        terminate_running: bool,
        tx_prefix: str,
        owner_scope: ScopeKey,
        now_str: str,
        actor: VerifiedActor,
        fence: storage_mod.MutationFence | None,
        guard_check: Callable[[GroupAggregate | None], bool],
        op_kind: str,
        budget: WorkBudget | None = None,
        reservation: Any = None,
        expected_machine_name: MachineName | None = None,
        expected_attempt_id: AttemptId | None = None,
        expected_fencing_token: FencingToken | None = None,
        expected_interval: GroupMemberInterval | None = None,
        expected_high_watermark: int | None = None,
        on_read_bytes: Callable[[int], None] | None = None,
        on_committed_active: Callable[[bool], None] | None = None,
    ) -> _CancelMemberOutcome:
        """Execute strictly ONE locked ``read_task`` + CAS cancel under ``10(SH)->40(EX)->50(EX)->sorted 81(EX)``.

        Derives publication ``tx_id`` from the authoritative ``(cur_task.rev, cur_task.cell_incarnation)``
        under lock and revalidates byte budget before any mutation.
        """
        require_claim_match = (
            expected_machine_name is not None or expected_attempt_id is not None or expected_fencing_token is not None
        )
        task_dir = self._layout.task_dir(task_id)
        obs_scope = observation_shard_scope_key(task_id)
        locks = (
            LockSpec(self._locks.group_key(group_name), mode="exclusive"),
            LockSpec(self._locks.task_key(task_id), mode="exclusive"),
            LockSpec(self._locks.scope_key(owner_scope), mode="exclusive"),
            LockSpec(self._locks.scope_key(obs_scope), mode="exclusive"),
        )
        outcome_tag: Literal["won", "unchanged", "guard_failed", "claim_changed", "retry"] = "retry"
        commit_nonce = secrets.token_hex(16)
        outer_tx_id = _task_cancel_tx_id(tx_prefix, obligation_id, task_id, None, None)
        snap_before = None if budget is None else budget.snapshot()

        def _action() -> tuple[TaskAggregate | None, list[DomainEvent]] | TxCommitResult[TaskAggregate | None]:
            nonlocal outcome_tag
            cur_group = self._groups.read_group(group_name, ensure_durable=True)
            if not guard_check(cur_group):
                outcome_tag = "guard_failed"
                return TxCommitResult(outcome="lost", value=None)
            if self._tasks.has_tombstone(task_id):
                outcome_tag = "unchanged"
                return TxCommitResult(outcome="lost", value=None)
            # Under exclusive TASK(50, EX), validate size and reserve delta before calling read_task.
            locked_bytes = _latest_version_file_size(task_dir)
            if budget is not None and reservation is not None and locked_bytes > reservation.bytes:
                delta = locked_bytes - reservation.bytes
                try:
                    budget.charge_unreserved(bytes_amount=delta)
                except InvariantViolationError as exc:
                    if exc.code == "bytes_limit_exceeded":
                        if reservation.active:
                            reservation.release()
                        raise _LockedBudgetExceeded(locked_bytes) from exc
                    raise
                if on_read_bytes is not None:
                    on_read_bytes(reservation.bytes)
            elif on_read_bytes is not None:
                on_read_bytes(locked_bytes)
            cur_task = self._tasks.read_task(task_id, ensure_durable=True)
            if cur_task is None or cur_task.rev is None or cur_task.phase in _TERMINAL_TASK_PHASES:
                outcome_tag = "unchanged"
                return TxCommitResult(outcome="lost", value=None)
            self.assert_task_membership(
                cur_task,
                task_id=task_id,
                group_name=group_name,
                expected_interval=expected_interval,
                expected_high_watermark=expected_high_watermark,
            )
            if require_claim_match:
                cur_claim = cur_task.active_claim
                if (
                    cur_claim is None
                    or (expected_machine_name is not None and cur_claim.machine_name != expected_machine_name)
                    or (expected_attempt_id is not None and cur_claim.attempt_id != expected_attempt_id)
                    or (expected_fencing_token is not None and cur_claim.fencing_token != expected_fencing_token)
                ):
                    outcome_tag = "claim_changed"
                    return TxCommitResult(outcome="lost", value=None)
            cur_owner = ready_owner_scope_key(cur_task.placement, group_name=cur_task.group_name)
            if cur_owner != owner_scope:
                outcome_tag = "retry"
                return TxCommitResult(outcome="lost", value=None)
            # Derive tx_id from authoritative (cur_task.rev, cur_task.cell_incarnation) under lock.
            inc_val = None if cur_task.cell_incarnation is None else cur_task.cell_incarnation.value
            auth_tx_id = _task_cancel_tx_id(tx_prefix, obligation_id, task_id, cur_task.rev.value, inc_val)
            next_task, pre_commit, events, changed = self._lifecycle.cancel_task_in_tx(
                cur_task,
                terminate_running=terminate_running,
                tx_id=auth_tx_id,
                op_id=obligation_id,
                updated_at=now_str,
                actor=actor,
                commit_nonce=commit_nonce,
            )
            if not changed:
                outcome_tag = "unchanged"
                return TxCommitResult(outcome="lost", value=None)

            target_rev = cur_task.rev.value + 1
            for scope_key in (owner_scope, obs_scope):
                self._scope_fences.mark_pending_pre_write(
                    ScopeTouch(
                        scope_key=scope_key,
                        entity_kind="task",
                        subject_kind=TxSubjectKind.TASK_WORKLOAD_MUTATION,
                        subject_id=task_id.value,
                        min_source_rev=target_rev,
                        op_kind=op_kind,
                    ),
                    tx_id=auth_tx_id,
                    updated_at=now_str,
                    actor=actor,
                    mutation_fence=fence,
                    bump_on_existing=True,
                )
            pre_commit()
            task_cell = self._tasks.cell(task_id)
            cas_outcome = task_cell.cas_publish(
                cur_task.rev.value,
                next_task.to_payload(),
                tx_id=auth_tx_id.value,
                commit_nonce=commit_nonce,
                causal_chain_verifier=self._tasks.build_causal_chain_verifier(task_id),
                expected_incarnation=inc_val,
            )
            if isinstance(cas_outcome, storage_mod.Lost):
                outcome_tag = "retry"
                return TxCommitResult(outcome="lost", value=None)
            if isinstance(cas_outcome, storage_mod.Unknown):
                _ensure_tx_error(
                    "task_cancel_cas_unknown",
                    f"Task cancel CAS indeterminate for {task_id.value!r}: {cas_outcome.reason}",
                )
            outcome_tag = "won"
            return next_task, list(events)

        try:
            res = self._tx.run_locked_tx(
                locks=locks,
                scope_touches=(),
                tx_id=outer_tx_id,
                action=_action,
                actor=actor,
                updated_at=now_str,
                mutation_fence=fence,
            )
        except _LockedBudgetExceeded as exc:
            if snap_before is not None and snap_before.bytes_consumed == 0 and snap_before.operations_consumed == 0:
                raise ValidationError(
                    "insufficient_work_budget",
                    f"Atomic locked read of {exc.locked_bytes} bytes exceeds WorkBudget bytes_limit.",
                ) from exc
            return "budget_exhausted"
        if outcome_tag == "guard_failed":
            return "guard_failed"
        if outcome_tag == "claim_changed":
            return "claim_changed"
        if outcome_tag == "unchanged":
            return "unchanged"
        if outcome_tag == "won" and res.outcome == "won":
            if on_committed_active is not None:
                committed = res.value
                on_committed_active(
                    committed is not None
                    and (
                        committed.active_claim is not None
                        or committed.current_attempt is not None
                        or committed.phase not in _TERMINAL_TASK_PHASES
                    )
                )
            return "cancelled"
        return "retry"

    def advance_to_next_interval(
        self,
        group: GroupAggregate,
        cur: _ScanCursor,
        *,
        page_interval_count: int,
        prev_cold_ref: str | None,
        prev_cold_digest: str | None,
        keep_earliest_active: bool,
    ) -> _ScanCursor | None:
        """Advance past current interval; return ``None`` when all intervals are exhausted."""
        earliest = cur.earliest_active if keep_earliest_active else None
        next_iv = cur.interval_index + 1
        if next_iv < page_interval_count:
            return replace(
                cur.cleared_interval_state(),
                interval_index=next_iv,
                interval_op_id=None,
                page_index=0,
                item_index=0,
                earliest_active=earliest,
            )
        if cur.interval_source == "hot":
            if group.intervals_root is None:
                return None
            return _ScanCursor(
                interval_source="cold",
                interval_page_ref=group.intervals_root.page_ref,
                interval_page_digest=group.intervals_root.digest.value,
                earliest_active=earliest,
                obligation_id=cur.obligation_id,
                group_name=cur.group_name,
                generation=cur.generation,
                scan_baseline=cur.scan_baseline,
            )
        if prev_cold_ref is None:
            return None
        return _ScanCursor(
            interval_source="cold",
            interval_page_ref=prev_cold_ref,
            interval_page_digest=prev_cold_digest,
            earliest_active=earliest,
            obligation_id=cur.obligation_id,
            group_name=cur.group_name,
            generation=cur.generation,
            scan_baseline=cur.scan_baseline,
        )

    def advance_past_item(
        self,
        group: GroupAggregate,
        cur: _ScanCursor,
        interval: GroupMemberInterval,
        *,
        page_item_count: int,
        page_interval_count: int,
        prev_cold_ref: str | None,
        prev_cold_digest: str | None,
        keep_earliest_active: bool,
    ) -> tuple[_ScanCursor | None, bool]:
        """Advance past current item/page/interval; return ``(next_cursor_or_None, done_all)``."""
        next_item = cur.item_index + 1
        if next_item < page_item_count:
            return replace(cur.cleared_task_state(), item_index=next_item), False
        next_page = cur.page_index + 1
        if next_page < interval.page_count:
            return replace(cur.cleared_page_state(), page_index=next_page, item_index=0), False
        nxt = self.advance_to_next_interval(
            group,
            cur,
            page_interval_count=page_interval_count,
            prev_cold_ref=prev_cold_ref,
            prev_cold_digest=prev_cold_digest,
            keep_earliest_active=keep_earliest_active,
        )
        return nxt, nxt is None

    def run_cancel_staged_task_budgeted(
        self,
        *,
        group_name: GroupName,
        task_id: TaskId,
        obligation_id: OperationId,
        terminate_running: bool,
        tx_prefix: str,
        owner_scope: ScopeKey,
        now_str: str,
        actor: VerifiedActor,
        fence: storage_mod.MutationFence | None,
        guard_check: Callable[[GroupAggregate | None], bool],
        op_kind: str,
        budget: WorkBudget,
        allow_first_overrun: bool,
        expected_machine_name: MachineName | None = None,
        expected_attempt_id: AttemptId | None = None,
        expected_fencing_token: FencingToken | None = None,
        expected_interval: GroupMemberInterval | None = None,
        expected_high_watermark: int | None = None,
        on_committed_active: Callable[[bool], None] | None = None,
    ) -> Literal["budget", "cancelled", "unchanged", "guard_failed", "claim_changed", "retry", "budget_exhausted"]:
        pub_bytes = _latest_version_file_size(self._layout.task_dir(task_id))
        res_pub = _reserve_read(budget, pub_bytes, allow_first_overrun=allow_first_overrun)
        if res_pub is None:
            return "budget"
        read_pub = 0

        def _rec_bytes(sz: int) -> None:
            nonlocal read_pub
            read_pub += max(0, sz)

        try:
            return self.cancel_staged_task_locked(
                group_name=group_name,
                task_id=task_id,
                obligation_id=obligation_id,
                terminate_running=terminate_running,
                tx_prefix=tx_prefix,
                owner_scope=owner_scope,
                now_str=now_str,
                actor=actor,
                fence=fence,
                guard_check=guard_check,
                op_kind=op_kind,
                budget=budget,
                reservation=res_pub,
                expected_machine_name=expected_machine_name,
                expected_attempt_id=expected_attempt_id,
                expected_fencing_token=expected_fencing_token,
                expected_interval=expected_interval,
                expected_high_watermark=expected_high_watermark,
                on_read_bytes=_rec_bytes,
                on_committed_active=on_committed_active,
            )
        finally:
            _commit_read(budget, res_pub, read_pub)

    def run_outer_interval_scan(
        self,
        group: GroupAggregate,
        state: _ScanStepState,
        *,
        group_name: GroupName,
        budget: WorkBudget,
        next_phase: Literal["scan_intervals", "drain_worker"],
        cursor_hmac_key: str,
        keep_earliest_active: bool,
        high_watermark: int | None,
        handle_item: Callable[
            ...,
            tuple[
                Literal[
                    "advance",
                    "continue_outer",
                    "continue_inner",
                    "done_all",
                    "yield_budget",
                    "yield_unresolved",
                    "noop_stale",
                ],
                _ScanCursor,
                _CancelMemberOutcome | None,
            ],
        ],
    ) -> ObligationBusinessStepResult | None:
        """Drive hot/cold interval resolution, submission page reads, and budgeted item dispatch."""

        def _yield_budget(c: _ScanCursor) -> ObligationBusinessStepResult:
            return _make_step_yield_result(
                c,
                next_phase=next_phase,
                made_progress=(state.processed > 0 or state.cursor_advanced),
                mac_key=cursor_hmac_key,
                wait_scope=WaitScope.BUDGET_EXHAUSTED,
            )

        def _yield_unresolved(c: _ScanCursor, outcome: _CancelMemberOutcome) -> ObligationBusinessStepResult:
            wait_sc = WaitScope.BUDGET_EXHAUSTED if outcome == "budget_exhausted" else WaitScope.LOCK_CONTENDED
            return _make_step_yield_result(
                c,
                next_phase=next_phase,
                made_progress=(state.processed > 0 or state.cursor_advanced),
                mac_key=cursor_hmac_key,
                wait_scope=wait_sc,
                reason=ProjectReasonCode.CAS_CONFLICT if outcome == "retry" else None,
            )

        while True:
            cur = state.cur
            if cur.resolved_interval is not None:
                interval, prev_cold_ref, prev_cold_digest, page_iv_count = _interval_from_cached_dict(
                    cur.resolved_interval
                )
            elif cur.interval_source == "hot":
                iv_items = group.member_intervals_hot
                page_iv_count = len(iv_items)
                prev_cold_ref = None
                prev_cold_digest = None
                if cur.interval_index >= page_iv_count:
                    nxt = self.advance_to_next_interval(
                        group,
                        cur,
                        page_interval_count=page_iv_count,
                        prev_cold_ref=None,
                        prev_cold_digest=None,
                        keep_earliest_active=keep_earliest_active,
                    )
                    if nxt is None:
                        return None
                    state.cur = nxt
                    state.cursor_advanced = True
                    continue
                interval = iv_items[cur.interval_index]
            else:
                if cur.interval_page_ref is None:
                    return None
                cold_path = self._layout.group_dir(group_name) / cur.interval_page_ref
                cold_bytes = _file_size_or_zero(cold_path)
                res_iv_pg = _reserve_read(
                    budget, cold_bytes, allow_first_overrun=(state.processed == 0 and not state.cursor_advanced)
                )
                if res_iv_pg is None:
                    return _yield_budget(cur)
                try:
                    cold_page = self._groups.read_interval_page(
                        group_name,
                        cur.interval_page_ref,
                        expected_digest=cur.interval_page_digest,
                        ensure_durable=True,
                    )
                finally:
                    _commit_read(budget, res_iv_pg, max(cold_bytes, _file_size_or_zero(cold_path)))
                iv_items = cold_page.items
                page_iv_count = len(iv_items)
                prev_cold_ref = None if cold_page.prev_page is None else cold_page.prev_page["page_ref"]
                prev_cold_digest = None if cold_page.prev_page is None else cold_page.prev_page["digest"]
                if cur.interval_index >= page_iv_count:
                    nxt = self.advance_to_next_interval(
                        group,
                        cur,
                        page_interval_count=page_iv_count,
                        prev_cold_ref=prev_cold_ref,
                        prev_cold_digest=prev_cold_digest,
                        keep_earliest_active=keep_earliest_active,
                    )
                    if nxt is None:
                        return None
                    state.cur = nxt
                    state.cursor_advanced = True
                    continue
                interval = iv_items[cur.interval_index]
                cur = replace(
                    cur,
                    interval_op_id=interval.op_id.value,
                    resolved_interval=_interval_to_cached_dict(
                        interval,
                        prev_cold_ref=prev_cold_ref,
                        prev_cold_digest=prev_cold_digest,
                        page_interval_count=page_iv_count,
                    ),
                )
                state.cur = cur
                state.cursor_advanced = True

            if high_watermark is not None and interval.seq_start > high_watermark:
                nxt = self.advance_to_next_interval(
                    group,
                    cur,
                    page_interval_count=page_iv_count,
                    prev_cold_ref=prev_cold_ref,
                    prev_cold_digest=prev_cold_digest,
                    keep_earliest_active=keep_earliest_active,
                )
                if nxt is None:
                    return None
                state.cur = nxt
                state.cursor_advanced = True
                continue
            if cur.interval_op_id != interval.op_id.value:
                cur = replace(cur.cleared_interval_state(), interval_op_id=interval.op_id.value)
                state.cur = cur

            # Fast path: resume cached pending_task_id without re-reading submission page.
            if cur.pending_task_id is not None:
                pg_len_cached = max(cur.pending_page_item_count, cur.item_index + 1)
                action, next_cur, outcome = handle_item(
                    TaskId(cur.pending_task_id),
                    cur.pending_task_seq,
                    pg_len_cached,
                    interval,
                    page_iv_count=page_iv_count,
                    prev_cold_ref=prev_cold_ref,
                    prev_cold_digest=prev_cold_digest,
                    from_pending=True,
                    allow_first_overrun=(state.processed == 0 and not state.cursor_advanced),
                )
                state.cur = next_cur
                if action == "yield_budget":
                    return _yield_budget(next_cur)
                if action == "yield_unresolved":
                    assert outcome is not None
                    return _yield_unresolved(next_cur, outcome)
                if action == "noop_stale":
                    return _noop_stale_result(next_cur)
                if action == "done_all":
                    return None
                if action == "continue_outer":
                    continue
                nxt, done_all = self.advance_past_item(
                    group,
                    next_cur,
                    interval,
                    page_item_count=pg_len_cached,
                    page_interval_count=page_iv_count,
                    prev_cold_ref=prev_cold_ref,
                    prev_cold_digest=prev_cold_digest,
                    keep_earliest_active=keep_earliest_active,
                )
                if done_all:
                    return None
                assert nxt is not None
                state.cur = nxt
                continue

            # Resolve submission page ref one atomic read at a time.
            step_kind, cur, leaf_ref = self.resolve_page_ref_step(
                interval,
                cur,
                budget=budget,
                allow_first_overrun=(state.processed == 0 and not state.cursor_advanced),
            )
            state.cur = cur
            if step_kind == "budget":
                return _yield_budget(cur)
            if step_kind == "stepped":
                state.cursor_advanced = True
                continue
            assert leaf_ref is not None

            sub_path = self._layout.submission_dir(interval.op_id) / leaf_ref.ref
            sub_bytes = _file_size_or_zero(sub_path)
            res_pg = _reserve_read(
                budget, sub_bytes, allow_first_overrun=(state.processed == 0 and not state.cursor_advanced)
            )
            if res_pg is None:
                return _yield_budget(cur)
            try:
                page_items = self._pages.read_page(interval.op_id, leaf_ref, ensure_durable=True).items
            finally:
                _commit_read(budget, res_pg, max(sub_bytes, _file_size_or_zero(sub_path)))

            page_len = len(page_items)
            if cur.item_index >= page_len:
                raise ConflictError(
                    "invalid_cursor_position",
                    f"Cursor item_index {cur.item_index} >= submission page item count {page_len}.",
                )
            broke_for_outer = False
            while state.cur.item_index < page_len:
                item = page_items[state.cur.item_index]
                item_seq = interval.seq_start + (
                    item.group_seq_offset if item.group_seq_offset is not None else state.cur.item_index
                )
                action, next_cur, outcome = handle_item(
                    item.task_id,
                    item_seq,
                    page_len,
                    interval,
                    page_iv_count=page_iv_count,
                    prev_cold_ref=prev_cold_ref,
                    prev_cold_digest=prev_cold_digest,
                    from_pending=False,
                    allow_first_overrun=False,
                )
                state.cur = next_cur
                if action == "yield_budget":
                    return _yield_budget(next_cur)
                if action == "yield_unresolved":
                    assert outcome is not None
                    return _yield_unresolved(next_cur, outcome)
                if action == "noop_stale":
                    return _noop_stale_result(next_cur)
                if action == "done_all":
                    return None
                if action == "continue_outer":
                    broke_for_outer = True
                    break
                if action == "continue_inner":
                    continue
                state.cur = replace(next_cur.cleared_task_state(), item_index=next_cur.item_index + 1)

            if not broke_for_outer and state.cur.item_index >= page_len:
                nxt, done_all = self.advance_past_item(
                    group,
                    replace(state.cur, item_index=page_len - 1),
                    interval,
                    page_item_count=page_len,
                    page_interval_count=page_iv_count,
                    prev_cold_ref=prev_cold_ref,
                    prev_cold_digest=prev_cold_digest,
                    keep_earliest_active=keep_earliest_active,
                )
                if done_all:
                    return None
                assert nxt is not None
                state.cur = nxt
                state.cursor_advanced = True
