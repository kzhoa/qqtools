"""Static RankedV1QueueProvider implementing QueueProviderProtocol over ready_v3."""

from __future__ import annotations

import hashlib
import inspect
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from ...domain.attempt_invariants import is_cleanup_pending_on_task
from ...domain.policies import group_worker_allows
from ...runtime.admission_contexts import LockedMutationContext, ProjectReadContext
from ...runtime.dependencies import DependencyGate, dependency_gate
from ...runtime.gather import GatherSlotRecord, read_gather_slot
from ...runtime.gather_policy import GatherPolicyDecision, evaluate_gather_competitor_admission, evaluate_gather_policy
from ...runtime.group_cancellation import has_active_cancellation
from ...runtime.group_namespace import read_group
from ...runtime.operation_store import operation_exists
from ...runtime.placement import task_gather_blocks_machine, task_machine_matches
from ...runtime.project_activation import read_activation_watermark
from ...runtime.project_format import validate_project_format
from ...runtime.queue_contracts import (
    ActivityResult,
    BudgetExhausted,
    Candidate,
    CandidateValidation,
    Exhausted,
    HealthFinding,
    MachineView,
    NoFreeCapacity,
    PrimaryDemandResult,
    RecoveryOutcome,
    RepairRequired,
    RepairScope,
    Selected,
    SelectionContext,
    SelectionResult,
    Unresolved,
    WitnessVerification,
    is_initial_empty_legacy_probe_state,
    working_directory_reason,
)
from ...runtime.rank_authority import allocate_back
from ...runtime.ready_v3 import (
    BucketEntry,
    MatchedBucket,
    RankedContinuation,
    ReadyIndex,
    ReadyV3StorageError,
    bounded_first_fit_scan,
    bucket_address_for_task,
    compute_group_usage_digest,
    has_dirty_markers,
    read_ready_v3_owners,
    read_ready_v3_state,
    recover_dirty_markers,
    task_is_ready_v3_indexable,
    verify_ranked_bucket_membership,
)
from ...runtime.ready_v3.traversal import _ScanBudgetExceeded, _trim_continuation_to_budget, advance_groups_digest
from ...runtime.records import TaskRecord, normalize_group_record
from ...runtime.submission_control import read_submission_state
from ...runtime.tasks import load_task
from ...runtime.worker_eligibility import fits_worker_gpu_limit


class _GroupBudgetExceeded(_ScanBudgetExceeded):
    """Raised when Group, submission, or witness metadata loading hits SliceBudget limits."""


class _GatherDepBudgetExceeded(_GroupBudgetExceeded):
    """Raised when Gather dependency checking hits SliceBudget limits with resumable index."""

    def __init__(
        self,
        *,
        task_id: str,
        task_revision: int,
        ready_generation: int,
        gather_id: str,
        gather_generation: int,
        dep_index: int,
    ) -> None:
        super().__init__()
        self.task_id = task_id
        self.task_revision = task_revision
        self.ready_generation = ready_generation
        self.gather_id = gather_id
        self.gather_generation = gather_generation
        self.dep_index = dep_index

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_revision": int(self.task_revision),
            "ready_generation": int(self.ready_generation),
            "gather_id": self.gather_id,
            "gather_generation": int(self.gather_generation),
            "dep_index": int(self.dep_index),
        }


class _GroupReadError(OSError):
    """Missing, transient, unpublished, or corrupt Group read that must prevent false exhaustion/quiescence."""


class _DependencyReadError(OSError):
    """Transient prerequisite Task or cleanup I/O failure that must prevent false exhaustion/quiescence."""


def _charge_budget_op(budget: Any | None) -> None:
    if budget is None:
        return
    if not budget.can_start_operation():
        raise _GroupBudgetExceeded()
    budget.consume_operation()


def _submission_committed_bounded(
    cfg: object,
    task: TaskRecord,
    cache: dict[str, str],
    *,
    budget: Any | None = None,
) -> str:
    """Return 'committed', 'uncommitted', or 'error' with slice caching and SliceBudget accounting."""
    op_id = task.submission_operation_id
    if not op_id:
        return "committed"
    cached = cache.get(op_id)
    if cached is not None:
        return cached
    _charge_budget_op(budget)
    try:
        state = read_submission_state(cfg, op_id, should_request_repair=False)
    except FileNotFoundError:
        verdict = "uncommitted"
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        return "error"
    else:
        verdict = "committed" if state == "committed" else "uncommitted"
    cache[op_id] = verdict
    return verdict


def _call_read_group_readonly(
    read_group_fn: Callable[..., dict[str, Any]],
    shared_root: Path,
    group_name: str,
) -> dict[str, Any]:
    try:
        sig = inspect.signature(read_group_fn)
    except (TypeError, ValueError):
        sig = None
    if sig is not None and (
        "should_request_repair" in sig.parameters
        or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    ):
        return read_group_fn(shared_root, group_name, should_request_repair=False)
    return read_group_fn(shared_root, group_name)


def _load_group_cached(
    cfg: object,
    group_name: str,
    cache: dict[str, dict[str, Any]],
    *,
    budget: Any | None = None,
    read_group_fn: Callable[..., dict[str, Any]] = read_group,
) -> dict[str, Any]:
    if group_name not in cache:
        _charge_budget_op(budget)
        try:
            raw = _call_read_group_readonly(read_group_fn, cfg.shared_root, group_name)
            cache[group_name] = normalize_group_record(raw)
        except (FileNotFoundError, OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            raise _GroupReadError(str(exc)) from exc
    return cache[group_name]


def _read_ranked_entry(
    cfg: object,
    entry: BucketEntry,
    *,
    submission_cache: dict[str, str],
    group_cache: dict[str, dict[str, Any]],
    budget: Any | None,
    load_task_fn: Callable[[object, str], TaskRecord],
    read_group_fn: Callable[..., dict[str, Any]],
) -> (
    tuple[TaskRecord, dict[str, Any] | None]
    | Literal["stale", "skip", "budget_reached", "stop_unresolved", "uncommitted"]
):
    """Read ordinary bucket evidence before applying caller-specific eligibility."""
    try:
        task = load_task_fn(cfg, entry.task_id)
    except FileNotFoundError:
        return "stale"
    except (OSError, ValueError):
        return "stop_unresolved"
    if not task_is_ready_v3_indexable(task) or task.ready_generation != entry.ready_gen:
        return "stale"
    if is_cleanup_pending_on_task(task) or operation_exists(cfg, "cleanup", task.task_id):
        return "stale"
    try:
        status = _submission_committed_bounded(cfg, task, submission_cache, budget=budget)
        if status != "committed":
            return "stop_unresolved" if status == "error" else "uncommitted"
        if task.group_name is None:
            return task, None
        group_doc = _load_group_cached(cfg, task.group_name, group_cache, budget=budget, read_group_fn=read_group_fn)
    except _GroupBudgetExceeded:
        return "budget_reached"
    except _GroupReadError:
        return "stop_unresolved"
    if has_active_cancellation(cfg, task, group_doc):
        return "skip"
    return task, group_doc


class _BoundedDependencyEvaluator:
    """Slice-scoped dependency readiness evaluator charging every Task and cleanup filesystem check."""

    def __init__(
        self,
        cfg: object,
        *,
        load_task_fn: Callable[[object, str], TaskRecord] = load_task,
        operation_exists_fn: Callable[[object, str, str], bool] = operation_exists,
    ) -> None:
        self._cfg = cfg
        self._load_task_fn = load_task_fn
        self._operation_exists_fn = operation_exists_fn
        self._edges: dict[str, DependencyGate] = {}

    def gate_bounded(
        self,
        task: TaskRecord,
        *,
        budget: Any | None = None,
        start_index: int = 0,
        exit_cost: int = 0,
    ) -> tuple[DependencyGate | None, int | None]:
        """Return the gate and the first paused or non-ready edge, if any."""
        deps = task.depends_on_task_ids
        if not deps or start_index >= len(deps):
            return DependencyGate("ready"), None
        start = max(0, int(start_index))
        for idx in range(start, len(deps)):
            if idx > start and getattr(budget, "at_checkpoint_limit", False):
                return None, idx
            # A new Gather cursor needs a four-read base header even on a hard yield.
            if exit_cost and budget.remaining_operations < exit_cost + 2:
                return None, idx
            dep_id = deps[idx]
            cached_edge = self._edges.get(dep_id)
            if cached_edge is not None:
                if budget is not None and not getattr(budget, "in_resumable_slice", False):
                    deadline_ns = getattr(budget, "_deadline_ns", None)
                    clock_ns = getattr(budget, "clock_ns", None)
                    if callable(clock_ns) and isinstance(deadline_ns, int) and clock_ns() >= deadline_ns:
                        return None, idx
                if not cached_edge.is_ready:
                    return cached_edge, idx
                continue

            if budget is not None:
                if not budget.can_start_operation():
                    return None, idx
                budget.consume_operation()
            try:
                loaded = self._load_task_fn(self._cfg, dep_id)
                dependency = loaded if loaded.task_id == dep_id else None
            except (FileNotFoundError, KeyError, TypeError, ValueError):
                dependency = None
            except OSError as exc:
                raise _DependencyReadError(str(exc)) from exc

            if dependency is None:
                edge = DependencyGate("invalid", ({"task_id": dep_id, "reason": "missing_or_invalid"},))
            else:
                has_inline_cleanup = bool(
                    dependency.control.get("cleanup_operation_id") or dependency.control.get("cleanup_state")
                )
                cleanup_active = has_inline_cleanup
                if not has_inline_cleanup:
                    if budget is not None:
                        if not budget.can_start_operation():
                            return None, idx
                        budget.consume_operation()
                    try:
                        cleanup_active = self._operation_exists_fn(self._cfg, "cleanup", dep_id)
                    except OSError as exc:
                        raise _DependencyReadError(str(exc)) from exc
                if cleanup_active:
                    edge = DependencyGate("invalid", ({"task_id": dep_id, "reason": "cleanup_in_progress"},))
                elif (proj := dependency.state["projection"]) in {"failed", "cancelled"}:
                    edge = DependencyGate("blocked", ({"task_id": dep_id, "reason": proj},))
                elif proj != "succeeded":
                    edge = DependencyGate("waiting", ({"task_id": dep_id, "reason": proj},))
                else:
                    edge = DependencyGate("ready")
            self._edges[dep_id] = edge
            if not edge.is_ready:
                return edge, idx
        return DependencyGate("ready"), None


def _dependency_scan_state(continuation: RankedContinuation | None) -> dict[str, Any]:
    return {
        "resume_task_id": continuation.dependency_task_id if continuation is not None else None,
        "resume_index": int(continuation.dependency_after_index) if continuation is not None else 0,
        "paused_index": 0,
    }


def _entry_dependency_verdict(
    dep_eval: _BoundedDependencyEvaluator,
    task: TaskRecord,
    budget: Any | None,
    dep_state: dict[str, Any],
) -> Literal["ready", "blocked", "budget_reached", "stop_unresolved"]:
    start = 0
    if dep_state["resume_task_id"] == task.task_id:
        start = dep_state["resume_index"]
        dep_state["resume_task_id"] = None
        dep_state["resume_index"] = 0
    try:
        gate, paused_idx = dep_eval.gate_bounded(task, budget=budget, start_index=start)
    except _DependencyReadError:
        return "stop_unresolved"
    if gate is None:
        dep_state["paused_index"] = int(paused_idx or 0)
        return "budget_reached"
    return "ready" if gate.is_ready else "blocked"


def _capture_base_header_bounded(
    cfg: object, *, budget: Any | None = None, mark_yield: bool = False
) -> dict[str, Any] | None:
    """Capture 4-op base ready_v3 header (without O(G) Group reads) under SliceBudget."""
    try:
        _charge_budget_op(budget)
        state = read_ready_v3_state(cfg)
        if state is None or state.get("state") != "active":
            return None
        _charge_budget_op(budget)
        if has_dirty_markers(cfg):
            return None
        _charge_budget_op(budget)
        watermark = read_activation_watermark(cfg.shared_root)
        if watermark is None:
            return None
        activation_epoch, activation_sequence = watermark
        _charge_budget_op(budget)
        owners_doc = read_ready_v3_owners(cfg, require_present=True)
    except _GroupBudgetExceeded:
        if mark_yield:
            _mark_budget_yield(budget)
        return None
    except (ReadyV3StorageError, OSError, ValueError):
        return None
    entries = owners_doc.get("entries", {})
    if not isinstance(entries, Mapping):
        return None
    digest_payload = "|".join(
        f"{key}:{meta.get('revision', 0)}" for key, meta in sorted(entries.items()) if isinstance(meta, Mapping)
    ).encode("utf-8")
    owners_digest = hashlib.sha256(digest_payload).hexdigest()[:16]
    return {
        "scheduling_model": "ranked_queue_v1",
        "index_revision": int(state["index_revision"]),
        "rebuild_generation": int(state["rebuild_generation"]),
        "owners_revision": int(owners_doc["revision"]),
        "owners_digest": owners_digest,
        "activation_epoch": activation_epoch,
        "activation_sequence": activation_sequence,
        "_entries": entries,
    }


def _capture_witness_bounded(
    cfg: object,
    *,
    budget: Any | None = None,
    group_cache: dict[str, dict[str, Any]] | None = None,
    optional: bool = False,
) -> dict[str, Any] | None:
    """Capture a witness, allowing optional observations to stop between Groups."""
    if optional and getattr(budget, "at_checkpoint_limit", False):
        return None
    base = _capture_base_header_bounded(cfg, budget=budget)
    if base is None:
        return None
    entries = base.pop("_entries")
    cache = group_cache if group_cache is not None else {}
    running_digest: str | None = None
    for _owner_key, meta in sorted(entries.items()):
        if optional and getattr(budget, "at_checkpoint_limit", False):
            return None
        if not isinstance(meta, Mapping) or meta.get("owner_type") != "group":
            continue
        group_name = meta.get("group_name")
        if not isinstance(group_name, str) or not group_name:
            return None
        try:
            gdoc = _load_group_cached(cfg, group_name, cache, budget=budget)
        except (_GroupBudgetExceeded, _GroupReadError):
            return None
        group = gdoc.get("group") if isinstance(gdoc, Mapping) else None
        gmeta = gdoc.get("meta") if isinstance(gdoc, Mapping) else None
        if not isinstance(group, Mapping) or not isinstance(gmeta, Mapping):
            return None
        part = (
            f"{group_name}:{gmeta.get('revision', 0)}:{group.get('dispatch_state')}:"
            f"{group.get('dispatch_epoch', 0)}:{group.get('worker_set_epoch', 0)}"
        )
        running_digest = advance_groups_digest(running_digest, part)
    base["groups_digest"] = hashlib.sha256(b"").hexdigest()[:16] if running_digest is None else running_digest
    return base


def _is_active_gather_target(task: TaskRecord, machine_name: str) -> bool:
    gather = task.gather_state
    return isinstance(gather, dict) and gather.get("target_machine") == machine_name


@dataclass(frozen=True, slots=True)
class _ActiveGatherContext:
    """Bounded read-only resolution of the active Gather slot on one Machine."""

    task_id: str | None
    group_name: str | None
    slot: GatherSlotRecord | None
    task: TaskRecord | None
    group_doc: dict[str, Any] | None
    worker: dict[str, Any] | None
    decision: GatherPolicyDecision | None
    stale_slot: bool = False
    maintenance_hint: dict[str, Any] | None = None
    completed_dependencies: dict[str, Any] | None = None


def _mark_budget_yield(budget: Any | None, stage: str = "scan") -> None:
    if getattr(budget, "in_resumable_slice", False):
        budget.yield_stage = stage


def _scan_budget_cursor(
    cursor: RankedContinuation | None,
    gather: _ActiveGatherContext | None,
    budget: Any | None,
    max_bytes: int | None,
) -> RankedContinuation | None:
    _mark_budget_yield(budget)
    if cursor is None or not getattr(budget, "in_resumable_slice", False):
        return cursor
    cursor = replace(cursor, gather_dep_progress=gather.completed_dependencies if gather else None)
    if max_bytes is not None and max_bytes > 0:
        cursor = _trim_continuation_to_budget(cursor, max_bytes=max_bytes)
    return cursor


def _build_gather_maintenance_hint(
    reason: str,
    *,
    machine_name: str,
    slot: GatherSlotRecord | None = None,
) -> dict[str, Any]:
    hint: dict[str, Any] = {
        "gather_maintenance_needed": True,
        "reason": reason,
        "machine_name": machine_name,
    }
    if slot is not None:
        hint["task_id"] = slot.task_id
        hint["gather_id"] = slot.gather_id
        hint["generation"] = slot.generation
    return hint


def _validated_gather_cursor(
    cfg: object, cursor: RankedContinuation | None, budget: Any | None
) -> RankedContinuation | None:
    """Invalidate the entire old position before a dependency pause can reuse its header."""
    if cursor is None or not cursor.gather_dep_progress or not getattr(budget, "in_resumable_slice", False):
        return cursor
    header = _capture_base_header_bounded(cfg, budget=budget, mark_yield=True)
    if not header or any(
        header[key] != getattr(cursor, key)
        for key in ("index_revision", "rebuild_generation", "activation_epoch", "activation_sequence")
    ):
        return None
    return cursor


def _with_gather_dep_progress(
    cfg: object,
    continuation: RankedContinuation | None,
    exc: _GatherDepBudgetExceeded,
    *,
    budget: Any | None,
    lane: str,
    free_capacity: int,
    admission_role: str | None = None,
    usage_digest: str | None = None,
    max_bytes: int | None = None,
) -> RankedContinuation | None:
    if continuation is not None:
        cursor = replace(continuation, gather_dep_progress=exc.to_dict())
        if max_bytes is not None and max_bytes > 0:
            cursor = _trim_continuation_to_budget(cursor, max_bytes=max_bytes)
        return cursor
    base = _capture_base_header_bounded(cfg, budget=budget)
    if base is None:
        return None
    return RankedContinuation(
        index_revision=int(base["index_revision"]),
        rebuild_generation=int(base["rebuild_generation"]),
        activation_epoch=str(base["activation_epoch"]),
        activation_sequence=int(base["activation_sequence"]),
        after_rank=0,
        after_task_id="",
        lane=lane,
        admission_role=admission_role,
        free_capacity=free_capacity,
        group_usage_digest=usage_digest,
        cursor_active=False,
        gather_dep_progress=exc.to_dict(),
    )


def _resolve_active_gather_context(
    cfg: object,
    *,
    machine_name: str,
    machine_view: MachineView | None,
    free_capacity: int,
    usage: Mapping[str, int],
    load_task_fn: Callable[[object, str], TaskRecord],
    read_group_fn: Callable[..., dict[str, Any]],
    operation_exists_fn: Callable[[object, str, str], bool],
    dep_eval: _BoundedDependencyEvaluator,
    submission_cache: dict[str, str],
    group_cache: dict[str, dict[str, Any]],
    budget: Any | None = None,
    gather_cursor: RankedContinuation | None = None,
) -> _ActiveGatherContext | None:
    """Resolve and cross-verify the derived Gather slot against Task authority, strictly read-only."""
    effective_mv = (
        machine_view
        if machine_view is not None
        else MachineView(
            machine_name=machine_name,
            unreserved_gpu_capacity=free_capacity,
            group_gpu_usage=usage,
            capacity_known=False,
            group_usage_known=False,
        )
    )
    try:
        _charge_budget_op(budget)
        slot = read_gather_slot(cfg.shared_root, machine_name)
    except _GroupBudgetExceeded:
        raise
    except (OSError, ValueError, TypeError):
        decision = evaluate_gather_policy(effective_mv, requested_gpus=1, authority_known=False)
        return _ActiveGatherContext(
            task_id=None,
            group_name=None,
            slot=None,
            task=None,
            group_doc=None,
            worker=None,
            decision=decision,
            maintenance_hint=_build_gather_maintenance_hint("gather_slot_corrupt", machine_name=machine_name),
        )

    if slot is None:
        return None

    try:
        _charge_budget_op(budget)
        task = load_task_fn(cfg, slot.task_id)
    except FileNotFoundError:
        if slot.state == "arming":
            decision = evaluate_gather_policy(
                effective_mv, requested_gpus=slot.requested_gpus, target_task_id=slot.task_id, authority_known=False
            )
            return _ActiveGatherContext(
                task_id=slot.task_id,
                group_name=slot.group_name,
                slot=slot,
                task=None,
                group_doc=None,
                worker=None,
                decision=decision,
                maintenance_hint=_build_gather_maintenance_hint(
                    "gather_arming_stale", machine_name=machine_name, slot=slot
                ),
            )
        return _ActiveGatherContext(
            task_id=slot.task_id,
            group_name=slot.group_name,
            slot=slot,
            task=None,
            group_doc=None,
            worker=None,
            decision=None,
            stale_slot=True,
            maintenance_hint=_build_gather_maintenance_hint(
                "gather_released_infeasible", machine_name=machine_name, slot=slot
            ),
        )
    except _GroupBudgetExceeded:
        raise
    except (OSError, ValueError):
        decision = evaluate_gather_policy(
            effective_mv, requested_gpus=slot.requested_gpus, target_task_id=slot.task_id, authority_known=False
        )
        return _ActiveGatherContext(
            task_id=slot.task_id,
            group_name=slot.group_name,
            slot=slot,
            task=None,
            group_doc=None,
            worker=None,
            decision=decision,
            maintenance_hint=_build_gather_maintenance_hint(
                "gather_authority_unreadable", machine_name=machine_name, slot=slot
            ),
        )

    if not slot.matches_overlay(task.gather_state):
        if slot.state == "arming":
            decision = evaluate_gather_policy(
                effective_mv, requested_gpus=slot.requested_gpus, target_task_id=slot.task_id, authority_known=False
            )
            return _ActiveGatherContext(
                task_id=slot.task_id,
                group_name=slot.group_name,
                slot=slot,
                task=task,
                group_doc=None,
                worker=None,
                decision=decision,
                maintenance_hint=_build_gather_maintenance_hint(
                    "gather_arming_pending", machine_name=machine_name, slot=slot
                ),
            )
        return _ActiveGatherContext(
            task_id=slot.task_id,
            group_name=slot.group_name,
            slot=slot,
            task=task,
            group_doc=None,
            worker=None,
            decision=None,
            stale_slot=True,
            maintenance_hint=_build_gather_maintenance_hint("gather_slot_stale", machine_name=machine_name, slot=slot),
        )

    infeasible = False
    authority_known = True
    group_doc: dict[str, Any] | None = None
    worker: dict[str, Any] | None = None
    group_limit: int | None = None
    group_usage = int(effective_mv.group_gpu_usage.get(task.group_name, 0)) if task.group_name is not None else 0

    if (
        not task_is_ready_v3_indexable(task)
        or task.spec.is_cpu_only
        or task.spec.requested_gpus < 1
        or not task_machine_matches(task, machine_name)
        or working_directory_reason(task.spec) is not None
        or is_cleanup_pending_on_task(task)
    ):
        infeasible = True

    if not infeasible:
        _charge_budget_op(budget)
        if operation_exists_fn(cfg, "cleanup", task.task_id):
            infeasible = True

    if not infeasible and authority_known:
        sub_status = _submission_committed_bounded(cfg, task, submission_cache, budget=budget)
        if sub_status == "error":
            authority_known = False
        elif sub_status != "committed":
            infeasible = True

    if not infeasible and authority_known and task.group_name is not None:
        try:
            group_doc = _load_group_cached(
                cfg, task.group_name, group_cache, budget=budget, read_group_fn=read_group_fn
            )
        except _GroupReadError:
            authority_known = False
        else:
            group = group_doc["group"]
            if has_active_cancellation(cfg, task, group_doc) or not group_worker_allows(group, task, machine_name):
                infeasible = True
            else:
                worker = group["worker_set"].get(machine_name)
                if worker is None or worker.get("scheduling_role") != "primary":
                    infeasible = True
                else:
                    group_limit = worker.get("gpu_limit_gpus")

    completed_dependencies = None
    if not infeasible and authority_known:
        task_revision = int(task.meta.get("revision", 0))
        identity = {
            "task_id": task.task_id,
            "task_revision": task_revision,
            "ready_generation": task.ready_generation,
            "gather_id": slot.gather_id,
            "gather_generation": slot.generation,
        }
        dep_count = len(task.depends_on_task_ids)
        gather_dep_start = 0
        scoped = getattr(budget, "in_resumable_slice", False)
        gather_dep_progress = gather_cursor.gather_dep_progress if gather_cursor else None
        if gather_dep_progress is not None and all(
            gather_dep_progress.get(key) == value for key, value in identity.items()
        ):
            offset = gather_dep_progress.get("dep_index")
            if type(offset) is int and 0 <= offset <= dep_count:
                gather_dep_start = offset
        try:
            gate, paused_idx = dep_eval.gate_bounded(
                task,
                budget=budget,
                start_index=gather_dep_start,
                exit_cost=4 if scoped and gather_cursor is None else 0,
            )
        except _DependencyReadError:
            authority_known = False
        else:
            if gate is None:
                raise _GatherDepBudgetExceeded(**identity, dep_index=int(paused_idx or 0))
            if not gate.is_ready:
                infeasible = True
            # Recheck a blocked edge on resume without replaying its ready prefix.
            ready_prefix = dep_count if gate.is_ready else paused_idx
            if scoped and ready_prefix:
                completed_dependencies = {**identity, "dep_index": ready_prefix}

    req_gpus = max(1, int(task.spec.requested_gpus))
    decision = evaluate_gather_policy(
        effective_mv,
        requested_gpus=req_gpus,
        group_gpu_usage=group_usage,
        group_gpu_limit=group_limit,
        target_task_id=task.task_id,
        target_structurally_infeasible=infeasible,
        authority_known=authority_known,
    )
    hint = (
        _build_gather_maintenance_hint(decision.maintenance_hint, machine_name=machine_name, slot=slot)
        if decision.maintenance_hint is not None
        else None
    )
    return _ActiveGatherContext(
        task_id=task.task_id,
        group_name=task.group_name,
        slot=slot,
        task=task,
        group_doc=group_doc,
        worker=worker,
        decision=decision,
        maintenance_hint=hint,
        completed_dependencies=completed_dependencies,
    )


def _build_gather_candidate_payload(
    task: TaskRecord,
    *,
    slot: GatherSlotRecord,
    group_doc: dict[str, Any] | None,
    worker: dict[str, Any] | None,
) -> dict[str, Any]:
    next_attempt = int(task.attempt_control["next_attempt_number"])
    fencing_token = int(task.claim_control["fencing_epoch"]) + 1
    candidate: dict[str, Any] = {
        "scheduling_model": "ranked_queue_v1",
        "kind": "active_gather_target",
        "task_id": task.task_id,
        "task_revision": int(task.meta["revision"]),
        "ready_generation": int(task.ready_generation),
        "queue_rank": int(task.queue_rank) if task.queue_rank is not None else 0,
        "gather_id": slot.gather_id,
        "gather_generation": int(slot.generation),
        "group_name": task.group_name,
        "admission_role": "primary",
        "lane": "gpu",
        "requested_gpus": int(task.spec.requested_gpus),
        "requested_cpus": 0,
        "attempt_number": next_attempt,
        "attempt_id": f"{task.task_id}-attempt-{next_attempt}",
        "fencing_token": fencing_token,
    }
    if group_doc is not None and worker is not None:
        group = group_doc["group"]
        candidate.update(
            {
                "group_revision": int(group_doc["meta"]["revision"]),
                "group_dispatch_epoch": group["dispatch_epoch"],
                "group_worker_set_epoch": group["worker_set_epoch"],
                "worker_state_epoch": worker.get("state_epoch", 0),
                "worker_scheduling_role": worker["scheduling_role"],
                "gpu_limit_gpus": worker.get("gpu_limit_gpus"),
            }
        )
    return candidate


def _group_header_allows_dispatch(
    group_doc: dict[str, Any] | None,
    *,
    machine_name: str,
    lane: str,
    admission_role: str,
    group_gpu_usage: Mapping[str, int],
) -> bool:
    """O(1) Group header filter: skip paused, inactive, wrong-role, or over-limit Groups."""
    if group_doc is None:
        return False
    group = group_doc["group"]
    if group.get("dispatch_state") != "active":
        return False
    worker = group["worker_set"].get(machine_name)
    if worker is None or worker.get("state") != "active":
        return False
    if worker.get("scheduling_role") != admission_role:
        return False
    if lane == "gpu":
        limit = worker.get("gpu_limit_gpus")
        if limit is not None:
            used = group_gpu_usage.get(group["name"], 0)
            if used >= limit:
                return False
    return True


def _evaluate_primary_candidate_pure(
    *,
    is_eligible: bool,
    has_primary_group_worker: bool,
    working_directory_reason: str | None,
    requested_gpus: int,
    visible_gpu_count: int,
    free_gpu_count: int,
    group_gpu_limit: int | None,
    group_gpu_usage: int,
    is_active_gather_target: bool,
) -> tuple[str, str | None]:
    if not is_eligible:
        return ("skip", "placement_rejected")
    if not has_primary_group_worker:
        return ("skip", None)
    if working_directory_reason is not None:
        return ("skip", f"working_directory:{working_directory_reason}")
    if not fits_worker_gpu_limit(requested_gpus, group_gpu_limit, used=group_gpu_usage):
        return ("skip", "group_gpu_limit_reached")
    if requested_gpus > visible_gpu_count:
        return ("skip", "exceeds_machine_capacity")
    if requested_gpus <= free_gpu_count:
        return ("runnable_now", None)
    if is_active_gather_target:
        return ("waiting_for_aggregation", "active_gather_target")
    return ("skip", "needs_aggregation")


def observe_ranked_candidate_raw(
    cfg: object,
    *,
    machine_name: str,
    lane: str,
    admission_role: str,
    free_capacity: int,
    group_gpu_usage: Mapping[str, int] | None = None,
    continuation: RankedContinuation | None = None,
    max_evaluations: int = 64,
    max_page_reads: int = 64,
    recover_dirty: bool = False,
    compact_stale: bool = False,
    mutation_fence: Callable[[], None] | None = None,
    budget: Any | None = None,
    binding_generation: str | None = None,
    max_continuation_bytes: int | None = 16384,
    machine_view: MachineView | None = None,
    scan_fn: Callable[..., dict[str, Any]] = bounded_first_fit_scan,
    load_task_fn: Callable[[object, str], TaskRecord] = load_task,
    read_group_fn: Callable[[Path, str], dict[str, Any]] = read_group,
    operation_exists_fn: Callable[[object, str, str], bool] = operation_exists,
) -> dict[str, Any]:
    """Select the lowest-ranked fitting runnable candidate from ready_v3 in O(sum E_{g,M} * W_populated)."""
    validate_project_format(cfg)

    if has_dirty_markers(cfg):
        if recover_dirty:
            recover_dirty_markers(cfg, max_markers=16, mutation_fence=mutation_fence)
        if has_dirty_markers(cfg):
            return {
                "scheduling_model": "ranked_queue_v1",
                "outcome": "none",
                "reason": "ready_v3_dirty",
                "candidate": None,
                "continuation": None,
                "witness": None,
                "compaction_needed": False,
            }

    rv3_state = read_ready_v3_state(cfg)
    if rv3_state is None or rv3_state.get("state") != "active":
        return {
            "scheduling_model": "ranked_queue_v1",
            "outcome": "none",
            "reason": (
                "ready_v3_dirty"
                if isinstance(rv3_state, dict) and rv3_state.get("state") == "degraded"
                else "ready_index_inactive"
            ),
            "candidate": None,
            "continuation": None,
            "witness": None,
            "compaction_needed": False,
        }

    if free_capacity <= 0:
        return {
            "scheduling_model": "ranked_queue_v1",
            "outcome": "none",
            "reason": "no_free_capacity",
            "candidate": None,
            "continuation": None,
            "witness": _capture_witness_bounded(cfg, budget=budget, optional=True),
            "compaction_needed": False,
        }

    usage = group_gpu_usage or {}
    usage_digest = compute_group_usage_digest(usage)
    if continuation is not None:
        if (
            (continuation.binding_generation is not None and binding_generation != continuation.binding_generation)
            or (continuation.lane is not None and lane != continuation.lane)
            or (continuation.admission_role is not None and admission_role != continuation.admission_role)
            or (continuation.free_capacity is not None and free_capacity > continuation.free_capacity)
            or (continuation.group_usage_digest is not None and usage_digest != continuation.group_usage_digest)
        ):
            continuation = None

    group_cache: dict[str, dict[str, Any]] = {}
    submission_cache: dict[str, str] = {}
    dep_eval = _BoundedDependencyEvaluator(cfg, load_task_fn=load_task_fn, operation_exists_fn=operation_exists_fn)
    gather_ctx: _ActiveGatherContext | None = None
    if lane == "gpu":
        continuation = _validated_gather_cursor(cfg, continuation, budget)
        try:
            gather_ctx = _resolve_active_gather_context(
                cfg,
                machine_name=machine_name,
                machine_view=machine_view,
                free_capacity=free_capacity,
                usage=usage,
                load_task_fn=load_task_fn,
                read_group_fn=read_group_fn,
                operation_exists_fn=operation_exists_fn,
                dep_eval=dep_eval,
                submission_cache=submission_cache,
                group_cache=group_cache,
                budget=budget,
                gather_cursor=continuation,
            )
        except _GatherDepBudgetExceeded as exc:
            _mark_budget_yield(budget, "gather")
            next_cont = _with_gather_dep_progress(
                cfg,
                continuation,
                exc,
                budget=budget if getattr(budget, "in_resumable_slice", False) else None,
                max_bytes=max_continuation_bytes if getattr(budget, "in_resumable_slice", False) else None,
                lane=lane,
                free_capacity=free_capacity,
                admission_role=admission_role,
                usage_digest=usage_digest,
            )
            return {
                "scheduling_model": "ranked_queue_v1",
                "outcome": "none",
                "reason": "slice_exhausted",
                "candidate": None,
                "continuation": next_cont.to_dict() if next_cont is not None else None,
                "witness": None,
                "compaction_needed": False,
            }
        except _GroupBudgetExceeded:
            _mark_budget_yield(budget)
            return {
                "scheduling_model": "ranked_queue_v1",
                "outcome": "none",
                "reason": "slice_exhausted",
                "candidate": None,
                "continuation": continuation.to_dict() if continuation is not None else None,
                "witness": None,
                "compaction_needed": False,
            }
        if gather_ctx is not None and gather_ctx.decision is not None:
            if gather_ctx.decision.state == "unresolved":
                return {
                    "scheduling_model": "ranked_queue_v1",
                    "outcome": "none",
                    "reason": "candidate_unresolved",
                    "candidate": None,
                    "continuation": None,
                    "witness": None,
                    "compaction_needed": False,
                    "maintenance_hint": gather_ctx.maintenance_hint,
                }
            if (
                gather_ctx.decision.target_runnable
                and admission_role == "primary"
                and gather_ctx.task is not None
                and gather_ctx.slot is not None
                and gather_ctx.task.spec.requested_gpus <= free_capacity
            ):
                return {
                    "scheduling_model": "ranked_queue_v1",
                    "outcome": "candidate",
                    "reason": "candidate_ready",
                    "candidate": _build_gather_candidate_payload(
                        gather_ctx.task,
                        slot=gather_ctx.slot,
                        group_doc=gather_ctx.group_doc,
                        worker=gather_ctx.worker,
                    ),
                    "continuation": None,
                    "witness": _capture_witness_bounded(cfg, budget=budget, optional=True),
                    "compaction_needed": False,
                    "maintenance_hint": gather_ctx.maintenance_hint,
                }

    dep_state = _dependency_scan_state(continuation)
    selected_payload: dict[str, Any] | None = None

    def group_predicate(group_name: str) -> bool:
        group_doc = _load_group_cached(cfg, group_name, group_cache, budget=budget, read_group_fn=read_group_fn)
        return _group_header_allows_dispatch(
            group_doc,
            machine_name=machine_name,
            lane=lane,
            admission_role=admission_role,
            group_gpu_usage=usage,
        )

    def evaluator(bucket: MatchedBucket, entry: BucketEntry) -> str:
        nonlocal selected_payload
        if bucket.group_name is None and admission_role != "primary":
            return "skip"
        evidence = _read_ranked_entry(
            cfg,
            entry,
            submission_cache=submission_cache,
            group_cache=group_cache,
            budget=budget,
            load_task_fn=load_task_fn,
            read_group_fn=read_group_fn,
        )
        if isinstance(evidence, str):
            return "skip" if evidence == "uncommitted" else evidence
        task, group_doc = evidence
        worker: dict[str, Any] | None = None
        if task_gather_blocks_machine(task, machine_name) or _is_active_gather_target(task, machine_name):
            return "skip"
        if not task_machine_matches(task, machine_name):
            return "skip"
        if working_directory_reason(task.spec) is not None:
            return "skip"

        req_units = (task.spec.requested_cpus or 0) if lane == "cpu" else task.spec.requested_gpus
        if req_units > free_capacity:
            return "skip"
        if lane == "gpu" and gather_ctx is not None and gather_ctx.decision is not None and req_units > 0:
            comp_decision = evaluate_gather_competitor_admission(
                gather_ctx.decision,
                competitor_gpus=req_units,
                same_group=(task.group_name is not None and task.group_name == gather_ctx.group_name),
                machine_view=machine_view,
                competitor_task_id=task.task_id,
            )
            if not comp_decision.allowed:
                return "stop_unresolved" if gather_ctx.decision.state == "unresolved" else "skip"

        if task.group_name is not None:
            if group_doc is None or not group_worker_allows(group_doc["group"], task, machine_name):
                return "skip"
            worker = group_doc["group"]["worker_set"].get(machine_name)
            if worker is None or worker.get("scheduling_role") != admission_role:
                return "skip"
            if lane == "gpu" and worker.get("gpu_limit_gpus") is not None:
                if not fits_worker_gpu_limit(req_units, worker["gpu_limit_gpus"], used=usage.get(task.group_name, 0)):
                    return "skip"

        verdict = _entry_dependency_verdict(dep_eval, task, budget, dep_state)
        if verdict == "blocked":
            return "skip"
        if verdict != "ready":
            return verdict

        next_attempt = int(task.attempt_control["next_attempt_number"])
        fencing_token = int(task.claim_control["fencing_epoch"]) + 1
        candidate: dict[str, Any] = {
            "scheduling_model": "ranked_queue_v1",
            "kind": "ready_v3_bucket_entry",
            "task_id": task.task_id,
            "task_revision": int(task.meta["revision"]),
            "ready_generation": int(task.ready_generation),
            "queue_rank": int(task.queue_rank) if task.queue_rank is not None else 0,
            "bucket_key": bucket.bucket_key,
            "bucket_revision": int(bucket.revision),
            "group_name": task.group_name,
            "admission_role": admission_role,
            "lane": lane,
            "requested_gpus": task.spec.requested_gpus if lane == "gpu" else 0,
            "requested_cpus": (task.spec.requested_cpus or 0) if lane == "cpu" else 0,
            "attempt_number": next_attempt,
            "attempt_id": f"{task.task_id}-attempt-{next_attempt}",
            "fencing_token": fencing_token,
        }
        if group_doc is not None and worker is not None:
            group = group_doc["group"]
            candidate.update(
                {
                    "group_revision": int(group_doc["meta"]["revision"]),
                    "group_dispatch_epoch": group["dispatch_epoch"],
                    "group_worker_set_epoch": group["worker_set_epoch"],
                    "worker_state_epoch": worker.get("state_epoch", 0),
                    "worker_scheduling_role": worker["scheduling_role"],
                    "gpu_limit_gpus": worker.get("gpu_limit_gpus"),
                }
            )
        selected_payload = candidate
        return "select"

    scan = scan_fn(
        cfg,
        machine_name=machine_name,
        lane=lane,
        max_width=free_capacity,
        evaluator=evaluator,
        continuation=continuation,
        group_predicate=group_predicate,
        max_evaluations=max_evaluations,
        max_page_reads=max_page_reads,
        compact_stale=compact_stale,
        mutation_fence=mutation_fence,
        budget=budget,
        dep_state=dep_state,
        max_continuation_bytes=max_continuation_bytes,
    )
    compaction_needed = bool(scan.get("compaction_needed") is True)
    raw_witness = scan.get("witness")
    witness = dict(raw_witness) if isinstance(raw_witness, Mapping) else None
    if witness is not None and compaction_needed:
        witness["compaction_needed"] = True
    gather_hint = gather_ctx.maintenance_hint if gather_ctx is not None else None
    if scan["status"] == "selected" and selected_payload is not None:
        return {
            "scheduling_model": "ranked_queue_v1",
            "outcome": "candidate",
            "reason": "candidate_ready",
            "candidate": selected_payload,
            "continuation": None,
            "witness": witness,
            "compaction_needed": compaction_needed,
            "maintenance_hint": gather_hint,
        }
    if scan["status"] == "budget_reached":
        cont = scan["continuation"]
        enriched_cont: RankedContinuation | None = None
        if cont is not None:
            enriched_cont = replace(
                cont,
                binding_generation=binding_generation,
                lane=lane,
                admission_role=admission_role,
                free_capacity=free_capacity,
                group_usage_digest=usage_digest,
            )
        enriched_cont = _scan_budget_cursor(enriched_cont, gather_ctx, budget, max_continuation_bytes)
        return {
            "scheduling_model": "ranked_queue_v1",
            "outcome": "none",
            "reason": "slice_exhausted",
            "candidate": None,
            "continuation": enriched_cont.to_dict() if enriched_cont is not None else None,
            "witness": witness,
            "compaction_needed": compaction_needed,
            "maintenance_hint": gather_hint,
        }
    if scan["status"] == "exhausted":
        return {
            "scheduling_model": "ranked_queue_v1",
            "outcome": "none",
            "reason": "no_candidate",
            "candidate": None,
            "continuation": None,
            "witness": witness,
            "compaction_needed": compaction_needed,
            "maintenance_hint": gather_hint,
        }
    return {
        "scheduling_model": "ranked_queue_v1",
        "outcome": "none",
        "reason": "candidate_unresolved",
        "candidate": None,
        "continuation": None,
        "witness": None,
        "compaction_needed": compaction_needed,
        "maintenance_hint": gather_hint,
    }


def _continuation_matches_witness(cont: RankedContinuation, witness: Mapping[str, Any] | None) -> bool:
    if getattr(cont, "witness_phase", None) == "pre":
        return True
    if not isinstance(witness, Mapping):
        return False
    return (
        cont.index_revision == witness.get("index_revision")
        and cont.rebuild_generation == witness.get("rebuild_generation")
        and cont.activation_epoch == witness.get("activation_epoch")
        and cont.activation_sequence == witness.get("activation_sequence")
        and (not cont.groups_digest or cont.groups_digest == witness.get("groups_digest"))
    )


def _merge_optional_min(a: int | None, b: int | None) -> int | None:
    if a is None:
        return b
    if b is None:
        return a
    return min(a, b)


def probe_ranked_primary_demand_raw(
    cfg: object,
    *,
    machine_name: str,
    lane: str,
    visible_capacity: int,
    free_capacity: int,
    group_gpu_usage: Mapping[str, int] | None = None,
    probe_state: Mapping[str, Any] | None = None,
    max_evaluations: int = 64,
    budget: Any | None = None,
    max_continuation_bytes: int | None = 16384,
    machine_view: MachineView | None = None,
    scan_fn: Callable[..., dict[str, Any]] = bounded_first_fit_scan,
    load_task_fn: Callable[[object, str], TaskRecord] = load_task,
    read_group_fn: Callable[[Path, str], dict[str, Any]] = read_group,
    operation_exists_fn: Callable[[object, str, str], bool] = operation_exists,
) -> dict[str, Any]:
    """Dual-lane (GPU/CPU) primary demand probe for ranked-queue-v1."""
    validate_project_format(cfg)

    usage = group_gpu_usage or {}
    usage_digest = compute_group_usage_digest(usage)
    continuation: RankedContinuation | None = None
    prior_min_agg: int | None = None
    prior_min_exceeded: int | None = None
    prior_limit_usage: dict[str, int] = {}

    if probe_state is not None:
        if is_initial_empty_legacy_probe_state(probe_state):  # QQTOOLS-COMPAT-0037
            pass
        elif probe_state.get("scheduling_model") != "ranked_queue_v1":
            raise ValueError("cross-model primary probe continuation rejected.")
        else:
            raw_cont = probe_state.get("continuation")
            if raw_cont is not None:
                parsed = RankedContinuation.from_dict(raw_cont)
                prev_vis = probe_state.get("visible_capacity")
                prev_free = probe_state.get("free_capacity")
                prev_udig = probe_state.get("group_usage_digest")
                capacity_or_usage_changed = (
                    (prev_vis is not None and prev_vis != visible_capacity)
                    or (prev_free is not None and free_capacity > int(prev_free))
                    or (prev_udig is not None and prev_udig != usage_digest)
                )
                if not capacity_or_usage_changed:
                    continuation = parsed
                    prior_min_agg = probe_state.get("min_aggregation_needed")
                    prior_min_exceeded = probe_state.get("min_exceeded_visible_needed")
                    prior_limit_usage = dict(probe_state.get("limit_blocked_group_usage") or {})

    group_cache: dict[str, dict[str, Any]] = {}
    submission_cache: dict[str, str] = {}
    dep_eval = _BoundedDependencyEvaluator(cfg, load_task_fn=load_task_fn, operation_exists_fn=operation_exists_fn)
    gather_ctx: _ActiveGatherContext | None = None
    if lane == "gpu":
        continuation = _validated_gather_cursor(cfg, continuation, budget)
        try:
            gather_ctx = _resolve_active_gather_context(
                cfg,
                machine_name=machine_name,
                machine_view=machine_view,
                free_capacity=free_capacity,
                usage=usage,
                load_task_fn=load_task_fn,
                read_group_fn=read_group_fn,
                operation_exists_fn=operation_exists_fn,
                dep_eval=dep_eval,
                submission_cache=submission_cache,
                group_cache=group_cache,
                budget=budget,
                gather_cursor=continuation,
            )
        except _GatherDepBudgetExceeded as exc:
            _mark_budget_yield(budget, "gather")
            next_cont = _with_gather_dep_progress(
                cfg,
                continuation,
                exc,
                budget=budget if getattr(budget, "in_resumable_slice", False) else None,
                max_bytes=max_continuation_bytes if getattr(budget, "in_resumable_slice", False) else None,
                lane=lane,
                free_capacity=free_capacity,
                usage_digest=usage_digest,
            )
            return {
                "scheduling_model": "ranked_queue_v1",
                "demand": "unresolved",
                "probe_state": {
                    "scheduling_model": "ranked_queue_v1",
                    "continuation": next_cont.to_dict() if next_cont is not None else None,
                    "min_aggregation_needed": prior_min_agg,
                    "min_exceeded_visible_needed": prior_min_exceeded,
                    "limit_blocked_group_usage": dict(prior_limit_usage),
                    "visible_capacity": visible_capacity,
                    "free_capacity": free_capacity,
                    "group_usage_digest": usage_digest,
                },
                "emptiness_witness": None,
            }
        except _GroupBudgetExceeded:
            _mark_budget_yield(budget)
            return {
                "scheduling_model": "ranked_queue_v1",
                "demand": "unresolved",
                "probe_state": {
                    "scheduling_model": "ranked_queue_v1",
                    "continuation": continuation.to_dict() if continuation is not None else None,
                    "min_aggregation_needed": prior_min_agg,
                    "min_exceeded_visible_needed": prior_min_exceeded,
                    "limit_blocked_group_usage": dict(prior_limit_usage),
                    "visible_capacity": visible_capacity,
                    "free_capacity": free_capacity,
                    "group_usage_digest": usage_digest,
                },
                "emptiness_witness": None,
            }
        if gather_ctx is not None and gather_ctx.decision is not None:
            if gather_ctx.decision.state == "unresolved":
                return {
                    "scheduling_model": "ranked_queue_v1",
                    "demand": "unresolved",
                    "probe_state": None,
                    "emptiness_witness": None,
                }
            if gather_ctx.decision.primary_demand in {"runnable_now", "waiting_for_aggregation"}:
                return {
                    "scheduling_model": "ranked_queue_v1",
                    "demand": gather_ctx.decision.primary_demand,
                    "probe_state": None,
                    "emptiness_witness": None,
                }

    dep_state = _dependency_scan_state(continuation)
    slice_min_agg: int | None = None
    slice_min_exceeded: int | None = None
    slice_limit_usage: dict[str, int] = {}
    found_demand: str | None = None

    def group_predicate(group_name: str) -> bool:
        group_doc = _load_group_cached(cfg, group_name, group_cache, budget=budget, read_group_fn=read_group_fn)
        group = group_doc["group"]
        if group.get("dispatch_state") != "active":
            return False
        worker = group["worker_set"].get(machine_name)
        return worker is not None and worker.get("state") == "active" and worker.get("scheduling_role") == "primary"

    def evaluator(_bucket: MatchedBucket, entry: BucketEntry) -> str:
        nonlocal found_demand, slice_min_agg, slice_min_exceeded
        evidence = _read_ranked_entry(
            cfg,
            entry,
            submission_cache=submission_cache,
            group_cache=group_cache,
            budget=budget,
            load_task_fn=load_task_fn,
            read_group_fn=read_group_fn,
        )
        if isinstance(evidence, str):
            return "stop_unresolved" if evidence == "uncommitted" else evidence
        task, group_doc = evidence
        if task_gather_blocks_machine(task, machine_name) or (
            gather_ctx is not None and task.task_id == gather_ctx.task_id
        ):
            return "skip"
        is_eligible = task_machine_matches(task, machine_name)
        if not is_eligible:
            return "skip"

        verdict = _entry_dependency_verdict(dep_eval, task, budget, dep_state)
        if verdict == "blocked":
            return "skip"
        if verdict != "ready":
            return verdict

        has_primary_worker = True
        group_limit: int | None = None
        used_gpus = 0
        if task.group_name is not None:
            if group_doc is None:
                return "stop_unresolved"
            worker = group_doc["group"]["worker_set"].get(machine_name)
            if worker is None or worker.get("state") != "active" or worker.get("scheduling_role") != "primary":
                has_primary_worker = False
            elif lane == "gpu":
                group_limit = worker.get("gpu_limit_gpus")
                if group_limit is not None:
                    used_gpus = usage.get(task.group_name, 0)

        requested_units = (task.spec.requested_cpus or 0) if lane == "cpu" else task.spec.requested_gpus
        outcome, reason = _evaluate_primary_candidate_pure(
            is_eligible=is_eligible,
            has_primary_group_worker=has_primary_worker,
            working_directory_reason=working_directory_reason(task.spec),
            requested_gpus=requested_units,
            visible_gpu_count=visible_capacity,
            free_gpu_count=free_capacity,
            group_gpu_limit=group_limit,
            group_gpu_usage=used_gpus,
            is_active_gather_target=_is_active_gather_target(task, machine_name),
        )
        if reason == "needs_aggregation":
            if slice_min_agg is None or requested_units < slice_min_agg:
                slice_min_agg = requested_units
        elif reason == "exceeds_machine_capacity":
            if slice_min_exceeded is None or requested_units < slice_min_exceeded:
                slice_min_exceeded = requested_units
        elif reason == "group_gpu_limit_reached" and task.group_name is not None:
            prev = slice_limit_usage.get(task.group_name)
            if prev is None or used_gpus < prev:
                slice_limit_usage[task.group_name] = used_gpus

        if outcome in {"runnable_now", "waiting_for_aggregation"}:
            found_demand = outcome
            return "select"
        return "skip"

    scan = scan_fn(
        cfg,
        machine_name=machine_name,
        lane=lane,
        max_width=None,
        evaluator=evaluator,
        continuation=continuation,
        group_predicate=group_predicate,
        max_evaluations=max_evaluations,
        compact_stale=False,
        budget=budget,
        dep_state=dep_state,
        max_continuation_bytes=max_continuation_bytes,
    )

    if scan["status"] == "selected" and found_demand is not None:
        return {
            "scheduling_model": "ranked_queue_v1",
            "demand": found_demand,
            "probe_state": None,
            "emptiness_witness": None,
        }

    keep_prior = continuation is not None and (
        _continuation_matches_witness(continuation, scan.get("witness"))
        or (
            scan["status"] == "budget_reached"
            and scan.get("witness") is None
            and isinstance(scan.get("continuation"), RankedContinuation)
            and scan["continuation"].index_revision == continuation.index_revision
            and scan["continuation"].rebuild_generation == continuation.rebuild_generation
            and scan["continuation"].activation_epoch == continuation.activation_epoch
            and scan["continuation"].activation_sequence == continuation.activation_sequence
        )
    )
    if keep_prior:
        min_agg = _merge_optional_min(prior_min_agg, slice_min_agg)
        min_exceeded = _merge_optional_min(prior_min_exceeded, slice_min_exceeded)
        limit_usage = dict(prior_limit_usage)
        for gname, val in slice_limit_usage.items():
            prev_val = limit_usage.get(gname)
            if prev_val is None or val < prev_val:
                limit_usage[gname] = val
    else:
        min_agg = slice_min_agg
        min_exceeded = slice_min_exceeded
        limit_usage = dict(slice_limit_usage)

    if scan["status"] == "budget_reached":
        cont = _scan_budget_cursor(scan["continuation"], gather_ctx, budget, max_continuation_bytes)
        return {
            "scheduling_model": "ranked_queue_v1",
            "demand": "unresolved",
            "probe_state": {
                "scheduling_model": "ranked_queue_v1",
                "continuation": cont.to_dict() if cont is not None else None,
                "min_aggregation_needed": min_agg,
                "min_exceeded_visible_needed": min_exceeded,
                "limit_blocked_group_usage": dict(limit_usage),
                "visible_capacity": visible_capacity,
                "free_capacity": free_capacity,
                "group_usage_digest": usage_digest,
            },
            "emptiness_witness": None,
        }
    if scan["status"] == "exhausted" and scan["witness"] is not None:
        if (
            lane == "gpu"
            and gather_ctx is not None
            and gather_ctx.decision is not None
            and gather_ctx.decision.state == "external_vram_suspended"
        ):
            # F-03: Prohibit cross-turn reuse of cached absence proofs while an active Gather
            # is only suspended by external VRAM pressure (clearing pressure reactivates the barrier).
            min_exceeded = 0
        witness = {
            **scan["witness"],
            "min_aggregation_needed": min_agg,
            "min_exceeded_visible_needed": min_exceeded,
            "limit_blocked_group_usage": dict(limit_usage),
            "earliest_offer_deadline_utc": None,  # QQTOOLS-COMPAT-0037: L1 v1.4.6 wire-envelope shim
        }
        return {
            "scheduling_model": "ranked_queue_v1",
            "demand": "no_primary_demand",
            "probe_state": None,
            "emptiness_witness": witness,
        }
    return {
        "scheduling_model": "ranked_queue_v1",
        "demand": "unresolved",
        "probe_state": None,
        "emptiness_witness": None,
    }


def verify_ranked_primary_emptiness_raw(
    cfg: object,
    target: Mapping[str, Any],
    *,
    budget: Any | None = None,
) -> bool:
    """Verify a bounded ranked_queue_v1 emptiness witness against current Project truth."""
    if target.get("scheduling_model") != "ranked_queue_v1":
        return False
    validate_project_format(cfg)
    current = _capture_witness_bounded(cfg, budget=budget)
    if current is None:
        return False
    return (
        current["index_revision"] == target.get("index_revision")
        and current["rebuild_generation"] == target.get("rebuild_generation")
        and current["owners_revision"] == target.get("owners_revision")
        and current["owners_digest"] == target.get("owners_digest")
        and current["groups_digest"] == target.get("groups_digest")
        and current["activation_epoch"] == target.get("activation_epoch")
        and current["activation_sequence"] == target.get("activation_sequence")
    )


def _pinned_witness_matches_base(pinned: Mapping[str, Any], base: Mapping[str, Any]) -> bool:
    return (
        pinned.get("index_revision") == base.get("index_revision")
        and pinned.get("rebuild_generation") == base.get("rebuild_generation")
        and pinned.get("owners_revision") == base.get("owners_revision")
        and pinned.get("owners_digest") == base.get("owners_digest")
        and pinned.get("activation_epoch") == base.get("activation_epoch")
        and pinned.get("activation_sequence") == base.get("activation_sequence")
        and isinstance(pinned.get("groups_digest"), str)
    )


def probe_ranked_quiescence_raw(
    cfg: object,
    *,
    machine_name: str,
    operation_kind: str,
    gpu_capacity: int | None = None,
    cpu_capacity: int | None = None,
    group_gpu_usage: Mapping[str, int] | None = None,
    continuation: RankedContinuation | Mapping[str, Any] | None = None,
    continuation_lane: str | None = None,
    pinned_witness: Mapping[str, Any] | None = None,
    max_evaluations: int = 64,
    max_page_reads: int = 64,
    budget: Any | None = None,
    max_continuation_bytes: int | None = 16384,
    machine_view: MachineView | None = None,
    scan_fn: Callable[..., dict[str, Any]] = bounded_first_fit_scan,
    load_task_fn: Callable[[object, str], TaskRecord] = load_task,
    read_group_fn: Callable[[Path, str], dict[str, Any]] = read_group,
    operation_exists_fn: Callable[[object, str, str], bool] = operation_exists,
) -> dict[str, Any]:
    """Caller-preserving quiescence / idle_job_probe / scheduling_readiness_publish for ranked-queue-v1."""
    validate_project_format(cfg)

    if isinstance(continuation, Mapping):
        if "lane" in continuation and (
            continuation.get("cursor") is None or isinstance(continuation.get("cursor"), Mapping)
        ):
            continuation_lane = continuation["lane"]
            raw_pw = continuation.get("pinned_witness")
            pinned_witness = dict(raw_pw) if isinstance(raw_pw, Mapping) else None
            raw_cur = continuation.get("cursor")
            continuation = RankedContinuation.from_dict(raw_cur) if isinstance(raw_cur, Mapping) else None
        else:
            continuation = RankedContinuation.from_dict(continuation)

    is_idle_job_probe = operation_kind == "idle_job_probe"
    is_readiness_publish = operation_kind == "scheduling_readiness_publish"
    usage = group_gpu_usage or {}
    group_cache: dict[str, dict[str, Any]] = {}
    submission_cache: dict[str, str] = {}
    dep_eval = _BoundedDependencyEvaluator(cfg, load_task_fn=load_task_fn, operation_exists_fn=operation_exists_fn)

    can_resume_cpu = False
    if continuation_lane == "cpu" and isinstance(pinned_witness, Mapping):
        base_header = _capture_base_header_bounded(cfg, budget=budget, mark_yield=True)
        if base_header is None:
            return {"scheduling_model": "ranked_queue_v1", "state": "pending", "continuation": None, "witness": None}
        base_header.pop("_entries", None)
        can_resume_cpu = _pinned_witness_matches_base(pinned_witness, base_header)

    lanes_to_scan = ("cpu",) if can_resume_cpu else ("gpu", "cpu")
    active_continuation = continuation if (can_resume_cpu or continuation_lane in {None, "gpu"}) else None
    effective_cont_lane = continuation_lane if can_resume_cpu else ("gpu" if continuation_lane == "gpu" else None)
    effective_pinned: Mapping[str, Any] | None = dict(pinned_witness) if can_resume_cpu and pinned_witness else None

    def group_predicate(group_name: str) -> bool:
        _load_group_cached(cfg, group_name, group_cache, budget=budget, read_group_fn=read_group_fn)
        return True

    last_witness: dict[str, Any] | None = None
    for lane in lanes_to_scan:
        cap = gpu_capacity if lane == "gpu" else cpu_capacity
        lane_cont = active_continuation if effective_cont_lane in {None, lane} else None
        active_continuation = None
        gather_ctx: _ActiveGatherContext | None = None
        if lane == "gpu":
            lane_cont = _validated_gather_cursor(cfg, lane_cont, budget)
            try:
                gather_ctx = _resolve_active_gather_context(
                    cfg,
                    machine_name=machine_name,
                    machine_view=machine_view,
                    free_capacity=int(gpu_capacity) if gpu_capacity is not None else 0,
                    usage=usage,
                    load_task_fn=load_task_fn,
                    read_group_fn=read_group_fn,
                    operation_exists_fn=operation_exists_fn,
                    dep_eval=dep_eval,
                    submission_cache=submission_cache,
                    group_cache=group_cache,
                    budget=budget,
                    gather_cursor=lane_cont,
                )
            except _GatherDepBudgetExceeded as exc:
                _mark_budget_yield(budget, "gather")
                next_cont = _with_gather_dep_progress(
                    cfg,
                    lane_cont,
                    exc,
                    budget=budget if getattr(budget, "in_resumable_slice", False) else None,
                    max_bytes=max_continuation_bytes if getattr(budget, "in_resumable_slice", False) else None,
                    lane="gpu",
                    free_capacity=int(gpu_capacity) if gpu_capacity is not None else 0,
                )
                return {
                    "scheduling_model": "ranked_queue_v1",
                    "state": "pending",
                    "continuation": (
                        {"lane": "gpu", "cursor": next_cont.to_dict(), "pinned_witness": None}
                        if next_cont is not None
                        else None
                    ),
                    "witness": None,
                }
            except _GroupBudgetExceeded:
                _mark_budget_yield(budget)
                return {
                    "scheduling_model": "ranked_queue_v1",
                    "state": "pending",
                    "continuation": None,
                    "witness": None,
                }
            if gather_ctx is not None and gather_ctx.decision is not None:
                if gather_ctx.decision.state == "unresolved":
                    return {
                        "scheduling_model": "ranked_queue_v1",
                        "state": "pending",
                        "continuation": None,
                        "witness": None,
                    }
                if gather_ctx.decision.quiescence == "active":
                    return {
                        "scheduling_model": "ranked_queue_v1",
                        "state": "active",
                        "continuation": None,
                        "witness": None,
                    }
        dep_state = _dependency_scan_state(lane_cont)

        def evaluator(_bucket: MatchedBucket, entry: BucketEntry) -> str:
            evidence = _read_ranked_entry(
                cfg,
                entry,
                submission_cache=submission_cache,
                group_cache=group_cache,
                budget=budget,
                load_task_fn=load_task_fn,
                read_group_fn=read_group_fn,
            )
            if isinstance(evidence, str):
                return "stop_unresolved" if evidence == "uncommitted" else evidence
            task, group_doc = evidence
            worker: dict[str, Any] | None = None
            if task_gather_blocks_machine(task, machine_name) or (
                gather_ctx is not None and task.task_id == gather_ctx.task_id and not is_readiness_publish
            ):
                return "skip"
            if not task_machine_matches(task, machine_name):
                if is_readiness_publish:
                    return "select"
                return "skip"
            if task.group_name is not None:
                if group_doc is None:
                    return "stop_unresolved"
                if not group_worker_allows(group_doc["group"], task, machine_name):
                    if is_readiness_publish:
                        return "select"
                    return "skip"
                worker = group_doc["group"]["worker_set"].get(machine_name)
            verdict = _entry_dependency_verdict(dep_eval, task, budget, dep_state)
            if verdict == "blocked":
                return "skip" if is_idle_job_probe else "stop_unresolved"
            if verdict != "ready":
                return verdict

            if is_idle_job_probe:
                if working_directory_reason(task.spec) is not None:
                    return "skip"
                req_units = (task.spec.requested_cpus or 0) if lane == "cpu" else task.spec.requested_gpus
                if lane == "gpu" and worker is not None and worker.get("gpu_limit_gpus") is not None:
                    if not fits_worker_gpu_limit(
                        req_units, worker["gpu_limit_gpus"], used=usage.get(task.group_name or "", 0)
                    ):
                        return "skip"
                if cap is not None and req_units > cap:
                    if not _is_active_gather_target(task, machine_name):
                        return "skip"
            return "select"

        scan = scan_fn(
            cfg,
            machine_name=machine_name,
            lane=lane,
            max_width=None,
            evaluator=evaluator,
            continuation=lane_cont,
            group_predicate=group_predicate,
            max_evaluations=max_evaluations,
            max_page_reads=max_page_reads,
            compact_stale=False,
            budget=budget,
            dep_state=dep_state,
            max_continuation_bytes=max_continuation_bytes,
        )
        if scan["status"] == "selected":
            return {
                "scheduling_model": "ranked_queue_v1",
                "state": "active",
                "continuation": None,
                "witness": scan.get("witness") or effective_pinned,
            }
        if scan["status"] == "budget_reached":
            next_cont = _scan_budget_cursor(scan["continuation"], gather_ctx, budget, max_continuation_bytes)
            scan_witness = scan.get("witness")
            if (
                lane == "cpu"
                and effective_pinned is not None
                and isinstance(scan_witness, Mapping)
                and dict(scan_witness) != dict(effective_pinned)
            ):
                return {
                    "scheduling_model": "ranked_queue_v1",
                    "state": "pending",
                    "continuation": None,
                    "witness": None,
                }
            next_pinned = effective_pinned if effective_pinned is not None else scan_witness
            return {
                "scheduling_model": "ranked_queue_v1",
                "state": "pending",
                "continuation": (
                    {"lane": lane, "cursor": next_cont.to_dict(), "pinned_witness": next_pinned}
                    if next_cont is not None
                    else (
                        {"lane": lane, "cursor": None, "pinned_witness": next_pinned}
                        if next_pinned is not None
                        else None
                    )
                ),
                "witness": None,
            }
        if scan["status"] != "exhausted" or scan.get("witness") is None:
            return {"scheduling_model": "ranked_queue_v1", "state": "pending", "continuation": None, "witness": None}
        if lane == "gpu":
            effective_pinned = scan["witness"]
            if getattr(budget, "at_checkpoint_limit", False):
                _mark_budget_yield(budget)
                return {
                    "scheduling_model": "ranked_queue_v1",
                    "state": "pending",
                    "continuation": {"lane": "cpu", "cursor": None, "pinned_witness": effective_pinned},
                    "witness": None,
                }
        last_witness = scan["witness"]

    if last_witness is None or effective_pinned is None or dict(last_witness) != dict(effective_pinned):
        return {"scheduling_model": "ranked_queue_v1", "state": "pending", "continuation": None, "witness": None}
    return {"scheduling_model": "ranked_queue_v1", "state": "quiescent", "continuation": None, "witness": last_witness}


def _thaw_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _thaw_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw_json_value(item) for item in value]
    return value


def _witness_digest(witness: Mapping[str, Any]) -> str:
    payload = json.dumps(_thaw_json_value(witness), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _selection_result_from_raw(raw: Mapping[str, Any]) -> SelectionResult:
    compaction_needed = bool(raw.get("compaction_needed"))
    raw_hint = raw.get("maintenance_hint")
    hint_dict: dict[str, Any] = dict(raw_hint) if isinstance(raw_hint, Mapping) else {}
    if compaction_needed:
        hint_dict["compaction_needed"] = True
    maintenance_hint = hint_dict if hint_dict else None
    witness = raw.get("witness")

    reason = raw.get("reason")
    cand = raw.get("candidate")
    if raw.get("outcome") == "candidate" and isinstance(cand, Mapping):
        candidate = Candidate(
            task_id=str(cand["task_id"]),
            task_revision=int(cand["task_revision"]),
            ready_generation=int(cand["ready_generation"]),
            lane=cand["lane"],
            admission_role=cand["admission_role"],
            requested_gpus=int(cand["requested_gpus"]),
            requested_cpus=int(cand["requested_cpus"]),
            group_name=cand.get("group_name"),
            group_dispatch_epoch=cand.get("group_dispatch_epoch"),
            group_worker_set_epoch=cand.get("group_worker_set_epoch"),
            worker_state_epoch=cand.get("worker_state_epoch"),
            worker_scheduling_role=cand.get("worker_scheduling_role"),
            gpu_limit_gpus=cand.get("gpu_limit_gpus"),
            attempt_number=int(cand["attempt_number"]),
            attempt_id=cand.get("attempt_id"),
            fencing_token=cand.get("fencing_token"),
        )
        kind = str(cand.get("kind", "ready_v3_bucket_entry"))
        queue_evidence: dict[str, Any] = {
            "scheduling_model": "ranked_queue_v1",
            "kind": kind,
            "queue_rank": int(cand["queue_rank"]),
        }
        if kind == "active_gather_target":
            queue_evidence["gather_id"] = str(cand["gather_id"])
            queue_evidence["gather_generation"] = int(cand["gather_generation"])
        elif kind == "ready_v3_bucket_entry":
            queue_evidence["bucket_key"] = str(cand["bucket_key"])
            queue_evidence["bucket_revision"] = int(cand["bucket_revision"])
        else:
            raise ValueError(f"Unsupported ranked candidate kind: {kind!r}.")
        if "group_revision" in cand:
            queue_evidence["group_revision"] = int(cand["group_revision"])
        return SelectionResult(
            outcome=Selected(candidate=candidate, queue_evidence=queue_evidence),
            witness=witness,
            maintenance_hint=maintenance_hint,
        )

    if reason == "no_free_capacity":
        return SelectionResult(
            outcome=NoFreeCapacity(),
            witness=witness,
            maintenance_hint=maintenance_hint,
        )
    if reason == "ready_v3_dirty":
        return SelectionResult(
            outcome=RepairRequired(scope=RepairScope.DIRTY_RECOVERY, detail="ready_v3_dirty"),
            witness=None,
            maintenance_hint=maintenance_hint,
        )
    if reason == "ready_index_inactive":
        return SelectionResult(
            outcome=RepairRequired(scope=RepairScope.INDEX_REBUILD, detail="ready_index_inactive"),
            witness=None,
            maintenance_hint=maintenance_hint,
        )
    if reason == "slice_exhausted":
        raw_cont = raw.get("continuation")
        next_cont = raw_cont if raw_cont is not None else {"scheduling_model": "ranked_queue_v1", "restart": True}
        return SelectionResult(
            outcome=BudgetExhausted(next_continuation=next_cont),
            witness=witness,
            maintenance_hint=maintenance_hint,
        )
    if reason == "no_candidate":
        return SelectionResult(
            outcome=Exhausted(),
            witness=witness,
            maintenance_hint=maintenance_hint,
        )
    return SelectionResult(
        outcome=Unresolved(reason=str(reason or "candidate_unresolved")),
        witness=None,
        maintenance_hint=maintenance_hint,
    )


@dataclass(frozen=True, slots=True)
class RankedCandidateEvidenceValidation:
    """Result of validating ranked_v1 queue evidence against authoritative Task & ready_v3 state."""

    valid: bool
    reason: str | None = None
    pre_claim_bucket_key: str | None = None


def validate_ranked_candidate_evidence_locked(
    cfg: object,
    task: TaskRecord,
    *,
    machine_name: str,
    lane: str,
    admission_role: str,
    expected_ready_generation: int,
    queue_evidence: Mapping[str, Any],
    require_scheduling_model: bool = False,
    verify_gather_slot: bool = True,
) -> RankedCandidateEvidenceValidation:
    """Authoritative ranked_v1 ready_v3 / Gather evidence validation under authority locks."""
    if require_scheduling_model:
        if queue_evidence.get("scheduling_model") != "ranked_queue_v1":
            return RankedCandidateEvidenceValidation(valid=False, reason="scheduling_model_mismatch")
    elif "scheduling_model" in queue_evidence and queue_evidence.get("scheduling_model") != "ranked_queue_v1":
        return RankedCandidateEvidenceValidation(valid=False, reason="scheduling_model_mismatch")

    if not task.is_ranked_queue:
        return RankedCandidateEvidenceValidation(valid=False, reason="scheduling_model_mismatch")
    if task.is_paused:
        return RankedCandidateEvidenceValidation(valid=False, reason="candidate_stale")

    rv3_state = read_ready_v3_state(cfg)
    if rv3_state is None or rv3_state.get("state") != "active" or has_dirty_markers(cfg):
        return RankedCandidateEvidenceValidation(valid=False, reason="ready_changed")

    cand_kind = queue_evidence.get("kind")
    pre_claim_bucket_key: str | None = None
    if cand_kind == "ready_v3_bucket_entry":
        # DEV-15: An actively gathered Task cannot be claimed via ordinary bucket evidence.
        if task.gather_state is not None:
            return RankedCandidateEvidenceValidation(valid=False, reason="gather_changed")
        if not task_is_ready_v3_indexable(task):
            return RankedCandidateEvidenceValidation(valid=False, reason="candidate_stale")
        pre_claim_bucket_key = bucket_address_for_task(task).bucket_key
        expected_bucket_key = queue_evidence.get("bucket_key")
        if expected_bucket_key is None or pre_claim_bucket_key != expected_bucket_key:
            return RankedCandidateEvidenceValidation(valid=False, reason="ready_changed")
        expected_queue_rank = queue_evidence.get("queue_rank")
        if (
            task.queue_rank is None
            or expected_queue_rank is None
            or task.queue_rank != expected_queue_rank
            or task.ready_generation != expected_ready_generation
        ):
            return RankedCandidateEvidenceValidation(valid=False, reason="ready_changed")
        if not verify_ranked_bucket_membership(
            cfg,
            pre_claim_bucket_key,
            task_id=task.task_id,
            queue_rank=int(task.queue_rank),
            ready_gen=int(expected_ready_generation),
        ):
            return RankedCandidateEvidenceValidation(valid=False, reason="ready_changed")
    elif cand_kind == "active_gather_target":
        if lane != "gpu" or admission_role != "primary" or task.spec.is_cpu_only:
            return RankedCandidateEvidenceValidation(valid=False, reason="gather_changed")
        gather = task.gather_state
        if (
            not isinstance(gather, dict)
            or gather.get("target_machine") != machine_name
            or gather.get("gather_id") != queue_evidence.get("gather_id")
            or gather.get("generation") != queue_evidence.get("gather_generation")
        ):
            return RankedCandidateEvidenceValidation(valid=False, reason="gather_changed")
        if verify_gather_slot:
            try:
                slot = read_gather_slot(cfg.shared_root, machine_name)
            except (OSError, ValueError, TypeError):
                return RankedCandidateEvidenceValidation(valid=False, reason="gather_changed")
            if slot is None or slot.state != "active" or not slot.matches_overlay(gather):
                return RankedCandidateEvidenceValidation(valid=False, reason="gather_changed")
        if task_is_ready_v3_indexable(task):
            pre_claim_bucket_key = bucket_address_for_task(task).bucket_key
    else:
        return RankedCandidateEvidenceValidation(valid=False, reason="candidate_invalid")

    return RankedCandidateEvidenceValidation(
        valid=True,
        pre_claim_bucket_key=pre_claim_bucket_key,
    )


class RankedV1QueueProvider:
    """Static built-in QueueProvider backed by ready_v3 and rank-authority."""

    @property
    def provider_name(self) -> str:
        return "ranked_v1"

    def select_next(
        self,
        read_ctx: ProjectReadContext,
        selection_ctx: SelectionContext,
        machine_view: MachineView,
        continuation: Mapping[str, Any] | None = None,
    ) -> SelectionResult:
        if machine_view.is_stale:
            return SelectionResult(outcome=Unresolved(reason="machine_view_stale"))

        if continuation is None or (
            isinstance(continuation, Mapping)
            and continuation.get("scheduling_model") == "ranked_queue_v1"
            and continuation.get("restart") is True
        ):
            parsed_cont = None
        else:
            parsed_cont = RankedContinuation.from_dict(continuation)
        raw = observe_ranked_candidate_raw(
            read_ctx.config,
            machine_name=selection_ctx.machine_name,
            lane=selection_ctx.lane,
            admission_role=selection_ctx.admission_role,
            free_capacity=selection_ctx.free_capacity,
            group_gpu_usage=selection_ctx.group_gpu_usage,
            continuation=parsed_cont,
            max_evaluations=selection_ctx.slice_budget.max_entries,
            max_page_reads=selection_ctx.slice_budget.max_pages,
            recover_dirty=False,
            compact_stale=False,
            budget=selection_ctx.work_budget,
            binding_generation=selection_ctx.binding_generation,
            max_continuation_bytes=selection_ctx.slice_budget.max_bytes,
            machine_view=machine_view,
        )
        return _selection_result_from_raw(raw)

    def validate_candidate_locked(
        self,
        locked_ctx: LockedMutationContext,
        candidate: Candidate,
        queue_evidence: Mapping[str, Any],
        machine_view: MachineView,
    ) -> CandidateValidation:
        cfg = locked_ctx.config
        machine_name = machine_view.machine_name
        validate_project_format(cfg)

        if machine_view.is_stale:
            return CandidateValidation(valid=False, reason="machine_view_stale")

        try:
            task = load_task(cfg, candidate.task_id)
        except (FileNotFoundError, OSError, ValueError) as exc:
            return CandidateValidation(valid=False, reason="candidate_stale", detail=str(exc))

        if not task.is_ranked_queue:
            return CandidateValidation(valid=False, reason="scheduling_model_mismatch")
        if task.meta.get("revision") != candidate.task_revision:
            return CandidateValidation(valid=False, reason="task_changed")
        if task.ready_generation != candidate.ready_generation:
            return CandidateValidation(valid=False, reason="ready_changed")
        if task.attempt_control.get("next_attempt_number") != candidate.attempt_number:
            return CandidateValidation(valid=False, reason="task_changed")
        if (
            candidate.fencing_token is not None
            and task.claim_control.get("fencing_epoch", -1) + 1 != candidate.fencing_token
        ):
            return CandidateValidation(valid=False, reason="task_changed")
        if not task_is_ready_v3_indexable(task):
            return CandidateValidation(valid=False, reason="candidate_stale")
        if is_cleanup_pending_on_task(task) or operation_exists(cfg, "cleanup", task.task_id):
            return CandidateValidation(valid=False, reason="candidate_stale")
        op_id = task.submission_operation_id
        if op_id:
            try:
                sub_state = read_submission_state(cfg, op_id, should_request_repair=False)
            except (FileNotFoundError, OSError, ValueError, RuntimeError, KeyError, TypeError):
                return CandidateValidation(valid=False, reason="candidate_stale")
            if sub_state != "committed":
                return CandidateValidation(valid=False, reason="candidate_stale")

        if (
            (candidate.lane == "cpu") != task.spec.is_cpu_only
            or (candidate.lane == "gpu" and task.spec.requested_gpus != candidate.requested_gpus)
            or (candidate.lane == "cpu" and (task.spec.requested_cpus or 0) != candidate.requested_cpus)
        ):
            return CandidateValidation(valid=False, reason="task_changed")

        if task_gather_blocks_machine(task, machine_name):
            return CandidateValidation(valid=False, reason="gather_non_target")
        if not task_machine_matches(task, machine_name):
            return CandidateValidation(valid=False, reason="placement_rejected")
        if working_directory_reason(task.spec) is not None:
            return CandidateValidation(valid=False, reason="working_directory_invalid")

        if task.group_name != candidate.group_name:
            return CandidateValidation(valid=False, reason="group_changed")
        if candidate.admission_role == "borrow" and task.group_name is None:
            return CandidateValidation(valid=False, reason="admission_role_changed")

        if task.group_name is not None:
            try:
                group_doc = normalize_group_record(read_group(cfg.shared_root, task.group_name))
            except (FileNotFoundError, OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
                return CandidateValidation(valid=False, reason="group_changed", detail=str(exc))
            group = group_doc["group"]
            group_meta = group_doc.get("meta")
            if has_active_cancellation(cfg, task, group_doc):
                return CandidateValidation(valid=False, reason="candidate_stale")
            if not group_worker_allows(group, task, machine_name):
                return CandidateValidation(valid=False, reason="group_changed")
            worker = group["worker_set"].get(machine_name)
            if worker is None or worker.get("scheduling_role") != candidate.admission_role:
                return CandidateValidation(valid=False, reason="admission_role_changed")
            if (
                not isinstance(group_meta, dict)
                or (
                    "group_revision" in queue_evidence
                    and group_meta.get("revision") != queue_evidence.get("group_revision")
                )
                or group.get("dispatch_epoch") != candidate.group_dispatch_epoch
                or group.get("worker_set_epoch") != candidate.group_worker_set_epoch
                or worker.get("state_epoch", 0) != candidate.worker_state_epoch
                or worker.get("scheduling_role") != candidate.worker_scheduling_role
                or worker.get("gpu_limit_gpus") != candidate.gpu_limit_gpus
            ):
                return CandidateValidation(valid=False, reason="group_changed")
            if candidate.lane == "gpu" and worker.get("gpu_limit_gpus") is not None:
                used = machine_view.group_gpu_usage.get(task.group_name, 0)
                if not fits_worker_gpu_limit(candidate.requested_gpus, int(worker["gpu_limit_gpus"]), used=used):
                    return CandidateValidation(valid=False, reason="group_gpu_limit_reached")

        evidence_validation = validate_ranked_candidate_evidence_locked(
            cfg,
            task,
            machine_name=machine_name,
            lane=candidate.lane,
            admission_role=candidate.admission_role,
            expected_ready_generation=candidate.ready_generation,
            queue_evidence=queue_evidence,
        )
        if not evidence_validation.valid:
            return CandidateValidation(valid=False, reason=evidence_validation.reason)

        if (
            queue_evidence.get("kind") == "ready_v3_bucket_entry"
            and candidate.lane == "gpu"
            and candidate.requested_gpus > 0
        ):
            gather_ctx = _resolve_active_gather_context(
                cfg,
                machine_name=machine_name,
                machine_view=machine_view,
                free_capacity=machine_view.unreserved_gpu_capacity,
                usage=machine_view.group_gpu_usage,
                load_task_fn=load_task,
                read_group_fn=read_group,
                operation_exists_fn=operation_exists,
                dep_eval=_BoundedDependencyEvaluator(cfg),
                submission_cache={},
                group_cache={},
            )
            if gather_ctx is not None and gather_ctx.decision is not None and gather_ctx.task_id != task.task_id:
                comp_decision = evaluate_gather_competitor_admission(
                    gather_ctx.decision,
                    competitor_gpus=candidate.requested_gpus,
                    same_group=(task.group_name is not None and task.group_name == gather_ctx.group_name),
                    machine_view=machine_view,
                    competitor_task_id=task.task_id,
                )
                if not comp_decision.allowed:
                    return CandidateValidation(
                        valid=False,
                        reason=comp_decision.reason or "held_by_gather",
                    )

        if not dependency_gate(cfg, task).is_ready:
            return CandidateValidation(valid=False, reason="dependency_not_ready")

        return CandidateValidation(
            valid=True,
            admitted_as_borrow=(candidate.admission_role == "borrow"),
        )

    def probe_primary_demand(
        self,
        read_ctx: ProjectReadContext,
        machine_view: MachineView,
        free_cap: int,
        lane: Literal["gpu", "cpu"],
        continuation: Mapping[str, Any] | None = None,
        *,
        work_budget: Any = None,
        visible_capacity: int | None = None,
    ) -> PrimaryDemandResult:
        if machine_view.is_stale:
            return PrimaryDemandResult(
                has_primary_demand=False,
                is_locally_valid=False,
                reason="machine_view_stale",
            )
        if visible_capacity is not None:
            visible_cap = int(visible_capacity)
        elif lane == "gpu":
            visible_cap = max(len(machine_view.visible_gpus), machine_view.unreserved_gpu_capacity, free_cap)
        else:
            visible_cap = max(machine_view.unreserved_cpu_capacity, free_cap)

        max_evals = int(getattr(getattr(work_budget, "policy", None), "record_hard_limit", 64) or 64)
        res = probe_ranked_primary_demand_raw(
            read_ctx.config,
            machine_name=machine_view.machine_name,
            lane=lane,
            visible_capacity=visible_cap,
            free_capacity=free_cap,
            group_gpu_usage=machine_view.group_gpu_usage,
            probe_state=continuation,
            max_evaluations=max_evals,
            budget=work_budget,
            max_continuation_bytes=16384,
            machine_view=machine_view,
        )
        demand = res["demand"]
        if demand in {"runnable_now", "waiting_for_aggregation"}:
            return PrimaryDemandResult(
                has_primary_demand=True,
                is_locally_valid=True,
                reason=demand,
            )
        if demand == "no_primary_demand":
            witness = res["emptiness_witness"]
            return PrimaryDemandResult(
                has_primary_demand=False,
                is_locally_valid=True,
                min_aggregation_needed=int((witness or {}).get("min_aggregation_needed") or 0),
                proof=witness,
                reason="no_primary_demand",
            )
        probe_state = res.get("probe_state")
        if probe_state is not None:
            return PrimaryDemandResult(
                has_primary_demand=False,
                is_locally_valid=True,
                next_continuation=probe_state,
                reason="slice_exhausted",
            )
        return PrimaryDemandResult(
            has_primary_demand=False,
            is_locally_valid=False,
            reason="unresolved",
        )

    def probe_quiescence(
        self,
        read_ctx: ProjectReadContext,
        machine_view: MachineView,
        free_cap: int,
        mode: str,
        continuation: Mapping[str, Any] | None = None,
        *,
        work_budget: Any = None,
    ) -> ActivityResult:
        if machine_view.is_stale:
            return ActivityResult(
                idle_job=False,
                scheduling_readiness="pending",
                quiescent=False,
                reason="machine_view_stale",
            )
        if mode in {"idle_job", "idle_job_probe"}:
            op_kind = "idle_job_probe"
        elif mode in {"scheduling_readiness", "scheduling_readiness_publish"}:
            op_kind = "scheduling_readiness_publish"
        else:
            op_kind = "scheduler_quiescence_probe"

        gpu_cap = free_cap if op_kind == "idle_job_probe" else None
        cpu_cap = machine_view.unreserved_cpu_capacity if op_kind == "idle_job_probe" else None
        max_evals = int(getattr(getattr(work_budget, "policy", None), "record_hard_limit", 64) or 64)
        res = probe_ranked_quiescence_raw(
            read_ctx.config,
            machine_name=machine_view.machine_name,
            operation_kind=op_kind,
            gpu_capacity=gpu_cap,
            cpu_capacity=cpu_cap,
            group_gpu_usage=machine_view.group_gpu_usage,
            continuation=continuation,
            max_evaluations=max_evals,
            budget=work_budget,
            max_continuation_bytes=16384,
            machine_view=machine_view,
        )
        state = res["state"]
        if state == "quiescent":
            return ActivityResult(
                idle_job=True,
                scheduling_readiness="quiescent",
                quiescent=True,
                pinned_witness=res.get("witness"),
                reason="quiescent",
            )
        if state == "active":
            return ActivityResult(
                idle_job=False,
                scheduling_readiness="active",
                quiescent=False,
                pinned_witness=res.get("witness"),
                reason="active",
            )
        return ActivityResult(
            idle_job=False,
            scheduling_readiness="pending",
            quiescent=False,
            pinned_witness=None,
            next_continuation=res.get("continuation"),
            reason="pending",
        )

    def verify_witness(
        self,
        read_ctx: ProjectReadContext,
        witness: Mapping[str, Any],
    ) -> WitnessVerification:
        if verify_ranked_primary_emptiness_raw(read_ctx.config, witness):
            return WitnessVerification(valid=True, witness_digest=_witness_digest(witness))
        return WitnessVerification(valid=False, reason="witness_stale")

    def prepare_projection_locked(
        self,
        locked_ctx: LockedMutationContext,
        *,
        task_ids: Sequence[str],
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        locked_ctx.before_write()
        meta = metadata or {}
        index = ReadyIndex(locked_ctx.config)
        return index.prepare_locked(
            task_ids=task_ids,
            old_bucket_keys=meta.get("old_bucket_keys", ()),
            new_buckets=meta.get("new_buckets", ()),
            expected_ready_gen=meta.get("expected_ready_gen"),
            op_id=meta.get("op_id"),
            submission_op_id=meta.get("submission_op_id"),
            removals_by_bucket=meta.get("removals_by_bucket"),
            allow_subset_cap_overflow=bool(meta.get("allow_subset_cap_overflow", False)),
            mutation_fence=locked_ctx.before_write,
        )

    def publish_projection_locked(
        self,
        locked_ctx: LockedMutationContext,
        *,
        before_snapshot: Mapping[str, Any] | None = None,
        after_snapshot: Mapping[str, Any] | None = None,
    ) -> None:
        locked_ctx.before_write()
        prev_task = TaskRecord.from_dict(dict(before_snapshot)) if before_snapshot is not None else None
        curr_task = TaskRecord.from_dict(dict(after_snapshot)) if after_snapshot is not None else None
        index = ReadyIndex(locked_ctx.config)
        index.publish_locked(
            previous_task=prev_task,
            current_task=curr_task,
            mutation_fence=locked_ctx.before_write,
        )

    def recover_projection_locked(self, locked_ctx: LockedMutationContext) -> RecoveryOutcome:
        locked_ctx.before_write()
        cfg = locked_ctx.config
        recovered = recover_dirty_markers(cfg, max_markers=16, mutation_fence=locked_ctx.before_write)
        state = read_ready_v3_state(cfg)
        if has_dirty_markers(cfg) or state is None or state.get("state") != "active":
            return RecoveryOutcome.REPAIR_REQUIRED
        return RecoveryOutcome.PROGRESSED if recovered > 0 else RecoveryOutcome.CLEAN

    def allocate_ranks_locked(self, locked_ctx: LockedMutationContext, count: int) -> tuple[int, ...]:
        locked_ctx.before_write()
        return tuple(allocate_back(locked_ctx.config, count=count, mutation_fence=locked_ctx.before_write))

    def run_maintenance_locked(
        self,
        locked_ctx: LockedMutationContext,
        *,
        scope: RepairScope | None = None,
    ) -> RecoveryOutcome:
        locked_ctx.before_write()
        cfg = locked_ctx.config
        index = ReadyIndex(cfg)
        if scope == RepairScope.DIRTY_RECOVERY:
            recovered = index.recover_dirty(max_markers=16, mutation_fence=locked_ctx.before_write)
            if has_dirty_markers(cfg):
                return RecoveryOutcome.DEFERRED if recovered > 0 else RecoveryOutcome.REPAIR_REQUIRED
            return RecoveryOutcome.PROGRESSED if recovered > 0 else RecoveryOutcome.CLEAN
        if scope == RepairScope.INDEX_REBUILD:
            res = index.advance_build(mutation_fence=locked_ctx.before_write)
            if res.get("complete") is True:
                return RecoveryOutcome.PROGRESSED if res.get("progressed") else RecoveryOutcome.CLEAN
            return RecoveryOutcome.DEFERRED

        recovered = index.recover_dirty(max_markers=16, mutation_fence=locked_ctx.before_write)
        compacted = index.compact_stale_prefix(max_entries=64, mutation_fence=locked_ctx.before_write)
        state = read_ready_v3_state(cfg)
        if has_dirty_markers(cfg) or state is None or state.get("state") != "active":
            return RecoveryOutcome.REPAIR_REQUIRED
        if recovered > 0 or compacted > 0:
            return RecoveryOutcome.PROGRESSED
        return RecoveryOutcome.CLEAN

    def check_health(self, read_ctx: ProjectReadContext) -> list[HealthFinding]:
        return ReadyIndex(read_ctx.config).inspect_health()


__all__ = [
    "RankedV1QueueProvider",
    "observe_ranked_candidate_raw",
    "probe_ranked_primary_demand_raw",
    "probe_ranked_quiescence_raw",
    "verify_ranked_primary_emptiness_raw",
]
