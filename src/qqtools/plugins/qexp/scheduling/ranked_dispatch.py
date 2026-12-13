"""Bounded First-Fit observe, dual-lane primary demand, and quiescence probes for ranked-queue-v1."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..domain.policies import group_worker_allows
from ..machine_dispatch_plan import PrimaryCandidateObservation, evaluate_primary_candidate
from ..runtime.dependencies import DependencyGate
from ..runtime.group_namespace import read_group
from ..runtime.operation_store import operation_exists
from ..runtime.placement import task_gather_blocks_machine, task_machine_matches
from ..runtime.project_activation import read_activation_watermark
from ..runtime.project_format import is_ranked_queue_project, validate_project_format
from ..runtime.ready_v3 import (
    BucketEntry,
    MatchedBucket,
    RankedContinuation,
    ReadyV3StorageError,
    bounded_first_fit_scan,
    compute_group_usage_digest,
    has_dirty_markers,
    read_ready_v3_owners,
    read_ready_v3_state,
    recover_dirty_markers,
)
from ..runtime.ready_v3.traversal import _ScanBudgetExceeded
from ..runtime.records import TaskRecord, normalize_group_record
from ..runtime.submission_control import read_submission_state
from ..runtime.tasks import load_task


def _working_directory_reason(spec: Any) -> str | None:
    path = Path(spec.working_directory)
    try:
        if not path.exists():
            return "missing"
        if not path.is_dir():
            return "not_a_directory"
    except OSError:
        return "unreadable"
    return None


class _GroupBudgetExceeded(_ScanBudgetExceeded):
    """Raised when Group, submission, or witness metadata loading hits SliceBudget limits."""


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


def _load_group_cached(
    cfg: object,
    group_name: str,
    cache: dict[str, dict[str, Any]],
    *,
    budget: Any | None = None,
) -> dict[str, Any]:
    if group_name not in cache:
        _charge_budget_op(budget)
        try:
            cache[group_name] = normalize_group_record(read_group(cfg.shared_root, group_name))
        except (FileNotFoundError, OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            raise _GroupReadError(str(exc)) from exc
    return cache[group_name]


class _BoundedDependencyEvaluator:
    """Slice-scoped dependency readiness evaluator charging every Task and cleanup filesystem check."""

    def __init__(self, cfg: object) -> None:
        self._cfg = cfg
        self._tasks: dict[str, TaskRecord | None] = {}
        self._edges: dict[str, DependencyGate] = {}

    def gate_bounded(
        self,
        task: TaskRecord,
        *,
        budget: Any | None = None,
        start_index: int = 0,
    ) -> tuple[DependencyGate | None, int | None]:
        deps = task.depends_on_task_ids
        if not deps or start_index >= len(deps):
            return DependencyGate("ready"), None
        start = max(0, int(start_index))
        for idx in range(start, len(deps)):
            dep_id = deps[idx]
            cached_edge = self._edges.get(dep_id)
            if cached_edge is not None:
                if budget is not None:
                    deadline_ns = getattr(budget, "_deadline_ns", None)
                    clock_ns = getattr(budget, "clock_ns", None)
                    if callable(clock_ns) and isinstance(deadline_ns, int) and clock_ns() >= deadline_ns:
                        return None, idx
                if not cached_edge.is_ready:
                    return cached_edge, None
                continue

            if dep_id not in self._tasks:
                if budget is not None:
                    if not budget.can_start_operation():
                        return None, idx
                    budget.consume_operation()
                try:
                    loaded = load_task(self._cfg, dep_id)
                    self._tasks[dep_id] = loaded if loaded.task_id == dep_id else None
                except FileNotFoundError:
                    self._tasks[dep_id] = None
                except (KeyError, TypeError, ValueError):
                    self._tasks[dep_id] = None
                except OSError as exc:
                    raise _DependencyReadError(str(exc)) from exc

            dependency = self._tasks[dep_id]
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
                        cleanup_active = operation_exists(self._cfg, "cleanup", dep_id)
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
                return edge, None
        return DependencyGate("ready"), None


def _capture_base_header_bounded(cfg: object, *, budget: Any | None = None) -> dict[str, Any] | None:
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
    except (_GroupBudgetExceeded, ReadyV3StorageError, OSError, ValueError):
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
) -> dict[str, Any] | None:
    """Capture a SliceBudget-bounded ready_v3 + Group witness failing closed on missing Groups."""
    base = _capture_base_header_bounded(cfg, budget=budget)
    if base is None:
        return None
    entries = base.pop("_entries")
    cache = group_cache if group_cache is not None else {}
    parts: list[str] = []
    for _owner_key, meta in sorted(entries.items()):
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
        parts.append(
            f"{group_name}:{gmeta.get('revision', 0)}:{group.get('dispatch_state')}:"
            f"{group.get('dispatch_epoch', 0)}:{group.get('worker_set_epoch', 0)}"
        )
    base["groups_digest"] = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]
    return base


def _is_active_gather_target(task: TaskRecord, machine_name: str) -> bool:
    gather = task.gather_state
    return isinstance(gather, dict) and gather.get("target_machine") == machine_name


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


def _is_initial_empty_legacy_probe_state(probe_state: Mapping[str, Any]) -> bool:
    """Return True iff *probe_state* is an untouched initial legacy PrimaryProbeSession (not a cross-model resume)."""
    if "scheduling_model" in probe_state:
        return False
    routes = probe_state.get("routes")
    if not isinstance(routes, Mapping) or not routes:
        return False
    for route in routes.values():
        if not isinstance(route, Mapping):
            return False
        if route.get("is_complete") is not False:
            return False
        if route.get("revision") not in (None, 0):
            return False
        if route.get("cursor") is not None:
            return False
    return True


def observe_ranked_candidate(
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
    recover_dirty: bool = True,
    compact_stale: bool = True,
    mutation_fence: Callable[[], None] | None = None,
    budget: Any | None = None,
    binding_generation: str | None = None,
) -> dict[str, Any]:
    """Select the lowest-ranked fitting runnable candidate from ready_v3 in O(sum E_{g,M} * W_populated)."""
    validate_project_format(cfg)
    if not is_ranked_queue_project(cfg):
        raise RuntimeError("observe_ranked_candidate called on a non-ranked-queue Project.")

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
        }

    if free_capacity <= 0:
        return {
            "scheduling_model": "ranked_queue_v1",
            "outcome": "none",
            "reason": "no_free_capacity",
            "candidate": None,
            "continuation": None,
            "witness": _capture_witness_bounded(cfg, budget=budget),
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
    dep_eval = _BoundedDependencyEvaluator(cfg)
    dep_state: dict[str, Any] = {
        "resume_task_id": continuation.dependency_task_id if continuation is not None else None,
        "resume_index": int(continuation.dependency_after_index) if continuation is not None else 0,
        "paused_task_id": None,
        "paused_index": 0,
    }
    selected_payload: dict[str, Any] | None = None

    def group_predicate(group_name: str) -> bool:
        group_doc = _load_group_cached(cfg, group_name, group_cache, budget=budget)
        return _group_header_allows_dispatch(
            group_doc,
            machine_name=machine_name,
            lane=lane,
            admission_role=admission_role,
            group_gpu_usage=usage,
        )

    def evaluator(bucket: MatchedBucket, entry: BucketEntry) -> str:
        nonlocal selected_payload
        # Standalone ungrouped tasks are primary-only
        if bucket.group_name is None and admission_role != "primary":
            return "skip"
        try:
            task = load_task(cfg, entry.task_id)
        except FileNotFoundError:
            return "stale"
        except (OSError, ValueError):
            return "stop_unresolved"
        if not task.is_ranked_queue or task.ready_generation != entry.ready_gen:
            return "stale"
        if task.state.get("projection") != "queued" or task.claim_control.get("active_claim") is not None:
            return "stale"
        if task.control.get("cancellation_requested_at") is not None or task.is_paused:
            return "stale"
        try:
            sub_status = _submission_committed_bounded(cfg, task, submission_cache, budget=budget)
        except _GroupBudgetExceeded:
            return "budget_reached"
        if sub_status == "error":
            return "stop_unresolved"
        if sub_status != "committed":
            return "skip"

        group_doc: dict[str, Any] | None = None
        worker: dict[str, Any] | None = None
        if task.group_name is not None:
            try:
                group_doc = _load_group_cached(cfg, task.group_name, group_cache, budget=budget)
            except _GroupBudgetExceeded:
                return "budget_reached"
            except _GroupReadError:
                return "stop_unresolved"

        # Phase 3 Gather non-target skip enforcement (Layer 1)
        if task_gather_blocks_machine(task, machine_name):
            return "skip"
        if not task_machine_matches(task, machine_name):
            return "skip"
        if _working_directory_reason(task.spec) is not None:
            return "skip"

        req_units = (task.spec.requested_cpus or 0) if lane == "cpu" else task.spec.requested_gpus
        if req_units > free_capacity:
            return "skip"

        if task.group_name is not None:
            if group_doc is None or not group_worker_allows(group_doc["group"], task, machine_name):
                return "skip"
            worker = group_doc["group"]["worker_set"].get(machine_name)
            if worker is None or worker.get("scheduling_role") != admission_role:
                return "skip"
            if lane == "gpu" and worker.get("gpu_limit_gpus") is not None:
                if req_units > worker["gpu_limit_gpus"] - usage.get(task.group_name, 0):
                    return "skip"

        # Real .is_ready dependency-gate contract (§5.2 #1 & #2):
        # never permanently retire recoverable dependency_blocked!
        dep_start = int(dep_state["resume_index"]) if dep_state.get("resume_task_id") == task.task_id else 0
        if dep_state.get("resume_task_id") == task.task_id:
            dep_state["resume_task_id"] = None
            dep_state["resume_index"] = 0
        try:
            gate, paused_idx = dep_eval.gate_bounded(task, budget=budget, start_index=dep_start)
        except _DependencyReadError:
            return "stop_unresolved"
        if gate is None:
            dep_state["paused_task_id"] = task.task_id
            dep_state["paused_index"] = int(paused_idx or 0)
            return "budget_reached"
        if not gate.is_ready:
            return "skip"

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

    scan = bounded_first_fit_scan(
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
    )
    raw_witness = scan.get("witness")
    witness = dict(raw_witness) if isinstance(raw_witness, Mapping) else None
    if witness is not None and scan.get("compaction_needed") is True:
        witness["compaction_needed"] = True
    if scan["status"] == "selected" and selected_payload is not None:
        return {
            "scheduling_model": "ranked_queue_v1",
            "outcome": "candidate",
            "reason": "candidate_ready",
            "candidate": selected_payload,
            "continuation": None,
            "witness": witness,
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
        return {
            "scheduling_model": "ranked_queue_v1",
            "outcome": "none",
            "reason": "slice_exhausted",
            "candidate": None,
            "continuation": enriched_cont.to_dict() if enriched_cont is not None else None,
            "witness": witness,
        }
    if scan["status"] == "exhausted":
        return {
            "scheduling_model": "ranked_queue_v1",
            "outcome": "none",
            "reason": "no_candidate",
            "candidate": None,
            "continuation": None,
            "witness": witness,
        }
    return {
        "scheduling_model": "ranked_queue_v1",
        "outcome": "none",
        "reason": "candidate_unresolved",
        "candidate": None,
        "continuation": None,
        "witness": None,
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


def probe_ranked_primary_demand(
    cfg: object,
    *,
    machine_name: str,
    lane: str,
    visible_capacity: int,
    free_capacity: int,
    group_gpu_usage: Mapping[str, int] | None = None,
    probe_state: dict[str, Any] | None = None,
    max_evaluations: int = 64,
    budget: Any | None = None,
) -> dict[str, Any]:
    """Dual-lane (GPU/CPU) primary demand probe for ranked-queue-v1 enforcing Invariant 2.

    Persists min_aggregation_needed, min_exceeded_visible_needed, and limit_blocked_group_usage
    across serialized continuation slices (reset when watermark invalidates continuation).
    """
    validate_project_format(cfg)
    if not is_ranked_queue_project(cfg):
        raise RuntimeError("probe_ranked_primary_demand called on a non-ranked-queue Project.")

    # Deserialize continuation state; watermark alignment is verified by bounded_first_fit_scan
    # without performing a redundant uncharged O(G) Group witness scan beforehand (P1-8).
    usage = group_gpu_usage or {}
    usage_digest = compute_group_usage_digest(usage)
    continuation: RankedContinuation | None = None
    prior_min_agg: int | None = None
    prior_min_exceeded: int | None = None
    prior_limit_usage: dict[str, int] = {}

    if probe_state is not None:
        if _is_initial_empty_legacy_probe_state(probe_state):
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
    dep_eval = _BoundedDependencyEvaluator(cfg)
    dep_state: dict[str, Any] = {
        "resume_task_id": continuation.dependency_task_id if continuation is not None else None,
        "resume_index": int(continuation.dependency_after_index) if continuation is not None else 0,
        "paused_task_id": None,
        "paused_index": 0,
    }
    slice_min_agg: int | None = None
    slice_min_exceeded: int | None = None
    slice_limit_usage: dict[str, int] = {}
    found_demand: str | None = None

    def group_predicate(group_name: str) -> bool:
        group_doc = _load_group_cached(cfg, group_name, group_cache, budget=budget)
        group = group_doc["group"]
        if group.get("dispatch_state") != "active":
            return False
        worker = group["worker_set"].get(machine_name)
        return worker is not None and worker.get("state") == "active" and worker.get("scheduling_role") == "primary"

    def evaluator(_bucket: MatchedBucket, entry: BucketEntry) -> str:
        nonlocal found_demand, slice_min_agg, slice_min_exceeded
        try:
            task = load_task(cfg, entry.task_id)
        except FileNotFoundError:
            return "stale"
        except (OSError, ValueError):
            return "stop_unresolved"
        if not task.is_ranked_queue or task.ready_generation != entry.ready_gen:
            return "stale"
        if task.state.get("projection") != "queued" or task.claim_control.get("active_claim") is not None:
            return "stale"
        if task.control.get("cancellation_requested_at") is not None or task.is_paused:
            return "stale"
        try:
            sub_status = _submission_committed_bounded(cfg, task, submission_cache, budget=budget)
        except _GroupBudgetExceeded:
            return "budget_reached"
        if sub_status != "committed":
            return "stop_unresolved"

        group_doc: dict[str, Any] | None = None
        if task.group_name is not None:
            try:
                group_doc = _load_group_cached(cfg, task.group_name, group_cache, budget=budget)
            except _GroupBudgetExceeded:
                return "budget_reached"
            except _GroupReadError:
                return "stop_unresolved"

        # Phase 3 Gather non-target skip enforcement (Layer 2)
        if task_gather_blocks_machine(task, machine_name):
            return "skip"
        is_eligible = task_machine_matches(task, machine_name)
        if not is_eligible:
            return "skip"

        dep_start = int(dep_state["resume_index"]) if dep_state.get("resume_task_id") == task.task_id else 0
        if dep_state.get("resume_task_id") == task.task_id:
            dep_state["resume_task_id"] = None
            dep_state["resume_index"] = 0
        try:
            gate, paused_idx = dep_eval.gate_bounded(task, budget=budget, start_index=dep_start)
        except _DependencyReadError:
            return "stop_unresolved"
        if gate is None:
            dep_state["paused_task_id"] = task.task_id
            dep_state["paused_index"] = int(paused_idx or 0)
            return "budget_reached"
        if not gate.is_ready:
            return "skip"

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
        decision = evaluate_primary_candidate(
            PrimaryCandidateObservation(
                is_eligible=is_eligible,
                has_primary_group_worker=has_primary_worker,
                working_directory_reason=_working_directory_reason(task.spec),
                requested_gpus=requested_units,
                visible_gpu_count=visible_capacity,
                free_gpu_count=free_capacity,
                group_gpu_limit=group_limit,
                group_gpu_usage=used_gpus,
                scheduling_model="ranked_queue_v1",
                is_active_gather_target=_is_active_gather_target(task, machine_name),
            )
        )
        if decision.reason == "needs_aggregation":
            if slice_min_agg is None or requested_units < slice_min_agg:
                slice_min_agg = requested_units
        elif decision.reason == "exceeds_machine_capacity":
            if slice_min_exceeded is None or requested_units < slice_min_exceeded:
                slice_min_exceeded = requested_units
        elif decision.reason == "group_gpu_limit_reached" and task.group_name is not None:
            prev = slice_limit_usage.get(task.group_name)
            if prev is None or used_gpus < prev:
                slice_limit_usage[task.group_name] = used_gpus

        if decision.outcome in {"runnable_now", "waiting_for_aggregation"}:
            found_demand = decision.outcome
            return "select"
        return "skip"

    # Scan all widths (max_width=None) so we accurately record min_aggregation_needed
    # and min_exceeded_visible_needed for Proof invalidation!
    scan = bounded_first_fit_scan(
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
        cont = scan["continuation"]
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
        witness = {
            **scan["witness"],
            "min_aggregation_needed": min_agg,
            "min_exceeded_visible_needed": min_exceeded,
            "limit_blocked_group_usage": dict(limit_usage),
            "earliest_offer_deadline_utc": None,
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


def verify_ranked_primary_emptiness(
    cfg: object,
    target: Mapping[str, Any],
    *,
    budget: Any | None = None,
) -> bool:
    """Verify a bounded ranked_queue_v1 emptiness witness against current Project truth."""
    if target.get("scheduling_model") != "ranked_queue_v1":
        return False
    validate_project_format(cfg)
    if not is_ranked_queue_project(cfg):
        return False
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


def probe_ranked_quiescence(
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
) -> dict[str, Any]:
    """Caller-preserving quiescence / idle_job_probe / scheduling_readiness_publish for ranked-queue-v1."""
    validate_project_format(cfg)
    if not is_ranked_queue_project(cfg):
        raise RuntimeError("probe_ranked_quiescence called on a non-ranked-queue Project.")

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
    dep_eval = _BoundedDependencyEvaluator(cfg)

    # Cross-lane witness pinning (P1-7 & P1-8): verify 4-op base header before skipping
    # GPU lane; full Group digest equality is verified by CPU scan's witness before certifying quiescent.
    can_resume_cpu = False
    if continuation_lane == "cpu" and isinstance(pinned_witness, Mapping):
        base_header = _capture_base_header_bounded(cfg, budget=budget)
        if base_header is None:
            return {"scheduling_model": "ranked_queue_v1", "state": "pending", "continuation": None, "witness": None}
        base_header.pop("_entries", None)
        can_resume_cpu = _pinned_witness_matches_base(pinned_witness, base_header)

    lanes_to_scan = ("cpu",) if can_resume_cpu else ("gpu", "cpu")
    active_continuation = continuation if (can_resume_cpu or continuation_lane in {None, "gpu"}) else None
    effective_cont_lane = continuation_lane if can_resume_cpu else ("gpu" if continuation_lane == "gpu" else None)
    effective_pinned: Mapping[str, Any] | None = dict(pinned_witness) if can_resume_cpu and pinned_witness else None

    def group_predicate(group_name: str) -> bool:
        _load_group_cached(cfg, group_name, group_cache, budget=budget)
        return True

    last_witness: dict[str, Any] | None = None
    for lane in lanes_to_scan:
        cap = gpu_capacity if lane == "gpu" else cpu_capacity
        lane_cont = active_continuation if effective_cont_lane in {None, lane} else None
        active_continuation = None
        dep_state: dict[str, Any] = {
            "resume_task_id": lane_cont.dependency_task_id if lane_cont is not None else None,
            "resume_index": int(lane_cont.dependency_after_index) if lane_cont is not None else 0,
            "paused_task_id": None,
            "paused_index": 0,
        }
        found_state: str | None = None

        def evaluator(_bucket: MatchedBucket, entry: BucketEntry) -> str:
            nonlocal found_state
            try:
                task = load_task(cfg, entry.task_id)
            except FileNotFoundError:
                return "stale"
            except (OSError, ValueError):
                found_state = "pending"
                return "stop_unresolved"
            if not task.is_ranked_queue or task.ready_generation != entry.ready_gen:
                return "stale"
            if task.state.get("projection") != "queued" or task.claim_control.get("active_claim") is not None:
                return "stale"
            if task.control.get("cancellation_requested_at") is not None or task.is_paused:
                return "stale"
            try:
                sub_status = _submission_committed_bounded(cfg, task, submission_cache, budget=budget)
            except _GroupBudgetExceeded:
                return "budget_reached"
            if sub_status != "committed":
                found_state = "pending"
                return "stop_unresolved"

            group_doc: dict[str, Any] | None = None
            worker: dict[str, Any] | None = None
            if task.group_name is not None:
                try:
                    group_doc = _load_group_cached(cfg, task.group_name, group_cache, budget=budget)
                except _GroupBudgetExceeded:
                    return "budget_reached"
                except _GroupReadError:
                    found_state = "pending"
                    return "stop_unresolved"

            # Phase 3 Gather non-target skip enforcement (Layer 2)
            if task_gather_blocks_machine(task, machine_name):
                return "skip"
            if not task_machine_matches(task, machine_name):
                if is_readiness_publish:
                    found_state = "active"
                    return "select"
                return "skip"
            if task.group_name is not None:
                if group_doc is None:
                    found_state = "pending"
                    return "stop_unresolved"
                if not group_worker_allows(group_doc["group"], task, machine_name):
                    if is_readiness_publish:
                        found_state = "active"
                        return "select"
                    return "skip"
                worker = group_doc["group"]["worker_set"].get(machine_name)
            dep_start = int(dep_state["resume_index"]) if dep_state.get("resume_task_id") == task.task_id else 0
            if dep_state.get("resume_task_id") == task.task_id:
                dep_state["resume_task_id"] = None
                dep_state["resume_index"] = 0
            try:
                gate, paused_idx = dep_eval.gate_bounded(task, budget=budget, start_index=dep_start)
            except _DependencyReadError:
                found_state = "pending"
                return "stop_unresolved"
            if gate is None:
                dep_state["paused_task_id"] = task.task_id
                dep_state["paused_index"] = int(paused_idx or 0)
                return "budget_reached"
            if not gate.is_ready:
                # Preserve non-premature quiescence semantics on waiting dependencies
                if not is_idle_job_probe:
                    found_state = "pending"
                    return "stop_unresolved"
                return "skip"

            if is_idle_job_probe:
                if _working_directory_reason(task.spec) is not None:
                    return "skip"
                req_units = (task.spec.requested_cpus or 0) if lane == "cpu" else task.spec.requested_gpus
                if lane == "gpu" and worker is not None and worker.get("gpu_limit_gpus") is not None:
                    if req_units > worker["gpu_limit_gpus"] - usage.get(task.group_name or "", 0):
                        return "skip"
                if cap is not None and req_units > cap:
                    # Invariant 2: un-gathered non-fitting Task does not block Idle Job
                    if not _is_active_gather_target(task, machine_name):
                        return "skip"
            found_state = "active"
            return "select"

        scan = bounded_first_fit_scan(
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
        )
        if found_state == "active" or scan["status"] == "selected":
            return {
                "scheduling_model": "ranked_queue_v1",
                "state": "active",
                "continuation": None,
                "witness": scan.get("witness") or effective_pinned,
            }
        if scan["status"] == "budget_reached":
            next_cont = scan["continuation"]
            scan_witness = scan.get("witness")
            if (
                lane == "cpu"
                and effective_pinned is not None
                and isinstance(scan_witness, Mapping)
                and dict(scan_witness) != dict(effective_pinned)
            ):
                # Snapshot changed mid-round (e.g. Group metadata mutated): restart from GPU lane next slice!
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
        if found_state == "pending" or scan["status"] != "exhausted" or scan.get("witness") is None:
            return {"scheduling_model": "ranked_queue_v1", "state": "pending", "continuation": None, "witness": None}
        if lane == "gpu":
            effective_pinned = scan["witness"]
        last_witness = scan["witness"]

    if last_witness is None or effective_pinned is None or dict(last_witness) != dict(effective_pinned):
        return {"scheduling_model": "ranked_queue_v1", "state": "pending", "continuation": None, "witness": None}
    return {"scheduling_model": "ranked_queue_v1", "state": "quiescent", "continuation": None, "witness": last_witness}
