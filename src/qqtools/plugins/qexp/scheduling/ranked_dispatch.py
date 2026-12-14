"""Bounded First-Fit observe, dual-lane primary demand, and quiescence probes for ranked-queue-v1."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from ..queue_providers.ranked_v1.provider import _capture_witness_bounded as _capture_witness_bounded
from ..queue_providers.ranked_v1.provider import (
    observe_ranked_candidate_raw,
    probe_ranked_primary_demand_raw,
    probe_ranked_quiescence_raw,
    verify_ranked_primary_emptiness_raw,
)
from ..runtime.group_namespace import read_group
from ..runtime.operation_store import operation_exists
from ..runtime.queue_contracts import MachineView
from ..runtime.ready_v3 import RankedContinuation, bounded_first_fit_scan
from ..runtime.tasks import load_task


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
    recover_dirty: bool = False,
    compact_stale: bool = False,
    mutation_fence: Callable[[], None] | None = None,
    budget: Any | None = None,
    binding_generation: str | None = None,
    max_continuation_bytes: int | None = 16384,
    machine_view: MachineView | None = None,
) -> dict[str, Any]:
    """Select the lowest-ranked fitting runnable candidate from ready_v3 in O(sum E_{g,M} * W_populated)."""
    res = observe_ranked_candidate_raw(
        cfg,
        machine_name=machine_name,
        lane=lane,
        admission_role=admission_role,
        free_capacity=free_capacity,
        group_gpu_usage=group_gpu_usage,
        continuation=continuation,
        max_evaluations=max_evaluations,
        max_page_reads=max_page_reads,
        recover_dirty=recover_dirty,
        compact_stale=compact_stale,
        mutation_fence=mutation_fence,
        budget=budget,
        binding_generation=binding_generation,
        max_continuation_bytes=max_continuation_bytes,
        machine_view=machine_view,
        scan_fn=bounded_first_fit_scan,
        load_task_fn=load_task,
        read_group_fn=read_group,
        operation_exists_fn=operation_exists,
    )
    res.pop("compaction_needed", None)
    return res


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
    max_continuation_bytes: int | None = 16384,
    machine_view: MachineView | None = None,
) -> dict[str, Any]:
    """Dual-lane (GPU/CPU) primary demand probe for ranked-queue-v1 enforcing Invariant 2."""
    return probe_ranked_primary_demand_raw(
        cfg,
        machine_name=machine_name,
        lane=lane,
        visible_capacity=visible_capacity,
        free_capacity=free_capacity,
        group_gpu_usage=group_gpu_usage,
        probe_state=probe_state,
        max_evaluations=max_evaluations,
        budget=budget,
        max_continuation_bytes=max_continuation_bytes,
        machine_view=machine_view,
        scan_fn=bounded_first_fit_scan,
        load_task_fn=load_task,
        read_group_fn=read_group,
        operation_exists_fn=operation_exists,
    )


def verify_ranked_primary_emptiness(
    cfg: object,
    target: Mapping[str, Any],
    *,
    budget: Any | None = None,
) -> bool:
    """Verify a bounded ranked_queue_v1 emptiness witness against current Project truth."""
    return verify_ranked_primary_emptiness_raw(cfg, target, budget=budget)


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
    max_continuation_bytes: int | None = 16384,
    machine_view: MachineView | None = None,
) -> dict[str, Any]:
    """Caller-preserving quiescence / idle_job_probe / scheduling_readiness_publish for ranked-queue-v1."""
    return probe_ranked_quiescence_raw(
        cfg,
        machine_name=machine_name,
        operation_kind=operation_kind,
        gpu_capacity=gpu_capacity,
        cpu_capacity=cpu_capacity,
        group_gpu_usage=group_gpu_usage,
        continuation=continuation,
        continuation_lane=continuation_lane,
        pinned_witness=pinned_witness,
        max_evaluations=max_evaluations,
        max_page_reads=max_page_reads,
        budget=budget,
        max_continuation_bytes=max_continuation_bytes,
        machine_view=machine_view,
        scan_fn=bounded_first_fit_scan,
        load_task_fn=load_task,
        read_group_fn=read_group,
        operation_exists_fn=operation_exists,
    )
