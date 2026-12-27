"""Pure shared decoder for published ``machines/<name>/state/summary.json`` payloads."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .. import kernel


@dataclass(frozen=True, slots=True)
class DecodedMachineSummary:
    """Decoded resource view and reservation metadata from a machine summary snapshot."""

    machine_view: kernel.MachineView
    usable_gpu_count: int
    free_gpu_count: int
    has_reserved: bool


def decode_machine_summary_details(
    machine_name: kernel.MachineName,
    summary: Mapping[str, Any],
    *,
    max_gpu_count: int | None = None,
) -> DecodedMachineSummary | None:
    """Decode a published ``summary.json`` mapping into a ``kernel.MachineView``.

    Preserves worker summary decoding semantics:
    - Returns ``None`` when required scalar fields or GPU container types are invalid.
    - Propagates ``kernel.ValidationError`` from ``kernel.canonical_gpu_ids`` on invalid GPU IDs.
    - Maps unknown ``external_vram_policy`` strings to ``ExternalVramPolicy.IGNORE``.
    - Leaves ``group_gpu_usage={}`` and ``group_usage_known=False`` so callers apply their own
      authority policy.
    """
    if not isinstance(summary, Mapping):
        return None
    try:
        usable_gpus = kernel.require_strict_int(
            summary["usable_gpu_count"], "usable_gpu_count", min_value=0, max_value=max_gpu_count
        )
        free_gpus = kernel.require_strict_int(summary["free_gpu_count"], "free_gpu_count", min_value=0)
        free_cpus = kernel.require_strict_int(summary["free_cpu_count"], "free_cpu_count", min_value=0)
        drain_active = kernel.require_strict_bool(summary["drain_active"], "drain_active")
    except (KeyError, kernel.ValidationError):
        return None

    raw_vis = summary.get("visible_gpu_ids") if "visible_gpu_ids" in summary else summary.get("visible_gpus")
    if raw_vis is not None and type(raw_vis) not in (list, tuple):
        return None
    if raw_vis is not None and (len(raw_vis) > 0 or usable_gpus == 0):
        visible = kernel.canonical_gpu_ids(raw_vis, allow_empty=True)
        reserved = (
            kernel.canonical_gpu_ids(summary["reserved_gpu_ids"], allow_empty=True)
            if "reserved_gpu_ids" in summary
            else visible[: max(0, usable_gpus - free_gpus)]
        )
        draining = (
            kernel.canonical_gpu_ids(summary["draining_gpu_ids"], allow_empty=True)
            if "draining_gpu_ids" in summary
            else (visible if drain_active else ())
        )
        external_busy = kernel.canonical_gpu_ids(summary.get("external_busy_gpu_ids", ()), allow_empty=True)
    else:
        visible = tuple(range(usable_gpus))
        reserved_count = max(0, usable_gpus - free_gpus)
        reserved = visible[:reserved_count] if reserved_count else ()
        draining = visible if drain_active else ()
        external_busy = ()

    raw_vram_policy = summary.get("external_vram_policy")
    vram_policy = kernel.ExternalVramPolicy.IGNORE
    if isinstance(raw_vram_policy, str):
        try:
            vram_policy = kernel.ExternalVramPolicy(raw_vram_policy)
        except (ValueError, kernel.ValidationError):
            vram_policy = kernel.ExternalVramPolicy.IGNORE

    gpu_capacity_known = summary.get("gpu_discovery_status") != "unavailable"
    has_reserved = bool(reserved) or max(0, usable_gpus - free_gpus) > 0
    machine_view = kernel.MachineView(
        machine_name=machine_name,
        visible_gpus=visible,
        draining_gpus=draining,
        reserved_gpus=reserved,
        external_busy_gpus=external_busy,
        external_vram_policy=vram_policy,
        unreserved_gpu_capacity=free_gpus,
        unreserved_cpu_capacity=free_cpus,
        group_gpu_usage={},
        provisional_offer_deducted=False,
        provisional_offer_task_id=None,
        provisional_offer_gpus=0,
        capacity_known=True,
        group_usage_known=False,
        is_stale=False,
        snapshot_generation=None,
        gpu_capacity_known=gpu_capacity_known,
    )
    return DecodedMachineSummary(
        machine_view=machine_view,
        usable_gpu_count=usable_gpus,
        free_gpu_count=free_gpus,
        has_reserved=has_reserved,
    )


__all__ = (
    "DecodedMachineSummary",
    "decode_machine_summary_details",
)
