"""Agent-side NVML external GPU VRAM observation and scheduling preference.

All NVML probes run strictly outside ``gpu-reservations.lock``. Cached results
are persisted locally and carried into machine status snapshots so cross-host
views (`ps`, `gpus`, `machine list`, `why`) surface external VRAM usage without
re-probing hardware under scheduling locks.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ..runtime.records import utc_now
from ..runtime.resources.idle_job import read_idle_job_ownership
from ..runtime.store import atomic_replace_advisory, read_json
from .config import (
    DEFAULT_EXTERNAL_VRAM_POLICY,
    DEFAULT_EXTERNAL_VRAM_THRESHOLD_MIB,
    EXTERNAL_VRAM_POLICIES,
    load_agent_config,
)

logger = logging.getLogger(__name__)

_MIB_BYTES = 1024 * 1024
_CACHE_FILENAME = "gpu-external-vram.json"


def _resolve_machine_runtime_root(runtime_or_path: Path | Any) -> Path:
    # Avoid reading Path.root ('/') when callers pass a Path directly.
    candidate = (
        runtime_or_path
        if isinstance(runtime_or_path, (str, os.PathLike))
        else getattr(runtime_or_path, "root", runtime_or_path)
    )
    return Path(candidate).expanduser().resolve()


def external_vram_cache_path(runtime_root: Path) -> Path:
    """Return the local advisory path for cached NVML external VRAM state."""
    return _resolve_machine_runtime_root(runtime_root) / "agent" / _CACHE_FILENAME


def active_idle_job_gpu_ids(runtime_root: Path) -> set[int]:
    """Return GPU IDs currently owned by qexp's own Idle Job."""
    try:
        ownership = read_idle_job_ownership(runtime_root)
    except (OSError, ValueError, TypeError, RuntimeError):
        return set()
    if not isinstance(ownership, Mapping):
        return set()
    raw_ids = ownership.get("gpu_ids")
    if not isinstance(raw_ids, Sequence) or isinstance(raw_ids, str | bytes):
        return set()
    return {gid for gid in raw_ids if type(gid) is int and gid >= 0}


def probe_nvml_external_vram(gpu_ids: Sequence[int]) -> tuple[str, dict[int, int], str | None]:
    """Query used GPU memory (MiB) via NVML outside any reservation lock.

    Returns ``(status, {gpu_id: used_mib}, reason)`` and falls back gracefully
    when ``pynvml`` or NVIDIA drivers are unavailable.
    """
    unique_ids = sorted({gid for gid in gpu_ids if type(gid) is int and gid >= 0})
    if not unique_ids:
        return "available", {}, None
    try:
        import pynvml  # type: ignore[import-not-found]
    except ImportError:
        return "unavailable", {}, "pynvml_not_installed"

    initialized = False
    try:
        pynvml.nvmlInit()
        initialized = True
        readings: dict[int, int] = {}
        for gpu_id in unique_ids:
            handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            used_bytes = int(mem.used)
            readings[gpu_id] = max(0, used_bytes // _MIB_BYTES)
        return "available", readings, None
    except Exception as exc:  # noqa: BLE001 — NVML errors vary across driver/pynvml builds.
        logger.debug("NVML external VRAM probe unavailable: %s", exc)
        return "unavailable", {}, "nvml_unavailable"
    finally:
        if initialized:
            try:
                pynvml.nvmlShutdown()
            except Exception:  # noqa: BLE001
                pass


def _is_external_vram_busy(used_mib: int | None, threshold_mib: int) -> bool:
    if used_mib is None:
        return False
    if threshold_mib == 0:
        return used_mib > 0
    return used_mib >= threshold_mib


def observe_external_vram(
    runtime: Any,
    visible_gpu_ids: Sequence[int],
    *,
    reserved_gpu_ids: Iterable[int] = (),
    idle_job_gpu_ids: Iterable[int] | None = None,
    threshold_mib: int | None = None,
    policy: str | None = None,
    probe_fn: Callable[[Sequence[int]], tuple[str, dict[int, int], str | None]] | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """Probe external VRAM outside locks, exclude qexp GPUs, and cache locally."""
    runtime_root = _resolve_machine_runtime_root(runtime)
    if threshold_mib is None or policy is None:
        try:
            agent_cfg = load_agent_config(runtime_root, require_initialized=False)
            if threshold_mib is None:
                threshold_mib = agent_cfg.external_vram_threshold_mib
            if policy is None:
                policy = agent_cfg.external_vram_policy
        except (OSError, ValueError, TypeError, RuntimeError):
            if threshold_mib is None:
                threshold_mib = DEFAULT_EXTERNAL_VRAM_THRESHOLD_MIB
            if policy is None:
                policy = DEFAULT_EXTERNAL_VRAM_POLICY

    if policy not in EXTERNAL_VRAM_POLICIES:
        policy = DEFAULT_EXTERNAL_VRAM_POLICY
    if type(threshold_mib) is not int or threshold_mib < 0:
        threshold_mib = DEFAULT_EXTERNAL_VRAM_THRESHOLD_MIB

    reserved = {gid for gid in reserved_gpu_ids if type(gid) is int and gid >= 0}
    idle = (
        {gid for gid in idle_job_gpu_ids if type(gid) is int and gid >= 0}
        if idle_job_gpu_ids is not None
        else active_idle_job_gpu_ids(runtime_root)
    )
    visible = sorted({gid for gid in visible_gpu_ids if type(gid) is int and gid >= 0})
    probe_ids = [gid for gid in visible if gid not in reserved and gid not in idle]

    active_probe = probe_fn or probe_nvml_external_vram
    if probe_ids:
        try:
            status, readings, reason = active_probe(probe_ids)
        except Exception:  # noqa: BLE001
            status, readings, reason = "unavailable", {}, "nvml_unavailable"
    else:
        status, readings, reason = "available", {}, None

    gpus: dict[str, dict[str, Any]] = {}
    busy_gpu_ids: list[int] = []
    for gid in visible:
        if gid in reserved:
            gpus[str(gid)] = {
                "gpu_id": gid,
                "external_vram_mib": None,
                "busy": False,
                "excluded_reason": "qexp_reserved",
            }
            continue
        if gid in idle:
            gpus[str(gid)] = {
                "gpu_id": gid,
                "external_vram_mib": None,
                "busy": False,
                "excluded_reason": "idle_job",
            }
            continue
        vram_mib = readings.get(gid) if status == "available" else None
        if vram_mib is not None and (type(vram_mib) is not int or vram_mib < 0):
            vram_mib = None
        busy = _is_external_vram_busy(vram_mib, threshold_mib)
        if busy:
            busy_gpu_ids.append(gid)
        gpus[str(gid)] = {
            "gpu_id": gid,
            "external_vram_mib": vram_mib,
            "busy": busy,
            "excluded_reason": None,
        }

    observation: dict[str, Any] = {
        "status": status,
        "reason": reason,
        "observed_at": utc_now(),
        "threshold_mib": threshold_mib,
        "policy": policy,
        "idle_job_gpu_ids": sorted(idle),
        "busy_gpu_ids": busy_gpu_ids,
        "blocked_gpu_ids": list(busy_gpu_ids) if policy == "skip-busy" else [],
        "gpus": gpus,
    }
    if hasattr(runtime, "cycle_external_vram_observation"):
        runtime.cycle_external_vram_observation = observation
    if persist:
        try:
            path = external_vram_cache_path(runtime_root)
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_replace_advisory(path, {"external_vram": observation})
        except OSError:
            pass
    return observation


def load_cached_external_vram(runtime_root: Path | Any) -> dict[str, Any] | None:
    """Load the most recent cached external VRAM observation without calling NVML."""
    root = _resolve_machine_runtime_root(runtime_root)
    path = external_vram_cache_path(root)
    if not path.is_file():
        return None
    try:
        data = read_json(path).get("external_vram")
    except (OSError, ValueError, TypeError, KeyError):
        return None
    if not isinstance(data, dict):
        return None
    if not isinstance(data.get("gpus"), dict) or not isinstance(data.get("policy"), str):
        return None
    return data


def snapshot_external_vram_summary(observation: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return a deterministic subset of an external VRAM observation for shared snapshots."""
    if not isinstance(observation, Mapping):
        return None
    raw_gpus = observation.get("gpus")
    gpus: dict[str, dict[str, Any]] = {}
    if isinstance(raw_gpus, Mapping):
        for key, entry in sorted(raw_gpus.items()):
            if not isinstance(entry, Mapping):
                continue
            gpus[str(key)] = {
                "gpu_id": entry.get("gpu_id"),
                "external_vram_mib": entry.get("external_vram_mib"),
                "busy": bool(entry.get("busy")),
                "excluded_reason": entry.get("excluded_reason"),
            }
    return {
        "status": observation.get("status"),
        "reason": observation.get("reason"),
        "threshold_mib": observation.get("threshold_mib"),
        "policy": observation.get("policy"),
        "idle_job_gpu_ids": list(observation.get("idle_job_gpu_ids") or ()),
        "busy_gpu_ids": list(observation.get("busy_gpu_ids") or ()),
        "blocked_gpu_ids": list(observation.get("blocked_gpu_ids") or ()),
        "gpus": gpus,
    }


@dataclass(frozen=True, slots=True)
class ExternalVramEvidence:
    """Structured external VRAM availability and busy-GPU evidence (PITCH-14)."""

    policy: str | None
    status: str
    telemetry_available: bool
    reason: str | None
    disposition: Literal[
        "skip_busy_active",
        "ignore",
        "prefer_clean",
        "telemetry_unavailable",
        "observation_missing",
    ]
    busy_gpu_ids: tuple[int, ...]
    excluded_busy_gpu_ids: tuple[int, ...]
    preferred_clean_gpu_ids: tuple[int, ...] = ()


def summarize_external_vram_evidence(
    observation: Mapping[str, Any] | None,
    *,
    free_gpu_ids: Sequence[int] | None = None,
) -> ExternalVramEvidence:
    """Summarize external VRAM evidence, distinguishing policy modes from unavailable telemetry."""
    candidates = [gid for gid in free_gpu_ids if type(gid) is int and gid >= 0] if free_gpu_ids is not None else None
    if not isinstance(observation, Mapping):
        return ExternalVramEvidence(
            policy=None,
            status="unknown",
            telemetry_available=False,
            reason=None,
            disposition="observation_missing",
            busy_gpu_ids=(),
            excluded_busy_gpu_ids=(),
            preferred_clean_gpu_ids=tuple(candidates) if candidates is not None else (),
        )

    raw_policy = observation.get("policy")
    policy = raw_policy if isinstance(raw_policy, str) and raw_policy in EXTERNAL_VRAM_POLICIES else None
    raw_status = observation.get("status")
    status = raw_status if isinstance(raw_status, str) and raw_status else "unknown"
    raw_reason = observation.get("reason")
    reason = raw_reason if isinstance(raw_reason, str) and raw_reason else None
    gpus_map = observation.get("gpus")
    telemetry_available = status == "available" and isinstance(gpus_map, Mapping)

    if policy is None:
        return ExternalVramEvidence(
            policy=None,
            status=status,
            telemetry_available=telemetry_available,
            reason=reason,
            disposition="observation_missing",
            busy_gpu_ids=(),
            excluded_busy_gpu_ids=(),
            preferred_clean_gpu_ids=tuple(candidates) if candidates is not None else (),
        )

    if policy == "ignore":
        return ExternalVramEvidence(
            policy=policy,
            status=status,
            telemetry_available=telemetry_available,
            reason=reason,
            disposition="ignore",
            busy_gpu_ids=(),
            excluded_busy_gpu_ids=(),
            preferred_clean_gpu_ids=tuple(candidates) if candidates is not None else (),
        )

    if not telemetry_available:
        return ExternalVramEvidence(
            policy=policy,
            status=status,
            telemetry_available=False,
            reason=reason,
            disposition="telemetry_unavailable",
            busy_gpu_ids=(),
            excluded_busy_gpu_ids=(),
            preferred_clean_gpu_ids=tuple(candidates) if candidates is not None else (),
        )

    busy_set: set[int] = set()
    for entry in gpus_map.values():
        if isinstance(entry, Mapping) and bool(entry.get("busy")):
            gid = entry.get("gpu_id")
            if type(gid) is int and gid >= 0:
                busy_set.add(gid)

    if candidates is not None:
        clean = [gid for gid in candidates if gid not in busy_set]
        busy = [gid for gid in candidates if gid in busy_set]
        if policy == "skip-busy":
            return ExternalVramEvidence(
                policy=policy,
                status=status,
                telemetry_available=True,
                reason=reason,
                disposition="skip_busy_active",
                busy_gpu_ids=tuple(sorted(set(busy))),
                excluded_busy_gpu_ids=tuple(sorted(set(busy))),
                preferred_clean_gpu_ids=tuple(clean),
            )
        return ExternalVramEvidence(
            policy=policy,
            status=status,
            telemetry_available=True,
            reason=reason,
            disposition="prefer_clean",
            busy_gpu_ids=tuple(sorted(set(busy))),
            excluded_busy_gpu_ids=(),
            preferred_clean_gpu_ids=tuple(clean + busy),
        )

    sorted_busy = tuple(sorted(busy_set))
    if policy == "skip-busy":
        return ExternalVramEvidence(
            policy=policy,
            status=status,
            telemetry_available=True,
            reason=reason,
            disposition="skip_busy_active",
            busy_gpu_ids=sorted_busy,
            excluded_busy_gpu_ids=sorted_busy,
            preferred_clean_gpu_ids=(),
        )
    return ExternalVramEvidence(
        policy=policy,
        status=status,
        telemetry_available=True,
        reason=reason,
        disposition="prefer_clean",
        busy_gpu_ids=sorted_busy,
        excluded_busy_gpu_ids=(),
        preferred_clean_gpu_ids=(),
    )


def order_free_gpus_by_external_vram(
    free_gpu_ids: Sequence[int],
    observation: Mapping[str, Any] | None,
) -> tuple[list[int], list[int]]:
    """Order or filter unreserved GPUs strictly from cached external VRAM evidence.

    Returns ``(schedulable_gpu_ids, skipped_busy_gpu_ids)``.
    """
    candidates = [gid for gid in free_gpu_ids if type(gid) is int and gid >= 0]
    if not candidates or not isinstance(observation, Mapping):
        return candidates, []
    policy = observation.get("policy", DEFAULT_EXTERNAL_VRAM_POLICY)
    if policy == "ignore" or observation.get("status") != "available":
        return candidates, []
    gpus_map = observation.get("gpus")
    if not isinstance(gpus_map, Mapping):
        return candidates, []

    clean: list[int] = []
    busy: list[int] = []
    for gid in candidates:
        entry = gpus_map.get(str(gid))
        if isinstance(entry, Mapping) and bool(entry.get("busy")):
            busy.append(gid)
        else:
            clean.append(gid)

    if policy == "skip-busy":
        return clean, busy
    # prefer-clean (default): always try clean GPUs before externally busy ones.
    return clean + busy, []


__all__ = [
    "ExternalVramEvidence",
    "active_idle_job_gpu_ids",
    "external_vram_cache_path",
    "load_cached_external_vram",
    "observe_external_vram",
    "order_free_gpus_by_external_vram",
    "probe_nvml_external_vram",
    "snapshot_external_vram_summary",
    "summarize_external_vram_evidence",
]
