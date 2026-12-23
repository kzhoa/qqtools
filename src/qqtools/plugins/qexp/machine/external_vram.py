"""Lock-free NVML external VRAM observer and verified Idle Job PID exclusion."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Final, Literal, Protocol

from ..kernel import (
    ExternalVramPolicy,
    Revision,
    RuntimeId,
    ValidationError,
    canonical_gpu_ids,
    format_utc_seconds,
    order_free_gpus_by_external_vram,
    require_strict_int,
)
from ..storage import OsProbeError, StorageError, os_env
from .capacity import CapacityLedger
from .config import MachineConfigStore
from .paths import IdleInstanceId, MachinePaths
from .responsibilities import ExternalVramSnapshot

DEFAULT_EXTERNAL_VRAM_THRESHOLD_MIB: Final[int] = 1024
_MIB_BYTES: Final[int] = 1024 * 1024
_UINT64_SENTINEL_MIN: Final[int] = 1 << 63
_PROC_ROOT: Final[str] = "/proc"
_DEAD_STATE_CHARS: Final[frozenset[str]] = frozenset({"Z", "X", "x"})
_EXCLUDABLE_LEASE_PHASES: Final[frozenset[str]] = frozenset({"ARMED", "RUNNING", "STOPPING"})
_IDLE_DEVICE_FALLBACK_REASON: Final[str] = "idle_job_device_fallback"
_PROCESS_QUERIES: Final[tuple[tuple[str, Literal["compute", "graphics"]], ...]] = (
    ("nvmlDeviceGetComputeRunningProcesses", "compute"),
    ("nvmlDeviceGetGraphicsRunningProcesses", "graphics"),
)


def _bytes_to_mib(raw_bytes: object, not_available: object = None) -> int | None:
    if type(raw_bytes) is not int or raw_bytes < 0 or raw_bytes >= _UINT64_SENTINEL_MIN:
        return None
    if not_available is not None and raw_bytes == not_available:
        return None
    return raw_bytes // _MIB_BYTES


def _query_nvml_processes(pynvml: Any, handle: Any, not_available: object) -> tuple[NvmlProcessMemory, ...] | None:
    collected: list[NvmlProcessMemory] = []
    for fn_name, kind in _PROCESS_QUERIES:
        query_fn = getattr(pynvml, fn_name, None)
        if not callable(query_fn):
            return None
        try:
            entries = query_fn(handle)
        except Exception:  # noqa: BLE001 — driver/MIG builds raise varied NVML errors.
            return None
        for entry in entries:
            raw_pid = getattr(entry, "pid", None)
            if type(raw_pid) is not int or raw_pid < 1:
                return None
            used_mib = _bytes_to_mib(getattr(entry, "usedGpuMemory", None), not_available)
            collected.append(NvmlProcessMemory(raw_pid, used_mib, kind))
    return tuple(collected)


@dataclass(frozen=True, slots=True)
class NvmlProcessMemory:
    """Single NVML process VRAM sample on one GPU."""

    pid: int
    used_mib: int | None
    kind: Literal["compute", "graphics"] = "compute"

    def __post_init__(self) -> None:
        require_strict_int(self.pid, "nvml_process.pid", min_value=1)
        if self.used_mib is not None:
            require_strict_int(self.used_mib, "nvml_process.used_mib", min_value=0)
        if self.kind not in ("compute", "graphics"):
            raise ValidationError("invalid_nvml_process_kind", f"Unsupported process kind: {self.kind!r}.")


@dataclass(frozen=True, slots=True)
class NvmlGpuSample:
    """NVML device-level and optional process-level VRAM sample for one GPU."""

    gpu_id: int
    device_used_mib: int | None
    processes: tuple[NvmlProcessMemory, ...] | None = None

    def __post_init__(self) -> None:
        require_strict_int(self.gpu_id, "nvml_gpu.gpu_id", min_value=0)
        if self.device_used_mib is not None:
            require_strict_int(self.device_used_mib, "nvml_gpu.device_used_mib", min_value=0)
        if self.processes is not None and type(self.processes) is not tuple:
            object.__setattr__(self, "processes", tuple(self.processes))


class NvmlProvider(Protocol):
    """Injectable NVML probe backend returning per-GPU samples or ``None`` if unavailable."""

    def sample_gpus(self, gpu_ids: Sequence[int]) -> Mapping[int, NvmlGpuSample] | None: ...


class DefaultNvmlProvider:
    """Lazy ``pynvml`` provider that degrades cleanly when NVML or drivers are absent."""

    def sample_gpus(self, gpu_ids: Sequence[int]) -> Mapping[int, NvmlGpuSample] | None:
        unique_ids = canonical_gpu_ids(gpu_ids, allow_empty=True)
        if not unique_ids:
            return {}
        try:
            import pynvml  # type: ignore[import-not-found]
        except ImportError:
            return None

        initialized = False
        not_available = getattr(pynvml, "NVML_VALUE_NOT_AVAILABLE", None)
        try:
            pynvml.nvmlInit()
            initialized = True
            samples: dict[int, NvmlGpuSample] = {}
            for gpu_id in unique_ids:
                handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                device_used_mib = _bytes_to_mib(getattr(mem, "used", None), not_available)
                procs = _query_nvml_processes(pynvml, handle, not_available)
                samples[gpu_id] = NvmlGpuSample(gpu_id, device_used_mib, procs)
            return samples
        except Exception:  # noqa: BLE001 — NVML errors vary across driver/pynvml builds.
            return None
        finally:
            if initialized:
                try:
                    pynvml.nvmlShutdown()
                except Exception:  # noqa: BLE001
                    pass


@dataclass(frozen=True, slots=True)
class VerifiedIdlePidSet:
    """Verified same-scope Idle Job PIDs eligible for NVML VRAM subtraction."""

    pids: frozenset[tuple[int, int]] = frozenset()
    resolved_gpu_ids: tuple[int, ...] = ()
    idle_instance_id: IdleInstanceId | None = None
    record_rev: Revision | None = None
    runtime_generation: int | None = None
    phase: str | None = None
    process_group_id: int | None = None
    process_group_start_ticks: int | None = None

    @property
    def pid_numbers(self) -> frozenset[int]:
        """Return PID integers for fast NVML membership lookup."""
        return frozenset(pid for pid, _ in self.pids)

    @property
    def has_verified_lease(self) -> bool:
        """Return True iff backed by a verified excludable lease and non-empty PID set."""
        return self.idle_instance_id is not None and bool(self.pids)


_EMPTY_IDLE_PIDS: Final[VerifiedIdlePidSet] = VerifiedIdlePidSet()


def _sample_verified_pgid_members(
    pgid: int, pg_start_ticks: int, *, scope: os_env.ProcessScope
) -> frozenset[tuple[int, int]]:
    leader = os_env.observe_exact_process(
        pgid,
        pg_start_ticks,
        expected_boot_id=scope.boot_id,
        expected_pid_ns_inode=scope.pid_ns_inode,
        expected_host_id=scope.host_id,
    )
    st = leader.stat
    if leader.state != "alive" or st is None or (st.pid, st.pgrp, st.start_time_ticks) != (pgid, pgid, pg_start_ticks):
        return frozenset()
    if st.state_char in _DEAD_STATE_CHARS:
        return frozenset()
    members: set[tuple[int, int]] = set()
    try:
        with os.scandir(_PROC_ROOT) as entries:
            for entry in entries:
                if not entry.name.isascii() or not entry.name.isdigit():
                    continue
                member_pid = int(entry.name)
                observed = os_env.observe_process_identity(member_pid) if member_pid >= 1 else None
                snap = observed.stat if observed is not None and observed.state == "present" else None
                if snap is None or snap.pgrp != pgid or snap.state_char in _DEAD_STATE_CHARS:
                    continue
                if snap.start_time_ticks >= pg_start_ticks:
                    members.add((snap.pid, snap.start_time_ticks))
    except OSError:
        return frozenset()
    return frozenset(members) if (pgid, pg_start_ticks) in members else frozenset()


def verified_preemptible_lease_pids(
    ledger: CapacityLedger,
    *,
    runtime_id: RuntimeId,
    expected_generation: int | None = None,
) -> VerifiedIdlePidSet:
    """Return verified Idle Job PGID member ``(pid, start_time_ticks)`` pairs or empty set."""
    if type(runtime_id) is not RuntimeId:
        raise ValidationError("invalid_runtime_id", f"Expected RuntimeId, got {type(runtime_id).__name__}.")
    if expected_generation is not None:
        require_strict_int(expected_generation, "expected_generation", min_value=1)
    try:
        obs = ledger.observe_preemptible_lease_readonly()
    except Exception:  # noqa: BLE001 — unreadable/corrupt lease state fails closed.
        return _EMPTY_IDLE_PIDS
    slot = obs.slot
    if not obs.present or not obs.valid or slot is None:
        return _EMPTY_IDLE_PIDS
    if expected_generation is None:
        if obs.matches_bound_generation is not True:
            return _EMPTY_IDLE_PIDS
    elif obs.matches_bound_generation is False or slot.runtime_generation != expected_generation:
        return _EMPTY_IDLE_PIDS
    if slot.runtime_id != runtime_id:
        return _EMPTY_IDLE_PIDS
    lease = slot.lease
    if lease is None or lease.phase not in _EXCLUDABLE_LEASE_PHASES or lease.process_identity is None:
        return _EMPTY_IDLE_PIDS
    try:
        scope = os_env.current_process_scope()
    except (OsProbeError, StorageError):
        return _EMPTY_IDLE_PIDS
    cur_scope = (scope.host_id, scope.boot_id, scope.pid_ns_inode)
    owner, proc_id = lease.owner_identity, lease.process_identity
    owner_scope = (owner.host_id, owner.boot_id.value, owner.pid_ns)
    proc_scope = (proc_id.host_id.value, proc_id.boot_id.value, proc_id.pid_ns)
    if owner_scope != cur_scope or proc_scope != cur_scope:
        return _EMPTY_IDLE_PIDS
    members = _sample_verified_pgid_members(proc_id.process_group_id, proc_id.process_group_start_ticks, scope=scope)
    if not members:
        return _EMPTY_IDLE_PIDS
    return VerifiedIdlePidSet(
        members,
        lease.resolved_gpu_ids,
        lease.idle_instance_id,
        slot.record_rev,
        slot.runtime_generation,
        lease.phase,
        proc_id.process_group_id,
        proc_id.process_group_start_ticks,
    )


_LEASE_IDENTITY_FIELDS: Final[tuple[str, ...]] = (
    "idle_instance_id",
    "runtime_generation",
    "record_rev",
    "process_group_id",
    "process_group_start_ticks",
)


def _intersect_verified_idle(pre: VerifiedIdlePidSet, post: VerifiedIdlePidSet) -> VerifiedIdlePidSet:
    if not pre.has_verified_lease or not post.has_verified_lease:
        return _EMPTY_IDLE_PIDS
    if any(getattr(pre, name) != getattr(post, name) for name in _LEASE_IDENTITY_FIELDS):
        return _EMPTY_IDLE_PIDS
    shared_pids = pre.pids & post.pids
    shared_gpus = tuple(sorted(set(pre.resolved_gpu_ids) & set(post.resolved_gpu_ids)))
    if not shared_pids or not shared_gpus:
        return _EMPTY_IDLE_PIDS
    return replace(pre, pids=shared_pids, resolved_gpu_ids=shared_gpus, phase=post.phase)


def _dedup_gpu_processes(processes: tuple[NvmlProcessMemory, ...]) -> dict[int, int] | None:
    by_pid: dict[int, int] = {}
    for proc in processes:
        if proc.used_mib is None:
            return None
        prev = by_pid.get(proc.pid)
        if prev is None or proc.used_mib > prev:
            by_pid[proc.pid] = proc.used_mib
    return by_pid


def rank_candidate_gpus_by_vram_policy(
    free_gpu_ids: Sequence[int],
    snapshot: ExternalVramSnapshot | None,
    *,
    policy: ExternalVramPolicy | str = ExternalVramPolicy.PREFER_CLEAN,
    threshold_mib: int = DEFAULT_EXTERNAL_VRAM_THRESHOLD_MIB,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Order or filter candidate free GPUs according to external VRAM policy."""
    resolved = policy if type(policy) is ExternalVramPolicy else ExternalVramPolicy(policy)
    threshold = require_strict_int(threshold_mib, "threshold_mib", min_value=0)
    available = snapshot is not None and snapshot.status != "unavailable" and snapshot.accounting_mode != "unavailable"
    per_gpu = snapshot.per_gpu_external_mib if available and snapshot is not None else {}
    busy = {
        gid
        for gid in free_gpu_ids
        if type(gid) is int
        and (used := per_gpu.get(gid)) is not None
        and (used > 0 if threshold == 0 else used >= threshold)
    }
    preferred, excluded = order_free_gpus_by_external_vram(
        free_gpu_ids, busy_gpu_ids=busy, policy=resolved, telemetry_available=available
    )
    if resolved is ExternalVramPolicy.PREFER_CLEAN and available:
        preferred = tuple(
            sorted(preferred, key=lambda gid: (gid in busy, per_gpu.get(gid) is None, per_gpu.get(gid, 0)))
        )
    return (preferred, excluded)


class ExternalVramObserver:
    """Strictly lock-free, read-only NVML external VRAM observer."""

    def __init__(
        self,
        paths: MachinePaths,
        config_store: MachineConfigStore,
        ledger: CapacityLedger,
        *,
        nvml_provider: NvmlProvider | None = None,
    ) -> None:
        self._paths = paths
        self._config_store = config_store
        self._ledger = ledger
        self._nvml_provider: NvmlProvider = DefaultNvmlProvider() if nvml_provider is None else nvml_provider

    def probe(
        self,
        visible_gpu_ids: Sequence[int],
        *,
        reserved_gpu_ids: Iterable[int],
        runtime_id: RuntimeId,
    ) -> ExternalVramSnapshot:
        """Probe external VRAM outside ``local_admission.lock``, subtracting verified Idle PIDs."""
        visible = canonical_gpu_ids(visible_gpu_ids, allow_empty=True)
        reserved = frozenset(canonical_gpu_ids(reserved_gpu_ids, allow_empty=True))
        probe_ids = tuple(gid for gid in visible if gid not in reserved)
        observed_at = format_utc_seconds(datetime.now(timezone.utc))
        if not probe_ids:
            return ExternalVramSnapshot({}, "process_level", observed_at=observed_at, status="ok")

        pre_idle = verified_preemptible_lease_pids(self._ledger, runtime_id=runtime_id)
        try:
            samples = self._nvml_provider.sample_gpus(probe_ids)
        except Exception:  # noqa: BLE001 — provider errors downgrade to unavailable.
            samples = None
        if samples is None:
            return ExternalVramSnapshot({}, "unavailable", observed_at=observed_at, status="unavailable")
        verified = _intersect_verified_idle(
            pre_idle, verified_preemptible_lease_pids(self._ledger, runtime_id=runtime_id)
        )
        idle_gpu_set = frozenset(verified.resolved_gpu_ids)
        excluded_pids = verified.pid_numbers

        per_gpu_mib: dict[int, int] = {}
        excluded_idle_gpus: list[int] = []
        excluded_reasons: dict[int, str] = {}
        saw_fallback = False
        had_partial = False
        for gid in probe_ids:
            sample = samples.get(gid)
            if sample is None:
                had_partial = True
                continue
            drop = excluded_pids if gid in idle_gpu_set else frozenset()
            by_pid = None if sample.processes is None else _dedup_gpu_processes(sample.processes)
            if by_pid is not None:
                per_gpu_mib[gid] = sum(mib for pid, mib in by_pid.items() if pid not in drop)
                if drop and any(pid in drop for pid in by_pid):
                    excluded_idle_gpus.append(gid)
                continue
            saw_fallback = True
            if gid in idle_gpu_set:
                excluded_reasons[gid] = _IDLE_DEVICE_FALLBACK_REASON
            if sample.device_used_mib is not None:
                per_gpu_mib[gid] = sample.device_used_mib
            else:
                had_partial = True

        if not per_gpu_mib and had_partial:
            return ExternalVramSnapshot(
                {}, "unavailable", excluded_reasons=excluded_reasons, observed_at=observed_at, status="unavailable"
            )
        mode: Literal["process_level", "device_fallback"] = "device_fallback" if saw_fallback else "process_level"
        status: Literal["ok", "partial"] = "partial" if had_partial else "ok"
        return ExternalVramSnapshot(per_gpu_mib, mode, tuple(excluded_idle_gpus), excluded_reasons, observed_at, status)


__all__ = (
    "DEFAULT_EXTERNAL_VRAM_THRESHOLD_MIB",
    "DefaultNvmlProvider",
    "ExternalVramObserver",
    "NvmlGpuSample",
    "NvmlProcessMemory",
    "NvmlProvider",
    "VerifiedIdlePidSet",
    "rank_candidate_gpus_by_vram_policy",
    "verified_preemptible_lease_pids",
)
