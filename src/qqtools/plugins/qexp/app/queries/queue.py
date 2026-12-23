"""Read-only queue query module for ``qexp.app.queries`` (zero writes, zero locks)."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final, TypeVar

from ... import kernel, storage
from ...machine import (
    AgentLifecycleStore,
    CapacityLedger,
    GpuPolicyRecord,
    GpuPolicyStore,
    IdleJobConfig,
    IdleJobStatusObservation,
    MachineConfigError,
    MachineConfigStore,
    MachineError,
    MachineIdentity,
    OccupancySnapshot,
    PreemptibleLeaseObservation,
    assess_idle_job_capability,
    detect_legacy_idle_markers,
    load_idle_job_config_readonly,
    read_idle_job_status_readonly,
)
from ...project import ProjectTruthReader
from ...projections.coverage.vector import CoverageEnvelope, CoverageState
from ...projections.ready.inspect import QueueInspectBudget, QueueInspectQuery, QueueSnapshot
from .facade import QueryFacade
from .models import (
    HintAction,
    ObservationMeta,
    QueueIdleSummary,
    QueueMachineSummary,
    QueueSharedPoolSummary,
    QueueView,
)

_T = TypeVar("_T")
_VALID_LANES: Final[frozenset[str]] = frozenset({"gpu", "cpu"})
_KNOWN_PROBE_STATUSES: Final[frozenset[str]] = frozenset({"available", "empty"})
_WAITING_KEYS: Final = (
    "dependencies_waiting",
    "dependencies_blocked",
    "cpu_waiting",
    "gpu_waiting",
    "gather_blocked",
    "group_limit_blocked",
)
_IDLE_NS: Final[str] = "machine.idle"
_QUEUE_NS: Final[str] = "query.queue"
_LOCAL_ERR = (MachineError, kernel.FailClosedError, kernel.ValidationError, storage.StorageError, OSError)
_PASS_ERR = (storage.IoBoundaryViolationError, storage.ReadOnlyViolationError)


@dataclass(frozen=True, slots=True)
class _LocalQueueContext:
    machine_name: str | None = None
    machine_view: kernel.MachineView | None = None
    idle_summary: QueueIdleSummary | None = None
    warnings: tuple[str, ...] = ()


def _safe_local(fn: Callable[[], _T], warnings: list[str], tag: str, default: _T) -> _T:
    try:
        return fn()
    except _PASS_ERR:
        raise
    except _LOCAL_ERR:
        warnings.append(tag)
        return default


def _int_tuple(raw: object) -> tuple[int, ...] | None:
    if type(raw) not in (list, tuple) or any(type(item) is not int or item < 0 for item in raw):
        return None
    return tuple(sorted(set(raw)))


def _build_local_machine_view(
    machine_name: str,
    *,
    occupancy: OccupancySnapshot | None,
    cpu_capacity: int | None,
    gpu_policy: GpuPolicyRecord | None,
    gpu_probe: Mapping[str, Any] | None,
    warnings: list[str],
) -> kernel.MachineView:
    """Construct ``kernel.MachineView`` strictly from read-only local state and ``gpu_probe``."""
    m = kernel.MachineName(machine_name)
    if occupancy is None or not occupancy.census_complete or occupancy.capacity_uncertain:
        warnings.append("local_capacity_uncertain")
        return kernel.MachineView(machine_name=m, capacity_known=False)
    free_cpus = max(0, cpu_capacity - occupancy.held_cpu_slots) if cpu_capacity is not None else 0
    vis_raw = None if gpu_probe is None else _int_tuple(gpu_probe.get("visible_gpu_ids"))
    status = None if gpu_probe is None else gpu_probe.get("status")
    if gpu_probe is None or type(status) is not str or status not in _KNOWN_PROBE_STATUSES or vis_raw is None:
        warnings.append("gpu_probe_unavailable" if gpu_probe is None else "gpu_probe_unknown")
        return kernel.MachineView(machine_name=m, unreserved_cpu_capacity=free_cpus, capacity_known=False)
    allowed = (
        set(gpu_policy.configured_gpu_ids)
        if (gpu_policy and gpu_policy.exists and gpu_policy.configured_gpu_ids is not None)
        else None
    )
    visible = vis_raw if allowed is None else tuple(g for g in vis_raw if g in allowed)
    vset = set(visible)
    ext_busy = tuple(g for g in (_int_tuple(gpu_probe.get("external_busy_gpu_ids")) or ()) if g in vset)
    reserved = tuple(sorted(g for g in occupancy.held_gpu_ids if g in vset))
    warnings.append("group_usage_unknown")
    return kernel.MachineView(
        machine_name=m,
        visible_gpus=visible,
        reserved_gpus=reserved,
        external_busy_gpus=ext_busy,
        unreserved_gpu_capacity=len(vset - set(reserved)),
        unreserved_cpu_capacity=free_cpus,
        group_gpu_usage={},
        capacity_known=True,
        group_usage_known=False,
    )


def _build_idle_summary(
    *,
    idle_config: IdleJobConfig | None,
    lease_obs: PreemptibleLeaseObservation,
    status_obs: IdleJobStatusObservation,
    agent_live: bool,
    config_error: str | None,
    legacy_markers: Sequence[str],
    agent_mode: str | None,
    runtime_id: kernel.RuntimeId | None,
    telemetry_reasons: Sequence[kernel.ReasonRef],
) -> QueueIdleSummary:
    cap = assess_idle_job_capability(
        config=idle_config,
        lease_observation=lease_obs,
        status_observation=status_obs,
        agent_live=agent_live,
        config_error=config_error,
        legacy_markers=legacy_markers,
        agent_mode=agent_mode,
        runtime_id=runtime_id,
    )
    slot = lease_obs.slot if lease_obs.present and lease_obs.valid else None
    lease = None if slot is None else slot.lease
    blockers: list[kernel.ReasonRef] = []
    if lease_obs.reason is not None and (not lease_obs.valid or lease_obs.matches_bound_generation is False):
        blockers.append(lease_obs.reason)
    if cap.code and (cap.status == "blocked" or cap.training_admission_impact == "may_block"):
        ref = kernel.ReasonRef(_IDLE_NS, cap.code)
        if ref not in blockers:
            blockers.append(ref)
    blockers.extend(tref for tref in telemetry_reasons if tref not in blockers)
    advisory = status_obs.state.value if status_obs.valid and status_obs.state is not None else None
    return QueueIdleSummary(
        configured_enabled=None if idle_config is None else idle_config.enabled,
        capability_status=cap.status,
        training_admission_impact=cap.training_admission_impact,
        lease_phase=None if lease is None else lease.phase,
        resolved_gpu_ids=cap.resolved_gpu_ids or (),
        blocking_reasons=tuple(blockers),
        advisory_state=advisory,
        detail=cap.reason,
        reason=kernel.ReasonRef(_IDLE_NS, cap.code) if cap.code else None,
    )


def _finite_pos(val: object) -> bool:
    return type(val) in (int, float) and math.isfinite(float(val)) and float(val) > 0.0


def _is_telemetry_fresh_for_owner(
    health: object, verified_proc: Any, expected_instance_id: kernel.InstanceId | None
) -> bool:
    """Positively confirm ``health`` matches ``verified_proc`` and carries finite monotonic freshness fields."""
    if not isinstance(health, Mapping) or verified_proc is None:
        return False
    if expected_instance_id is not None and health.get("instance_id") != expected_instance_id.value:
        return False
    proc = health.get("process")
    if not isinstance(proc, Mapping) or proc.get("clock_domain") != "CLOCK_MONOTONIC":
        return False
    if (
        proc.get("boot_id") != verified_proc.boot_id.value
        or type(proc.get("pid")) is not int
        or proc.get("pid") != verified_proc.pid
        or type(proc.get("start_ticks")) is not int
        or proc.get("start_ticks") != verified_proc.start_ticks
    ):
        return False
    reactor = health.get("reactor")
    last_mono = reactor.get("last_completed_mono") if isinstance(reactor, Mapping) else None
    if type(last_mono) not in (int, float) or not math.isfinite(float(last_mono)):
        return False
    return _finite_pos(health.get("effective_stale_after_seconds")) or _finite_pos(health.get("interval_seconds"))


def _verify_live_owner(
    ident: Any,
    lifecycle: Any,
    warnings: list[str],
) -> tuple[Any, bool, kernel.InstanceId | None]:
    """Verify ``lifecycle.owner`` liveness via ``storage.observe_exact_process``."""
    from ...agent.telemetry import VerifiedProcessIdentity

    owner = getattr(lifecycle, "owner", None) if lifecycle is not None else None
    if owner is None:
        return None, False, None
    expected_host = None if ident is None else ident.host_id.value
    status = _safe_local(
        lambda: storage.observe_exact_process(
            owner.pid, owner.start_ticks, expected_boot_id=owner.boot_id.value, expected_host_id=expected_host
        ),
        warnings,
        "process_probe_failed",
        None,
    )
    if status is None or status.state != "alive":
        return None, False, owner.instance_id
    return (
        VerifiedProcessIdentity(
            boot_id=kernel.BootId(owner.boot_id.value), pid=owner.pid, start_ticks=owner.start_ticks
        ),
        True,
        owner.instance_id,
    )


def _read_local_context(
    facade: QueryFacade,
    runtime_root: Path | None,
    *,
    allow_volatile_for_test: bool,
    now_mono: float | None = None,
) -> _LocalQueueContext:
    """Gather read-only local occupancy, lease, idle-job, and ``gpu_probe`` telemetry context."""
    eff_root = runtime_root if runtime_root is not None else facade.runtime_root
    if eff_root is None:
        return _LocalQueueContext()
    warnings: list[str] = []
    try:
        paths = facade.machine_paths(eff_root, allow_volatile_for_test=allow_volatile_for_test)
    except _PASS_ERR:
        raise
    except _LOCAL_ERR as exc:
        ref = getattr(exc, "reason", None) or kernel.ReasonRef(_QUEUE_NS, "runtime_unavailable")
        msg = f"Machine runtime unavailable: {exc}"
        return _LocalQueueContext(
            None,
            None,
            QueueIdleSummary(capability_status="unknown", detail=msg, reason=ref),
            ("runtime_unavailable",),
        )
    ident = _safe_local(MachineIdentity(paths).load_readonly, warnings, "identity_unreadable", None)
    agent_cfg = _safe_local(MachineConfigStore(paths).load_readonly, warnings, "agent_config_unreadable", None)
    # Local capacity belongs strictly to the configured local machine, never a caller filter.
    local_name = None if agent_cfg is None else agent_cfg.machine_name.value
    ledger = CapacityLedger(paths)
    occupancy = _safe_local(ledger.observe_readonly, warnings, "occupancy_unreadable", None)
    bad_lease = PreemptibleLeaseObservation(
        present=True, valid=False, slot=None, reason=kernel.ReasonRef(_IDLE_NS, "preemptible_lease_corrupt")
    )
    lease_obs = _safe_local(
        ledger.observe_preemptible_lease_readonly, warnings, "preemptible_lease_unreadable", bad_lease
    )
    cpu_pol = _safe_local(ledger.load_cpu_lane_policy, warnings, "cpu_policy_unreadable", None)
    gpu_policy = _safe_local(GpuPolicyStore(paths).load_readonly, warnings, "gpu_policy_unreadable", None)
    lifecycle = _safe_local(AgentLifecycleStore(paths).read_lifecycle_readonly, warnings, "lifecycle_unreadable", None)
    verified_proc, agent_live, exp_inst = _verify_live_owner(ident, lifecycle, warnings)
    tel_snap = _safe_local(
        lambda: facade.telemetry_reader(eff_root).read_snapshot(
            verified_process=verified_proc, expected_instance_id=exp_inst, now_mono=now_mono
        ),
        warnings,
        "telemetry_unreadable",
        None,
    )
    gpu_probe: Mapping[str, Any] | None = None
    tel_reasons: tuple[kernel.ReasonRef, ...] = ()
    if tel_snap is not None:
        tel_reasons = tel_snap.reasons
        if tel_snap.telemetry_coverage in ("partial", "unavailable"):
            warnings.append(f"telemetry_{tel_snap.telemetry_coverage}")
        if verified_proc is None:
            warnings.append("telemetry_process_unverified")
        if tel_snap.progress_evidence_stale:
            warnings.append("telemetry_progress_stale")
        if (
            verified_proc is not None
            and tel_snap.telemetry_coverage == "complete"
            and not tel_snap.progress_evidence_stale
        ):
            if _is_telemetry_fresh_for_owner(tel_snap.health, verified_proc, exp_inst):
                raw_probe = tel_snap.health.get("gpu_probe") if isinstance(tel_snap.health, Mapping) else None
                gpu_probe = raw_probe if isinstance(raw_probe, Mapping) else None
            else:
                warnings.append("telemetry_freshness_unverified")
    idle_config: IdleJobConfig | None = None
    config_error: str | None = None
    try:
        idle_config = load_idle_job_config_readonly(paths)
    except _PASS_ERR:
        raise
    except MachineConfigError as exc:
        config_error = exc.code
        warnings.append("idle_job_config_unreadable")
    status_obs = _safe_local(
        lambda: read_idle_job_status_readonly(paths, agent_instance_id=exp_inst),
        warnings,
        "idle_job_status_unreadable",
        IdleJobStatusObservation(present=True, valid=False, error_code="status_unreadable"),
    )
    legacy = _safe_local(lambda: detect_legacy_idle_markers(paths), warnings, "legacy_markers_unreadable", ())
    idle_summary = _build_idle_summary(
        idle_config=idle_config,
        lease_obs=lease_obs,
        status_obs=status_obs,
        agent_live=agent_live,
        config_error=config_error,
        legacy_markers=legacy,
        agent_mode=None if agent_cfg is None else agent_cfg.agent_mode,
        runtime_id=None if lifecycle is None else lifecycle.runtime_id,
        telemetry_reasons=tel_reasons,
    )
    mv = (
        _build_local_machine_view(
            local_name,
            occupancy=occupancy,
            cpu_capacity=None if cpu_pol is None else cpu_pol.capacity,
            gpu_policy=gpu_policy,
            gpu_probe=gpu_probe,
            warnings=warnings,
        )
        if local_name is not None
        else None
    )
    return _LocalQueueContext(local_name, mv, idle_summary, tuple(warnings))


def _enrich_local_gather(
    reader: ProjectTruthReader, local_ctx: _LocalQueueContext, gathers: list[dict[str, Any]], warnings: list[str]
) -> None:
    """Evaluate local Gather slot policy via ``kernel.evaluate_gather_policy`` when missing policy state."""
    if local_ctx.machine_name is None or local_ctx.machine_view is None:
        return
    name = local_ctx.machine_name
    if any(g["machine_name"] == name and (g["phase"] == "IDLE" or g["policy_state"] is not None) for g in gathers):
        return
    slot = _safe_local(
        lambda: reader.read_gather_slot(kernel.MachineName(name), ensure_durable=False),
        warnings,
        "local_gather_unreadable",
        None,
    )
    ref = (
        None
        if slot is None or slot.phase == "IDLE"
        else (slot.arming_new_target if slot.phase == "ARMING" else slot.active_target)
    )
    if slot is None or ref is None:
        return
    dec = kernel.evaluate_gather_policy(
        local_ctx.machine_view,
        requested_gpus=slot.requested_gpus or 1,
        group_gpu_usage=local_ctx.machine_view.group_gpu_usage.get(ref.group_name, 0) if ref.group_name else 0,
        group_gpu_limit=None,
        target_task_id=ref.task_id,
        target_group_name=ref.group_name,
        target_structurally_infeasible=False,
        authority_known=slot.phase == "ACTIVE",
    )
    entry: dict[str, Any] = {
        "machine_name": name,
        "phase": slot.phase,
        "target_task_id": ref.task_id.value,
        "target_group_name": None if ref.group_name is None else ref.group_name.value,
        "requested_gpus": slot.requested_gpus or 1,
        "policy_state": dec.state.value,
        "reason": None if dec.reason is None else dec.reason.qualified,
        "recommendation": None,
    }
    for idx, existing in enumerate(gathers):
        if existing["machine_name"] == name:
            gathers[idx] = entry
            return
    gathers.append(entry)


def _build_hints(
    coverage: CoverageEnvelope, idle: QueueIdleSummary | None, gather_recs: Sequence[str]
) -> tuple[HintAction, ...]:
    hints: list[HintAction] = []
    if coverage.state is not CoverageState.VERIFIED:
        hints.append(
            HintAction(
                "Queue coverage is not fully verified; inspect project status.", "qexp project status", coverage.reason
            )
        )
    if idle is not None and (idle.capability_status == "blocked" or idle.training_admission_impact == "may_block"):
        hints.append(
            HintAction("Idle job state may affect scheduling; inspect agent status.", "qexp agent status", idle.reason)
        )
    hints.extend(HintAction(rec) for rec in gather_recs[:3])
    return tuple(hints)


def _assemble_queue_view(
    snap: QueueSnapshot,
    *,
    paused_ids: tuple[str, ...],
    cov: CoverageEnvelope,
    local_ctx: _LocalQueueContext,
    reader: ProjectTruthReader,
    shared_root: Path,
    runtime_root: Path | None,
    lane: str | None,
) -> QueueView:
    allowed = None if lane is None else {c.task_id for c in snap.lanes.get(lane, ())}
    machines = tuple(
        QueueMachineSummary(
            m.machine_name,
            m.registration_status,
            m.capacity_known,
            m.visible_gpus,
            m.usable_gpus,
            m.free_cpus,
            asdict(m.gather),
            tuple(asdict(c) for c in m.candidates if lane is None or c.lane == lane),
            m.warnings,
        )
        for m in snap.machines
    )
    lanes = {k: tuple(asdict(c) for c in v) for k, v in snap.lanes.items() if lane is None or k == lane}
    owners = {
        k: tuple(asdict(c) for c in v if lane is None or c.lane == lane)
        for k, v in snap.owners.items()
        if lane is None or any(c.lane == lane for c in v)
    }
    pools = tuple(
        QueueSharedPoolSummary(p.scope_key, p.owner_key, p.bucket_name, p.lane, p.width, p.entry_count)
        for p in snap.shared_pools
        if lane is None or p.lane == lane
    )
    waiting = {
        k: tuple(t for t in getattr(snap.waiting_breakdown, k) if allowed is None or t in allowed)
        for k in _WAITING_KEYS
    }
    gathers = [asdict(g) for g in snap.gather_statuses]
    warnings = list(dict.fromkeys((*snap.warnings, *local_ctx.warnings)))
    _enrich_local_gather(reader, local_ctx, gathers, warnings)
    ident = _safe_local(reader.read_project_identity, [], "project_identity_unreadable", None)
    meta = ObservationMeta(
        project_id=None if ident is None else ident.project_id.value,
        shared_root=os.fspath(shared_root),
        runtime_root=None if runtime_root is None else os.fspath(runtime_root),
        machine_name=local_ctx.machine_name,
        coverage=cov,
        warnings=tuple(warnings),
    )
    return QueueView(
        coverage=cov,
        reason=cov.reason,
        warnings=tuple(warnings),
        meta=meta,
        hints=_build_hints(cov, local_ctx.idle_summary, snap.gather_recommendations),
        machines=machines,
        lanes=lanes,
        owners=owners,
        paused_queued_task_ids=paused_ids,
        shared_pools=pools,
        waiting_breakdown=waiting,
        gather_statuses=tuple(gathers),
        gather_recommendations=snap.gather_recommendations,
        idle_summary=local_ctx.idle_summary,
        budget_exhausted=snap.budget_exhausted,
        file_reads=snap.file_reads,
        task_hydrations=snap.task_hydrations,
        bytes_read=snap.bytes_read,
    )


def build_queue_view(
    facade: QueryFacade,
    *,
    shared_root: Path | None = None,
    runtime_root: Path | None = None,
    machine_name: str | None = None,
    group: str | None = None,
    lane: str | None = None,
    limit: int = 64,
    include_gather_hints: bool = True,
    allow_volatile_for_test: bool = False,
    now_mono: float | None = None,
) -> QueueView:
    """Build a strictly read-only ``QueueView`` with honest ``CoverageEnvelope`` propagation."""
    if not isinstance(facade, QueryFacade):
        raise kernel.ValidationError("invalid_facade", "facade must be a QueryFacade.")
    if machine_name is not None:
        kernel.MachineName(machine_name)
    if group is not None:
        kernel.GroupName(group)
    if lane is not None and (type(lane) is not str or lane not in _VALID_LANES):
        raise kernel.ValidationError("invalid_lane", f"lane must be 'gpu' or 'cpu', got {lane!r}.")
    kernel.require_strict_int(limit, "limit", min_value=1)
    kernel.require_strict_bool(include_gather_hints, "include_gather_hints")
    kernel.require_strict_bool(allow_volatile_for_test, "allow_volatile_for_test")

    def _run() -> QueueView:
        eff_shared = shared_root if shared_root is not None else facade.shared_root
        eff_runtime = runtime_root if runtime_root is not None else facade.runtime_root
        if eff_shared is None:
            raise kernel.ValidationError("missing_shared_root", "shared_root is required for queue queries.")
        local_ctx = _read_local_context(
            facade, eff_runtime, allow_volatile_for_test=allow_volatile_for_test, now_mono=now_mono
        )
        mviews = (
            {local_ctx.machine_name: local_ctx.machine_view}
            if local_ctx.machine_name is not None and local_ctx.machine_view is not None
            else {}
        )
        query = QueueInspectQuery(
            worker=machine_name,
            group=group,
            local_machine_name=local_ctx.machine_name,
            include_gather_hints=include_gather_hints,
        )
        snap = facade.queue_engine(eff_shared).inspect_queue(
            query, machine_views=mviews, budget=QueueInspectBudget(max_candidates_per_route=limit)
        )
        return _assemble_queue_view(
            snap,
            paused_ids=snap.paused_queued_task_ids,
            cov=snap.coverage,
            local_ctx=local_ctx,
            reader=facade.project_reader(eff_shared),
            shared_root=eff_shared,
            runtime_root=eff_runtime,
            lane=lane,
        )

    return facade.run_read_only(_run)


__all__ = ("build_queue_view",)
