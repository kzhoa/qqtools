"""Lock-free advisory Machine GPU resource and reservation-attribution observation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Protocol

from ..config_types import RootConfig
from .gpu_resources import (
    ExternalVramEvidence,
    _nonneg_ints,
    _opt_str,
    agent_policy_contradicts_gpu,
    evaluate_gpu_capacity_known,
    extract_external_vram_mapping,
    summarize_external_vram_evidence,
    validate_machine_reservations_readonly,
)
from .machine_observation import (
    DEFAULT_HEARTBEAT_FUTURE_SKEW_SECONDS,
    DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    MAX_HEARTBEAT_INTERVAL_SECONDS,
    MachineLivenessObservation,
    evaluate_timestamp_freshness,
    observe_machine_liveness,
    parse_gpu_id_list,
    parse_utc_timestamp,
    read_skew_allowance_seconds,
    read_snapshot_section,
)
from .paths import machine_registration_path, shared_paths
from .queue_contracts import MachineView

ResourceAvailabilityState = Literal["known", "capacity_unknown", "resource_unfresh", "agent_unfresh"]

_EMPTY_VRAM = ExternalVramEvidence(None, "unknown", False, None, "observation_missing", (), (), ())
_EMPTY_RES_MAP: Mapping[int, GpuReservationAttribution] = MappingProxyType({})
_EMPTY_GROUP_MAP: Mapping[str, int] = MappingProxyType({})


class SnapshotSectionReader(Protocol):
    """Exact read-only snapshot section loader matching ``read_snapshot_section``."""

    def __call__(
        self, path: Path, key: str, *, max_bytes: int | None = None
    ) -> tuple[Mapping[str, Any] | None, str | None, str | None]: ...


@dataclass(frozen=True, slots=True)
class GpuReservationAttribution:
    """Immutable per-GPU reservation attribution extracted from ``summary.json``."""

    reservation_id: str | None
    task_id: str | None
    group_name: str | None
    attempt_id: str | None
    state: str


@dataclass(frozen=True, slots=True)
class MachineResourceObservation:
    """Deeply immutable advisory Machine GPU capacity and attribution snapshot."""

    machine_name: str
    availability: ResourceAvailabilityState
    agent_state: str
    agent_freshness: str
    resource_freshness: str
    registration_status: str
    registration_generation: str | None = None
    observed_at: str | None = None
    age_seconds: int | None = None
    snapshot_generation: str | None = None
    stale_reason: str | None = None
    visible_gpu_ids: tuple[int, ...] = ()
    reserved_gpu_ids: tuple[int, ...] = ()
    draining_gpu_ids: tuple[int, ...] = ()
    unreserved_gpu_ids: tuple[int, ...] = ()
    usable_unreserved_gpu_ids: tuple[int, ...] = ()
    external_busy_gpu_ids: tuple[int, ...] = ()
    diagnostic_visible_gpu_ids: tuple[int, ...] = ()
    diagnostic_reserved_gpu_ids: tuple[int, ...] = ()
    diagnostic_draining_gpu_ids: tuple[int, ...] = ()
    external_vram: ExternalVramEvidence = _EMPTY_VRAM
    snapshots_consistent: bool = False
    attribution_trustworthy: bool = False
    reservations_by_gpu: Mapping[int, GpuReservationAttribution] = field(default_factory=lambda: _EMPTY_RES_MAP)
    group_gpu_usage: Mapping[str, int] = field(default_factory=lambda: _EMPTY_GROUP_MAP)
    group_gpu_usage_known: bool = False
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.availability != "known" and any(
            (
                self.visible_gpu_ids,
                self.reserved_gpu_ids,
                self.draining_gpu_ids,
                self.unreserved_gpu_ids,
                self.usable_unreserved_gpu_ids,
                self.external_busy_gpu_ids,
            )
        ):
            raise ValueError("Trusted GPU capacity tuples must be empty when availability != 'known'.")
        object.__setattr__(self, "reservations_by_gpu", MappingProxyType(dict(self.reservations_by_gpu)))
        object.__setattr__(self, "group_gpu_usage", MappingProxyType(dict(self.group_gpu_usage)))

    @property
    def capacity_known(self) -> bool:
        return self.availability == "known"

    @property
    def is_stale(self) -> bool:
        return self.availability in {"agent_unfresh", "resource_unfresh"}

    @property
    def unknown_slot_gpu_ids(self) -> tuple[int, ...]:
        return (
            ()
            if self.capacity_known
            else tuple(sorted(set(self.diagnostic_visible_gpu_ids) | set(self.diagnostic_reserved_gpu_ids)))
        )

    @property
    def unknown_gpu_count(self) -> int:
        return len(self.unknown_slot_gpu_ids)

    @property
    def structural_gpu_capacity(self) -> int | None:
        return len(set(self.visible_gpu_ids) - set(self.draining_gpu_ids)) if self.capacity_known else None

    @property
    def effective_gpu_capacity(self) -> int | None:
        if not self.capacity_known:
            return None
        return len(set(self.visible_gpu_ids) - set(self.draining_gpu_ids) - set(self.external_busy_gpu_ids))

    @property
    def external_vram_blocking_authority(self) -> bool:
        return self.external_vram.policy == "skip-busy" and not self.external_vram.telemetry_available

    def to_machine_view(self) -> MachineView:
        """Project trusted capacity and attribution into a scheduler-facing ``MachineView``."""
        return MachineView(
            machine_name=self.machine_name,
            visible_gpus=self.visible_gpu_ids,
            draining_gpus=self.draining_gpu_ids,
            external_busy_gpus=self.external_busy_gpu_ids,
            unreserved_gpu_capacity=len(self.unreserved_gpu_ids),
            provisional_offer_deducted=False,
            group_gpu_usage=dict(self.group_gpu_usage),
            snapshot_generation=self.snapshot_generation,
            is_stale=self.is_stale,
            external_vram_policy=self.external_vram.policy,
            capacity_known=self.capacity_known,
            group_usage_known=self.group_gpu_usage_known,
            reserved_gpus=self.reserved_gpu_ids,
        )


def _derive_stale_reason(liveness: MachineLivenessObservation, agent: Mapping[str, Any] | None) -> str | None:
    if liveness.fresh:
        return None
    if liveness.registration_status not in {"eligible", "missing"}:
        return liveness.reason
    if agent is None:
        return "agent_unavailable"
    if liveness.reason == "agent_not_active":
        return f"agent_{agent.get('observed_state') or 'inactive'}"
    if liveness.reason in {"invalid_heartbeat_interval", "missing_heartbeat", "invalid_heartbeat"}:
        return "invalid_heartbeat"
    return liveness.reason


def evaluate_advisory_machine_resources(
    machine_name: str,
    liveness: MachineLivenessObservation,
    gpu: Mapping[str, Any] | None,
    gpu_err: str | None,
    summary: Mapping[str, Any] | None,
    *,
    now_dt: datetime,
    skew_allowance: float = DEFAULT_HEARTBEAT_FUTURE_SKEW_SECONDS,
    check_machine_name: bool = False,
) -> MachineResourceObservation:
    """Derive a frozen ``MachineResourceObservation`` from pre-read snapshot sections."""
    agent_m: Mapping[str, Any] = liveness.agent or {}
    gpu_m: Mapping[str, Any] = gpu or {}
    sum_m: Mapping[str, Any] = summary or {}
    agent_state = _opt_str(agent_m, "observed_state") or "unknown"
    freshness = liveness.freshness_status
    age_seconds = liveness.agent_liveness.age_seconds
    interval = liveness.agent_liveness.heartbeat_interval_seconds or DEFAULT_HEARTBEAT_INTERVAL_SECONDS
    stale_reason = _derive_stale_reason(liveness, liveness.agent)

    gpu_obs_str = _opt_str(gpu_m, "observed_at")
    observed_at = _opt_str(agent_m, "heartbeat_at") or gpu_obs_str
    gpu_obs_dt = parse_utc_timestamp(gpu_obs_str, allow_naive=True)
    agent_gen, gpu_gen, reg_gen = (
        agent_m.get("registration_generation"),
        gpu_m.get("registration_generation"),
        liveness.registration_generation,
    )

    if gpu_err in {"unreadable", "malformed"} or (gpu_err != "missing" and gpu is None):
        res_fresh = "unavailable"
    elif gpu_err == "missing":
        res_fresh = "missing"
    elif agent_state == "stopped":
        res_fresh = "stopped"
    elif gpu_obs_dt is None or (check_machine_name and gpu_m.get("machine_name") not in (None, machine_name)):
        res_fresh = "unavailable"
    elif freshness == "fresh":
        if (now_dt - gpu_obs_dt).total_seconds() < -skew_allowance:
            res_fresh, stale_reason = "unavailable", "gpu_snapshot_future_skew"
        elif agent_gen != gpu_gen or len({g for g in (agent_gen, gpu_gen, reg_gen) if isinstance(g, str)}) > 1:
            res_fresh, stale_reason = "stale", "registration_generation_mismatch"
        elif agent_policy_contradicts_gpu(agent_m, gpu_m):
            res_fresh, stale_reason = "stale", "gpu_snapshot_policy_mismatch"
        else:
            res_fresh = "fresh"
    else:
        st, gpu_age, _ = evaluate_timestamp_freshness(gpu_obs_str, interval, now_dt, skew_allowance=skew_allowance)
        res_fresh = "stale" if freshness == "stale" else ("unavailable" if st in {"invalid", "future_skew"} else st)
        if age_seconds is None:
            age_seconds = gpu_age

    diag_v = diag_r = diag_d = ()
    parsed_ok = False
    ext_raw = extract_external_vram_mapping(gpu)
    if gpu is not None:
        pv = parse_gpu_id_list(gpu.get("visible_gpu_ids"))
        pr = parse_gpu_id_list(gpu.get("reserved_gpu_ids", []))
        pd = parse_gpu_id_list(gpu.get("draining_gpu_ids", []))
        diag_v, diag_r, diag_d = tuple(pv or ()), tuple(pr or ()), tuple(pd or ())
        parsed_ok = evaluate_gpu_capacity_known(gpu)[0] and None not in (pv, pr, pd)

    if freshness != "fresh":
        availability: ResourceAvailabilityState = "agent_unfresh"
    elif res_fresh != "fresh" or gpu is None:
        availability = "resource_unfresh"
    else:
        availability = "known" if parsed_ok else "capacity_unknown"

    base_meta = dict(
        machine_name=machine_name,
        availability=availability,
        agent_state=agent_state,
        agent_freshness=freshness,
        resource_freshness=res_fresh,
        registration_status=liveness.registration_status,
        registration_generation=reg_gen,
        observed_at=observed_at,
        age_seconds=age_seconds,
        diagnostic_visible_gpu_ids=diag_v,
        diagnostic_reserved_gpu_ids=diag_r,
        diagnostic_draining_gpu_ids=diag_d,
    )
    warnings: list[str] = []
    if availability != "known":
        if freshness != "fresh":
            warnings.append(f"agent_{freshness}")
        if res_fresh != "fresh":
            warnings.append(f"resource_{res_fresh}")
        if availability == "capacity_unknown":
            warnings.append("gpu_capacity_unknown")
        return MachineResourceObservation(
            **base_meta,
            stale_reason=stale_reason,
            external_vram=summarize_external_vram_evidence(ext_raw),
            warnings=tuple(warnings),
        )

    vis_set, res_set = set(diag_v), set(diag_r)
    draining_t = tuple(sorted(set(diag_d) | (res_set - vis_set)))
    unreserved_t = tuple(gid for gid in diag_v if gid not in res_set)
    ext_ev = summarize_external_vram_evidence(ext_raw, free_gpu_ids=unreserved_t)
    usable_t = ext_ev.preferred_clean_gpu_ids
    busy_set = set(ext_ev.busy_gpu_ids) if ext_ev.disposition == "skip_busy_active" else set()
    ext_busy_t = tuple(sorted(gid for gid in vis_set if gid in busy_set))
    if ext_ev.policy == "skip-busy" and not ext_ev.telemetry_available:
        warnings.append("external_vram_unavailable")

    sum_res = parse_gpu_id_list(sum_m["reserved_gpu_ids"]) if "reserved_gpu_ids" in sum_m else None
    gpu_sig, sum_sig = _opt_str(gpu_m, "occupancy_signature"), _opt_str(sum_m, "occupancy_signature")
    use_sig = gpu_sig is not None and sum_sig is not None
    sum_ts = parse_utc_timestamp(sum_m.get("observed_at"), allow_naive=True)
    ts_close = (
        gpu_obs_dt is not None and sum_ts is not None and abs((sum_ts - gpu_obs_dt).total_seconds()) <= skew_allowance
    )
    consistent = (
        summary is not None
        and sum_res == list(diag_r)
        and ((ts_close and gpu_sig == sum_sig) if use_sig else sum_m.get("observed_at") == gpu_m.get("observed_at"))
    )
    res_ok, valid_res = validate_machine_reservations_readonly(sum_m.get("machine_reservations"))
    trustworthy = consistent and res_ok
    if diag_r:
        if not consistent:
            warnings.append("snapshot_occupancy_mismatch" if use_sig and ts_close else "snapshot_timestamp_mismatch")
        elif not res_ok:
            warnings.append("malformed_machine_reservations")

    res_by_gpu: dict[int, GpuReservationAttribution] = {}
    grp_usage: dict[str, int] = {}
    if trustworthy:
        for res in valid_res:
            gids = [gid for gid in res["gpu_ids"] if gid in res_set]
            attr = GpuReservationAttribution(
                _opt_str(res, "reservation_id"),
                _opt_str(res, "task_id"),
                _opt_str(res, "group_name"),
                _opt_str(res, "attempt_id"),
                str(res["state"]),
            )
            for gid in gids:
                res_by_gpu[gid] = attr
            if attr.group_name:
                grp_usage[attr.group_name] = grp_usage.get(attr.group_name, 0) + len(gids)

    base_meta["diagnostic_draining_gpu_ids"] = draining_t
    snap_gen = _opt_str(gpu_m, "registration_generation") or _opt_str(agent_m, "registration_generation")
    return MachineResourceObservation(
        **base_meta,
        snapshot_generation=snap_gen,
        visible_gpu_ids=diag_v,
        reserved_gpu_ids=diag_r,
        draining_gpu_ids=draining_t,
        unreserved_gpu_ids=unreserved_t,
        usable_unreserved_gpu_ids=usable_t,
        external_busy_gpu_ids=ext_busy_t,
        external_vram=ext_ev,
        snapshots_consistent=consistent,
        attribution_trustworthy=trustworthy,
        reservations_by_gpu=res_by_gpu,
        group_gpu_usage=grp_usage,
        group_gpu_usage_known=(not diag_r) or trustworthy,
        warnings=tuple(warnings),
    )


def observe_machine_resources(
    cfg_or_shared_root: RootConfig | Path,
    machine_name: str,
    *,
    now_utc: datetime | None = None,
    skew_allowance: float | None = None,
    max_bytes: int | None = None,
    default_interval: float | None = DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    max_interval_seconds: float | None = MAX_HEARTBEAT_INTERVAL_SECONDS,
    check_machine_name: bool = False,
    require_active_state: bool = False,
    include_summary: bool = True,
    reader: SnapshotSectionReader | None = None,
) -> MachineResourceObservation:
    """Read registration, agent, gpu, and optional summary snapshots into one observation."""
    root = (
        cfg_or_shared_root.shared_root if isinstance(cfg_or_shared_root, RootConfig) else cfg_or_shared_root
    ).resolve()
    now_dt = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
    skew = (
        float(skew_allowance) if skew_allowance is not None else read_skew_allowance_seconds(root, max_bytes=max_bytes)
    )
    sec_reader: SnapshotSectionReader = read_snapshot_section if reader is None else reader
    state_dir = shared_paths(root)["machines"] / machine_name / "state"

    reg_ov = sec_reader(machine_registration_path(root, machine_name), "registration", max_bytes=max_bytes)
    agent_ov = sec_reader(state_dir / "agent.json", "agent", max_bytes=max_bytes)
    gpu, gpu_err, _ = sec_reader(state_dir / "gpu.json", "gpu", max_bytes=max_bytes)
    summary = sec_reader(state_dir / "summary.json", "summary", max_bytes=max_bytes)[0] if include_summary else None
    liveness = observe_machine_liveness(
        cfg_or_shared_root,
        machine_name,
        now_utc=now_dt,
        skew_allowance=skew,
        max_bytes=max_bytes,
        default_interval=default_interval,
        max_interval_seconds=max_interval_seconds,
        check_machine_name=check_machine_name,
        require_active_state=require_active_state,
        require_agent_generation=False,
        allow_missing_registration=True,
        reg_override=reg_ov,
        agent_override=agent_ov,
    )
    return evaluate_advisory_machine_resources(
        machine_name,
        liveness,
        gpu,
        gpu_err,
        summary,
        now_dt=now_dt,
        skew_allowance=skew,
        check_machine_name=check_machine_name,
    )


def build_local_gpu_policy_machine_view(
    machine_name: str,
    gpu_policy: Mapping[str, Any],
    *,
    group_gpu_usage: Mapping[str, int],
    group_usage_known: bool,
) -> tuple[MachineView, ExternalVramEvidence]:
    """Construct a local-authority ``MachineView`` and ``ExternalVramEvidence`` from a local policy dict."""
    vis_list = parse_gpu_id_list(gpu_policy.get("visible_gpu_ids"))
    capacity_known = vis_list is not None and evaluate_gpu_capacity_known(gpu_policy)[0]
    visible = tuple(vis_list or ())
    draining = tuple(sorted(set(_nonneg_ints(gpu_policy.get("draining_gpu_ids")))))
    reserved = tuple(sorted(set(_nonneg_ints(gpu_policy.get("reserved_gpu_ids")))))
    unres = _nonneg_ints(gpu_policy.get("unreserved_gpu_ids"))
    ext = extract_external_vram_mapping(gpu_policy)
    ext_ev = summarize_external_vram_evidence(
        {**ext, "status": "available"} if ext is not None and ext.get("status") is None else ext
    )
    ext_valid = ext_ev.disposition == "skip_busy_active"
    return (
        MachineView(
            machine_name=machine_name,
            visible_gpus=visible,
            draining_gpus=draining,
            reserved_gpus=reserved,
            external_busy_gpus=ext_ev.excluded_busy_gpu_ids,
            unreserved_gpu_capacity=len(unres) if unres else len(set(visible) - set(draining) - set(reserved)),
            group_gpu_usage=dict(group_gpu_usage),
            is_stale=False,
            external_vram_policy=ext_ev.policy if ext_valid else None,
            capacity_known=capacity_known,
            group_usage_known=group_usage_known,
        ),
        ext_ev,
    )
