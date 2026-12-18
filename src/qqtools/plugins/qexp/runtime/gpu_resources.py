"""Pure GPU capacity, external VRAM evidence, and snapshot reservation validators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType
from typing import Any, Literal

from .machine_observation import evaluate_agent_snapshot, parse_gpu_id_list, parse_utc_timestamp
from .records import validate_identifier

DEFAULT_EXTERNAL_VRAM_POLICY = "prefer-clean"
EXTERNAL_VRAM_POLICIES = frozenset({"prefer-clean", "skip-busy", "ignore"})
VALID_GPU_VISIBLE_STATUSES = frozenset({"available", "empty"})
INVALID_GPU_DISCOVERY_STATUSES = frozenset({"invalid", "unavailable"})
_DEFAULT_ACCEPTED_VRAM_STATUSES = frozenset({"available"})
GATHER_ARMING_ACCEPTED_VRAM_STATUSES = frozenset({"available", "fresh"})
_EMPTY_MIB_MAP: Mapping[int, int | None] = MappingProxyType({})
_VRAM_DISPOSITION = Literal[
    "skip_busy_active", "ignore", "prefer_clean", "telemetry_unavailable", "observation_missing"
]


@dataclass(frozen=True, slots=True)
class ExternalVramEvidence:
    """Deeply immutable external VRAM availability and busy-GPU evidence."""

    policy: str | None
    status: str
    telemetry_available: bool
    reason: str | None
    disposition: _VRAM_DISPOSITION
    busy_gpu_ids: tuple[int, ...]
    excluded_busy_gpu_ids: tuple[int, ...]
    preferred_clean_gpu_ids: tuple[int, ...] = ()
    threshold_mib: int | None = None
    gpu_vram_mib: Mapping[int, int | None] = field(default_factory=lambda: _EMPTY_MIB_MAP)

    def __post_init__(self) -> None:
        sanitized = {k: (v if type(v) is int and v >= 0 else None) for k, v in self.gpu_vram_mib.items()}
        object.__setattr__(self, "gpu_vram_mib", MappingProxyType(sanitized))

    def to_summary_dict(self, *, include_gpus: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "policy": self.policy,
            "status": self.status,
            "telemetry_available": self.telemetry_available,
            "disposition": self.disposition,
            "threshold_mib": self.threshold_mib,
            "busy_gpu_ids": list(self.busy_gpu_ids),
            "blocked_gpu_ids": list(self.excluded_busy_gpu_ids),
        }
        if include_gpus:
            out["gpus"] = {str(g): {"external_vram_mib": mib} for g, mib in self.gpu_vram_mib.items()}
        return out


@dataclass(frozen=True, slots=True)
class StrictReservationRecord:
    """Deeply immutable reservation entry validated from shared ``summary.json``."""

    reservation_id: str | None
    project_id: str | None
    group_name: str | None
    state: str
    gpu_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class StrictGpuSummarySnapshot:
    """Validated strict-window ``gpu.json`` + ``summary.json`` facts for claim barriers."""

    visible_gpus: tuple[int, ...]
    draining_gpus: tuple[int, ...]
    reserved_gpus: tuple[int, ...]
    external_busy_gpus: tuple[int, ...]
    external_vram_policy: str | None
    reservations: tuple[StrictReservationRecord, ...]


def _opt_str(mapping: Mapping[str, Any], key: str) -> str | None:
    val = mapping.get(key)
    return val if isinstance(val, str) and val.strip() else None


def _nonneg_ints(values: object) -> list[int]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        return []
    return [g for g in values if type(g) is int and g >= 0]


def snapshot_external_vram_summary(observation: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return a deterministic subset of an external VRAM observation for shared snapshots."""
    if not isinstance(observation, Mapping):
        return None
    raw_gpus = observation.get("gpus")
    gpus: dict[str, dict[str, Any]] = {}
    if isinstance(raw_gpus, Mapping):
        for k, e in sorted(raw_gpus.items()):
            if isinstance(e, Mapping):
                gpus[str(k)] = {
                    "gpu_id": e.get("gpu_id"),
                    "external_vram_mib": e.get("external_vram_mib"),
                    "busy": bool(e.get("busy")),
                    "excluded_reason": e.get("excluded_reason"),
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


def select_gpu_policy_sources(*roots: Mapping[str, Any] | None) -> tuple[Mapping[str, Any], ...]:
    """Return ordered GPU policy sources, placing each root's nested ``gpu_policy`` ahead of the root."""
    sources: list[Mapping[str, Any]] = []
    for root in roots:
        if isinstance(root, Mapping) and root:
            nested = root.get("gpu_policy")
            if isinstance(nested, Mapping) and nested:
                sources.append(nested)
            sources.append(root)
    return tuple(sources)


def extract_external_vram_mapping(
    section: Mapping[str, Any] | None, fallback_policy: Mapping[str, Any] | None = None
) -> Mapping[str, Any] | None:
    """Extract the external VRAM evidence mapping from a GPU snapshot or policy block."""
    nested = (
        fallback_policy
        if isinstance(fallback_policy, Mapping)
        else (section.get("gpu_policy") if isinstance(section, Mapping) else None)
    )
    return next(
        (
            src["external_vram"]
            for src in (section, nested)
            if isinstance(src, Mapping) and isinstance(src.get("external_vram"), Mapping)
        ),
        None,
    )


def _extract_busy_and_vram(observation: Mapping[str, Any]) -> tuple[set[int], dict[int, int | None]]:
    busy_set: set[int] = set()
    vram_mib: dict[int, int | None] = {}
    gpus_map = observation.get("gpus")
    saw_explicit_busy = False
    if isinstance(gpus_map, Mapping):
        for key, entry in gpus_map.items():
            if not isinstance(entry, Mapping):
                continue
            gid = entry.get("gpu_id")
            if type(gid) is not int or gid < 0:
                gid = int(key) if isinstance(key, str) and len(key) <= 9 and key.isascii() and key.isdigit() else None
            if gid is None:
                continue
            if "external_vram_mib" in entry:
                vram_mib[gid] = entry.get("external_vram_mib")
            if "busy" in entry:
                saw_explicit_busy = True
                if bool(entry.get("busy")):
                    busy_set.add(gid)
    if not saw_explicit_busy:
        raw = next(
            (observation[k] for k in ("blocked_gpu_ids", "busy_gpu_ids") if isinstance(observation.get(k), list)), ()
        )
        busy_set = set(_nonneg_ints(raw))
    return busy_set, vram_mib


def summarize_external_vram_evidence(
    observation: Mapping[str, Any] | None,
    *,
    free_gpu_ids: Sequence[int] | None = None,
    default_policy: str | None = None,
    accepted_statuses: frozenset[str] = _DEFAULT_ACCEPTED_VRAM_STATUSES,
) -> ExternalVramEvidence:
    """Summarize external VRAM evidence, preserving candidate input order."""
    cands = _nonneg_ints(free_gpu_ids) if free_gpu_ids is not None else None
    clean_fallback = tuple(cands) if cands is not None else ()
    if not isinstance(observation, Mapping):
        return ExternalVramEvidence(None, "unknown", False, None, "observation_missing", (), (), clean_fallback)

    cand_pol = default_policy if observation.get("policy") is None else observation.get("policy")
    policy = cand_pol if isinstance(cand_pol, str) and cand_pol in EXTERNAL_VRAM_POLICIES else None
    status = _opt_str(observation, "status") or "unknown"
    reason = _opt_str(observation, "reason")
    thr = observation.get("threshold_mib") if type(observation.get("threshold_mib")) is int else None
    has_struct = any(
        isinstance(observation.get(k), t)
        for k, t in (("gpus", Mapping), ("blocked_gpu_ids", list), ("busy_gpu_ids", list))
    )
    telemetry_ok = status in accepted_statuses and has_struct

    busy_t: tuple[int, ...] = ()
    excl_t: tuple[int, ...] = ()
    pref_t = clean_fallback
    vram_mib: Mapping[int, int | None] = _EMPTY_MIB_MAP
    disp: _VRAM_DISPOSITION
    if policy is None:
        disp = "observation_missing"
    elif policy == "ignore":
        disp = "ignore"
    elif not telemetry_ok:
        disp = "telemetry_unavailable"
    else:
        busy_set, vram_mib = _extract_busy_and_vram(observation)
        busy_t = tuple(sorted(busy_set))
        disp = "skip_busy_active" if policy == "skip-busy" else "prefer_clean"
        if cands is not None:
            clean = [g for g in cands if g not in busy_set]
            busy_in_order = [g for g in cands if g in busy_set]
            if policy == "skip-busy":
                excl_t, pref_t = tuple(busy_in_order), tuple(clean)
            else:
                pref_t = tuple(clean + busy_in_order)
        else:
            excl_t = busy_t if policy == "skip-busy" else ()
            pref_t = ()
    return ExternalVramEvidence(policy, status, telemetry_ok, reason, disp, busy_t, excl_t, pref_t, thr, vram_mib)


def order_free_gpus_by_external_vram(
    free_gpu_ids: Sequence[int], observation: Mapping[str, Any] | None
) -> tuple[list[int], list[int]]:
    """Order or filter unreserved GPUs strictly from cached external VRAM evidence."""
    cands = _nonneg_ints(free_gpu_ids)
    if not cands or not isinstance(observation, Mapping):
        return cands, []
    ev = summarize_external_vram_evidence(observation, free_gpu_ids=cands, default_policy=DEFAULT_EXTERNAL_VRAM_POLICY)
    return list(ev.preferred_clean_gpu_ids), list(ev.excluded_busy_gpu_ids)


def evaluate_gpu_capacity_known(
    section: Mapping[str, Any] | None,
    *,
    fallback_policy: Mapping[str, Any] | None = None,
    extra_sources: Sequence[Mapping[str, Any] | None] = (),
    require_visible_status: bool = False,
) -> tuple[bool, str | None]:
    """Return ``(capacity_known, reason)`` validating all provided sources without crashing on malformed JSON."""
    if not isinstance(section, Mapping):
        return False, "gpu_section_missing"
    nested = fallback_policy if isinstance(fallback_policy, Mapping) else section.get("gpu_policy")
    saw_vis = False
    for m in (section, nested, *extra_sources):
        if not isinstance(m, Mapping):
            continue
        if "capacity_known" in m and m.get("capacity_known") is not True:
            return False, "capacity_known_false"
        vs = m.get("visible_status")
        if vs is not None:
            saw_vis = True
            if not isinstance(vs, str) or vs not in VALID_GPU_VISIBLE_STATUSES:
                return False, f"invalid_visible_status={vs!r}"
        ds = m.get("discovery_status")
        if ds is not None and (not isinstance(ds, str) or ds in INVALID_GPU_DISCOVERY_STATUSES):
            return False, f"invalid_discovery_status={ds!r}"
    if require_visible_status and not saw_vis:
        return False, "missing_visible_status"
    return True, None


def _pick_first_key(sources: Sequence[Mapping[str, Any]], keys: tuple[str, ...], default: object = None) -> object:
    for m in sources:
        for k in keys:
            if m.get(k) is not None:
                return m[k]
    return default


def _extract_snapshot_gpu_lists(
    sources: Sequence[Mapping[str, Any]], *, default_visible_empty: bool = False
) -> tuple[list[int] | None, list[int] | None]:
    vis = _pick_first_key(sources, ("visible_gpus", "visible_gpu_ids"), [] if default_visible_empty else None)
    drn = _pick_first_key(sources, ("draining_gpus", "draining_gpu_ids"), [])
    return parse_gpu_id_list(vis), parse_gpu_id_list(drn)


def evaluate_policy_gpu_capacity(
    policy: Mapping[str, Any] | None = None,
    *,
    fallback_section: Mapping[str, Any] | None = None,
    agent_section: Mapping[str, Any] | None = None,
    gpu_section: Mapping[str, Any] | None = None,
    accepted_vram_statuses: frozenset[str] = GATHER_ARMING_ACCEPTED_VRAM_STATUSES,
) -> tuple[bool, int | None, int | None, str | None]:
    """Compute ``(ok, c_structural, c_ext, reason)`` across ordered policy/agent/gpu evidence sources."""
    sources = select_gpu_policy_sources(policy, agent_section, gpu_section, fallback_section)
    if not sources:
        return False, None, None, "missing_gpu_policy"
    known, reason = evaluate_gpu_capacity_known(sources[0], extra_sources=sources[1:])
    if not known:
        return False, None, None, reason
    vis, drn = _extract_snapshot_gpu_lists(sources, default_visible_empty=True)
    if None in (vis, drn):
        return False, None, None, "invalid_gpu_ids"
    structural = set(vis) - set(drn)
    ext_map = next((m["external_vram"] for m in sources if isinstance(m.get("external_vram"), Mapping)), None)
    ev = summarize_external_vram_evidence(ext_map, accepted_statuses=accepted_vram_statuses)
    return True, len(structural), len(structural - set(ev.excluded_busy_gpu_ids)), None


def validate_machine_reservations_readonly(
    raw_reservations: object, *, require_valid_state: bool = True
) -> tuple[bool, tuple[Mapping[str, Any], ...]]:
    """Validate shared ``summary.json`` ``machine_reservations`` without publisher-only fields."""
    if not isinstance(raw_reservations, list):
        return False, ()
    for item in raw_reservations:
        if not isinstance(item, Mapping) or parse_gpu_id_list(item.get("gpu_ids")) is None:
            return False, ()
        state = item.get("state")
        if require_valid_state and (not isinstance(state, str) or state not in {"active", "provisional"}):
            return False, ()
    return True, tuple(raw_reservations)


def _extract_structural_snapshot_gpu_lists(gpu_section: Mapping[str, Any]) -> tuple[list[int] | None, list[int] | None]:
    """Extract authoritative GPU lists across structural, raw, and nested fields; reject any contradiction."""
    nested = gpu_section.get("gpu_policy") if isinstance(gpu_section.get("gpu_policy"), Mapping) else {}
    out: list[list[int] | None] = []
    for candidates, default in (
        ((gpu_section.get("visible_gpus"), gpu_section.get("visible_gpu_ids"), nested.get("visible_gpu_ids")), None),
        ((gpu_section.get("draining_gpus"), gpu_section.get("draining_gpu_ids"), nested.get("draining_gpu_ids")), []),
    ):
        present = [raw for raw in candidates if raw is not None]
        if not present:
            out.append(default)
            continue
        parsed = [parse_gpu_id_list(raw) for raw in present]
        if None in parsed or len({frozenset(p) for p in parsed if p is not None}) > 1:
            return None, None
        out.append(parsed[0])
    return out[0], out[1]


def agent_policy_contradicts_gpu(agent: Mapping[str, Any] | None, gpu: Mapping[str, Any] | None) -> bool:
    """Return True when ``agent.gpu_policy`` explicitly disagrees with ``gpu.json`` (interrupted publication)."""
    policy = agent.get("gpu_policy") if isinstance(agent, Mapping) else None
    if not isinstance(policy, Mapping) or not policy or not isinstance(gpu, Mapping):
        return False
    if evaluate_gpu_capacity_known(policy)[0] != evaluate_gpu_capacity_known(gpu)[0]:
        return True
    for key in ("visible_gpu_ids", "draining_gpu_ids", "reserved_gpu_ids", "free_gpu_ids"):
        if key in policy and key in gpu:
            ap_ids, g_ids = parse_gpu_id_list(policy[key]), parse_gpu_id_list(gpu[key])
            if ap_ids is not None and g_ids is not None and set(ap_ids) != set(g_ids):
                return True
    if any(key in policy and key in gpu and policy[key] != gpu[key] for key in ("visible_status", "discovery_status")):
        return True
    ap_ext, g_ext = extract_external_vram_mapping(policy), extract_external_vram_mapping(gpu)
    if ap_ext is not None:
        a_ev = summarize_external_vram_evidence(ap_ext)
        if g_ext is None:
            return a_ev.policy == "skip-busy" and (bool(a_ev.excluded_busy_gpu_ids) or not a_ev.telemetry_available)
        g_ev = summarize_external_vram_evidence(g_ext)
        return (a_ev.policy, a_ev.disposition, a_ev.excluded_busy_gpu_ids) != (
            g_ev.policy,
            g_ev.disposition,
            g_ev.excluded_busy_gpu_ids,
        )
    return False


def _in_window(ts_raw: object, now_dt: datetime, max_age_seconds: float, skew_allowance: float) -> bool:
    parsed = parse_utc_timestamp(ts_raw)
    return parsed is not None and -skew_allowance <= (now_dt - parsed).total_seconds() <= max_age_seconds


def evaluate_structural_gpu_capacity_snapshot(
    gpu_section: Mapping[str, Any] | None,
    *,
    now_dt: datetime,
    max_age_seconds: float,
    skew_allowance: float,
    expected_generation: str | None = None,
) -> int | None:
    """Return ``len(visible - draining)`` iff ``gpu.json`` is valid, fresh, and capacity-known."""
    if (
        not isinstance(gpu_section, Mapping)
        or (expected_generation is not None and gpu_section.get("registration_generation") != expected_generation)
        or not _in_window(gpu_section.get("observed_at"), now_dt, max_age_seconds, skew_allowance)
        or not evaluate_gpu_capacity_known(gpu_section)[0]
    ):
        return None
    vis, drn = _extract_structural_snapshot_gpu_lists(gpu_section)
    return None if vis is None or drn is None else len(set(vis) - set(drn))


def evaluate_strict_gpu_summary_snapshot(
    gpu_sec: Mapping[str, Any] | None,
    summary_sec: Mapping[str, Any] | None,
    *,
    now_dt: datetime,
    max_age_seconds: float,
    skew_allowance: float,
) -> StrictGpuSummarySnapshot | None:
    """Validate fresh, signature-consistent ``gpu.json`` + ``summary.json`` for strict claim barriers."""
    if (
        gpu_sec is None
        or summary_sec is None
        or not _in_window(gpu_sec.get("observed_at"), now_dt, max_age_seconds, skew_allowance)
        or not _in_window(summary_sec.get("observed_at"), now_dt, max_age_seconds, skew_allowance)
    ):
        return None
    gpu_sig, sum_sig = _opt_str(gpu_sec, "occupancy_signature"), _opt_str(summary_sec, "occupancy_signature")
    if gpu_sig is None or gpu_sig != sum_sig or not evaluate_gpu_capacity_known(gpu_sec)[0]:
        return None
    vis, drn = _extract_structural_snapshot_gpu_lists(gpu_sec)
    res = parse_gpu_id_list(gpu_sec.get("reserved_gpu_ids", []))
    if None in (vis, drn, res):
        return None

    if gpu_sec.get("external_busy_gpus") is not None:
        busy_ids = parse_gpu_id_list(gpu_sec.get("external_busy_gpus"))
        if busy_ids is None:
            return None
        ext_policy = _opt_str(gpu_sec, "external_vram_policy")
    else:
        ext_ev = summarize_external_vram_evidence(extract_external_vram_mapping(gpu_sec))
        busy_ids, ext_policy = list(ext_ev.excluded_busy_gpu_ids), ext_ev.policy

    res_ok, raw_res = validate_machine_reservations_readonly(
        summary_sec.get("machine_reservations"), require_valid_state=True
    )
    if not res_ok:
        return None
    try:
        for r in raw_res:
            for k in ("reservation_id", "project_id", "group_name"):
                if r.get(k) is not None:
                    validate_identifier(r[k], k)
    except ValueError:
        return None
    records = tuple(
        StrictReservationRecord(
            _opt_str(r, "reservation_id"),
            r.get("project_id"),
            _opt_str(r, "group_name"),
            str(r["state"]),
            tuple(r["gpu_ids"]),
        )
        for r in raw_res
    )
    return StrictGpuSummarySnapshot(tuple(vis), tuple(drn), tuple(res), tuple(busy_ids), ext_policy, records)


def evaluate_heartbeat_certified_gpu_counts(
    machine_name: str,
    agent: Mapping[str, Any] | None,
    gpu: Mapping[str, Any] | None,
    *,
    generation: str,
    now_dt: datetime,
    skew_allowance: float,
) -> tuple[int, int] | None:
    """Return ``(structural_available, free_available)`` from heartbeat-certified snapshots."""
    if not isinstance(agent, Mapping) or not isinstance(gpu, Mapping):
        return None
    if gpu.get("machine_name") != machine_name or gpu.get("registration_generation") != generation:
        return None
    liveness = evaluate_agent_snapshot(
        agent,
        machine_name,
        now_dt,
        skew_allowance=skew_allowance,
        expected_generation=generation,
        require_agent_generation=True,
        check_machine_name=True,
        require_active_state=True,
    )
    gpu_obs = parse_utc_timestamp(gpu.get("observed_at"))
    if not liveness.fresh or gpu_obs is None or (now_dt - gpu_obs).total_seconds() < -skew_allowance:
        return None
    if agent_policy_contradicts_gpu(agent, gpu) or not evaluate_gpu_capacity_known(gpu, require_visible_status=True)[0]:
        return None
    vis = parse_gpu_id_list(gpu.get("visible_gpu_ids"))
    free = parse_gpu_id_list(gpu.get("free_gpu_ids"))
    drn = parse_gpu_id_list(gpu.get("draining_gpu_ids", []))
    res = parse_gpu_id_list(gpu.get("reserved_gpu_ids", []))
    if None in (vis, free, drn, res):
        return None
    avail = set(vis) - set(drn)
    return len(avail), len((avail - set(res)) & set(free))
