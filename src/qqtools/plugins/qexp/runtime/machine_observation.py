"""Lock-free read-only Machine registration and agent heartbeat liveness observation."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config_types import RootConfig
from ..infrastructure.clock import parse_utc
from .lease import decode_lease_policy
from .paths import machine_registration_path, shared_paths
from .registration_protocol import validate_registration
from .store import read_json, read_json_limited

DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 5.0
MAX_HEARTBEAT_INTERVAL_SECONDS = 300.0
DEFAULT_HEARTBEAT_FUTURE_SKEW_SECONDS = 5.0


@dataclass(frozen=True)
class AgentLivenessResult:
    """Lock-free freshness evaluation for one Machine's ``agent.json``."""

    fresh: bool
    status: str
    reason: str | None = None
    detail: str | None = None
    heartbeat_at: datetime | None = None
    heartbeat_interval_seconds: float | None = None
    age_seconds: int | None = None


@dataclass(frozen=True)
class MachineLivenessObservation:
    """Combined lock-free ``registration.json`` + ``agent.json`` observation."""

    machine_name: str
    registration_status: str
    registration: Mapping[str, Any] | None = None
    registration_generation: str | None = None
    agent: Mapping[str, Any] | None = None
    agent_liveness: AgentLivenessResult = AgentLivenessResult(False, "unavailable")
    skew_allowance_seconds: float = DEFAULT_HEARTBEAT_FUTURE_SKEW_SECONDS
    reason: str | None = None
    detail: str | None = None
    allow_missing_registration: bool = False

    @property
    def fresh(self) -> bool:
        reg_ok = self.registration_status == "eligible" or (
            self.allow_missing_registration and self.registration_status == "missing"
        )
        return reg_ok and self.agent_liveness.fresh

    @property
    def freshness_status(self) -> str:
        """Canonical freshness status unifying registration eligibility and agent heartbeat."""
        if self.agent_liveness.status == "stopped":
            return "stopped"
        if self.fresh:
            return "fresh"
        if self.registration_status in {"expired", "retired", "superseded", "not_eligible"}:
            return "stale"
        if self.registration_status in {"unreadable", "malformed", "invalid", "shared_root_mismatch"}:
            return "unavailable"
        return self.agent_liveness.status


def parse_utc_timestamp(raw: object, *, allow_naive: bool = False) -> datetime | None:
    """Parse an ISO-8601 UTC timestamp, returning ``None`` on missing tz or parse failure."""
    if not isinstance(raw, str) or not raw:
        return None
    try:
        parsed = parse_utc(raw)
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            return parsed.replace(tzinfo=timezone.utc) if allow_naive else None
        return parsed.astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError):
        return None


def read_skew_allowance_seconds(
    shared_root: Path,
    *,
    default: float = DEFAULT_HEARTBEAT_FUTURE_SKEW_SECONDS,
    max_bytes: int | None = None,
    reader: Callable[[Path], Any] | None = None,
) -> float:
    """Read future-clock-skew allowance from ``lease_policy.json`` without holding locks."""
    skew = float(default)
    path = shared_paths(shared_root)["lease_policy"]
    try:
        raw = (
            reader(path)
            if reader is not None
            else (read_json_limited(path, max_bytes=max_bytes) if max_bytes is not None else read_json(path))
        )
        return max(skew, float(decode_lease_policy(raw).max_clock_skew_seconds))
    except (FileNotFoundError, OSError, TypeError, ValueError):
        return skew


def parse_heartbeat_interval(
    raw: object,
    *,
    default: float | None = None,
    max_seconds: float | None = MAX_HEARTBEAT_INTERVAL_SECONDS,
) -> float | None:
    """Validate ``heartbeat_interval_seconds``, falling back to ``default`` when omitted."""
    if raw is None:
        return default
    if type(raw) not in {int, float}:
        return None
    try:
        val = float(raw)
    except OverflowError:
        return None
    return val if math.isfinite(val) and val > 0.0 and (max_seconds is None or val <= max_seconds) else None


def evaluate_timestamp_freshness(
    timestamp_raw: object,
    interval_seconds: float,
    now_dt: datetime,
    *,
    skew_allowance: float = DEFAULT_HEARTBEAT_FUTURE_SKEW_SECONDS,
) -> tuple[str, int | None, datetime | None]:
    """Classify one timestamp against ``-skew_allowance <= elapsed <= 3.0 * interval``."""
    parsed = parse_utc_timestamp(timestamp_raw)
    if parsed is None:
        return "invalid", None, None
    elapsed = (now_dt - parsed).total_seconds()
    if elapsed < -skew_allowance:
        return "future_skew", None, parsed
    return ("stale" if elapsed > 3.0 * interval_seconds else "fresh"), max(0, int(round(elapsed))), parsed


def parse_gpu_id_list(raw: object) -> list[int] | None:
    """Validate and deduplicate a list of non-negative integer GPU IDs."""
    if not isinstance(raw, list) or any(type(item) is not int or item < 0 for item in raw):
        return None
    return sorted(set(raw))


def read_snapshot_section(
    path: Path, key: str, *, max_bytes: int | None = None
) -> tuple[Mapping[str, Any] | None, str | None, str | None]:
    """Read a JSON snapshot file and extract mapping ``doc[key]`` without raising."""
    try:
        doc = read_json_limited(path, max_bytes=max_bytes) if max_bytes is not None else read_json(path)
    except FileNotFoundError:
        return None, "missing", None
    except (OSError, ValueError, TypeError) as exc:
        return None, "unreadable", str(exc)
    section = doc.get(key) if isinstance(doc, Mapping) else None
    return (section, None, None) if isinstance(section, Mapping) else (None, "malformed", None)


def evaluate_agent_snapshot(
    agent: Mapping[str, Any] | None,
    machine_name: str,
    now_dt: datetime,
    *,
    missing: bool = False,
    unreadable: bool = False,
    skew_allowance: float = DEFAULT_HEARTBEAT_FUTURE_SKEW_SECONDS,
    default_interval: float | None = None,
    max_interval_seconds: float | None = MAX_HEARTBEAT_INTERVAL_SECONDS,
    expected_generation: str | None = None,
    require_agent_generation: bool = True,
    check_machine_name: bool = True,
    require_active_state: bool = True,
) -> AgentLivenessResult:
    """Evaluate liveness and freshness for a parsed ``agent.json['agent']`` mapping."""
    if unreadable:
        return AgentLivenessResult(False, "unavailable", "agent_state_unreadable")
    if missing:
        return AgentLivenessResult(False, "missing", "agent_state_missing")
    if not isinstance(agent, Mapping):
        return AgentLivenessResult(False, "unavailable", "agent_state_malformed")
    if check_machine_name and agent.get("machine_name") != machine_name:
        return AgentLivenessResult(False, "unavailable", "agent_machine_mismatch")
    agent_gen = agent.get("registration_generation")
    if (
        expected_generation is not None
        and (require_agent_generation or agent_gen is not None)
        and agent_gen != expected_generation
    ):
        return AgentLivenessResult(False, "stale", "registration_generation_mismatch")

    state = agent.get("observed_state")
    if state is not None and not isinstance(state, str):
        return AgentLivenessResult(False, "unavailable", "agent_not_active", f"observed_state={state!r}")
    if state is None:
        if require_active_state:
            return AgentLivenessResult(False, "unavailable", "agent_not_active", "observed_state=None")
        state = ""
    default_iv = DEFAULT_HEARTBEAT_INTERVAL_SECONDS if state == "stopped" else default_interval
    interval = parse_heartbeat_interval(
        agent.get("heartbeat_interval_seconds"), default=default_iv, max_seconds=max_interval_seconds
    )
    if state == "stopped":
        iv = interval or DEFAULT_HEARTBEAT_INTERVAL_SECONDS
        _, age, hb = evaluate_timestamp_freshness(agent.get("heartbeat_at"), iv, now_dt, skew_allowance=skew_allowance)
        return AgentLivenessResult(False, "stopped", "agent_not_active", "observed_state='stopped'", hb, interval, age)
    if require_active_state and state not in {"active", "idle"}:
        return AgentLivenessResult(False, "unavailable", "agent_not_active", f"observed_state={state!r}")
    if interval is None:
        return AgentLivenessResult(False, "unavailable", "invalid_heartbeat_interval")

    raw_hb = agent.get("heartbeat_at")
    if not isinstance(raw_hb, str) or not raw_hb:
        return AgentLivenessResult(False, "unavailable", "missing_heartbeat", heartbeat_interval_seconds=interval)

    status, age, hb = evaluate_timestamp_freshness(raw_hb, interval, now_dt, skew_allowance=skew_allowance)
    if status == "invalid":
        return AgentLivenessResult(False, "unavailable", "invalid_heartbeat", heartbeat_interval_seconds=interval)
    elapsed = (now_dt - hb).total_seconds() if hb is not None else 0.0
    if status == "future_skew":
        detail = f"elapsed={elapsed:.3f}s, skew_allowance={skew_allowance:.3f}s"
        return AgentLivenessResult(False, "unavailable", "heartbeat_future_skew", detail, hb, interval)
    if status == "stale":
        detail = f"elapsed={elapsed:.3f}s, limit={3.0 * interval:.3f}s"
        return AgentLivenessResult(False, "stale", "heartbeat_stale", detail, hb, interval, age)
    return AgentLivenessResult(True, "fresh", heartbeat_at=hb, heartbeat_interval_seconds=interval, age_seconds=age)


def _validate_reg_section(
    reg: Mapping[str, Any],
    root: Path,
    machine_name: str,
    now: datetime,
    cfg: RootConfig | None,
    project_id: str | None,
) -> tuple[str, str | None, str | None, str | None]:
    """Validate structural/identity/eligibility invariants on a loaded ``registration.json``."""
    raw_gen = reg.get("generation")
    reg_gen = raw_gen if isinstance(raw_gen, str) and raw_gen else None
    raw_root = reg.get("shared_root")
    if not isinstance(raw_root, str) or not raw_root:
        return "shared_root_mismatch", "shared_root_mismatch", None, reg_gen
    try:
        resolved_root = Path(raw_root).resolve()
    except (OSError, ValueError, RuntimeError) as exc:
        return "invalid", "registration_invalid", str(exc), reg_gen
    if resolved_root != root:
        return "shared_root_mismatch", "shared_root_mismatch", None, reg_gen
    reg_machine = reg.get("machine_name")
    if not isinstance(reg_machine, str) or reg_machine != machine_name:
        return "invalid", "registration_invalid", f"machine_name mismatch: {reg_machine!r}", reg_gen
    if project_id is not None and cfg is not None:
        try:
            validate_registration(dict(reg), project_id, replace(cfg, machine_name=machine_name, shared_root=root))
        except Exception as exc:
            return "invalid", "registration_invalid", str(exc), reg_gen
    reg_state = reg.get("state")
    if not isinstance(reg_state, str):
        return "invalid", "registration_invalid", f"invalid state={reg_state!r}", reg_gen
    if reg_state != "eligible":
        st = reg_state if reg_state in {"retired", "superseded"} else "not_eligible"
        reason = "registration_retired" if st == "retired" else "registration_not_eligible"
        return st, reason, None if st == "retired" else f"state={reg_state!r}", reg_gen
    if reg_gen is None:
        return "invalid", "registration_invalid", "missing or invalid generation", None
    expiry = parse_utc_timestamp(reg.get("eligibility_expires_at"))
    if expiry is None:
        return "invalid", "registration_invalid", "invalid eligibility_expires_at", reg_gen
    if expiry <= now:
        return "expired", "registration_lease_expired", None, reg_gen
    return "eligible", None, None, reg_gen


def observe_machine_liveness(
    cfg_or_shared_root: RootConfig | Path,
    machine_name: str,
    *,
    project_id: str | None = None,
    now_utc: datetime | None = None,
    skew_allowance: float | None = None,
    max_bytes: int | None = None,
    default_interval: float | None = None,
    max_interval_seconds: float | None = MAX_HEARTBEAT_INTERVAL_SECONDS,
    check_machine_name: bool = True,
    require_active_state: bool = True,
    require_agent_generation: bool = True,
    allow_missing_registration: bool = False,
    reg_override: tuple[Mapping[str, Any] | None, str | None, str | None] | None = None,
    agent_override: tuple[Mapping[str, Any] | None, str | None, str | None] | None = None,
) -> MachineLivenessObservation:
    """Lock-free ``registration.json`` + ``agent.json`` liveness & clock-skew observer."""
    cfg = cfg_or_shared_root if isinstance(cfg_or_shared_root, RootConfig) else None
    root = (cfg.shared_root if cfg is not None else cfg_or_shared_root).resolve()
    now = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
    skew = (
        float(skew_allowance) if skew_allowance is not None else read_skew_allowance_seconds(root, max_bytes=max_bytes)
    )

    reg, reg_err, reg_detail = (
        reg_override
        if reg_override is not None
        else read_snapshot_section(machine_registration_path(root, machine_name), "registration", max_bytes=max_bytes)
    )
    if reg is None:
        reg_status = reg_err or "malformed"
        reg_reason: str | None = (
            None if (reg_status == "missing" and allow_missing_registration) else f"registration_{reg_status}"
        )
        reg_gen = None
    else:
        reg_status, reg_reason, reg_detail, reg_gen = _validate_reg_section(
            reg, root, machine_name, now, cfg, project_id
        )

    agent_map: Mapping[str, Any] | None = None
    liveness = AgentLivenessResult(False, "unavailable")
    if reg_status == "eligible" or allow_missing_registration:
        agent_path = shared_paths(root)["machines"] / machine_name / "state" / "agent.json"
        agent_map, a_err, a_detail = (
            agent_override
            if agent_override is not None
            else read_snapshot_section(agent_path, "agent", max_bytes=max_bytes)
        )
        liveness = evaluate_agent_snapshot(
            agent_map,
            machine_name,
            now,
            missing=a_err == "missing",
            unreadable=a_err == "unreadable",
            skew_allowance=skew,
            default_interval=default_interval,
            max_interval_seconds=max_interval_seconds,
            expected_generation=reg_gen if reg_status == "eligible" else None,
            require_agent_generation=require_agent_generation,
            check_machine_name=check_machine_name,
            require_active_state=require_active_state,
        )
        if a_err == "unreadable" and a_detail is not None:
            liveness = replace(liveness, detail=a_detail)

    return MachineLivenessObservation(
        machine_name,
        reg_status,
        reg,
        reg_gen,
        agent_map,
        liveness,
        skew,
        reg_reason if reg_reason is not None else liveness.reason,
        reg_detail if reg_reason is not None else liveness.detail,
        allow_missing_registration,
    )
