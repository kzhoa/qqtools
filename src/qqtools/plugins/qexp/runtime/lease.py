"""Clock-capability persistence, timed-offer proofs, and fenced lease policy."""

from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from ..config_types import RootConfig
from ..infrastructure.clock import (
    ClockCapability,
    ClockObservation,
    chrony_health,
    holder_safe_deadline,
    parse_utc,
    reclaim_allowed_at,
)
from ..infrastructure.clock import _boot_id as _infra_boot_id
from ..infrastructure.clock import _provider_observations as _infra_provider_observations
from .locks import exclusive
from .paths import local_paths, shared_paths
from .records import utc_now
from .store import atomic_replace, read_json

AUTHORITY_MODES = ("bounded_lease", "holder_bound")
LEASE_POLICY_LOCK_FILENAME = "lease-policy.lock"


def _boot_id() -> str:
    return _infra_boot_id()


def _provider_observations(policy: LeasePolicy) -> tuple[list[ClockObservation], list[str]]:
    return _infra_provider_observations(policy)


class LeaseRenewalOutcome(str, Enum):
    RENEWED = "renewed"
    NOT_REQUIRED = "not_required"
    RETRYABLE_ERROR = "retryable_error"
    AUTHORITY_CHANGED = "authority_changed"
    ORPHANED_RECOVERY_REQUIRED = "orphaned_recovery_required"
    TERMINATION_REQUESTED = "termination_requested"
    INVALID_PROCESS_EVIDENCE = "invalid_process_evidence"


class AuthorityResolutionOutcome(str, Enum):
    RENEWED = "renewed"
    RECOVERED = "recovered"
    TERMINATION_REQUIRED = "termination_required"
    AUTHORITY_UNAVAILABLE = "authority_unavailable"
    QUARANTINE_REQUIRED = "quarantine_required"


@dataclass(frozen=True, slots=True)
class LeaseFailureDetails:
    error_type: str
    message: str
    errno: int | None = None


@dataclass(frozen=True, slots=True)
class LeaseRenewalResult:
    outcome: LeaseRenewalOutcome
    attempt_id: str
    observed_token: int | None = None
    lease_expires_at: str | None = None
    error: LeaseFailureDetails | None = None


@dataclass(frozen=True, slots=True)
class AuthorityResolution:
    outcome: AuthorityResolutionOutcome
    decision_id: str
    attempt_id: str
    previous_token: int
    effective_token: int | None = None
    lease_expires_at: str | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class LeasePolicy:
    ttl_seconds: int = 120
    renew_interval_seconds: float = 10.0
    retry_initial_seconds: float = 0.25
    retry_max_seconds: float = 5.0
    retry_jitter_ratio: float = 0.20
    max_clock_skew_seconds: float = 1.0
    renewal_commit_margin_seconds: float = 5.0
    clock_observation_max_age_seconds: float = 30.0
    clock_provider_margin_seconds: float = 0.001
    clock_provider_priority: tuple[str, ...] = ("chrony", "linux_adjtimex")
    lease_loss_action: str = "isolate"

    def __post_init__(self) -> None:
        if self.ttl_seconds <= 0 or self.renew_interval_seconds <= 0:
            raise ValueError("lease TTL and renewal interval must be positive.")
        if self.renew_interval_seconds >= self.ttl_seconds:
            raise ValueError("renew interval must be less than the lease TTL.")
        if self.retry_initial_seconds <= 0 or self.retry_max_seconds < self.retry_initial_seconds:
            raise ValueError("lease retry bounds are invalid.")
        if not 0 <= self.retry_jitter_ratio <= 1:
            raise ValueError("retry jitter ratio must be between zero and one.")
        if self.max_clock_skew_seconds <= 0 or self.renewal_commit_margin_seconds <= 0:
            raise ValueError("clock skew and renewal commit margin must be positive.")
        if self.clock_observation_max_age_seconds <= 0 or self.clock_provider_margin_seconds < 0:
            raise ValueError("clock observation age and provider margin are invalid.")
        if not self.clock_provider_priority or len(set(self.clock_provider_priority)) != len(
            self.clock_provider_priority
        ):
            raise ValueError("clock provider priority must contain unique providers.")
        if set(self.clock_provider_priority) - {"chrony", "linux_adjtimex"}:
            raise ValueError("clock provider priority contains an unsupported provider.")
        minimum = 2 * self.max_clock_skew_seconds + self.renewal_commit_margin_seconds + self.retry_max_seconds
        if self.ttl_seconds <= minimum:
            raise ValueError("lease TTL has no safe clock and retry budget.")
        if self.lease_loss_action != "isolate":
            raise ValueError("only lease_loss_action='isolate' is supported.")

    def retry_delay(self, failure_count: int) -> float:
        capped = min(self.retry_max_seconds, self.retry_initial_seconds * 2 ** max(0, failure_count - 1))
        spread = capped * self.retry_jitter_ratio
        return max(0.0, capped + random.uniform(-spread, spread))


def default_lease_policy_document() -> dict[str, Any]:
    return {"lease_policy": asdict(LeasePolicy())}


def lease_policy_path(cfg: RootConfig) -> Path:
    """Return the authoritative project lease-policy path."""
    return shared_paths(cfg.shared_root)["lease_policy"]


def lease_policy_lock_path(cfg: RootConfig) -> Path:
    """Return the lock used only for lease-policy reads and writes."""
    return shared_paths(cfg.shared_root)["locks"] / LEASE_POLICY_LOCK_FILENAME


def _read_lease_policy(cfg: RootConfig) -> LeasePolicy:
    path = lease_policy_path(cfg)
    try:
        document = read_json(path)
    except FileNotFoundError:
        return LeasePolicy()
    return decode_lease_policy(document)


def decode_lease_policy(document: dict[str, Any]) -> LeasePolicy:
    """Decode a policy read through either the authority or bounded observation reader."""
    value = document.get("lease_policy")
    if not isinstance(value, dict):
        raise RuntimeError("qexp lease policy is malformed.")
    value = dict(value)
    if isinstance(value.get("clock_provider_priority"), list):
        value["clock_provider_priority"] = tuple(value["clock_provider_priority"])
    try:
        return LeasePolicy(**value)
    except TypeError as exc:
        raise ValueError(f"Invalid qexp lease policy: {exc}") from exc


def load_lease_policy(cfg: RootConfig) -> LeasePolicy:
    """Load the policy, using the built-in policy only when its file is absent."""
    return _read_lease_policy(cfg)


def save_lease_policy(cfg: RootConfig, policy: LeasePolicy) -> None:
    """Validate the current record and atomically save a lease policy under lock."""
    value = asdict(policy)
    value["clock_provider_priority"] = list(policy.clock_provider_priority)
    path = lease_policy_path(cfg)
    with exclusive(lease_policy_lock_path(cfg)):
        _read_lease_policy(cfg)
        atomic_replace(path, {"lease_policy": value})


def reset_lease_policy(cfg: RootConfig) -> LeasePolicy:
    """Remove the explicit policy after strictly validating any existing record."""
    path = lease_policy_path(cfg)
    with exclusive(lease_policy_lock_path(cfg)):
        _read_lease_policy(cfg)
        path.unlink(missing_ok=True)
    return LeasePolicy()


def lease_expiry(policy: LeasePolicy) -> str:
    return (
        (datetime.now(timezone.utc) + timedelta(seconds=policy.ttl_seconds))
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def new_timed_offer_proof(
    observation: ClockObservation,
    after_seconds: int,
    *,
    wall_now: datetime | None = None,
    monotonic_now: float | None = None,
) -> tuple[str, dict[str, Any]]:
    """Create the immutable creator-side proof for a timed sharing deadline."""
    if not isinstance(after_seconds, int) or after_seconds < 0:
        raise ValueError("timed offer delay must be a non-negative integer.")
    wall_now = wall_now or datetime.now(timezone.utc)
    # Sample monotonic time after wall time.  That can only overstate the observation age
    # associated with the persisted deadline, which is conservative.
    monotonic_now = time.monotonic() if monotonic_now is None else monotonic_now
    if not isinstance(monotonic_now, (int, float)) or not math.isfinite(monotonic_now):
        raise ValueError("timed offer monotonic time is invalid.")
    deadline_monotonic_at = monotonic_now + after_seconds
    deadline = wall_now + timedelta(seconds=after_seconds)
    return (
        deadline.isoformat().replace("+00:00", "Z"),
        {
            "creator_observation": observation.to_dict(),
            "deadline_monotonic_at": deadline_monotonic_at,
        },
    )


def timed_offer_deadline_upper(deadline: str, proof: dict[str, Any]) -> datetime:
    """Return the latest UTC instant at which a creator's deadline may occur."""
    try:
        observation = ClockObservation.from_dict(proof["creator_observation"])
        deadline_monotonic_at = proof["deadline_monotonic_at"]
        deadline_at = parse_utc(deadline)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("timed offer proof is malformed.") from exc
    numeric = (
        observation.monotonic_observed_at,
        observation.lower_error_seconds,
        observation.upper_error_seconds,
        observation.max_drift_rate,
        observation.provider_margin_seconds,
        deadline_monotonic_at,
    )
    if (
        any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in numeric)
        or observation.max_drift_rate < 0
        or observation.provider_margin_seconds < 0
        or deadline_monotonic_at < observation.monotonic_observed_at
    ):
        raise ValueError("timed offer deadline monotonic time is invalid.")
    try:
        return deadline_at + timedelta(seconds=observation.bound_at(deadline_monotonic_at))
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("timed offer deadline bound is invalid.") from exc


def clock_capability(cfg: RootConfig, policy: LeasePolicy | None = None) -> ClockCapability:
    """Return the current fail-closed authority capability, refreshing stale evidence."""
    policy = policy or load_lease_policy(cfg)
    path = local_paths(cfg.runtime_root)["clock_health"]
    now_mono = time.monotonic()
    try:
        cached = read_json(path).get("clock_capability", {})
        observation = ClockObservation.from_dict(cached["observation"])
        if (
            cached.get("status") == "healthy"
            and observation.boot_id == _boot_id()
            and 0 <= now_mono - observation.monotonic_observed_at <= policy.clock_observation_max_age_seconds
            and observation.bound_at(now_mono) <= policy.max_clock_skew_seconds
        ):
            return ClockCapability("healthy", "healthy", observation, tuple(cached.get("providers", [])))
    except (KeyError, OSError, TypeError, ValueError):
        pass
    observations, reasons = _provider_observations(policy)
    qualifying = [item for item in observations if item.bound_at(now_mono) <= policy.max_clock_skew_seconds]
    if not qualifying:
        status = "unavailable" if not observations else "unhealthy"
        capability = ClockCapability(
            status,
            ";".join(reasons) or "clock_error_bound_exceeds_policy",
            None,
            tuple(item.provider for item in observations),
        )
    else:
        intervals = [item.interval_at(now_mono) for item in qualifying]
        lower = max(item[0] for item in intervals)
        upper = min(item[1] for item in intervals)
        if lower > upper:
            capability = ClockCapability(
                "unhealthy", "provider_conflict", None, tuple(item.provider for item in qualifying)
            )
        else:
            selected = next(
                item for name in policy.clock_provider_priority for item in qualifying if item.provider == name
            )
            capability = ClockCapability("healthy", "healthy", selected, tuple(item.provider for item in qualifying))
    try:
        payload: dict[str, Any] = {
            "status": capability.status,
            "reason": capability.reason,
            "providers": list(capability.providers),
            "checked_at": utc_now(),
        }
        if capability.observation:
            payload["observation"] = capability.observation.to_dict()
        atomic_replace(path, {"clock_capability": payload})
    except OSError:
        return ClockCapability("unavailable", "clock_capability_persistence_failed")
    return capability


def persist_clock_observation(cfg: RootConfig, observation: ClockObservation) -> None:
    """Persist immutable shared audit evidence before it is committed into authority."""
    path = shared_paths(cfg.shared_root)["clock_observations"] / cfg.machine_name / f"{observation.observation_id}.json"
    if path.exists():
        return
    atomic_replace(path, {"clock_observation": observation.to_dict()})


def authority_clock_health(cfg: RootConfig, policy: LeasePolicy | None = None) -> tuple[bool, str]:
    capability = clock_capability(cfg, policy)
    return capability.is_healthy, capability.reason


__all__ = [
    "AUTHORITY_MODES",
    "AuthorityResolution",
    "AuthorityResolutionOutcome",
    "ClockCapability",
    "ClockObservation",
    "LEASE_POLICY_LOCK_FILENAME",
    "LeaseFailureDetails",
    "LeasePolicy",
    "LeaseRenewalOutcome",
    "LeaseRenewalResult",
    "authority_clock_health",
    "chrony_health",
    "clock_capability",
    "decode_lease_policy",
    "default_lease_policy_document",
    "holder_safe_deadline",
    "lease_expiry",
    "lease_policy_lock_path",
    "lease_policy_path",
    "load_lease_policy",
    "new_timed_offer_proof",
    "parse_utc",
    "persist_clock_observation",
    "reclaim_allowed_at",
    "reset_lease_policy",
    "save_lease_policy",
    "timed_offer_deadline_upper",
]
