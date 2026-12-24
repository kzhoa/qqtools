"""Pure conservative clock-interval arithmetic, lease safety deadzone math, and backoff."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import StrEnum
from typing import Any, Literal

from .errors import ValidationError
from .ids import BootId, require_finite_float, require_identifier, require_strict_bool, require_strict_int

_UTC_STRICT_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|\+00:00)\Z",
    re.ASCII,
)
_ZERO_OFFSET = timedelta(0)


class AuthorityMode(StrEnum):
    """Lease authority mode for an active claim."""

    BOUNDED_LEASE = "bounded_lease"
    HOLDER_BOUND = "holder_bound"


class ClockProviderKind(StrEnum):
    """Supported OS clock-uncertainty observation providers."""

    CHRONY = "chrony"
    LINUX_ADJTIMEX = "linux_adjtimex"


class ClockCapabilityStatus(StrEnum):
    """Aggregated clock-capability health status."""

    HEALTHY = "healthy"
    UNHEALTHY = "unhealthy"
    UNAVAILABLE = "unavailable"


class LeaseRenewalOutcome(StrEnum):
    """Outcome classification for a single bounded-lease renewal attempt."""

    RENEWED = "renewed"
    NOT_REQUIRED = "not_required"
    RETRYABLE_ERROR = "retryable_error"
    AUTHORITY_CHANGED = "authority_changed"
    TERMINATION_REQUESTED = "termination_requested"
    INVALID_PROCESS_EVIDENCE = "invalid_process_evidence"


def _require_utc_datetime(value: object, name: str) -> datetime:
    if type(value) is not datetime or value.tzinfo is not timezone.utc:
        raise ValidationError("invalid_utc_datetime", f"{name} must be a UTC-aware datetime with tzinfo=timezone.utc.")
    return value


def _decimal_fraction_from_float(value: float) -> tuple[int, int]:
    """Convert a nonnegative finite float to an exact ``(num, den)`` from its shortest decimal repr."""
    if value == 0.0:
        return (0, 1)
    text = repr(value)
    if "e" in text or "E" in text:
        mantissa, exp_str = text.replace("E", "e").split("e", 1)
        exp = int(exp_str)
    else:
        mantissa, exp = text, 0
    if "." in mantissa:
        int_part, frac_part = mantissa.split(".", 1)
    else:
        int_part, frac_part = mantissa, ""
    num = int(int_part + frac_part)
    power = exp - len(frac_part)
    if power >= 0:
        return (num * (10**power), 1)
    return (num, 10 ** (-power))


def _ceil_timedelta(*bounds: float) -> timedelta:
    """Round the exact shortest-decimal sum of nonnegative bounds outward to microseconds."""
    num = 0
    den = 1
    for bound in bounds:
        if bound == 0.0:
            continue
        b_num, b_den = _decimal_fraction_from_float(bound)
        if b_num == 0:
            continue
        num = num * b_den + b_num * den
        den *= b_den
    if num == 0:
        return _ZERO_OFFSET
    microseconds = (num * 1_000_000 + den - 1) // den
    try:
        return timedelta(microseconds=microseconds)
    except OverflowError as exc:
        raise ValidationError("timestamp_overflow", "Duration overflows timedelta range.") from exc


def parse_utc_strict(raw: str) -> datetime:
    """Parse a strict ISO-8601 UTC timestamp (``...Z`` or ``...+00:00``) into UTC ``datetime``."""
    if type(raw) is not str or _UTC_STRICT_RE.fullmatch(raw) is None:
        raise ValidationError("invalid_utc_timestamp", f"Invalid strict UTC timestamp: {raw!r}.")
    normalized = f"{raw[:-1]}+00:00" if raw.endswith("Z") else raw
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValidationError("invalid_utc_timestamp", f"Invalid strict UTC timestamp: {raw!r}.") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != _ZERO_OFFSET:
        raise ValidationError("invalid_utc_timestamp", f"Timestamp must be UTC: {raw!r}.")
    return parsed.astimezone(timezone.utc)


def format_utc_seconds(dt: datetime) -> str:
    """Format a UTC-aware ``datetime`` as ``YYYY-MM-DDTHH:MM:SSZ``."""
    checked = _require_utc_datetime(dt, "dt")
    return (
        f"{checked.year:04d}-{checked.month:02d}-{checked.day:02d}"
        f"T{checked.hour:02d}:{checked.minute:02d}:{checked.second:02d}Z"
    )


def is_valid_utc_timestamp(raw: object) -> bool:
    """Return True iff ``raw`` satisfies ``parse_utc_strict``."""
    if type(raw) is not str:
        return False
    try:
        parse_utc_strict(raw)
    except ValidationError:
        return False
    return True


@dataclass(frozen=True, slots=True)
class ClockObservation:
    """One provider's conservative system-clock-to-UTC error interval observation."""

    observation_id: str
    provider: ClockProviderKind
    observed_at: datetime
    monotonic_observed_at: float
    boot_id: BootId
    lower_error_seconds: float
    upper_error_seconds: float
    max_drift_rate: float
    provider_margin_seconds: float

    def __post_init__(self) -> None:
        require_identifier(self.observation_id, "observation_id")
        if type(self.provider) is not ClockProviderKind:
            raise ValidationError(
                "invalid_clock_provider",
                f"provider must be ClockProviderKind, got {type(self.provider).__name__}.",
            )
        _require_utc_datetime(self.observed_at, "observed_at")
        mono = require_finite_float(self.monotonic_observed_at, "monotonic_observed_at", min_value=0.0)
        if type(self.boot_id) is not BootId:
            raise ValidationError("invalid_boot_id", f"boot_id must be BootId, got {type(self.boot_id).__name__}.")
        lower = require_finite_float(self.lower_error_seconds, "lower_error_seconds")
        upper = require_finite_float(self.upper_error_seconds, "upper_error_seconds")
        if lower > upper:
            raise ValidationError(
                "invalid_error_interval",
                f"lower_error_seconds ({lower}) must be <= upper_error_seconds ({upper}).",
            )
        drift = require_finite_float(self.max_drift_rate, "max_drift_rate", min_value=0.0)
        margin = require_finite_float(self.provider_margin_seconds, "provider_margin_seconds", min_value=0.0)
        object.__setattr__(self, "monotonic_observed_at", mono)
        object.__setattr__(self, "lower_error_seconds", lower)
        object.__setattr__(self, "upper_error_seconds", upper)
        object.__setattr__(self, "max_drift_rate", drift)
        object.__setattr__(self, "provider_margin_seconds", margin)

    @property
    def observed_bound_seconds(self) -> float:
        """Maximum absolute UTC error at the instant of observation."""
        return max(abs(self.lower_error_seconds), abs(self.upper_error_seconds))

    def _elapsed_age(self, now_monotonic: float) -> float:
        now = require_finite_float(now_monotonic, "now_monotonic", min_value=0.0)
        if now < self.monotonic_observed_at:
            raise ValidationError(
                "clock_monotonic_regression",
                f"now_monotonic ({now}) precedes observation timestamp ({self.monotonic_observed_at}).",
            )
        return now - self.monotonic_observed_at

    def bound_at(self, now_monotonic: float) -> float:
        """Return conservative absolute error bound expanded for drift and provider margin."""
        age = self._elapsed_age(now_monotonic)
        return self.observed_bound_seconds + age * self.max_drift_rate + self.provider_margin_seconds

    def interval_at(self, now_monotonic: float) -> tuple[float, float]:
        """Return conservative ``(lower, upper)`` UTC error interval at ``now_monotonic``."""
        margin = self._elapsed_age(now_monotonic) * self.max_drift_rate + self.provider_margin_seconds
        return (self.lower_error_seconds - margin, self.upper_error_seconds + margin)


@dataclass(frozen=True, slots=True)
class ClockCapability:
    """Aggregated health verdict across clock observation providers."""

    status: ClockCapabilityStatus
    reason: str | None = None
    observation: ClockObservation | None = None
    providers: tuple[ClockProviderKind, ...] = ()
    provider_errors: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if type(self.status) is not ClockCapabilityStatus:
            raise ValidationError(
                "invalid_clock_capability_status",
                f"status must be ClockCapabilityStatus, got {type(self.status).__name__}.",
            )
        if self.reason is not None and type(self.reason) is not str:
            raise ValidationError("invalid_reason", "ClockCapability.reason must be str or None.")
        if self.observation is not None and type(self.observation) is not ClockObservation:
            raise ValidationError(
                "invalid_clock_observation",
                "ClockCapability.observation must be ClockObservation or None.",
            )
        if type(self.providers) is not tuple or any(type(p) is not ClockProviderKind for p in self.providers):
            raise ValidationError(
                "invalid_clock_providers",
                "ClockCapability.providers must be a tuple of ClockProviderKind.",
            )
        if type(self.provider_errors) is not tuple or any(type(e) is not str for e in self.provider_errors):
            raise ValidationError(
                "invalid_provider_errors",
                "ClockCapability.provider_errors must be a tuple of str.",
            )

    @property
    def is_healthy(self) -> bool:
        """Return True iff status is HEALTHY and a qualifying observation is attached."""
        return self.status is ClockCapabilityStatus.HEALTHY and self.observation is not None


@dataclass(frozen=True, slots=True)
class LeasePolicy:
    """Pure static policy governing bounded leases, clock skew, and renewal backoff."""

    ttl_seconds: int = 120
    renew_interval_seconds: float = 10.0
    max_clock_skew_seconds: float = 1.0
    clock_observation_max_age_seconds: float = 30.0
    clock_provider_margin_seconds: float = 0.0
    renewal_commit_margin_seconds: float = 5.0
    retry_initial_seconds: float = 0.25
    retry_max_seconds: float = 5.0
    retry_jitter_ratio: float = 0.20
    clock_provider_priority: tuple[ClockProviderKind, ...] = (
        ClockProviderKind.CHRONY,
        ClockProviderKind.LINUX_ADJTIMEX,
    )
    lease_loss_action: Literal["isolate"] = "isolate"

    def __post_init__(self) -> None:
        ttl = require_strict_int(self.ttl_seconds, "ttl_seconds", min_value=1)
        renew = require_finite_float(self.renew_interval_seconds, "renew_interval_seconds")
        skew = require_finite_float(self.max_clock_skew_seconds, "max_clock_skew_seconds", min_value=0.0)
        max_age = require_finite_float(self.clock_observation_max_age_seconds, "clock_observation_max_age_seconds")
        provider_margin = require_finite_float(
            self.clock_provider_margin_seconds,
            "clock_provider_margin_seconds",
            min_value=0.0,
        )
        commit_margin = require_finite_float(
            self.renewal_commit_margin_seconds,
            "renewal_commit_margin_seconds",
            min_value=0.0,
        )
        retry_init = require_finite_float(self.retry_initial_seconds, "retry_initial_seconds")
        retry_max = require_finite_float(self.retry_max_seconds, "retry_max_seconds")
        jitter = require_finite_float(self.retry_jitter_ratio, "retry_jitter_ratio", min_value=0.0, max_value=1.0)

        if renew <= 0.0 or renew >= ttl:
            raise ValidationError(
                "invalid_lease_policy",
                f"renew_interval_seconds ({renew}) must satisfy 0 < renew_interval < ttl ({ttl}).",
            )
        if retry_init <= 0.0 or retry_max < retry_init:
            raise ValidationError(
                "invalid_lease_policy",
                f"retry bounds must satisfy 0 < retry_initial ({retry_init}) <= retry_max ({retry_max}).",
            )
        if max_age <= 0.0:
            raise ValidationError(
                "invalid_lease_policy",
                f"clock_observation_max_age_seconds ({max_age}) must be > 0.",
            )
        if (
            type(self.clock_provider_priority) is not tuple
            or not self.clock_provider_priority
            or any(type(p) is not ClockProviderKind for p in self.clock_provider_priority)
            or len(set(self.clock_provider_priority)) != len(self.clock_provider_priority)
        ):
            raise ValidationError(
                "invalid_lease_policy",
                "clock_provider_priority must be a nonempty tuple of unique ClockProviderKind values.",
            )
        if type(self.lease_loss_action) is not str or self.lease_loss_action != "isolate":
            raise ValidationError(
                "invalid_lease_policy",
                f"Only lease_loss_action='isolate' is supported, got {self.lease_loss_action!r}.",
            )
        minimum_ttl = 2.0 * skew + commit_margin + retry_max
        if ttl <= minimum_ttl:
            raise ValidationError(
                "invalid_lease_policy",
                f"ttl_seconds ({ttl}) must exceed 2*max_clock_skew + renewal_commit_margin + retry_max ({minimum_ttl}).",
            )

        object.__setattr__(self, "renew_interval_seconds", renew)
        object.__setattr__(self, "max_clock_skew_seconds", skew)
        object.__setattr__(self, "clock_observation_max_age_seconds", max_age)
        object.__setattr__(self, "clock_provider_margin_seconds", provider_margin)
        object.__setattr__(self, "renewal_commit_margin_seconds", commit_margin)
        object.__setattr__(self, "retry_initial_seconds", retry_init)
        object.__setattr__(self, "retry_max_seconds", retry_max)
        object.__setattr__(self, "retry_jitter_ratio", jitter)


def evaluate_clock_capability(
    observations: Sequence[ClockObservation],
    *,
    policy: LeasePolicy,
    now_monotonic: float,
    expected_boot_id: BootId,
    provider_errors: Sequence[str] = (),
) -> ClockCapability:
    """Evaluate multi-provider clock observations via conservative interval intersection."""
    if type(policy) is not LeasePolicy:
        raise ValidationError("invalid_lease_policy", "policy must be a LeasePolicy.")
    now = require_finite_float(now_monotonic, "now_monotonic", min_value=0.0)
    if type(expected_boot_id) is not BootId:
        raise ValidationError("invalid_boot_id", "expected_boot_id must be a BootId.")
    if isinstance(observations, (str, bytes, bytearray)) or not isinstance(observations, Sequence):
        raise ValidationError("invalid_clock_observations", "observations must be a sequence of ClockObservation.")
    obs_tuple = tuple(observations)
    for obs in obs_tuple:
        if type(obs) is not ClockObservation:
            raise ValidationError("invalid_clock_observation", "Each observation must be a ClockObservation.")
    if isinstance(provider_errors, (str, bytes, bytearray)) or not isinstance(provider_errors, Sequence):
        raise ValidationError("invalid_provider_errors", "provider_errors must be a sequence of str.")
    err_tuple = tuple(provider_errors)
    for err in err_tuple:
        if type(err) is not str:
            raise ValidationError("invalid_provider_errors", "Each provider error must be a str.")

    if not obs_tuple:
        return ClockCapability(
            status=ClockCapabilityStatus.UNAVAILABLE,
            reason=";".join(err_tuple) or "no_clock_observations",
            observation=None,
            providers=(),
            provider_errors=err_tuple,
        )

    seen_providers = tuple(obs.provider for obs in obs_tuple)
    qualifying: list[ClockObservation] = []
    saw_same_boot = False
    saw_stale = False
    saw_out_of_bound = False

    for obs in obs_tuple:
        if obs.boot_id != expected_boot_id:
            continue
        saw_same_boot = True
        # Propagates ValidationError("clock_monotonic_regression") on monotonic clock rollback.
        bound = obs.bound_at(now)
        age = now - obs.monotonic_observed_at
        if age > policy.clock_observation_max_age_seconds:
            saw_stale = True
            continue
        if bound > policy.max_clock_skew_seconds:
            saw_out_of_bound = True
            continue
        qualifying.append(obs)

    if not qualifying:
        if not saw_same_boot:
            reason = "boot_id_mismatch"
        elif saw_out_of_bound:
            reason = "clock_error_bound_exceeds_policy"
        elif saw_stale:
            reason = "clock_observation_stale"
        else:
            reason = "clock_unhealthy"
        return ClockCapability(
            status=ClockCapabilityStatus.UNHEALTHY,
            reason=reason,
            observation=None,
            providers=seen_providers,
            provider_errors=err_tuple,
        )

    qualifying_providers = tuple(obs.provider for obs in qualifying)
    intervals = [obs.interval_at(now) for obs in qualifying]
    lower = max(lo for lo, _ in intervals)
    upper = min(hi for _, hi in intervals)
    if lower > upper:
        return ClockCapability(
            status=ClockCapabilityStatus.UNHEALTHY,
            reason="provider_conflict",
            observation=None,
            providers=qualifying_providers,
            provider_errors=err_tuple,
        )

    selected: ClockObservation | None = None
    for preferred in policy.clock_provider_priority:
        matches = [obs for obs in qualifying if obs.provider is preferred]
        if matches:
            selected = min(matches, key=lambda obs: (obs.bound_at(now), -obs.monotonic_observed_at, obs.observation_id))
            break
    if selected is None:
        return ClockCapability(
            status=ClockCapabilityStatus.UNHEALTHY,
            reason="provider_not_in_policy",
            observation=None,
            providers=qualifying_providers,
            provider_errors=err_tuple,
        )

    return ClockCapability(
        status=ClockCapabilityStatus.HEALTHY,
        reason="healthy",
        observation=selected,
        providers=qualifying_providers,
        provider_errors=err_tuple,
    )


def clock_observation_from_sample(
    sample: Any,
    *,
    provider_margin_seconds: float,
) -> ClockObservation:
    """Convert a raw provider sample (with chrony/linux_adjtimex fields) into a ``ClockObservation``."""
    provider = ClockProviderKind.CHRONY if sample.provider == "chrony" else ClockProviderKind.LINUX_ADJTIMEX
    observed_dt = datetime.fromtimestamp(sample.observed_utc_ns / 1_000_000_000.0, tz=timezone.utc)
    return ClockObservation(
        observation_id=sample.sample_id,
        provider=provider,
        observed_at=observed_dt,
        monotonic_observed_at=sample.observed_monotonic_ns / 1_000_000_000.0,
        boot_id=BootId(sample.boot_id),
        lower_error_seconds=sample.lower_error_seconds,
        upper_error_seconds=sample.upper_error_seconds,
        max_drift_rate=sample.max_drift_rate,
        provider_margin_seconds=provider_margin_seconds,
    )


def evaluate_probed_clock_capability(
    results: Sequence[Any],
    *,
    policy: LeasePolicy,
    now_monotonic: float,
    expected_boot_id: BootId,
) -> ClockCapability:
    """Convert raw clock probe results and evaluate ``ClockCapability`` under ``policy``."""
    observations = tuple(
        clock_observation_from_sample(
            item.sample,
            provider_margin_seconds=policy.clock_provider_margin_seconds,
        )
        for item in results
        if item.sample is not None
    )
    provider_errors = tuple(
        f"{item.provider}:{item.error}" for item in results if item.sample is None and item.error is not None
    )
    return evaluate_clock_capability(
        observations,
        policy=policy,
        now_monotonic=now_monotonic,
        expected_boot_id=expected_boot_id,
        provider_errors=provider_errors,
    )


def select_authority_mode(capability: ClockCapability, *, is_post_launch: bool) -> AuthorityMode:
    """Return ``HOLDER_BOUND`` post-launch or whenever the clock capability is unhealthy."""
    if type(capability) is not ClockCapability:
        raise ValidationError("invalid_clock_capability", "capability must be a ClockCapability.")
    require_strict_bool(is_post_launch, "is_post_launch")
    if is_post_launch:
        return AuthorityMode.HOLDER_BOUND
    return AuthorityMode.BOUNDED_LEASE if capability.is_healthy else AuthorityMode.HOLDER_BOUND


def holder_safe_deadline(expires_at: datetime, holder_bound_seconds: float) -> datetime:
    """Return the exclusive upper bound at which the holder may assume its lease is valid."""
    expiry = _require_utc_datetime(expires_at, "expires_at")
    bound = require_finite_float(holder_bound_seconds, "holder_bound_seconds", min_value=0.0)
    try:
        return expiry - _ceil_timedelta(bound)
    except OverflowError as exc:
        raise ValidationError("timestamp_overflow", "holder_safe_deadline overflows datetime range.") from exc


def reclaim_allowed_at(
    expires_at: datetime,
    holder_bound_seconds: float,
    reclaimer_bound_seconds: float,
) -> datetime:
    """Return the inclusive lower bound at which a reclaimer may take over a prelaunch lease."""
    expiry = _require_utc_datetime(expires_at, "expires_at")
    holder_bound = require_finite_float(holder_bound_seconds, "holder_bound_seconds", min_value=0.0)
    reclaimer_bound = require_finite_float(reclaimer_bound_seconds, "reclaimer_bound_seconds", min_value=0.0)
    try:
        return expiry + _ceil_timedelta(holder_bound, reclaimer_bound)
    except OverflowError as exc:
        raise ValidationError("timestamp_overflow", "reclaim_allowed_at overflows datetime range.") from exc


def is_bounded_lease_current(
    expires_at: datetime,
    holder_bound_seconds: float,
    *,
    now_utc: datetime,
) -> bool:
    """Return True strictly when ``now_utc < holder_safe_deadline(...)``."""
    now = _require_utc_datetime(now_utc, "now_utc")
    return now < holder_safe_deadline(expires_at, holder_bound_seconds)


def can_reclaim_prelaunch_lease(
    expires_at: datetime,
    holder_bound_seconds: float,
    reclaimer_bound_seconds: float,
    *,
    now_utc: datetime,
) -> bool:
    """Return True when ``now_utc >= reclaim_allowed_at(...)``."""
    now = _require_utc_datetime(now_utc, "now_utc")
    return now >= reclaim_allowed_at(expires_at, holder_bound_seconds, reclaimer_bound_seconds)


def compute_backoff_delay(
    failure_count: int,
    *,
    initial_seconds: float,
    max_seconds: float,
    jitter_ratio: float,
    unit_sample: float = 0.5,
) -> float:
    """Compute deterministic exponential backoff with caller-supplied jitter sample in ``[0, 1]``."""
    failures = require_strict_int(failure_count, "failure_count", min_value=1)
    initial = require_finite_float(initial_seconds, "initial_seconds")
    if initial <= 0.0:
        raise ValidationError("invalid_backoff_initial", f"initial_seconds must be > 0, got {initial}.")
    maximum = require_finite_float(max_seconds, "max_seconds", min_value=initial)
    jitter = require_finite_float(jitter_ratio, "jitter_ratio", min_value=0.0, max_value=1.0)
    sample = require_finite_float(unit_sample, "unit_sample", min_value=0.0, max_value=1.0)

    exponent = failures - 1
    if exponent >= 1024:
        capped = maximum
    else:
        scaled = initial * (2.0**exponent)
        capped = maximum if not math.isfinite(scaled) or scaled > maximum else scaled
    delay = capped + (2.0 * sample - 1.0) * capped * jitter
    return 0.0 if delay < 0.0 else delay


def advance_periodic_deadline(
    scheduled_at: float,
    interval: float,
    finished_at: float,
) -> tuple[float, int]:
    """Advance a monotonic periodic deadline, skipping missed slots and avoiding busy loops."""
    sched = require_finite_float(scheduled_at, "scheduled_at")
    step = require_finite_float(interval, "interval")
    if step <= 0.0:
        raise ValidationError("invalid_interval", f"interval must be positive, got {step}.")
    done = require_finite_float(finished_at, "finished_at")

    deadline = sched + step
    skipped = 0
    if not math.isfinite(deadline) or deadline <= done:
        if sched <= done:
            f_n, f_d = done.as_integer_ratio()
            s_n, s_d = sched.as_integer_ratio()
            i_n, i_d = step.as_integer_ratio()
            numerator = (f_n * s_d - s_n * f_d) * i_d
            denominator = f_d * s_d * i_n
            skipped = numerator // denominator
            try:
                candidate = sched + (skipped + 1) * step
            except OverflowError:
                candidate = math.inf
            deadline = candidate if math.isfinite(candidate) and candidate > done else math.nextafter(done, math.inf)
        else:
            deadline = math.nextafter(done, math.inf)
    if not math.isfinite(deadline):
        raise ValidationError("deadline_overflow", "Advanced deadline overflows finite float range.")
    return deadline, skipped


__all__ = (
    "AuthorityMode",
    "ClockCapability",
    "ClockCapabilityStatus",
    "ClockObservation",
    "ClockProviderKind",
    "LeasePolicy",
    "LeaseRenewalOutcome",
    "advance_periodic_deadline",
    "can_reclaim_prelaunch_lease",
    "clock_observation_from_sample",
    "compute_backoff_delay",
    "evaluate_clock_capability",
    "evaluate_probed_clock_capability",
    "format_utc_seconds",
    "holder_safe_deadline",
    "is_bounded_lease_current",
    "is_valid_utc_timestamp",
    "parse_utc_strict",
    "reclaim_allowed_at",
    "select_authority_mode",
)
