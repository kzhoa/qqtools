"""Operating-system clock providers, UTC parsing, and drift-bound math."""

from __future__ import annotations

import ctypes
import os
import re
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Protocol


class _ClockPolicyLike(Protocol):
    clock_provider_margin_seconds: float
    max_clock_skew_seconds: float
    clock_provider_priority: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ClockObservation:
    """One provider's conservative system-clock-to-UTC interval observation."""

    observation_id: str
    provider: str
    observed_at: str
    monotonic_observed_at: float
    boot_id: str
    lower_error_seconds: float
    upper_error_seconds: float
    max_drift_rate: float
    provider_margin_seconds: float

    @property
    def observed_bound_seconds(self) -> float:
        return max(abs(self.lower_error_seconds), abs(self.upper_error_seconds))

    def bound_at(self, monotonic_now: float) -> float:
        age = max(0.0, monotonic_now - self.monotonic_observed_at)
        return self.observed_bound_seconds + age * self.max_drift_rate + self.provider_margin_seconds

    def interval_at(self, monotonic_now: float) -> tuple[float, float]:
        growth = max(0.0, monotonic_now - self.monotonic_observed_at) * self.max_drift_rate
        margin = growth + self.provider_margin_seconds
        return self.lower_error_seconds - margin, self.upper_error_seconds + margin

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> ClockObservation:
        return cls(**value)


@dataclass(frozen=True, slots=True)
class ClockCapability:
    status: str
    reason: str
    observation: ClockObservation | None = None
    providers: tuple[str, ...] = ()

    @property
    def is_healthy(self) -> bool:
        return self.status == "healthy" and self.observation is not None


def clock_evidence(observation: Any) -> dict[str, Any]:
    return {
        "clock_error_bound_seconds": observation.bound_at(time.monotonic()),
        "provider": observation.provider,
        "observation_id": observation.observation_id,
    }


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def parse_utc(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def holder_safe_deadline(expires_at: str, holder_bound_seconds: float) -> datetime:
    return parse_utc(expires_at) - timedelta(seconds=holder_bound_seconds)


def reclaim_allowed_at(expires_at: str, holder_bound_seconds: float, reclaimer_bound_seconds: float) -> datetime:
    return parse_utc(expires_at) + timedelta(seconds=holder_bound_seconds + reclaimer_bound_seconds)


_OFFSET_PATTERN = re.compile(r"^System time\s*:\s*([+-]?[0-9.]+)\s+seconds", re.MULTILINE)
_ROOT_DELAY_PATTERN = re.compile(r"^Root delay\s*:\s*([+-]?[0-9.]+)\s+seconds", re.MULTILINE)
_DISPERSION_PATTERN = re.compile(r"^Root dispersion\s*:\s*([0-9.]+)\s+seconds", re.MULTILINE)
_SKEW_PATTERN = re.compile(r"^Skew\s*:\s*([0-9.]+)\s+ppm", re.MULTILINE)
_LEAP_PATTERN = re.compile(r"^Leap status\s*:\s*(.+)$", re.MULTILINE)


def _boot_id() -> str:
    try:
        return open("/proc/sys/kernel/random/boot_id", encoding="utf-8").read().strip()
    except OSError:
        return "unknown-boot"


def _chrony_observation(policy: _ClockPolicyLike, *, run: Callable[..., Any] = subprocess.run) -> ClockObservation:
    try:
        completed = run(["chronyc", "tracking", "-n"], check=False, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"chrony_unavailable:{type(exc).__name__}") from exc
    if completed.returncode:
        raise RuntimeError(f"chrony_exit:{completed.returncode}")
    offset = _OFFSET_PATTERN.search(completed.stdout)
    root_delay = _ROOT_DELAY_PATTERN.search(completed.stdout)
    dispersion = _DISPERSION_PATTERN.search(completed.stdout)
    skew = _SKEW_PATTERN.search(completed.stdout)
    leap = _LEAP_PATTERN.search(completed.stdout)
    if not all((offset, root_delay, dispersion, skew, leap)) or leap.group(1).strip() != "Normal":
        raise RuntimeError("chrony_tracking_incomplete")
    # chrony reports remaining system correction plus the NTP root distance components.
    # Root delay contributes half its round-trip delay to one-way UTC uncertainty.
    observed = abs(float(offset.group(1))) + abs(float(root_delay.group(1))) / 2 + float(dispersion.group(1))
    return ClockObservation(
        uuid.uuid4().hex,
        "chrony",
        _utc_now(),
        time.monotonic(),
        _boot_id(),
        -observed,
        observed,
        float(skew.group(1)) / 1_000_000,
        policy.clock_provider_margin_seconds,
    )


class _Timex(ctypes.Structure):
    _fields_ = [
        ("modes", ctypes.c_uint),
        ("offset", ctypes.c_long),
        ("freq", ctypes.c_long),
        ("maxerror", ctypes.c_long),
        ("esterror", ctypes.c_long),
        ("status", ctypes.c_int),
        ("constant", ctypes.c_long),
        ("precision", ctypes.c_long),
        ("tolerance", ctypes.c_long),
        ("time_sec", ctypes.c_long),
        ("time_usec", ctypes.c_long),
        ("tick", ctypes.c_long),
        ("ppsfreq", ctypes.c_long),
        ("jitter", ctypes.c_long),
        ("shift", ctypes.c_int),
        ("stabil", ctypes.c_long),
        ("jitcnt", ctypes.c_long),
        ("calcnt", ctypes.c_long),
        ("errcnt", ctypes.c_long),
        ("stbcnt", ctypes.c_long),
        ("tai", ctypes.c_int),
    ]


_TIME_ERROR = 5
_STA_UNSYNC = 0x0040
_STA_CLOCKERR = 0x1000


def _adjtimex_observation(policy: _ClockPolicyLike) -> ClockObservation:
    if os.name != "posix":
        raise RuntimeError("linux_adjtimex_unavailable:unsupported_platform")
    value = _Timex()
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        state = libc.adjtimex(ctypes.byref(value))
    except (AttributeError, OSError) as exc:
        raise RuntimeError(f"linux_adjtimex_unavailable:{type(exc).__name__}") from exc
    if state < 0:
        raise RuntimeError(f"linux_adjtimex_errno:{ctypes.get_errno()}")
    if state == _TIME_ERROR or value.status & (_STA_UNSYNC | _STA_CLOCKERR):
        raise RuntimeError("linux_adjtimex_unsynchronized")
    if min(value.maxerror, value.esterror, value.precision, value.tolerance) < 0:
        raise RuntimeError("linux_adjtimex_invalid_metrics")
    # maxerror is the kernel's absolute maximum error.  The estimated error plus
    # clock precision is included as a second independent conservative lower bound.
    observed = max(value.maxerror / 1_000_000, (value.esterror + value.precision) / 1_000_000)
    # Linux stores tolerance in the same 16.16 ppm representation as frequency.
    return ClockObservation(
        uuid.uuid4().hex,
        "linux_adjtimex",
        _utc_now(),
        time.monotonic(),
        _boot_id(),
        -observed,
        observed,
        value.tolerance / (65_536 * 1_000_000),
        policy.clock_provider_margin_seconds,
    )


def chrony_health(policy: _ClockPolicyLike, *, run: Callable[..., Any] = subprocess.run) -> tuple[bool, str]:
    """Compatibility probe retained for diagnostics and provider contract tests."""
    try:
        observation = _chrony_observation(policy, run=run)
    except RuntimeError as exc:
        return False, str(exc)
    if observation.bound_at(time.monotonic()) > policy.max_clock_skew_seconds:
        return False, "chrony_error_bound_exceeds_policy"
    return True, "healthy"


def _provider_observations(policy: _ClockPolicyLike) -> tuple[list[ClockObservation], list[str]]:
    observations: list[ClockObservation] = []
    reasons: list[str] = []
    adapters: dict[str, Callable[[_ClockPolicyLike], ClockObservation]] = {
        "chrony": _chrony_observation,
        "linux_adjtimex": _adjtimex_observation,
    }
    for provider in policy.clock_provider_priority:
        try:
            observations.append(adapters[provider](policy))
        except RuntimeError as exc:
            reasons.append(f"{provider}:{exc}")
    return observations, reasons
