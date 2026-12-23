"""Unit and property tests for ``qexp_v2.kernel.clock`` (T4) and ``budget`` (T5)."""

from __future__ import annotations

import copy
import dataclasses
import math
import random
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from qqtools.plugins.qexp.kernel import budget, clock
from qqtools.plugins.qexp.kernel.algebra import ProgressScope, WaitScope
from qqtools.plugins.qexp.kernel.budget import (
    AdaptiveBatchSizer,
    BudgetReservation,
    ExhaustionReason,
    ObligationKey,
    ObligationStepResult,
    ResourceVector,
    WorkBudget,
    WorkBudgetPolicy,
    WorkBudgetState,
)
from qqtools.plugins.qexp.kernel.clock import (
    AuthorityMode,
    ClockCapability,
    ClockCapabilityStatus,
    ClockObservation,
    ClockProviderKind,
    LeasePolicy,
    LeaseRenewalOutcome,
    advance_periodic_deadline,
    can_reclaim_prelaunch_lease,
    compute_backoff_delay,
    evaluate_clock_capability,
    format_utc_seconds,
    holder_safe_deadline,
    is_bounded_lease_current,
    is_valid_utc_timestamp,
    parse_utc_strict,
    reclaim_allowed_at,
    select_authority_mode,
)
from qqtools.plugins.qexp.kernel.errors import InvariantViolationError, ValidationError
from qqtools.plugins.qexp.kernel.ids import BootId, Digest, Generation, OperationId, Revision

BOOT_A = BootId("11111111-1111-4111-8111-111111111111")
BOOT_B = BootId("22222222-2222-4222-8222-222222222222")
T0 = datetime(2026, 12, 20, 12, 2, 0, tzinfo=timezone.utc)


def _obs(
    obs_id: str,
    provider: ClockProviderKind,
    *,
    lower: float = -0.05,
    upper: float = 0.05,
    drift: float = 1e-5,
    margin: float = 0.001,
    mono: float = 100.0,
    boot_id: BootId = BOOT_A,
) -> ClockObservation:
    return ClockObservation(
        observation_id=obs_id,
        provider=provider,
        observed_at=T0,
        monotonic_observed_at=mono,
        boot_id=boot_id,
        lower_error_seconds=lower,
        upper_error_seconds=upper,
        max_drift_rate=drift,
        provider_margin_seconds=margin,
    )


# ---------------------------------------------------------------------------
# Export and immutability sanity checks
# ---------------------------------------------------------------------------


def test_exports_and_value_objects_are_frozen_slotted() -> None:
    for cls in (
        ClockObservation,
        ClockCapability,
        LeasePolicy,
        WorkBudgetPolicy,
        WorkBudgetState,
        ResourceVector,
        ObligationKey,
        ObligationStepResult,
    ):
        assert dataclasses.is_dataclass(cls)
        assert cls.__dataclass_params__.frozen is True  # type: ignore[attr-defined]
        assert "__slots__" in cls.__dict__

    for mod in (clock, budget):
        assert mod.__all__
        for name in mod.__all__:
            assert not name.startswith("_")
            assert hasattr(mod, name)

    assert set(LeaseRenewalOutcome) == {
        LeaseRenewalOutcome.RENEWED,
        LeaseRenewalOutcome.NOT_REQUIRED,
        LeaseRenewalOutcome.RETRYABLE_ERROR,
        LeaseRenewalOutcome.AUTHORITY_CHANGED,
        LeaseRenewalOutcome.TERMINATION_REQUESTED,
        LeaseRenewalOutcome.INVALID_PROCESS_EVIDENCE,
    }


# ---------------------------------------------------------------------------
# T4: UTC parsing/formatting, ClockObservation, ClockCapability, LeasePolicy
# ---------------------------------------------------------------------------


def test_utc_parse_format_and_validation() -> None:
    dt_z = parse_utc_strict("2026-12-20T12:02:00Z")
    assert dt_z == T0 and dt_z.tzinfo == timezone.utc
    assert format_utc_seconds(dt_z) == "2026-12-20T12:02:00Z"

    dt_plus = parse_utc_strict("2026-12-20T12:02:00.123456+00:00")
    assert dt_plus.tzinfo == timezone.utc and dt_plus.microsecond == 123456
    assert format_utc_seconds(dt_plus) == "2026-12-20T12:02:00Z"
    assert is_valid_utc_timestamp("2026-12-20T12:02:00.5Z") is True

    invalid_inputs = [
        None,
        123,
        "2026-12-20T12:02:00",  # naive
        "2026-12-20T12:02:00+01:00",  # non-UTC
        "2026-12-20T12:02:00-00:00",  # disallowed negative zero offset
        "2026-12-20 12:02:00Z",  # space instead of T
        "2026-12-20t12:02:00Z",  # lowercase t
        "2026-12-20T12:02:00z",  # lowercase z
        "2026-12-20T12:02:00Z\n",  # trailing newline
        "2026-12-20T12:02:00.1234567Z",  # >6 fractional digits
        "2026-13-40T12:02:00Z",  # impossible calendar date
    ]
    for raw in invalid_inputs:
        assert is_valid_utc_timestamp(raw) is False
        with pytest.raises(ValidationError):
            parse_utc_strict(raw)  # type: ignore[arg-type]

    naive = datetime(2026, 12, 20, 12, 2, 0)
    non_utc = datetime(2026, 12, 20, 13, 2, 0, tzinfo=timezone(timedelta(hours=1)))
    london_winter = datetime(2026, 3, 29, 0, 59, 59, tzinfo=ZoneInfo("Europe/London"))
    assert london_winter.utcoffset() == timedelta(0)
    with pytest.raises(ValidationError):
        format_utc_seconds(naive)
    with pytest.raises(ValidationError):
        format_utc_seconds(non_utc)
    with pytest.raises(ValidationError):
        format_utc_seconds(london_winter)
    for bad_dt in (london_winter,):
        with pytest.raises(ValidationError):
            ClockObservation(
                observation_id="bad-seasonal-tz",
                provider=ClockProviderKind.CHRONY,
                observed_at=bad_dt,
                monotonic_observed_at=1.0,
                boot_id=BOOT_A,
                lower_error_seconds=0.0,
                upper_error_seconds=0.0,
                max_drift_rate=0.0,
                provider_margin_seconds=0.0,
            )
        with pytest.raises(ValidationError):
            holder_safe_deadline(bad_dt, 0.1)
        with pytest.raises(ValidationError):
            reclaim_allowed_at(bad_dt, 0.1, 0.1)
        with pytest.raises(ValidationError):
            is_bounded_lease_current(T0, 0.1, now_utc=bad_dt)
        with pytest.raises(ValidationError):
            can_reclaim_prelaunch_lease(T0, 0.1, 0.1, now_utc=bad_dt)


def test_clock_observation_bounds_intervals_and_regression() -> None:
    obs = _obs("obs-1", ClockProviderKind.CHRONY, lower=-0.08, upper=0.04, drift=1e-5, margin=0.001, mono=100.0)
    assert obs.observed_bound_seconds == pytest.approx(0.08)
    assert obs.bound_at(110.0) == pytest.approx(0.08 + 10.0 * 1e-5 + 0.001)
    assert obs.interval_at(110.0) == (
        pytest.approx(-0.08 - 10.0 * 1e-5 - 0.001),
        pytest.approx(0.04 + 10.0 * 1e-5 + 0.001),
    )

    with pytest.raises(ValidationError) as exc_info:
        obs.bound_at(99.999)
    assert exc_info.value.code == "clock_monotonic_regression"

    with pytest.raises(ValidationError) as exc_info:
        obs.interval_at(99.999)
    assert exc_info.value.code == "clock_monotonic_regression"

    with pytest.raises(ValidationError):
        _obs("bad-order", ClockProviderKind.CHRONY, lower=0.2, upper=0.1)
    with pytest.raises(ValidationError):
        _obs("bad-nan", ClockProviderKind.CHRONY, upper=float("nan"))
    with pytest.raises(ValidationError):
        _obs("bad-inf", ClockProviderKind.CHRONY, lower=float("-inf"))
    with pytest.raises(ValidationError):
        _obs("bad-drift", ClockProviderKind.CHRONY, drift=-0.001)
    with pytest.raises(ValidationError):
        _obs("bad-margin", ClockProviderKind.CHRONY, margin=-0.001)
    with pytest.raises(ValidationError):
        _obs("bad-mono", ClockProviderKind.CHRONY, mono=-1.0)
    with pytest.raises(ValidationError):
        ClockObservation(
            observation_id="bad-tz",
            provider=ClockProviderKind.CHRONY,
            observed_at=datetime(2026, 12, 20, 12, 2, 0),
            monotonic_observed_at=1.0,
            boot_id=BOOT_A,
            lower_error_seconds=0.0,
            upper_error_seconds=0.0,
            max_drift_rate=0.0,
            provider_margin_seconds=0.0,
        )


def test_evaluate_clock_capability_conflict_degradation_and_priority() -> None:
    policy = LeasePolicy()

    # Empty -> UNAVAILABLE -> HOLDER_BOUND
    empty_cap = evaluate_clock_capability(
        (),
        policy=policy,
        now_monotonic=110.0,
        expected_boot_id=BOOT_A,
        provider_errors=("chrony:down",),
    )
    assert empty_cap.status is ClockCapabilityStatus.UNAVAILABLE
    assert empty_cap.is_healthy is False
    assert empty_cap.reason == "chrony:down"
    assert empty_cap.provider_errors == ("chrony:down",)
    assert select_authority_mode(empty_cap, is_post_launch=False) is AuthorityMode.HOLDER_BOUND

    # Cross-boot observation ignored even when its monotonic time > now_monotonic
    boot_cap = evaluate_clock_capability(
        [_obs("old-boot", ClockProviderKind.CHRONY, mono=5000.0, boot_id=BOOT_B)],
        policy=policy,
        now_monotonic=10.0,
        expected_boot_id=BOOT_A,
    )
    assert boot_cap.status is ClockCapabilityStatus.UNHEALTHY
    assert boot_cap.reason == "boot_id_mismatch"
    assert select_authority_mode(boot_cap, is_post_launch=False) is AuthorityMode.HOLDER_BOUND

    # Same-boot monotonic regression MUST propagate ValidationError
    with pytest.raises(ValidationError) as exc_info:
        evaluate_clock_capability(
            [_obs("same-boot", ClockProviderKind.CHRONY, mono=200.0, boot_id=BOOT_A)],
            policy=policy,
            now_monotonic=199.0,
            expected_boot_id=BOOT_A,
        )
    assert exc_info.value.code == "clock_monotonic_regression"

    # Stale & out-of-bound observations degrade to HOLDER_BOUND
    stale_cap = evaluate_clock_capability(
        [_obs("stale", ClockProviderKind.CHRONY, mono=10.0)],
        policy=policy,
        now_monotonic=10.0 + policy.clock_observation_max_age_seconds + 0.1,
        expected_boot_id=BOOT_A,
    )
    assert stale_cap.status is ClockCapabilityStatus.UNHEALTHY
    assert stale_cap.reason == "clock_observation_stale"

    oob_cap = evaluate_clock_capability(
        [_obs("oob", ClockProviderKind.CHRONY, lower=-1.2, upper=1.2, mono=100.0)],
        policy=policy,
        now_monotonic=105.0,
        expected_boot_id=BOOT_A,
    )
    assert oob_cap.status is ClockCapabilityStatus.UNHEALTHY
    assert oob_cap.reason == "clock_error_bound_exceeds_policy"

    # Disjoint intervals from two individually qualifying providers -> provider_conflict
    chrony = _obs("c1", ClockProviderKind.CHRONY, lower=-0.08, upper=0.08, drift=1e-5, margin=0.001, mono=100.0)
    adjtimex = _obs("a1", ClockProviderKind.LINUX_ADJTIMEX, lower=0.20, upper=0.35, drift=0.0, margin=0.0, mono=100.0)
    conflict_cap = evaluate_clock_capability(
        [chrony, adjtimex],
        policy=policy,
        now_monotonic=110.0,
        expected_boot_id=BOOT_A,
    )
    assert conflict_cap.status is ClockCapabilityStatus.UNHEALTHY
    assert conflict_cap.reason == "provider_conflict"
    assert conflict_cap.observation is None
    assert conflict_cap.is_healthy is False
    assert conflict_cap.providers == (ClockProviderKind.CHRONY, ClockProviderKind.LINUX_ADJTIMEX)
    assert select_authority_mode(conflict_cap, is_post_launch=False) is AuthorityMode.HOLDER_BOUND

    # Healthy overlapping providers pick highest priority; post-launch ALWAYS HOLDER_BOUND
    adj_ok = _obs("a2", ClockProviderKind.LINUX_ADJTIMEX, lower=-0.02, upper=0.05, mono=100.0)
    healthy_cap = evaluate_clock_capability(
        [adj_ok, chrony],
        policy=policy,
        now_monotonic=110.0,
        expected_boot_id=BOOT_A,
    )
    assert healthy_cap.is_healthy is True
    assert healthy_cap.observation == chrony
    assert select_authority_mode(healthy_cap, is_post_launch=False) is AuthorityMode.BOUNDED_LEASE
    assert select_authority_mode(healthy_cap, is_post_launch=True) is AuthorityMode.HOLDER_BOUND

    # Provider not listed in policy priority fails closed
    chrony_only_policy = LeasePolicy(clock_provider_priority=(ClockProviderKind.CHRONY,))
    unlisted_cap = evaluate_clock_capability(
        [adj_ok],
        policy=chrony_only_policy,
        now_monotonic=110.0,
        expected_boot_id=BOOT_A,
    )
    assert unlisted_cap.status is ClockCapabilityStatus.UNHEALTHY
    assert unlisted_cap.reason == "provider_not_in_policy"

    # HEALTHY without observation still reports is_healthy=False
    assert ClockCapability(ClockCapabilityStatus.HEALTHY, "healthy", None).is_healthy is False


def test_t4_randomized_clock_degradation_properties() -> None:
    rng = random.Random(20261220)
    for idx in range(200):
        skew_limit = rng.uniform(0.05, 2.0)
        max_age = rng.uniform(5.0, 60.0)
        commit_margin = rng.uniform(0.1, 3.0)
        retry_max = rng.uniform(0.1, 3.0)
        ttl = int(math.ceil(2.0 * skew_limit + commit_margin + retry_max)) + 2
        policy = LeasePolicy(
            ttl_seconds=ttl,
            renew_interval_seconds=1.0,
            max_clock_skew_seconds=skew_limit,
            clock_observation_max_age_seconds=max_age,
            renewal_commit_margin_seconds=commit_margin,
            retry_initial_seconds=0.1,
            retry_max_seconds=retry_max,
            retry_jitter_ratio=0.2,
        )
        mono = rng.uniform(0.0, 100.0)
        age = rng.uniform(0.0, max_age * 1.5)
        now = mono + age
        lower = rng.uniform(-skew_limit * 1.5, skew_limit * 1.5)
        upper = lower + rng.uniform(0.0, skew_limit * 0.5)
        drift = rng.uniform(0.0, 1e-3)
        margin = rng.uniform(0.0, skew_limit * 0.2)
        boot = BOOT_A if idx % 5 != 0 else BOOT_B
        obs = _obs(
            f"r-{idx}",
            ClockProviderKind.CHRONY,
            lower=lower,
            upper=upper,
            drift=drift,
            margin=margin,
            mono=mono,
            boot_id=boot,
        )
        cap = evaluate_clock_capability([obs], policy=policy, now_monotonic=now, expected_boot_id=BOOT_A)
        mode = select_authority_mode(cap, is_post_launch=False)
        must_degrade = (boot != BOOT_A) or (age > max_age) or (obs.bound_at(now) > skew_limit)
        if must_degrade:
            assert cap.is_healthy is False
            assert mode is AuthorityMode.HOLDER_BOUND
        else:
            assert cap.is_healthy is True
            assert mode is AuthorityMode.BOUNDED_LEASE
        assert select_authority_mode(cap, is_post_launch=True) is AuthorityMode.HOLDER_BOUND


def test_lease_safety_deadzone_exact_boundaries_and_grid() -> None:
    # Exact boundary from 01-kernel.md Path 1 Scenario C
    t_holder_edge = parse_utc_strict("2026-12-20T12:01:59.200Z")
    t_deadzone_end = parse_utc_strict("2026-12-20T12:02:01.499Z")
    t_reclaim_edge = parse_utc_strict("2026-12-20T12:02:01.500Z")

    assert holder_safe_deadline(T0, 0.8) == t_holder_edge
    assert reclaim_allowed_at(T0, 0.8, 0.7) == t_reclaim_edge

    assert is_bounded_lease_current(T0, 0.8, now_utc=t_holder_edge - timedelta(milliseconds=1)) is True
    assert is_bounded_lease_current(T0, 0.8, now_utc=t_holder_edge) is False
    assert can_reclaim_prelaunch_lease(T0, 0.8, 0.7, now_utc=t_holder_edge) is False

    assert is_bounded_lease_current(T0, 0.8, now_utc=t_deadzone_end) is False
    assert can_reclaim_prelaunch_lease(T0, 0.8, 0.7, now_utc=t_deadzone_end) is False

    assert is_bounded_lease_current(T0, 0.8, now_utc=t_reclaim_edge) is False
    assert can_reclaim_prelaunch_lease(T0, 0.8, 0.7, now_utc=t_reclaim_edge) is True

    # Sub-microsecond positive bounds MUST round outward (never down to zero)
    assert holder_safe_deadline(T0, 0.2e-6) == T0 - timedelta(microseconds=1)
    assert holder_safe_deadline(T0, 0.2e-6) < T0
    assert reclaim_allowed_at(T0, 0.2e-6, 0.2e-6) == T0 + timedelta(microseconds=1)
    assert reclaim_allowed_at(T0, 0.2e-6, 0.2e-6) > T0
    assert is_bounded_lease_current(T0, 0.2e-6, now_utc=T0) is False
    assert can_reclaim_prelaunch_lease(T0, 0.2e-6, 0.2e-6, now_utc=T0) is False
    assert reclaim_allowed_at(T0, 0.6e-6, 0.6e-6) == T0 + timedelta(microseconds=2)
    assert reclaim_allowed_at(T0, 0.8e-6, 0.8e-6) == T0 + timedelta(microseconds=2)

    # Adjacent floats on either side of 75 us must preserve representable excess via shortest decimal
    base_75us = 75 / 1_000_000
    above_75us = math.nextafter(base_75us, math.inf)
    below_75us = math.nextafter(base_75us, -math.inf)
    assert holder_safe_deadline(T0, base_75us) == T0 - timedelta(microseconds=75)
    assert holder_safe_deadline(T0, above_75us) == T0 - timedelta(microseconds=76)
    assert holder_safe_deadline(T0, below_75us) == T0 - timedelta(microseconds=75)
    assert reclaim_allowed_at(T0, above_75us, 0.0) == T0 + timedelta(microseconds=76)
    assert reclaim_allowed_at(T0, below_75us, 0.0) == T0 + timedelta(microseconds=75)
    assert can_reclaim_prelaunch_lease(T0, above_75us, 0.0, now_utc=T0 + timedelta(microseconds=75)) is False
    assert can_reclaim_prelaunch_lease(T0, above_75us, 0.0, now_utc=T0 + timedelta(microseconds=76)) is True

    # Exact microsecond boundaries stay exact
    assert holder_safe_deadline(T0, 1e-6) == T0 - timedelta(microseconds=1)
    assert reclaim_allowed_at(T0, 1e-6, 2e-6) == T0 + timedelta(microseconds=3)
    assert holder_safe_deadline(T0, 0.0) == T0
    assert reclaim_allowed_at(T0, 0.0, 0.0) == T0

    # Grid property: NEVER both True for any (e_h, e_r, t)
    for e_h in (0.0, 0.001, 0.25, 0.8, 2.5):
        for e_r in (0.0, 0.001, 0.25, 0.7, 3.0):
            for offset in (-3.0, -e_h - 0.001, -e_h, 0.0, e_h + e_r - 0.001, e_h + e_r, 10.0):
                now = T0 + timedelta(seconds=offset)
                current = is_bounded_lease_current(T0, e_h, now_utc=now)
                reclaim = can_reclaim_prelaunch_lease(T0, e_h, e_r, now_utc=now)
                assert not (current and reclaim)


def test_lease_policy_static_invariants() -> None:
    default = LeasePolicy()
    assert default.lease_loss_action == "isolate"

    # Boundary equality must fail (strict >)
    with pytest.raises(ValidationError):
        LeasePolicy(
            ttl_seconds=12,
            renew_interval_seconds=2.0,
            max_clock_skew_seconds=1.0,
            renewal_commit_margin_seconds=5.0,
            retry_max_seconds=5.0,
        )
    # 13 > 12 passes
    LeasePolicy(
        ttl_seconds=13,
        renew_interval_seconds=2.0,
        max_clock_skew_seconds=1.0,
        renewal_commit_margin_seconds=5.0,
        retry_max_seconds=5.0,
    )

    invalid_kwargs: list[dict[str, object]] = [
        {"ttl_seconds": True},
        {"renew_interval_seconds": 0.0},
        {"renew_interval_seconds": 120.0},
        {"retry_initial_seconds": 0.0},
        {"retry_initial_seconds": 6.0, "retry_max_seconds": 5.0},
        {"retry_jitter_ratio": -0.01},
        {"retry_jitter_ratio": 1.01},
        {"max_clock_skew_seconds": -0.1},
        {"clock_observation_max_age_seconds": 0.0},
        {"renewal_commit_margin_seconds": -0.1},
        {"lease_loss_action": "kill"},
        {"clock_provider_priority": ()},
        {"clock_provider_priority": (ClockProviderKind.CHRONY, ClockProviderKind.CHRONY)},
        {"clock_provider_priority": [ClockProviderKind.CHRONY]},
        {"clock_provider_priority": ("chrony",)},
    ]
    for kwargs in invalid_kwargs:
        with pytest.raises(ValidationError):
            LeasePolicy(**kwargs)  # type: ignore[arg-type]


def test_compute_backoff_delay_and_advance_periodic_deadline() -> None:
    assert compute_backoff_delay(1, initial_seconds=0.5, max_seconds=4.0, jitter_ratio=0.0) == pytest.approx(0.5)
    assert compute_backoff_delay(3, initial_seconds=0.5, max_seconds=4.0, jitter_ratio=0.0) == pytest.approx(2.0)
    assert compute_backoff_delay(5, initial_seconds=0.5, max_seconds=4.0, jitter_ratio=0.0) == pytest.approx(4.0)
    assert compute_backoff_delay(
        10_000, initial_seconds=0.5, max_seconds=4.0, jitter_ratio=0.5, unit_sample=0.5
    ) == pytest.approx(4.0)

    low = compute_backoff_delay(2, initial_seconds=1.0, max_seconds=10.0, jitter_ratio=0.25, unit_sample=0.0)
    mid = compute_backoff_delay(2, initial_seconds=1.0, max_seconds=10.0, jitter_ratio=0.25, unit_sample=0.5)
    high = compute_backoff_delay(2, initial_seconds=1.0, max_seconds=10.0, jitter_ratio=0.25, unit_sample=1.0)
    assert low == pytest.approx(1.5)
    assert mid == pytest.approx(2.0)
    assert high == pytest.approx(2.5)
    assert compute_backoff_delay(1, initial_seconds=1.0, max_seconds=1.0, jitter_ratio=1.0, unit_sample=0.0) == 0.0

    for bad_kwargs in (
        {"failure_count": 0},
        {"failure_count": True},
        {"initial_seconds": 0.0},
        {"max_seconds": 0.2},
        {"jitter_ratio": 1.1},
        {"unit_sample": -0.01},
        {"unit_sample": 1.01},
        {"unit_sample": float("nan")},
    ):
        kwargs: dict[str, object] = {
            "failure_count": 1,
            "initial_seconds": 0.5,
            "max_seconds": 4.0,
            "jitter_ratio": 0.2,
            "unit_sample": 0.5,
        }
        kwargs.update(bad_kwargs)
        with pytest.raises(ValidationError):
            compute_backoff_delay(**kwargs)  # type: ignore[arg-type]

    assert advance_periodic_deadline(10.0, 5.0, 12.0) == (15.0, 0)
    assert advance_periodic_deadline(0.0, 10.0, 35.0) == (40.0, 3)

    # Extreme floating-point scales must always satisfy next_deadline > finished_at
    for sched, step, finished in (
        (1e12, 1e-6, 1e12),
        (1e12, 1e-12, 1e12),
        (1e15, 1e-3, 1e15 + 1.0),
        (1e16, 1e-9, 1e16),
    ):
        nxt, skipped = advance_periodic_deadline(sched, step, finished)
        assert math.isfinite(nxt)
        assert nxt > finished
        assert skipped >= 0

    # Non-finite quotient / extreme subnormal interval must preserve exact skipped count without OverflowError
    nxt_sub, skipped_sub = advance_periodic_deadline(0.0, 1e-320, 1.0)
    assert math.isfinite(nxt_sub)
    assert nxt_sub > 1.0
    assert type(skipped_sub) is int
    assert skipped_sub > 10**300
    for sched, step, finished in (
        (-1e308, 1.0, 1e308),
        (0.0, 1e-308, 1e100),
    ):
        nxt, skipped = advance_periodic_deadline(sched, step, finished)
        assert math.isfinite(nxt)
        assert nxt > finished
        assert type(skipped) is int
        assert skipped > 10**300

    for bad_args in ((0.0, 0.0, 1.0), (0.0, -1.0, 1.0), (0.0, float("inf"), 1.0), (float("nan"), 1.0, 1.0)):
        with pytest.raises(ValidationError):
            advance_periodic_deadline(*bad_args)


# ---------------------------------------------------------------------------
# T5: WorkBudget, BudgetReservation, AdaptiveBatchSizer, ResourceVector, Obligation
# ---------------------------------------------------------------------------


def test_work_budget_policy_rejects_invalid_limits() -> None:
    assert WorkBudgetPolicy().items_limit == 64
    invalid_kwargs: list[dict[str, object]] = [
        {"items_limit": 0},
        {"operations_limit": 0},
        {"bytes_limit": 0},
        {"soft_deadline_ms": 0},
        {"minimum_batch_size": 0},
        {"initial_batch_size": 0},
        {"growth_observations": 0},
        {"items_limit": -1},
        {"items_limit": True},
        {"minimum_batch_size": 5, "initial_batch_size": 4},
        {"initial_batch_size": 10, "items_limit": 8},
    ]
    for kwargs in invalid_kwargs:
        with pytest.raises(ValidationError):
            WorkBudgetPolicy(**kwargs)  # type: ignore[arg-type]


def test_work_budget_split_conservation_and_reservation_safety() -> None:
    now = [0]
    policy = WorkBudgetPolicy(
        items_limit=8, operations_limit=10, bytes_limit=100, soft_deadline_ms=50, initial_batch_size=2
    )
    b1 = WorkBudget(policy, clock_ns=lambda: now[0])
    b2 = WorkBudget(policy, clock_ns=lambda: now[0])

    r1 = b1.reserve(max_operations=6, max_bytes=60)
    assert isinstance(r1, BudgetReservation)
    assert r1.active is True
    assert b1.snapshot().operations_reserved == 6
    assert b1.snapshot().bytes_reserved == 60

    r2 = b1.split(r1, operations=2, bytes_amount=25)
    assert r1.operations == 4 and r1.bytes == 35
    assert r2.operations == 2 and r2.bytes == 25
    assert b1.snapshot().operations_reserved == 6
    assert b1.snapshot().bytes_reserved == 60

    # Splitting all or more operations fails
    with pytest.raises(InvariantViolationError):
        b1.split(r2, operations=2, bytes_amount=0)
    with pytest.raises(InvariantViolationError):
        b1.split(r2, operations=1, bytes_amount=26)

    # Over-commit rejected (both ops and bytes)
    with pytest.raises(InvariantViolationError):
        b1.commit(r2, actual_operations=3, actual_bytes=0)
    with pytest.raises(InvariantViolationError):
        b1.commit(r2, actual_operations=1, actual_bytes=26)

    # Cross-budget operations rejected
    with pytest.raises(InvariantViolationError):
        b2.commit(r2, actual_operations=1, actual_bytes=10)
    with pytest.raises(InvariantViolationError):
        b2.release(r2)
    with pytest.raises(InvariantViolationError):
        b2.split(r1, operations=1)

    # Valid commit releases remainder
    b1.commit(r2, actual_operations=1, actual_bytes=10)
    assert r2.active is False
    snap = b1.snapshot()
    assert snap.operations_consumed == 1 and snap.operations_reserved == 4
    assert snap.bytes_consumed == 10 and snap.bytes_reserved == 35

    # Double commit / release after commit rejected
    with pytest.raises(InvariantViolationError):
        b1.commit(r2, actual_operations=0, actual_bytes=0)
    with pytest.raises(InvariantViolationError):
        b1.release(r2)

    b1.release(r1)
    assert r1.active is False
    with pytest.raises(InvariantViolationError):
        b1.release(r1)


def test_work_budget_reservation_unforgeable_and_non_copyable() -> None:
    policy = WorkBudgetPolicy(items_limit=8, operations_limit=2, bytes_limit=100, soft_deadline_ms=50)
    b = WorkBudget(policy, clock_ns=lambda: 0)

    # Direct construction is rejected
    with pytest.raises(InvariantViolationError) as exc_info:
        BudgetReservation(b, 1, 0)
    assert exc_info.value.code == "unissued_reservation"
    with pytest.raises(InvariantViolationError) as exc_info:
        BudgetReservation(b, 1, 0, _token=object())
    assert exc_info.value.code == "unissued_reservation"

    # Forged instance bypassing __init__ is rejected by live identity tracking
    forged = object.__new__(BudgetReservation)
    forged._budget = b
    forged._operations = 1
    forged._bytes = 0
    forged._active = True
    with pytest.raises(InvariantViolationError) as exc_info:
        b.release(forged)
    assert exc_info.value.code == "unissued_reservation"
    with pytest.raises(InvariantViolationError) as exc_info:
        b.commit(forged, actual_operations=1)
    assert exc_info.value.code == "unissued_reservation"

    r1 = b.reserve(max_operations=1, max_bytes=10)
    r2 = b.reserve(max_operations=1, max_bytes=10)
    assert r1 is not None and r2 is not None
    assert b.reserve(max_operations=1) is None

    # Shallow and deep copies are rejected
    with pytest.raises(InvariantViolationError) as exc_info:
        copy.copy(r1)
    assert exc_info.value.code == "reservation_not_copyable"
    with pytest.raises(InvariantViolationError) as exc_info:
        copy.deepcopy(r1)
    assert exc_info.value.code == "reservation_not_copyable"

    # Even if released, third op cannot exceed limit while r2 stays live
    b.release(r1)
    assert b.snapshot().operations_reserved == 1
    assert b.reserve(max_operations=2) is None
    b.release(r2)
    assert b.snapshot().operations_reserved == 0
    assert b.snapshot().bytes_reserved == 0


def test_work_budget_first_overrun_exemption_and_admitted_context() -> None:
    now = [-1]
    policy = WorkBudgetPolicy(
        items_limit=4, operations_limit=10, bytes_limit=100, soft_deadline_ms=50, initial_batch_size=1
    )
    # Create started at t=0, then jump past soft deadline (50ms -> 80ms)
    b = WorkBudget(policy, clock_ns=lambda: 0 if now[0] == -1 else now[0])
    now[0] = 80_000_000

    assert b.can_admit(max_operations=1, allow_first_overrun=False) is False
    # can_admit is a pure read-only probe: does not mutate state or consume exemption
    assert b._state.exhaustion_reason is None
    assert b._state.deadline_overrun_ms == 0
    assert b._first_overrun_used is False
    assert b.snapshot().exhaustion_reason is ExhaustionReason.DEADLINE
    assert b.can_admit(max_operations=1, allow_first_overrun=True) is True
    assert b._first_overrun_used is False
    assert b._state.exhaustion_reason is None

    r = b.reserve(max_operations=2, max_bytes=20, allow_first_overrun=True)
    assert r is not None
    # While reserved (non-zero activity), a second overrun admission MUST fail
    assert b.reserve(max_operations=1, allow_first_overrun=True) is None
    b.commit(r, actual_operations=1, actual_bytes=5)
    # After consumption, overrun admission STILL fails
    assert b.reserve(max_operations=1, allow_first_overrun=True) is None
    snap = b.snapshot()
    assert snap.exhaustion_reason is ExhaustionReason.DEADLINE
    assert snap.deadline_overrun_ms == 30

    # Zero-cost commit MUST NOT re-arm allow_first_overrun
    now_zero = [-1]
    b_zero = WorkBudget(policy, clock_ns=lambda: 0 if now_zero[0] == -1 else now_zero[0])
    now_zero[0] = 80_000_000
    r_zero = b_zero.reserve(max_operations=2, max_bytes=20, allow_first_overrun=True)
    assert r_zero is not None
    b_zero.commit(r_zero, actual_operations=0, actual_bytes=0)
    assert b_zero.can_admit(max_operations=1, allow_first_overrun=True) is False
    assert b_zero.reserve(max_operations=1, allow_first_overrun=True) is None

    # Release MUST NOT re-arm allow_first_overrun
    now_rel = [-1]
    b_rel = WorkBudget(policy, clock_ns=lambda: 0 if now_rel[0] == -1 else now_rel[0])
    now_rel[0] = 80_000_000
    r_rel = b_rel.reserve(max_operations=2, max_bytes=20, allow_first_overrun=True)
    assert r_rel is not None
    b_rel.release(r_rel)
    assert b_rel.can_admit(max_operations=1, allow_first_overrun=True) is False
    assert b_rel.reserve(max_operations=1, allow_first_overrun=True) is None

    # Negative actuals raise InvariantViolationError; non-int/bool raise ValidationError
    b_neg = WorkBudget(policy, clock_ns=lambda: 0)
    r_neg = b_neg.reserve(max_operations=3, max_bytes=30)
    assert r_neg is not None
    with pytest.raises(InvariantViolationError):
        b_neg.commit(r_neg, actual_operations=-1, actual_bytes=0)
    with pytest.raises(InvariantViolationError):
        b_neg.commit(r_neg, actual_operations=0, actual_bytes=-1)
    for bad_val in (True, False, 1.0, "1"):
        with pytest.raises(ValidationError):
            b_neg.commit(r_neg, actual_operations=bad_val, actual_bytes=0)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            b_neg.commit(r_neg, actual_operations=0, actual_bytes=bad_val)  # type: ignore[arg-type]
    assert r_neg.active is True
    assert b_neg.snapshot().operations_reserved == 3
    b_neg.release(r_neg)

    # Fresh budget for admitted() context manager checks
    t = [0]
    b_ctx = WorkBudget(policy, clock_ns=lambda: t[0])
    with b_ctx.admitted(max_operations=4, max_bytes=40, charge=lambda: (2, 15)) as tok:
        assert tok is not None and tok.active
    assert b_ctx.snapshot().operations_consumed == 2
    assert b_ctx.snapshot().operations_reserved == 0
    assert b_ctx.snapshot().bytes_consumed == 15

    # Manual release inside admitted() skips auto-commit
    with b_ctx.admitted(max_operations=3, max_bytes=10, charge=lambda: (3, 10)) as tok2:
        assert tok2 is not None
        tok2.release()
    assert b_ctx.snapshot().operations_consumed == 2
    assert b_ctx.snapshot().operations_reserved == 0

    # Raising charge() settles conservatively with full reserved amount and zero leak
    def _boom() -> tuple[int, int]:
        raise RuntimeError("charge boom")

    with pytest.raises(RuntimeError, match="charge boom"):
        with b_ctx.admitted(max_operations=3, max_bytes=25, charge=_boom) as tok3:
            assert tok3 is not None and tok3.active
    assert tok3.active is False
    snap_boom = b_ctx.snapshot()
    assert snap_boom.operations_consumed == 5
    assert snap_boom.operations_reserved == 0
    assert snap_boom.bytes_consumed == 40
    assert snap_boom.bytes_reserved == 0

    # Invalid charge() return values settle conservatively with full reserved amount
    bad_policy = WorkBudgetPolicy(
        items_limit=16, operations_limit=20, bytes_limit=200, soft_deadline_ms=50, initial_batch_size=1
    )
    b_bad = WorkBudget(bad_policy, clock_ns=lambda: 0)
    for bad_measured, expected_exc in (
        ("bad", ValidationError),
        ((1,), ValidationError),
        ((1, 2, 3), ValidationError),
        ((-1, 0), InvariantViolationError),
        ((2, 0), InvariantViolationError),
        ((0, -1), InvariantViolationError),
        ((0, 11), InvariantViolationError),
        ((True, 0), ValidationError),
    ):
        before = b_bad.snapshot()
        with pytest.raises(expected_exc):
            with b_bad.admitted(max_operations=1, max_bytes=10, charge=lambda m=bad_measured: m) as tok_bad:  # type: ignore[arg-type,misc]
                assert tok_bad is not None
        assert tok_bad.active is False
        after = b_bad.snapshot()
        assert after.operations_reserved == 0
        assert after.bytes_reserved == 0
        assert after.operations_consumed == before.operations_consumed + 1
        assert after.bytes_consumed == before.bytes_consumed + 10


def test_t5_randomized_interleaved_budget_conservation() -> None:
    rng = random.Random(20261220)
    for _trial in range(50):
        now = [0]
        policy = WorkBudgetPolicy(
            items_limit=rng.randint(4, 20),
            operations_limit=rng.randint(10, 60),
            bytes_limit=rng.randint(100, 1000),
            soft_deadline_ms=rng.randint(5, 50),
            minimum_batch_size=1,
            initial_batch_size=1,
            growth_observations=2,
        )
        b = WorkBudget(policy, clock_ns=lambda: now[0])
        active: list[BudgetReservation] = []
        expected_ops_res = 0
        expected_bytes_res = 0

        for _step in range(120):
            op = rng.choice(("reserve", "split", "commit", "release", "item", "unreserved", "tick"))
            if op == "reserve":
                req_ops = rng.randint(1, 8)
                req_bts = rng.randint(0, 120)
                r = b.reserve(max_operations=req_ops, max_bytes=req_bts, allow_first_overrun=rng.random() < 0.3)
                if r is not None:
                    active.append(r)
                    expected_ops_res += req_ops
                    expected_bytes_res += req_bts
            elif op == "split" and active:
                parent = rng.choice(active)
                if parent.operations > 1:
                    child_ops = rng.randint(1, parent.operations - 1)
                    child_bts = rng.randint(0, parent.bytes)
                    child = b.split(parent, operations=child_ops, bytes_amount=child_bts)
                    active.append(child)
            elif op == "commit" and active:
                idx = rng.randrange(len(active))
                tok = active.pop(idx)
                act_ops = rng.randint(0, tok.operations)
                act_bts = rng.randint(0, tok.bytes)
                expected_ops_res -= tok.operations
                expected_bytes_res -= tok.bytes
                b.commit(tok, actual_operations=act_ops, actual_bytes=act_bts)
            elif op == "release" and active:
                idx = rng.randrange(len(active))
                tok = active.pop(idx)
                expected_ops_res -= tok.operations
                expected_bytes_res -= tok.bytes
                b.release(tok)
            elif op == "item":
                if b.snapshot().items_consumed < policy.items_limit:
                    b.consume_item()
                else:
                    with pytest.raises(InvariantViolationError):
                        b.consume_item()
            elif op == "unreserved":
                chg_ops = rng.randint(0, 5)
                chg_bts = rng.randint(0, 80)
                snap_before = b.snapshot()
                will_fit = (
                    snap_before.operations_consumed + snap_before.operations_reserved + chg_ops
                    <= policy.operations_limit
                    and snap_before.bytes_consumed + snap_before.bytes_reserved + chg_bts <= policy.bytes_limit
                )
                if will_fit:
                    b.charge_unreserved(operations=chg_ops, bytes_amount=chg_bts)
                else:
                    with pytest.raises(InvariantViolationError):
                        b.charge_unreserved(operations=chg_ops, bytes_amount=chg_bts)
            else:
                now[0] += rng.randint(0, 3_000_000)

            snap = b.snapshot()
            assert 0 <= snap.items_consumed <= policy.items_limit
            assert 0 <= snap.operations_consumed + snap.operations_reserved <= policy.operations_limit
            assert 0 <= snap.bytes_consumed + snap.bytes_reserved <= policy.bytes_limit
            assert snap.operations_reserved == expected_ops_res
            assert snap.bytes_reserved == expected_bytes_res
            assert sum(tok.operations for tok in active) == snap.operations_reserved
            assert sum(tok.bytes for tok in active) == snap.bytes_reserved
            assert len(b._live_reservations) == len(active)
            assert all(b._live_reservations.get(id(tok)) is tok for tok in active)


def test_adaptive_batch_sizer_resource_vector_and_obligation_step() -> None:
    policy = WorkBudgetPolicy(
        items_limit=8,
        operations_limit=64,
        bytes_limit=1024,
        soft_deadline_ms=10,
        minimum_batch_size=1,
        initial_batch_size=4,
        growth_observations=3,
    )
    sizer = AdaptiveBatchSizer(policy)
    assert sizer.batch_size == 4
    # Sudden slowdown (8ms/record -> target=1) halves/clamps quickly
    assert sizer.observe(8_000_000) == 1
    # Fast observations grow only after growth_observations streak
    assert sizer.observe(500_000) == 1
    assert sizer.observe(500_000) == 1
    assert sizer.observe(500_000) == 1  # EWMA still decaying
    for _ in range(12):
        sizer.observe(100_000)
    assert 2 <= sizer.batch_size <= policy.items_limit
    with pytest.raises(ValidationError):
        sizer.observe(0)
    with pytest.raises(ValidationError):
        sizer.observe(True)  # type: ignore[arg-type]

    # ResourceVector arithmetic and checked subtraction
    cap = ResourceVector(gpus=4, cpus=16)
    req = ResourceVector(gpus=2, cpus=8)
    assert req.fits_within(cap) is True
    assert (req + ResourceVector(gpus=1, cpus=2)) == ResourceVector(gpus=3, cpus=10)
    assert cap.subtract_checked(req) == ResourceVector(gpus=2, cpus=8)
    with pytest.raises(InvariantViolationError):
        cap.subtract_checked(ResourceVector(gpus=5, cpus=1))
    with pytest.raises(InvariantViolationError):
        cap.subtract_checked(ResourceVector(gpus=1, cpus=17))
    with pytest.raises(ValidationError):
        ResourceVector(gpus=True, cpus=0)  # type: ignore[arg-type]

    # ObligationKey and ObligationStepResult tail-proof invariants
    key = ObligationKey(
        obligation_id=OperationId("op-1"),
        generation=Generation(2),
        phase="scan",
        expected_cursor="c0",
        expected_cursor_digest=Digest("a" * 64),
        expected_progress_rev=Revision(3),
    )
    state = WorkBudget(policy, clock_ns=lambda: 0).snapshot()
    for terminal_progress in (ProgressScope.OUTBOX_DRAINED, ProgressScope.OBLIGATION_COMPLETE):
        with pytest.raises(InvariantViolationError) as exc_info:
            ObligationStepResult(
                key=key,
                next_cursor=None,
                progress=terminal_progress,
                wait=WaitScope.NONE,
                more=True,
                budget=state,
            )
        assert exc_info.value.code == "invalid_tail_proof"
        ok = ObligationStepResult(
            key=key,
            next_cursor=None,
            progress=terminal_progress,
            wait=WaitScope.NONE,
            more=False,
            budget=state,
        )
        assert ok.more is False

    inter = ObligationStepResult(
        key=key,
        next_cursor="c1",
        progress=ProgressScope.SHARED,
        wait=WaitScope.BUDGET_EXHAUSTED,
        more=True,
        budget=state,
    )
    assert inter.more is True
