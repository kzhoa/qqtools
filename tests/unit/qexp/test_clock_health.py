import pytest

from qqtools.plugins.qexp.infrastructure.clock import chrony_health
from qqtools.plugins.qexp.runtime.lease import LeasePolicy, decode_lease_policy


def test_chrony_health_rejects_large_offset() -> None:
    class Completed:
        returncode = 0
        stdout = (
            "System time     : 2.0 seconds slow of NTP time\n"
            "Root delay      : 0.1 seconds\n"
            "Root dispersion : 0.1 seconds\n"
            "Skew            : 0.01 ppm\n"
            "Leap status     : Normal\n"
        )

    result = chrony_health(LeasePolicy(), run=lambda *_args, **_kwargs: Completed())

    assert result == (False, "chrony_error_bound_exceeds_policy")


def test_lease_policy_accepts_current_clock_age_field_only():
    policy = decode_lease_policy({"lease_policy": {"clock_observation_max_age_seconds": 17}})
    assert policy.clock_observation_max_age_seconds == 17
    with pytest.raises(ValueError, match="unknown_setting"):
        decode_lease_policy({"lease_policy": {"unknown_setting": 17}})
