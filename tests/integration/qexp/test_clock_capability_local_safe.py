from __future__ import annotations

from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.infrastructure.clock import ClockCapability, ClockObservation
from qqtools.plugins.qexp.runtime.lease import LeasePolicy, clock_capability
from qqtools.plugins.qexp.runtime.tasks import load_task
from tests.helpers.qexp.scheduling import authorize_launch, claim_task

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _observation(provider: str, lower: float, upper: float) -> ClockObservation:
    return ClockObservation(
        observation_id=f"{provider}-observation",
        provider=provider,
        observed_at="2026-08-06T00:00:00Z",
        monotonic_observed_at=1.0,
        boot_id="test-boot",
        lower_error_seconds=lower,
        upper_error_seconds=upper,
        max_drift_rate=0.0,
        provider_margin_seconds=0.0,
    )


def test_conflicting_provider_intervals_fail_closed(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    monkeypatch.setattr(
        "qqtools.plugins.qexp.runtime.lease._provider_observations",
        lambda _policy: ([_observation("chrony", -0.2, 0.2), _observation("linux_adjtimex", 0.5, 0.7)], []),
    )
    monkeypatch.setattr("qqtools.plugins.qexp.runtime.lease._boot_id", lambda: "test-boot")
    capability = clock_capability(cfg, LeasePolicy(clock_provider_margin_seconds=0.0))
    assert capability.status == "unhealthy"
    assert capability.reason == "provider_conflict"


def test_unqualified_clock_creates_holder_bound_claim(tmp_path: Path, monkeypatch):
    cfg = init_shared_root(tmp_path / ".qexp", "g1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "ok"])
    monkeypatch.setattr(
        "tests.helpers.qexp.scheduling.clock_capability",
        lambda *_args: ClockCapability("unavailable", "no_qualified_provider"),
    )
    attempt = claim_task(cfg, task.task_id, [0])
    assert attempt is not None
    assert attempt.authority_mode == "holder_bound"
    assert attempt.lease["expires_at"] is None
    assert authorize_launch(cfg, task.task_id, attempt.attempt_id, attempt.current_fencing_token)
    claim = load_task(cfg, task.task_id).claim_control["active_claim"]
    assert claim["authority_mode"] == "holder_bound"
    assert claim["lease_expires_at"] is None
