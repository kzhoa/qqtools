"""Idle decisions use explicit time and demand without machine or process fixtures."""

import pytest

from qqtools.plugins.qexp.agent.idle_job_interval import IdleInterval
from qqtools.plugins.qexp.agent.idle_job_observation import DemandObservation
from qqtools.plugins.qexp.agent.idle_job_policy import (
    ActionKind,
    ExactOwner,
    IdleObservation,
    OwnerObservation,
    PermitState,
    RetryState,
    SupervisorState,
    decide,
    stop_reason,
)


@pytest.mark.parametrize("check", [None, "observation_failed", "launch_handoff_pending", "demand_census_unknown"])
def test_immediate_reset_does_not_depend_on_optional_detail(check):
    assert stop_reason(DemandObservation("unknown", check), enabled=True) == "unknown_demand"


def idle_decision(interval, key, *, now, delay, launch_allowed, in_backoff):
    state = SupervisorState(interval, retry=RetryState(now + 1 if in_backoff else None))
    return decide(state, IdleObservation(key, now, now, delay, launch_allowed))


@pytest.mark.parametrize(
    ("key", "now", "allowed", "backoff", "action", "reason", "credit"),
    [
        ("a", 63.999, True, False, None, "idle_delay", 59.999),
        ("a", 64, True, False, ActionKind.PREPARE, "preparing", 60),
        ("a", 64, True, True, None, "backoff", 60),
        ("a", 64, False, False, None, "partition_scan_pending", 60),
        ("b", 64, True, True, None, "idle_delay", 0),
        ("b", 64, False, False, None, "partition_scan_pending", 0),
    ],
)
def test_preparation_needs_matching_credit_and_permission(key, now, allowed, backoff, action, reason, credit):
    decision = idle_decision(IdleInterval("a", 4), key, now=now, delay=60, launch_allowed=allowed, in_backoff=backoff)
    assert (decision.action.kind if decision.action else None, decision.reason) == (action, reason)
    assert decision.successor.interval.key == (key if allowed else "a")
    assert decision.successor.interval.elapsed(now) == pytest.approx(credit)
    assert (decision.successor.interval.since is not None) == (allowed or key == "a")


def test_zero_delay_still_requires_idle_and_launch_permission():
    assert stop_reason(DemandObservation("busy"), enabled=True) == "busy"
    assert stop_reason(DemandObservation("idle"), enabled=False) == "disabled"
    assert stop_reason(DemandObservation("invalid"), enabled=True) == "unknown_demand"
    for allowed in (False, True):
        decision = idle_decision(IdleInterval(), "a", now=0, delay=0, launch_allowed=allowed, in_backoff=True)
        assert (decision.action is not None and decision.action.kind is ActionKind.PREPARE) == allowed
        assert (decision.successor.interval.since is not None) == allowed


@pytest.mark.parametrize(
    ("phase", "permit", "allowed", "expected"),
    [
        ("prepared", PermitState.UNAVAILABLE, True, ActionKind.STOP),
        ("prepared", PermitState.UNAVAILABLE, False, ActionKind.STOP),
        ("prepared", PermitState.PENDING, False, ActionKind.CONTINUE),
        ("prepared", PermitState.PENDING, True, ActionKind.DELIVER_PERMIT),
        ("prepared", PermitState.SENT, True, ActionKind.CONTINUE),
        ("prepared", PermitState.SENT, False, ActionKind.STOP),
        ("launching", PermitState.SENT, False, ActionKind.STOP),
        ("running", PermitState.UNAVAILABLE, False, ActionKind.STOP),
        ("running", PermitState.UNAVAILABLE, True, ActionKind.CONTINUE),
        ("stopping", PermitState.UNAVAILABLE, False, ActionKind.CONTINUE),
        ("stopping", PermitState.SENT, False, ActionKind.STOP),
    ],
)
def test_owner_continuation_and_permit_requests(phase, permit, allowed, expected):
    identity = ExactOwner(2, "runtime", "boot", "job", 1, (0,), 1, 1, "time")
    owner = OwnerObservation(identity, phase, permit, ready=True)
    assert owner.continuation(launch_allowed=allowed) is expected
