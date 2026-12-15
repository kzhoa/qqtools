"""Bounded event sequences against an independent credit and effect oracle."""

from dataclasses import replace
from itertools import product
from random import Random

import pytest

from qqtools.plugins.qexp.agent.idle_job_interval import IdleInterval
from qqtools.plugins.qexp.agent.idle_job_policy import (
    AbsentOwner,
    ActionKind,
    Decision,
    EffectOutcome,
    EffectStatus,
    ExactOwner,
    IdleObservation,
    IntervalReset,
    OwnerObservation,
    PendingStop,
    PermitState,
    ReleaseObservation,
    RetryState,
    StopObservation,
    SupervisorState,
    UnobservedOwner,
    abandon,
    decide,
    interrupt,
    record_preparation_failure,
    record_terminal_exit,
    settle,
)

OWNER = ExactOwner(2, "runtime", "boot", "a", 1, (0,), 1, 1, "time")
OTHER = replace(OWNER, instance_id="b")


def idle(now, *, delay=60, owner=None):
    return IdleObservation("key", now, now, delay, True, owner=owner)


def gap(reason):
    return StopObservation(PendingStop(reason, None), AbsentOwner())


@pytest.mark.parametrize("reason", ["busy", "unknown_demand"])
@pytest.mark.parametrize("now", [10, 60, 61])
def test_interruption_requires_a_full_new_delay(reason, now):
    state = decide(SupervisorState(), idle(0)).successor
    step = decide(state, gap(reason))
    assert step.interval_reset == IntervalReset(state.interval, reason)
    assert step.successor.interval.since is None
    assert step.action.kind is ActionKind.STOP
    cleared = settle(step.successor, step, EffectOutcome(step.action, EffectStatus.SUCCEEDED))
    resumed = decide(cleared, idle(now))
    assert resumed.action is None
    assert resumed.successor.interval.since == now
    assert decide(resumed.successor, idle(now + 59)).action is None
    assert decide(resumed.successor, idle(now + 60)).action.kind is ActionKind.PREPARE


def check_replay(before, after, trace):
    assert after is before, trace


def test_oracles_detect_stale_credit_and_duplicate_effects():
    with pytest.raises(AssertionError):
        run_trace(["idle", "error", "idle"], None, invalidate=lambda state: state)
    with pytest.raises(AssertionError):
        run_owner_trace(
            ["ready", "busy", "replay"],
            None,
            replay=lambda state, decision, outcome: settle(decision.successor, decision, outcome),
        )


def run_trace(events, seed, invalidate=interrupt):
    state = SupervisorState()
    credit = None
    for index, event in enumerate(events):
        prefix = (seed, events[: index + 1])
        now = index * 5
        if credit is not None:
            credit += 5
        if event == "error":
            state = invalidate(state)
            credit = None
        elif event == "idle":
            credit = 0 if credit is None else credit
            decision = decide(state, idle(now))
            assert (decision.action is not None) == (credit >= 60), prefix
            state = decision.successor
            if decision.action is not None:
                assert decision.action.kind is ActionKind.PREPARE
                state = interrupt(state)
                credit = None
        else:
            credit = None
            decision = decide(state, gap(event))
            state = decision.successor
            if decision.action is not None:
                assert decision.action.kind is ActionKind.STOP, prefix
                state = settle(state, decision, EffectOutcome(decision.action, EffectStatus.SUCCEEDED))
        actual = state.interval.elapsed(now) if state.interval.since is not None else None
        assert actual == credit, prefix


def test_every_countdown_prefix_against_accumulated_time():
    events = ("idle", "error", "busy", "unknown_demand")
    for trace in product(events, repeat=5):
        run_trace(trace, None)
    for seed in range(32):
        run_trace(Random(seed).choices(events, weights=[10, 1, 2, 2], k=128), seed)


@pytest.mark.parametrize("target", [AbsentOwner(), OWNER])
@pytest.mark.parametrize("failures", list(product((EffectStatus.FAILED, EffectStatus.UNCERTAIN), repeat=3)))
def test_stop_survives_failures_without_retargeting(target, failures):
    state = SupervisorState()
    stop = PendingStop("busy", None, target)
    for status in failures:
        decision = decide(state, StopObservation(stop, target))
        assert decision.action.kind is ActionKind.STOP
        state = settle(
            decision.successor, decision, EffectOutcome(decision.action, status, OWNER if target == OWNER else None)
        )
        assert state.pending_stop == stop
        assert decide(state, idle(0, delay=0)).action is None
    changed = decide(state, StopObservation(stop, OTHER))
    assert changed.action is None
    assert changed.successor.pending_stop is None


def test_outcomes_are_single_use_even_after_identical_requests():
    first = decide(SupervisorState(), idle(0, delay=0))
    second = decide(interrupt(first.successor), idle(0, delay=0))
    stale = EffectOutcome(first.action, EffectStatus.SUCCEEDED, OWNER)
    state = second.successor
    check_replay(state, settle(state, first, stale), "older preparation")
    for kind in (ActionKind.PREPARE, ActionKind.SPAWN, ActionKind.VERIFY_SPAWN):
        action = state.pending_action
        assert action.kind is kind
        decision = Decision(state, action, "preparing")
        outcome = EffectOutcome(action, EffectStatus.SUCCEEDED, OWNER)
        if kind is not ActionKind.PREPARE:
            check_replay(state, settle(state, decision, replace(outcome, owner=OTHER)), kind)
        state = settle(state, decision, outcome)
        check_replay(state, settle(state, decision, outcome), kind)
    assert state.pending_action is None


@pytest.mark.parametrize("status", list(EffectStatus))
def test_permit_and_release_require_current_evidence(status):
    state = decide(SupervisorState(), idle(0)).successor
    owner = OwnerObservation(OWNER, "prepared", PermitState.PENDING, ready=True)
    decision = decide(state, idle(60, owner=owner))
    assert decision.action.kind is ActionKind.DELIVER_PERMIT
    outcome = EffectOutcome(decision.action, status, OWNER)
    state = settle(decision.successor, decision, outcome)
    check_replay(state, settle(state, decision, outcome), status)
    if status is not EffectStatus.SUCCEEDED:
        assert state.interval.since is None
    assert decide(state, ReleaseObservation(owner)).action is None
    release = decide(state, ReleaseObservation(replace(owner, process_absent=True)))
    assert release.action.kind is ActionKind.RELEASE
    check_replay(
        release.successor, settle(release.successor, release, EffectOutcome(release.action, status, OTHER)), status
    )


@pytest.mark.parametrize("failure", [EffectStatus.FAILED, EffectStatus.REJECTED, EffectStatus.UNCERTAIN])
def test_failures_at_each_effect_boundary_lose_credit_and_reject_late_success(failure):
    credited = decide(SupervisorState(), idle(0)).successor
    owner = OwnerObservation(OWNER, "running")
    prepared = replace(owner, phase="prepared", permit=PermitState.PENDING, ready=True)
    decisions = [
        decide(credited, idle(60)),
        decide(credited, idle(60, owner=owner)),
        decide(credited, idle(60, owner=prepared)),
        decide(credited, StopObservation(PendingStop("busy", None), OWNER)),
        decide(credited, ReleaseObservation(replace(owner, process_absent=True))),
    ]
    state = decisions[0].successor
    for _ in range(2):
        decision = Decision(state, state.pending_action, "preparing")
        state = settle(state, decision, EffectOutcome(decision.action, EffectStatus.SUCCEEDED, OWNER))
        decisions.append(Decision(state, state.pending_action, "preparing"))
    assert {d.action.kind for d in decisions} == set(ActionKind)
    for decision in decisions:
        pending = decision.successor
        action = decision.action
        assert decide(pending, idle(100)).action is None
        outcome = EffectOutcome(action, failure, OWNER)
        failed = settle(pending, decision, outcome)
        assert failed.pending_action is None
        assert failed.interval.since is None
        late = replace(outcome, status=EffectStatus.SUCCEEDED)
        for current in (failed, interrupt(pending), interrupt(failed)):
            check_replay(current, settle(current, decision, late), (action.kind, failure))


def test_absent_target_cannot_accept_another_owners_stop_receipt():
    decision = decide(SupervisorState(), StopObservation(PendingStop("busy", None), AbsentOwner()))
    state = decision.successor
    assert settle(state, decision, EffectOutcome(decision.action, EffectStatus.SUCCEEDED, OTHER)) is state


def run_owner_trace(events, seed, replay=settle):
    """A prepared resource reports its remaining endpoint independently of policy."""
    state = decide(SupervisorState(), idle(0)).successor
    owner = OWNER
    pending = None
    consumed = False
    receipts = []
    for index, event in enumerate(events):
        prefix = (seed, events[: index + 1])
        if event == "replace":
            owner = replace(owner, instance_id=f"new-{index}")
            consumed = False
        elif event in {"replay", "late"} and receipts:
            decision, outcome = receipts[0 if event == "late" else -1]
            check_replay(state, replay(state, decision, outcome), prefix)
        elif event in {"busy", "fail"} or pending is not None:
            stop = PendingStop("busy", None, owner)
            decision = decide(state, StopObservation(stop, owner))
            if pending is not None and pending != owner:
                assert decision.action is None, prefix
                pending = None
                state = decision.successor
            else:
                assert decision.action.kind is ActionKind.STOP and decision.action.target == owner, prefix
                failed = event == "fail"
                pending = owner if failed else None
                status = EffectStatus.UNCERTAIN if failed else EffectStatus.SUCCEEDED
                outcome = EffectOutcome(decision.action, status, owner)
                state = settle(decision.successor, decision, outcome)
                receipts.append((decision, outcome))
                consumed = True
        else:
            # Controller passes the independently observed socket state each turn.
            prepared = OwnerObservation(
                owner, "prepared", PermitState.SENT if consumed else PermitState.PENDING, ready=event == "ready"
            )
            decision = decide(state, idle(index + 1, owner=prepared))
            deliver = event == "ready" and not consumed
            assert decision.action.kind is (ActionKind.DELIVER_PERMIT if deliver else ActionKind.CONTINUE), prefix
            assert decision.action.target == owner, prefix
            outcome = EffectOutcome(decision.action, EffectStatus.SUCCEEDED, owner)
            state = settle(decision.successor, decision, outcome)
            receipts.append((decision, outcome))
            consumed |= deliver
        assert state.pending_action is None, prefix
        assert (state.pending_stop.target if state.pending_stop else None) == pending, prefix
        if pending is not None:
            assert decide(state, idle(index + 1, delay=0)).action is None, prefix


def test_generated_owner_receipts_and_permit_consumption():
    events = ("ready", "wait", "busy", "fail", "replace", "replay", "late")
    for trace in product(events, repeat=3):
        run_owner_trace(trace, None)
    for seed in range(32):
        run_owner_trace(Random(seed).choices(events, k=128), seed)


def test_backoff_survives_repeated_interruptions_but_expires_at_equality():
    initial = decide(SupervisorState(), idle(0)).successor
    for trace in product(("interrupt", "stop", "retry"), repeat=4):
        state = replace(initial, retry=RetryState(at=4, failures=1))
        for now, event in enumerate(trace):
            if event == "interrupt":
                state = interrupt(state)
            elif event == "stop":
                decision = decide(state, StopObservation(PendingStop("busy", None), AbsentOwner()))
                state = settle(decision.successor, decision, EffectOutcome(decision.action, EffectStatus.SUCCEEDED))
            else:
                decision = decide(state, idle(now, delay=0))
                assert decision.reason == "backoff", trace[: now + 1]
                state = decision.successor
            assert state.retry == RetryState(4, 1), trace[: now + 1]
        assert decide(state, idle(4, delay=0)).action.kind is ActionKind.PREPARE


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("stopped", [False, True])
def test_first_exit_after_revocation_keeps_launch_key(deferred, stopped):
    previous = decide(SupervisorState(), idle(0)).successor
    current = interrupt(previous)
    stop = PendingStop("busy", None)
    assert current.interval == IdleInterval("key")
    if deferred:
        blocked = decide(
            current,
            StopObservation(stop, UnobservedOwner(), reconciliation_error="ownership_reconciliation_failed"),
            previous=previous,
        )
        assert blocked.action is None
        assert blocked.interval_reset == IntervalReset(previous.interval, "busy")
        previous = blocked.successor
        current = interrupt(previous)
    owner = OwnerObservation(OWNER, "running", process_absent=True)
    release = decide(current, ReleaseObservation(owner))
    accounted = record_terminal_exit(
        release.successor, OWNER, receipt_matches=False, stopped=stopped, successful=False, wall_time=100
    )
    assert accounted.interval == IdleInterval("key")
    assert accounted.retry == (RetryState() if stopped else RetryState(101, 1))
    current = settle(accounted, release, EffectOutcome(release.action, EffectStatus.SUCCEEDED, OWNER))
    busy = decide(current, StopObservation(stop, AbsentOwner()), previous=previous)
    current = settle(busy.successor, busy, EffectOutcome(busy.action, EffectStatus.SUCCEEDED))
    assert current.interval == IdleInterval("key")
    assert current.pending_stop is None
    restarted = SupervisorState(interval=IdleInterval(current.interval.key), retry=current.retry)
    for state in (current, restarted):
        still_waiting = decide(state, idle(100, delay=0))
        assert still_waiting.reason == ("preparing" if stopped else "backoff")
        assert still_waiting.persist_interval
        assert decide(state, idle(101, delay=0)).action.kind is ActionKind.PREPARE
        changed = decide(state, replace(idle(100, delay=0), key="different"))
        assert changed.action.kind is ActionKind.PREPARE
        assert changed.successor.retry == RetryState()


def test_terminal_accounting_matches_the_release_and_reuses_failed_persistence():
    stop = PendingStop("busy", "busy", OWNER)
    state = SupervisorState(interval=IdleInterval("key"), pending_stop=stop, retry=RetryState(None, 2))
    release = ReleaseObservation(OwnerObservation(OWNER, "stopping", process_absent=True))
    decision = decide(state, release)
    pending = decision.successor
    facts = dict(receipt_matches=False, stopped=False, successful=False, wall_time=100)
    assert record_terminal_exit(state, OWNER, **facts) is state
    assert record_terminal_exit(pending, OTHER, **facts) is pending
    accounted = record_terminal_exit(pending, OWNER, **facts)
    assert accounted.retry == RetryState(104, 3)
    failed = settle(accounted, decision, EffectOutcome(decision.action, EffectStatus.FAILED, OWNER))
    assert failed.pending_stop == stop
    assert failed.interval == IdleInterval("key")
    retry = decide(failed, release)
    replayed = record_terminal_exit(
        retry.successor, OWNER, receipt_matches=True, stopped=False, successful=False, wall_time=200
    )
    assert replayed is retry.successor
    assert replayed.retry == accounted.retry
    released = settle(replayed, retry, EffectOutcome(retry.action, EffectStatus.SUCCEEDED, OWNER))
    assert released.pending_stop is None
    assert settle(released, retry, EffectOutcome(retry.action, EffectStatus.SUCCEEDED, OWNER)) is released
    success = record_terminal_exit(pending, OWNER, receipt_matches=False, stopped=False, successful=True, wall_time=100)
    assert success.retry == RetryState(101)


def test_preparation_failure_clears_only_a_stop_for_the_failed_preparation():
    state = SupervisorState(interval=IdleInterval("key", 10), pending_stop=PendingStop("busy", None, OWNER))
    failed = record_preparation_failure(state, owner=OWNER, wall_time=100)
    assert failed.interval == IdleInterval("key")
    assert failed.pending_stop is None
    assert failed.retry == RetryState(101, 1)
    assert record_preparation_failure(state, owner=OTHER, wall_time=100).pending_stop == state.pending_stop


def test_required_write_precedes_credit_and_is_independent_of_display_reason():
    current = SupervisorState()
    proposed = decide(current, idle(0))
    assert proposed.reason == "idle_delay"
    assert proposed.persist_interval
    assert proposed.successor.interval.since == 0
    assert current.interval.since is None

    previous = proposed.successor
    interrupted = interrupt(previous)
    rejected = decide(interrupted, replace(idle(10), local_reason=proposed.reason), previous=previous)
    assert rejected.reason == proposed.reason
    assert not rejected.persist_interval
    assert rejected.interval_reset == IntervalReset(previous.interval, "idle_delay")
    assert rejected.successor.interval.since is None

    failed = abandon(current, previous=proposed.successor, check="observation_failed")
    assert failed.successor.interval.since is None
    later = decide(failed.successor, idle(61))
    assert later.action is None
    assert later.successor.interval.elapsed(61) == 0


def test_unverified_partition_key_cannot_rescope_backoff():
    previous = SupervisorState(interval=IdleInterval("key", 0), retry=RetryState(110, 1))
    pending = decide(
        interrupt(previous), replace(idle(100, delay=0), key="changed", launch_allowed=False), previous=previous
    )
    assert pending.action is None
    assert not pending.persist_interval
    assert pending.successor.interval == IdleInterval("key")
    assert pending.interval_reset == IntervalReset(previous.interval, "observation_changed", "changed")
    assert decide(pending.successor, idle(100, delay=0)).reason == "backoff"
    changed = decide(pending.successor, replace(idle(100, delay=0), key="changed"))
    assert changed.action.kind is ActionKind.PREPARE
    assert changed.successor.retry == RetryState()


@pytest.mark.parametrize("target", [AbsentOwner(), OWNER])
def test_reconciliation_does_not_redirect_a_deferred_stop(target):
    stop = PendingStop("busy", None, target)
    previous = SupervisorState(interval=IdleInterval("key", 0), pending_stop=stop)
    current = replace(interrupt(previous), retry=RetryState(101, 1))
    decision = decide(current, StopObservation(stop, OTHER), previous=previous)
    assert decision.action is None
    assert decision.reason == "ownership_changed"
    assert decision.successor.pending_stop is None
    assert decision.successor.retry == current.retry
    assert decision.interval_reset == IntervalReset(previous.interval, "ownership_changed")


def test_reconciled_absence_can_resume_idle_without_restoring_stopped_credit():
    stop = PendingStop("unknown_demand", None, OWNER)
    previous = decide(SupervisorState(), idle(0)).successor
    current = replace(interrupt(previous), retry=RetryState(101, 1))
    observed = StopObservation(stop, AbsentOwner(), resume_if_unowned=True)
    decision = decide(current, observed, previous=previous)
    assert decision.resume_idle
    assert decision.action is None
    assert decision.successor == current
    assert decision.interval_reset == IntervalReset(previous.interval, "unknown_demand")
    continued = decide(decision.successor, idle(10))
    assert continued.successor.interval.since == 10
    assert continued.successor.retry == current.retry


def test_shutdown_can_request_a_stop_for_the_current_owner():
    state = SupervisorState(pending_stop=PendingStop("busy", None, OWNER))
    shutdown = PendingStop("agent_stop", None, OTHER)
    decision = decide(state, StopObservation(shutdown, OTHER, replace_pending=True))
    assert decision.action.kind is ActionKind.STOP
    assert decision.action.target == OTHER
    assert decision.successor.pending_stop == shutdown


def test_terminal_absence_cannot_preserve_prior_running_credit():
    previous = decide(SupervisorState(), idle(0)).successor
    current = interrupt(previous)
    observation = replace(gap("unknown_demand"), reconciled_exit=True)
    decision = decide(current, observation, previous=previous)
    assert decision.action.kind is ActionKind.STOP
    assert decision.successor.interval == IdleInterval("key")
    assert decision.interval_reset == IntervalReset(previous.interval, "unknown_demand")
