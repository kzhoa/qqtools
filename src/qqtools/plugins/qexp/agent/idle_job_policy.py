"""Pure countdown and preparation policy. No decision here authorizes a command."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum, auto
from typing import Any

from .idle_job_interval import IdleInterval
from .idle_job_observation import DemandObservation

MAX_IDLE_JOB_FAILURE_BACKOFF_SECONDS = 60.0
NORMAL_EXIT_RETRY_SECONDS = 1.0


def stop_reason(observation: DemandObservation, *, enabled: bool) -> str | None:
    if not enabled:
        return "disabled"
    if observation.demand == "idle":
        return None
    return "busy" if observation.demand == "busy" else "unknown_demand"


class PermitState(Enum):
    UNAVAILABLE = auto()
    PENDING = auto()
    SENT = auto()


class EffectStatus(Enum):
    SUCCEEDED = auto()
    REJECTED = auto()
    FAILED = auto()
    UNCERTAIN = auto()


@dataclass(frozen=True, slots=True)
class UnobservedOwner:
    """Reconciliation has yet to identify the owner."""


@dataclass(frozen=True, slots=True)
class AbsentOwner:
    """Reconciliation observed that there was no owner."""


@dataclass(frozen=True, slots=True)
class ExactOwner:
    """Durable identity, excluding the mutable phase."""

    version: int
    runtime_id: str
    boot_id: str
    instance_id: str
    config_revision: int
    gpu_ids: tuple[int, ...]
    parent_pid: int
    parent_start_ticks: int
    created_at: str

    @classmethod
    def from_record(cls, owner: Mapping[str, Any]) -> ExactOwner:
        return cls(
            owner["version"],
            owner["runtime_id"],
            owner["boot_id"],
            owner["instance_id"],
            owner["config_revision"],
            tuple(owner["gpu_ids"]),
            owner["parent_pid"],
            owner["parent_start_ticks"],
            owner["created_at"],
        )


StopTarget = UnobservedOwner | AbsentOwner | ExactOwner


@dataclass(frozen=True, slots=True)
class PendingStop:
    reason: str
    check: str | None
    target: StopTarget = UnobservedOwner()

    def observed(self, target: StopTarget) -> PendingStop:
        if isinstance(self.target, UnobservedOwner):
            return replace(self, target=target)
        return self


@dataclass(frozen=True, slots=True)
class RetryState:
    at: float | None = None
    failures: int = 0

    def failed(self, wall_time: float) -> RetryState:
        delay = min(2.0 ** min(self.failures, 6), MAX_IDLE_JOB_FAILURE_BACKOFF_SECONDS)
        return RetryState(wall_time + delay, self.failures + 1)

    def exited(self, *, stopped: bool, successful: bool, wall_time: float | None) -> RetryState:
        if stopped:
            return replace(self, at=None)
        assert wall_time is not None
        if successful:
            return RetryState(wall_time + NORMAL_EXIT_RETRY_SECONDS)
        return self.failed(wall_time)


class ActionKind(Enum):
    PREPARE = auto()
    SPAWN = auto()
    VERIFY_SPAWN = auto()
    CONTINUE = auto()
    DELIVER_PERMIT = auto()
    STOP = auto()
    RELEASE = auto()


@dataclass(frozen=True, slots=True, eq=False)
class Action:
    kind: ActionKind
    target: StopTarget


@dataclass(frozen=True, slots=True)
class SupervisorState:
    interval: IdleInterval = IdleInterval()
    handoff_revision: int | None = None
    pending_stop: PendingStop | None = None
    retry: RetryState = RetryState()
    pending_action: Action | None = None


@dataclass(frozen=True, slots=True)
class OwnerObservation:
    identity: ExactOwner
    phase: str
    permit: PermitState = PermitState.UNAVAILABLE
    ready: bool = False
    process_absent: bool = False

    def continuation(self, *, launch_allowed: bool) -> ActionKind:
        if self.phase == "prepared":
            if self.permit is PermitState.UNAVAILABLE:
                return ActionKind.STOP
            if self.permit is PermitState.PENDING:
                return ActionKind.DELIVER_PERMIT if launch_allowed and self.ready else ActionKind.CONTINUE
        if not launch_allowed and (self.phase != "stopping" or self.permit is PermitState.SENT):
            return ActionKind.STOP
        return ActionKind.CONTINUE


@dataclass(frozen=True, slots=True)
class IdleObservation:
    key: str
    monotonic_time: float
    wall_time: float
    delay: float
    launch_allowed: bool
    handoff_revision: int | None = None
    owner: OwnerObservation | None = None
    local_reason: str | None = None


@dataclass(frozen=True, slots=True)
class StopObservation:
    stop: PendingStop
    target: StopTarget
    resume_if_unowned: bool = False
    reconciliation_error: str | None = None
    replace_pending: bool = False
    reconciled_exit: bool = False


@dataclass(frozen=True, slots=True)
class ReleaseObservation:
    owner: OwnerObservation


SupervisorObservation = IdleObservation | StopObservation | ReleaseObservation


@dataclass(frozen=True, slots=True)
class IntervalReset:
    interval: IdleInterval
    check: str
    replacement_key: str | None = None


@dataclass(frozen=True, slots=True, eq=False)
class Decision:
    successor: SupervisorState
    action: Action | None
    reason: str
    persist_interval: bool = False
    interval_reset: IntervalReset | None = None
    resume_idle: bool = False


@dataclass(frozen=True, slots=True)
class EffectOutcome:
    action: Action
    status: EffectStatus
    owner: ExactOwner | None = None


def interrupt(state: SupervisorState, *, stop: PendingStop | None = None) -> SupervisorState:
    """Invalidate transient authority while retaining the retry scope and stop obligations."""
    if stop is not None and isinstance(stop.target, UnobservedOwner) and state.pending_action is not None:
        stop = stop.observed(state.pending_action.target)
    return SupervisorState(
        interval=IdleInterval(state.interval.key),
        pending_stop=state.pending_stop or stop,
        retry=state.retry,
    )


def _request(state: SupervisorState, kind: ActionKind, target: StopTarget, reason: str) -> Decision:
    action = Action(kind, target)
    return Decision(replace(state, pending_action=action), action, reason)


def _reset(interval: IdleInterval, check: str, replacement_key: str | None = None) -> IntervalReset | None:
    if interval.since is None:
        return None
    return IntervalReset(interval, check, replacement_key if replacement_key != interval.key else None)


def abandon(
    state: SupervisorState, *, check: str, previous: SupervisorState | None = None, stop: PendingStop | None = None
) -> Decision:
    """Discard credit after a failed observation and keep outstanding responsibility."""
    return Decision(
        interrupt(state, stop=stop), None, check, interval_reset=_reset((previous or state).interval, check)
    )


def _decide_stop(state: SupervisorState, prior: SupervisorState, observation: StopObservation) -> Decision:
    pending = None if observation.replace_pending else state.pending_stop
    stop = pending or observation.stop
    target = observation.target
    current = interrupt(state)
    check = stop.check or stop.reason
    target_changed = isinstance(target, ExactOwner) or (
        isinstance(target, AbsentOwner) and observation.reconciliation_error is not None
    )
    if target_changed and not isinstance(stop.target, UnobservedOwner) and stop.target != target:
        reason = "ownership_changed"
        return Decision(
            replace(current, pending_stop=None), None, reason, interval_reset=_reset(prior.interval, reason)
        )
    if observation.reconciliation_error is not None or isinstance(target, UnobservedOwner):
        reason = observation.reconciliation_error or "ownership_reconciliation_failed"
        return Decision(
            replace(current, pending_stop=stop.observed(target)),
            None,
            reason,
            interval_reset=_reset(prior.interval, check),
        )
    previous_stop = None if observation.replace_pending else prior.pending_stop
    discharged = isinstance(target, AbsentOwner) and (
        observation.reconciled_exit
        or previous_stop is not None
        or pending is not None
        or isinstance(stop.target, ExactOwner)
    )
    if discharged:
        if observation.resume_if_unowned:
            return Decision(
                replace(current, pending_stop=None),
                None,
                stop.reason,
                interval_reset=_reset(prior.interval, check),
                resume_idle=True,
            )
        stop = replace(observation.stop, target=target)
        check = stop.check or stop.reason
    decision = _request(replace(current, pending_stop=stop.observed(target)), ActionKind.STOP, target, stop.reason)
    return replace(decision, interval_reset=_reset(prior.interval, check))


def decide(
    state: SupervisorState, observation: SupervisorObservation, *, previous: SupervisorState | None = None
) -> Decision:
    """Combine a prior eligible snapshot with the current reconciled state."""
    if state.pending_action is not None:
        return Decision(state, None, "action_pending")
    prior = state if previous is None else previous
    if isinstance(observation, ReleaseObservation):
        owner = observation.owner
        if not owner.process_absent:
            return Decision(state, None, "cleanup_uncertain")
        return _request(interrupt(state), ActionKind.RELEASE, owner.identity, "release")
    if isinstance(observation, StopObservation):
        return _decide_stop(state, prior, observation)

    if state.pending_stop is not None:
        return Decision(state, None, "stop_pending")
    owner = observation.owner
    if observation.local_reason is not None:
        reason = observation.local_reason
        if owner is not None and reason != "stopping":
            stop = PendingStop(reason, None, owner.identity)
            decision = _decide_stop(state, prior, StopObservation(stop, owner.identity))
        else:
            decision = Decision(interrupt(state), None, reason)
        return replace(decision, interval_reset=_reset(prior.interval, reason, observation.key))
    if owner is not None:
        kind = owner.continuation(launch_allowed=observation.launch_allowed)
        if kind is ActionKind.STOP:
            stop = PendingStop("unknown_demand", "demand_census_unknown", owner.identity)
            return _decide_stop(state, prior, StopObservation(stop, owner.identity))
        successor = replace(state, interval=prior.interval, handoff_revision=observation.handoff_revision)
        return _request(successor, kind, owner.identity, owner.phase)

    interval = prior.interval
    changed = observation.key != interval.key
    allowed = observation.launch_allowed
    credit = interval.observe(observation.key, observation.monotonic_time, can_start=allowed)
    if changed and not allowed:
        # An incomplete scan can revoke credit, but cannot rescope a durable retry.
        credit = IdleInterval(state.interval.key)
    successor = replace(
        state,
        interval=credit,
        handoff_revision=observation.handoff_revision,
        retry=RetryState() if changed and allowed else state.retry,
    )
    if not allowed:
        decision = Decision(successor, None, "partition_scan_pending")
    elif credit.elapsed(observation.monotonic_time) < observation.delay:
        decision = Decision(successor, None, "idle_delay")
    elif successor.retry.at is not None and observation.wall_time < successor.retry.at:
        decision = Decision(successor, None, "backoff")
    else:
        decision = _request(successor, ActionKind.PREPARE, AbsentOwner(), "preparing")
    return replace(
        decision,
        persist_interval=allowed and (changed or interval.since is None),
        interval_reset=_reset(interval, "observation_changed", observation.key) if changed else None,
    )


def record_terminal_exit(
    state: SupervisorState,
    owner: ExactOwner,
    *,
    receipt_matches: bool,
    stopped: bool,
    successful: bool,
    wall_time: float | None,
) -> SupervisorState:
    """Calculate the retry that must be saved with the exact owner's exit receipt."""
    action = state.pending_action
    if receipt_matches or action is None or action.kind is not ActionKind.RELEASE or action.target != owner:
        return state
    return replace(state, retry=state.retry.exited(stopped=stopped, successful=successful, wall_time=wall_time))


def record_preparation_failure(
    state: SupervisorState, *, owner: ExactOwner | None, wall_time: float
) -> SupervisorState:
    """Record a failed preparation after verifying no published owner remains."""
    current = interrupt(state)
    stop = current.pending_stop
    if stop is not None and stop.target == owner:
        current = replace(current, pending_stop=None)
    return replace(current, retry=current.retry.failed(wall_time))


def settle(state: SupervisorState, decision: Decision, outcome: EffectOutcome) -> SupervisorState:
    """Apply only a current outcome for the requested action and exact identity."""
    action = decision.action
    if action is None or state.pending_action is not action or outcome.action is not action:
        return state
    if isinstance(action.target, ExactOwner) and outcome.owner != action.target:
        return state
    if action.kind is ActionKind.STOP and isinstance(action.target, AbsentOwner) and outcome.owner is not None:
        return state
    if action.kind is ActionKind.PREPARE and outcome.status is EffectStatus.SUCCEEDED and outcome.owner is None:
        return state
    current = replace(state, pending_action=None)
    if action.kind is ActionKind.STOP:
        return replace(current, pending_stop=None) if outcome.status is EffectStatus.SUCCEEDED else current
    if action.kind is ActionKind.RELEASE and outcome.status is EffectStatus.SUCCEEDED:
        stop = current.pending_stop
        return replace(current, pending_stop=None) if stop is not None and stop.target == action.target else current
    if action.kind is ActionKind.PREPARE and outcome.status is EffectStatus.SUCCEEDED:
        assert outcome.owner is not None
        return _request(current, ActionKind.SPAWN, outcome.owner, "preparing").successor
    if action.kind is ActionKind.SPAWN and outcome.status is EffectStatus.SUCCEEDED:
        assert outcome.owner is not None
        return _request(current, ActionKind.VERIFY_SPAWN, outcome.owner, "preparing").successor
    if action.kind is ActionKind.VERIFY_SPAWN and outcome.status is EffectStatus.SUCCEEDED:
        return replace(current, retry=replace(current.retry, at=None))
    if outcome.status is EffectStatus.SUCCEEDED:
        return current
    if action.kind is ActionKind.RELEASE or (
        action.kind in {ActionKind.PREPARE, ActionKind.SPAWN} and outcome.status is EffectStatus.FAILED
    ):
        return interrupt(current)
    return interrupt(
        current,
        stop=PendingStop("unknown_demand", "observation_failed", outcome.owner or action.target),
    )
