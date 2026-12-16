"""Machine-local supervision for the optional Idle Job.

The supervisor deliberately knows only about machine-local state.  Project
registries, Tasks, and shared roots are outside this module's authority.  A
single durable ownership record fences training admission; this module keeps
that record until the process helper proves that the complete process group is
gone.
"""

from __future__ import annotations

import json
import math
import time
import uuid
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import Any, TypeVar
from weakref import finalize

from ..gpu_policy import GpuPolicyView, GpuReservationPolicy, resolve_gpu_policy
from ..runtime.locks import exclusive
from ..runtime.paths import machine_runtime_paths
from ..runtime.records import utc_now
from ..runtime.resources.cpu_lane import cpu_occupied_locked
from ..runtime.resources.idle_job import (
    idle_job_guard,
    idle_job_instance_path,
    read_idle_job_demand,
    read_idle_job_ownership,
    write_idle_job_ownership,
)
from ..runtime.resources.reservations import gpu_occupied_locked
from ..runtime.store import atomic_replace, read_json_limited
from . import idle_job_policy as policy
from . import idle_job_status as idle_status
from .config import load_agent_config
from .idle_job_authorization import IdleAuthorization, IdleDecisionRejected, IdlePermitTarget
from .idle_job_config import IdleJobConfig, load_idle_job_config, resolve_idle_job_gpus, validate_idle_job_mode
from .idle_job_diagnostics import build_demand_observation
from .idle_job_effects import (
    PreparedIdleJob,
    SpawnState,
    prepare_idle_job,
    prune_terminal_idle_job_instances,
    release_idle_job,
    seal_unstarted_idle_job,
    spawn_prepared_idle_job,
    stop_idle_job,
)
from .idle_job_interval import IdleInterval
from .idle_job_observation import DemandObservation
from .idle_job_policy import (
    AbsentOwner,
    ActionKind,
    Decision,
    EffectStatus,
    ExactOwner,
    PendingStop,
    StopTarget,
    SupervisorState,
    UnobservedOwner,
)
from .idle_job_process import IdleJobProcessObservation, current_boot_id, observe_idle_job_process
from .idle_job_reconciliation import OwnershipSample, Reconciliation, classify
from .idle_job_records import INSTANCE_IDENTITY_FIELDS, read_stop_reason
from .idle_job_reporting import IdleJobReporter
from .idle_job_status import IDLE_JOB_STATUS_VERSION, idle_job_status
from .idle_launch_permit import poll_idle_launch_ready
from .idle_local_reader import IdleLocalReader
from .launch_handoff_state import LaunchHandoffState

_T = TypeVar("_T")
_LOCAL_ERRORS = (OSError, RuntimeError, TypeError, ValueError, KeyError)

IDLE_DECISION_SECONDS = 0.05
DEFAULT_SHUTDOWN_EXTRA_SECONDS = 5.0
SUPERVISOR_POLL_SECONDS = 0.05
_STOP_REASONS = frozenset(
    {
        "busy",
        "unknown",
        "unknown_demand",
        "disabled",
        "config_changed",
        "gpu_changed",
        "gpu_policy_unavailable",
        "gpu_reserved",
        "on_demand_mode",
        "agent_stop",
        "training_demand",
        "parent_exit",
        "supervisor_signal",
        "invalid_stop_request",
    }
)


@dataclass(frozen=True, slots=True)
class _ConfigObservation:
    config: IdleJobConfig
    agent_mode: str


@dataclass(frozen=True, slots=True)
class _GpuObservation:
    resolved: tuple[int, ...]
    key: str
    reservation_policy: GpuReservationPolicy


@dataclass(frozen=True, slots=True)
class _LocalIdleObservation:
    owner: dict[str, Any] | None
    key: str
    demand_revision: int
    reason: str | None = None


def _owner_target(owner: Mapping[str, Any] | None) -> AbsentOwner | ExactOwner:
    return AbsentOwner() if owner is None else ExactOwner.from_record(owner)


@dataclass(frozen=True, slots=True)
class _StopAttempt:
    target: StopTarget
    reason: str
    blocked: bool = False
    resume_idle: bool = False


class IdleJobSupervisor:
    """Coordinate one machine-local Idle Job without owning shared work."""

    def __init__(
        self,
        runtime: Any,
        runtime_id: str | None = None,
        *,
        agent_mode: str | None = None,
        clock: Callable[[], float] | None = None,
        monotonic: Callable[[], float] | None = None,
        wall_clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self.runtime = runtime
        self.root = idle_status.runtime_root(runtime)
        self.runtime_id = runtime_id or idle_status.runtime_id_without_initializing(runtime, self.root)
        if not isinstance(self.runtime_id, str) or not self.runtime_id or len(self.runtime_id) > 128:
            raise ValueError("runtime_id must be a bounded non-empty string")
        if clock is not None and monotonic is not None:
            raise ValueError("provide clock or monotonic, not both")
        self._monotonic = clock or monotonic or time.monotonic
        self._wall_clock = wall_clock or time.time
        self._sleep = sleep or time.sleep
        self._agent_mode_override = agent_mode
        self._state = SupervisorState()
        self._last_exit: dict[str, Any] | None = None
        self._started_at: str | None = None
        self._log_path: str | None = None
        self._local_owner: ExactOwner | None = None
        self._process: dict[str, Any] | None = None
        self._configured_gpu_ids: tuple[int, ...] | None = None
        self._resolved_gpu_ids: tuple[int, ...] | None = None
        self._config_revision: int | None = None
        self._local_reader: IdleLocalReader | None = None
        self._reporter = IdleJobReporter(self.root, self._now, self._wall_now)
        self._state_corrupt = False
        self._children = []
        self._preparation: PreparedIdleJob | None = None
        self._supervision_active = True
        self._load_state()

    def _now(self) -> float:
        value = float(self._monotonic())
        if not math.isfinite(value):
            raise RuntimeError("monotonic clock is unavailable")
        return value

    def _wall_now(self) -> float:
        value = float(self._wall_clock())
        if not math.isfinite(value):
            raise RuntimeError("wall clock is unavailable")
        return value

    def _load_state(self) -> None:
        try:
            value = read_json_limited(idle_status.state_path(self.root), max_bytes=65_536, record_type="idle_job_state")
            state = idle_status.validate_state(value)
        except FileNotFoundError:
            return
        except (OSError, TypeError, ValueError, KeyError):
            self._state_corrupt = True
            return
        self._state = SupervisorState(
            interval=IdleInterval(state["observation_key"]),
            retry=policy.RetryState(
                float(state["retry_at"]) if state["retry_at"] is not None else None,
                state["failure_count"],
            ),
        )
        self._last_exit = state["last_exit"]
        self._started_at = state["started_at"]
        self._log_path = state["log_path"]

    def _persist_state(self, successor: SupervisorState | None = None) -> None:
        current = self._state if successor is None else successor
        state = {
            "version": idle_status.IDLE_JOB_STATE_VERSION,
            "observation_key": current.interval.key,
            "idle_since": current.interval.since,
            "retry_at": current.retry.at,
            "failure_count": current.retry.failures,
            "last_exit": self._last_exit,
            "started_at": self._started_at,
            "log_path": self._log_path,
        }
        atomic_replace(idle_status.state_path(self.root), {"idle_job_state": state})
        self._state_corrupt = False

    def _payload(self, *, state: str, reason: str) -> dict[str, Any]:
        return idle_status.validate_status(
            {
                "version": IDLE_JOB_STATUS_VERSION,
                "state": "waiting" if state == "launching" else state,
                "reason": reason,
                "runtime_id": self.runtime_id,
                "configured_gpu_ids": list(self._configured_gpu_ids) if self._configured_gpu_ids is not None else None,
                "resolved_gpu_ids": list(self._resolved_gpu_ids) if self._resolved_gpu_ids is not None else None,
                "process": self._process,
                "started_at": self._started_at,
                "last_exit_reason": self._last_exit.get("reason") if self._last_exit is not None else None,
                "next_retry_at": self._state.retry.at,
                "log_path": self._log_path,
                "config_revision": self._config_revision,
                "supervision_active": self._supervision_active,
                "failure_count": self._state.retry.failures,
            }
        )

    def _report(self, *, state: str, reason: str) -> dict[str, Any]:
        return self._reporter.publish(self._payload(state=state, reason=reason), interval=self._state.interval)

    def _blocked(
        self, reason: str, *, previous: SupervisorState | None = None, stop: PendingStop | None = None
    ) -> dict[str, Any]:
        self._clear_idle_interval(reason, previous=previous, stop=stop)
        self._close_prepared_permit()
        return self._report(state="blocked", reason=reason)

    def _load_config(self) -> _ConfigObservation:
        config = load_idle_job_config(self.runtime)
        mode = self._agent_mode_override
        try:
            loaded_mode = load_agent_config(self.runtime).agent_mode
        except _LOCAL_ERRORS:
            if mode is None and config.enabled:
                raise
            if mode is None:
                mode = "daemon"
        else:
            mode = loaded_mode
        if not isinstance(mode, str):
            raise ValueError("agent mode is invalid")
        validate_idle_job_mode(config, mode)
        return _ConfigObservation(config, mode)

    @staticmethod
    def _policy_key(policy: GpuPolicyView, resolved: tuple[int, ...]) -> str:
        fields = {
            "revision": policy.revision,
            "visible_gpu_ids": policy.visible_gpu_ids,
            "resolved_gpu_ids": resolved,
            "visible_status": policy.visible_status,
        }
        return json.dumps(fields, sort_keys=True, separators=(",", ":"))

    @staticmethod
    def _observation_key_for(demand_revision: int, config: IdleJobConfig, policy_key: str) -> str:
        return json.dumps(
            {
                "demand": "idle",
                "demand_revision": demand_revision,
                "config_revision": config.revision,
                "policy": policy_key,
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    def _record_interval_reset(self, reset: policy.IntervalReset | None) -> None:
        if reset is not None:
            interval = reset.interval
            self._reporter.history.record_reset(
                interval.since,
                reset.check,
                previous_key=interval.key,
                replacement_key=reset.replacement_key,
            )

    def _commit_decision(self, decision: Decision) -> None:
        """Expose credit only after its required durable write succeeds."""
        if decision.persist_interval:
            self._persist_state(decision.successor)
        self._state = decision.successor
        self._record_interval_reset(decision.interval_reset)

    def _complete(self, decision: Decision, status: EffectStatus, owner: ExactOwner | None) -> None:
        """Correlate an effect with the still-current action and its actual owner."""
        assert decision.action is not None
        self._state = policy.settle(self._state, decision, policy.EffectOutcome(decision.action, status, owner))

    def _clear_idle_interval(
        self, check: str, *, previous: SupervisorState | None = None, stop: PendingStop | None = None
    ) -> None:
        if stop is not None and self._local_owner is not None:
            stop = stop.observed(self._local_owner)
        decision = policy.abandon(self._state, check=check, previous=previous, stop=stop)
        self._commit_decision(decision)

    def _close_prepared_permit(self) -> None:
        if self._preparation is not None:
            self._preparation.close_permit()

    def _set_owner_fields(self, owner: dict[str, Any], process: dict[str, Any] | None) -> None:
        self._local_owner = ExactOwner.from_record(owner)
        self._resolved_gpu_ids = tuple(owner["gpu_ids"])
        self._config_revision = owner["config_revision"]
        self._started_at = owner["created_at"] if owner["version"] == 1 or process is not None else None
        self._log_path = str(idle_job_instance_path(self.root, owner["instance_id"]) / "command.log")
        self._process = process

    def _clear_owner_after_exit(
        self, owner: dict[str, Any], observation: IdleJobProcessObservation, *, fallback: str
    ) -> bool:
        identity = ExactOwner.from_record(owner)
        decision = policy.decide(
            self._state,
            policy.ReleaseObservation(
                policy.OwnerObservation(identity, owner["phase"], process_absent=observation.presence == "absent")
            ),
        )
        action = decision.action
        if action is None:
            return False
        record = self._last_exit
        receipt_matches = record is not None and all(record.get(k) == owner[k] for k in INSTANCE_IDENTITY_FIELDS)
        if not receipt_matches:
            record = observation.exit_record or {
                "version": 1,
                "runtime_id": identity.runtime_id,
                "instance_id": identity.instance_id,
                "boot_id": identity.boot_id,
                "returncode": None,
                "reason": fallback,
                "exited_at": utc_now(),
            }
            preparation = self._preparation
            if (
                preparation is not None
                and preparation.matches(owner)
                and preparation.spawn_state is SpawnState.REVOKED
                and observation.sealed_unstarted
            ):
                # Retain the launch_failed seal on disk. Only the retry receipt
                # accounts for the known training cancellation as a normal stop.
                record = {**record, "reason": "training_demand"}
        assert record is not None
        stopped = record.get("reason") in _STOP_REASONS
        self._state = policy.record_terminal_exit(
            decision.successor,
            identity,
            receipt_matches=receipt_matches,
            stopped=stopped,
            successful=record.get("returncode") == 0,
            wall_time=None if stopped or receipt_matches else self._wall_now(),
        )
        # Keep both values for a retry even if the atomic replace or its directory sync fails.
        self._last_exit = record
        try:
            self._persist_state()
        except _LOCAL_ERRORS:
            status = EffectStatus.FAILED
        else:
            status = release_idle_job(self.root, owner, observation, exit_record=record).status
        self._complete(decision, status, identity)
        return status is EffectStatus.SUCCEEDED

    def _read_ownership_observation(self, expected_owner: StopTarget) -> OwnershipSample:
        """Read the validated owner and, when relevant, its exact process evidence."""
        try:
            owner = read_idle_job_ownership(self.root)
        except _LOCAL_ERRORS:
            return OwnershipSample(None, error="malformed_ownership")
        if owner is None or owner["runtime_id"] != self.runtime_id:
            return OwnershipSample(owner)
        if not isinstance(expected_owner, UnobservedOwner) and _owner_target(owner) != expected_owner:
            return OwnershipSample(owner)
        instance_dir = idle_job_instance_path(self.root, owner["instance_id"])
        try:
            return OwnershipSample(owner, observe_idle_job_process(instance_dir, owner=owner))
        except _LOCAL_ERRORS:
            return OwnershipSample(owner, error="cleanup_uncertain")

    def _read_local_before(self, read: Callable[[], _T], deadline: float) -> _T:
        if self._local_reader is None:
            self._local_reader = IdleLocalReader()
            finalize(self, self._local_reader.close)
        # Box the result so a valid None is distinct from a missed deadline.
        result = self._local_reader.read_before(lambda: (read(),), deadline=deadline)
        if result is None:
            raise IdleDecisionRejected("demand_census_unknown")
        return result[0]

    def _reconcile_locked(
        self,
        *,
        deadline: float | None = None,
        expected_owner: StopTarget = UnobservedOwner(),
        fallback: str = "natural_exit",
    ) -> Reconciliation:
        if deadline is None:
            deadline = time.monotonic() + IDLE_DECISION_SECONDS
        sample = self._read_local_before(lambda: self._read_ownership_observation(expected_owner), deadline)
        preparation = self._preparation
        owner = sample.owner
        may_seal = preparation is not None and preparation.can_seal(owner)
        result = classify(sample, expected=expected_owner, runtime_id=self.runtime_id, may_seal=may_seal)
        if result.kind == "seal":
            assert preparation is not None
            try:
                sealed = seal_unstarted_idle_job(preparation)
            except _LOCAL_ERRORS:
                sealed = False
            if sealed:
                sample = self._read_local_before(lambda: self._read_ownership_observation(result.target), deadline)
                result = classify(sample, expected=result.target, runtime_id=self.runtime_id, may_seal=False)
            else:
                result = Reconciliation("blocked", sample, "cleanup_uncertain", stop_allowed=True)
        owner = result.owner
        if result.kind == "release":
            assert owner is not None and result.sample.process is not None
            # The group can disappear before its supervisor publishes exit.json.
            # A requested stop must not become a failed command with retry backoff.
            if owner["phase"] == "stopping" and result.sample.process.exit_record is None:
                directory = idle_job_instance_path(self.root, owner["instance_id"])
                fallback = self._read_local_before(lambda: read_stop_reason(directory), deadline) or fallback
            if self._clear_owner_after_exit(owner, result.sample.process, fallback=fallback):
                result = Reconciliation("empty", OwnershipSample(None), released=True)
            else:
                result = Reconciliation("blocked", result.sample, "cleanup_uncertain", result.process)
        elif result.kind == "promote":
            assert owner is not None
            try:
                write_idle_job_ownership(self.root, running := {**owner, "phase": "running"})
            except _LOCAL_ERRORS:
                result = Reconciliation(
                    "blocked", result.sample, "ownership_update_failed", result.process, stop_allowed=True
                )
            else:
                result = replace(result, kind="active", sample=replace(result.sample, owner=running))

        owner = result.owner
        if owner is not None and owner["runtime_id"] == self.runtime_id:
            self._set_owner_fields(owner, result.process)
        elif not isinstance(result.target, UnobservedOwner):
            self._local_owner = None
            self._process = None
        if result.released:
            self._started_at = None
            assert sample.owner is not None
            self._log_path = self._log_path or str(
                idle_job_instance_path(self.root, sample.owner["instance_id"]) / "command.log"
            )
            prune_terminal_idle_job_instances(self.root, self.runtime_id)
        if (
            preparation is not None
            and not isinstance(result.target, UnobservedOwner)
            and (owner is None or not preparation.matches(owner))
        ):
            preparation.close_permit()
            self._preparation = None
        return result

    def _execute_stop(self, decision: Decision, owner: dict[str, Any] | None) -> str | None:
        self._close_prepared_permit()
        action = decision.action
        stop = decision.successor.pending_stop
        assert action is not None and action.kind is ActionKind.STOP and stop is not None
        outcome = stop_idle_job(self.root, self.runtime_id, owner, stop.reason)
        self._complete(decision, outcome.status, ExactOwner.from_record(owner) if owner else None)
        current = outcome.owner
        if current is not None:
            if outcome.first_request:
                self._reporter.history.record_stop(current["instance_id"], stop.check or stop.reason)
            self._set_owner_fields(current, self._process if outcome.status is EffectStatus.SUCCEEDED else None)
        if outcome.status is EffectStatus.REJECTED:
            return "foreign_ownership"
        if outcome.status is not EffectStatus.SUCCEEDED:
            return "stop_request_failed"
        return None

    def _preparation_failed_locked(self, error: BaseException | None) -> dict[str, Any]:
        preparation = self._preparation
        self._close_prepared_permit()
        identity = ExactOwner.from_record(preparation.owner) if preparation is not None else None
        try:
            result = self._reconcile_locked(expected_owner=identity or AbsentOwner(), fallback="launch_failed")
        except IdleDecisionRejected:
            return self._blocked("cleanup_uncertain")
        if not isinstance(result.target, AbsentOwner):
            return self._blocked("cleanup_uncertain")
        if not result.released:
            if preparation is not None:
                seal_unstarted_idle_job(preparation)
            self._state = policy.record_preparation_failure(self._state, owner=identity, wall_time=self._wall_now())
            record = {
                "version": 1,
                "runtime_id": self.runtime_id,
                "instance_id": uuid.uuid4().hex,
                "boot_id": None,
                "returncode": None,
                "reason": "launch_failed",
                "exited_at": utc_now(),
            }
            if error is not None:
                record["error"] = str(error)[:1024]
            self._last_exit = record
            self._persist_state()
        return self._report(state="backoff", reason="launch_failed")

    def _defer_stop(self, stop: PendingStop, *, previous: SupervisorState) -> dict[str, Any]:
        self._clear_idle_interval(stop.check or stop.reason, previous=previous, stop=stop)
        self._close_prepared_permit()
        if not self.has_local_instance and stop.reason == "unknown_demand":
            return self._report(state="waiting", reason=stop.reason)
        return self._report(state="blocked", reason="ownership_reconciliation_failed")

    def _stop_attempt_locked(
        self,
        stop: PendingStop,
        *,
        previous: SupervisorState | None = None,
        resume_if_unowned: bool = False,
        replace_pending: bool = False,
        deadline: float | None = None,
    ) -> _StopAttempt:
        """Resolve a stop target and apply at most one stop under caller-held admission."""
        active = stop if replace_pending else self._state.pending_stop or stop
        result = self._reconcile_locked(expected_owner=active.target, deadline=deadline)
        blocked = result.kind == "blocked"
        if isinstance(result.target, UnobservedOwner) and self._local_owner is not None and not replace_pending:
            stop = stop.observed(self._local_owner)
        decision = policy.decide(
            self._state,
            policy.StopObservation(
                stop,
                result.target,
                resume_if_unowned=resume_if_unowned,
                reconciliation_error=result.reason if blocked and not result.stop_allowed else None,
                replace_pending=replace_pending,
                reconciled_exit=result.released,
            ),
            previous=previous,
        )
        self._commit_decision(decision)
        if decision.action is not None:
            error = self._execute_stop(decision, result.owner)
            if error is not None:
                return _StopAttempt(result.target, error, blocked=True)
        return _StopAttempt(
            result.target,
            result.reason if blocked and result.reason is not None else decision.reason,
            blocked=blocked or decision.reason == "ownership_changed",
            resume_idle=decision.resume_idle,
        )

    def _settle_stop(
        self,
        config: IdleJobConfig | None,
        stop: PendingStop,
        *,
        previous: SupervisorState,
        resume_if_unowned: bool = False,
    ) -> dict[str, Any] | None:
        """Reconcile and act on an exact target under local admission."""
        active = self._state.pending_stop or stop
        self._close_prepared_permit()
        try:
            with idle_job_guard(self.root, blocking=False) as acquired:
                if not acquired:
                    return self._defer_stop(active, previous=previous)
                attempt = self._stop_attempt_locked(
                    stop,
                    previous=previous,
                    resume_if_unowned=resume_if_unowned,
                )
                reason = attempt.reason
                if attempt.blocked:
                    return self._report(state="blocked", reason=reason)
                if attempt.resume_idle:
                    return None
                if isinstance(attempt.target, ExactOwner):
                    return self._report(state="blocked" if reason == "config_invalid" else "stopping", reason=reason)
                self._started_at = None
                if config is None:
                    self._configured_gpu_ids = None
                    self._config_revision = None
                if reason != "gpu_reserved":
                    self._resolved_gpu_ids = None
                if reason in {"config_invalid", "gpu_policy_unavailable"}:
                    return self._report(state="blocked", reason=reason)
                return self._report(state="disabled" if reason == "disabled" else "waiting", reason=reason)
        except IdleDecisionRejected:
            return self._defer_stop(active, previous=previous)
        except _LOCAL_ERRORS:
            return self._blocked("supervision_failed", previous=previous, stop=active)

    def _reject_idle_decision(
        self,
        config: IdleJobConfig,
        owner: dict[str, Any] | None,
        failure: DemandObservation,
        *,
        previous: SupervisorState,
        owner_known: bool = True,
    ) -> dict[str, Any]:
        self._reporter.observe_demand(failure, build_demand_observation(failure.check or "demand_census_unknown"))
        stop = PendingStop("unknown_demand", failure.check, _owner_target(owner) if owner_known else UnobservedOwner())
        status = self._settle_stop(config, stop, previous=previous)
        assert status is not None
        return status

    def _observe_local_idle_locked(
        self,
        owner: dict[str, Any] | None,
        observation: _ConfigObservation,
        gpus: _GpuObservation,
        deadline: float,
        previous: SupervisorState,
    ) -> _LocalIdleObservation:
        """Inspect local fences without publishing state or reconciling ownership."""
        current_owner = self._read_local_before(lambda: read_idle_job_ownership(self.root), deadline)
        if _owner_target(current_owner) != _owner_target(owner):
            raise IdleDecisionRejected("demand_census_unknown")
        owner = current_owner
        current, demand_revision = self._read_local_before(
            lambda: (self._load_config(), read_idle_job_demand(self.root)), deadline
        )
        key = self._observation_key_for(demand_revision, current.config, gpus.key)
        if current != observation:
            return _LocalIdleObservation(owner, key, demand_revision, "config_changed")
        if owner is not None:
            if owner["phase"] == "stopping":
                return _LocalIdleObservation(owner, key, demand_revision, "stopping")
            if owner["config_revision"] != current.config.revision:
                return _LocalIdleObservation(owner, key, demand_revision, "config_changed")
            if tuple(owner["gpu_ids"]) != gpus.resolved:
                return _LocalIdleObservation(owner, key, demand_revision, "gpu_changed")
            if previous.interval.since is not None and previous.interval.key != key:
                raise IdleDecisionRejected("demand_census_unknown")
        paths = machine_runtime_paths(self.root)
        # Only the decision thread owns capacity locks. A timed-out reader may
        # finish after admission resumes, but cannot block or mutate either lane.
        with exclusive(paths["locks"] / "cpu-lane.lock", blocking=False) as acquired:
            if not acquired:
                raise IdleDecisionRejected("demand_census_unknown")
            if self._read_local_before(lambda: cpu_occupied_locked(self.root), deadline):
                return _LocalIdleObservation(owner, key, demand_revision, "gpu_reserved")
        with exclusive(paths["reservation_lock"], blocking=False) as acquired:
            if not acquired:
                raise IdleDecisionRejected("demand_census_unknown")
            if self._read_local_before(lambda: gpu_occupied_locked(self.root), deadline):
                return _LocalIdleObservation(owner, key, demand_revision, "gpu_reserved")
            policy = gpus.reservation_policy
            current = self._read_local_before(
                lambda: resolve_gpu_policy(
                    self.root,
                    discovery=policy.discovery,
                    environment_gpu_ids=policy.environment_gpu_ids,
                    environment_status=policy.environment_status,
                ),
                deadline,
            )
            if self._policy_key(current, gpus.resolved) != gpus.key:
                raise IdleDecisionRejected("demand_census_unknown")
        return _LocalIdleObservation(owner, key, demand_revision)

    def _apply_idle_decision_locked(
        self,
        decision: Decision,
        local: _LocalIdleObservation,
        config: IdleJobConfig,
        resolved: tuple[int, ...],
        launch_allowed: bool,
        boot_id: str,
    ) -> dict[str, Any] | PreparedIdleJob:
        """Persist a required successor before making its credit usable."""
        action = decision.action
        successor = decision.successor
        reason = decision.reason
        owner = local.owner
        self._commit_decision(decision)
        if action is not None and action.kind is ActionKind.STOP:
            error = self._execute_stop(decision, owner)
            return self._blocked(error) if error is not None else self._report(state="stopping", reason=reason)
        if owner is not None:
            if action is not None:
                self._complete(decision, EffectStatus.SUCCEEDED, ExactOwner.from_record(owner))
            if owner["phase"] == "stopping":
                self._close_prepared_permit()
            if idle_status.owner_is_preparing(owner):
                return self._report(state="waiting", reason="preparing")
            return self._report(state=owner["phase"], reason=owner["phase"])

        if local.reason == "gpu_policy_unavailable":
            return self._report(state="blocked", reason=reason)
        if launch_allowed or local.reason is not None:
            self._resolved_gpu_ids = resolved
        if action is None:
            return self._report(state="backoff" if reason == "backoff" else "waiting", reason=reason)

        assert action.kind is ActionKind.PREPARE
        outcome = prepare_idle_job(
            self.root,
            self.runtime_id,
            config,
            resolved,
            boot_id,
            observation_key=successor.interval.key,
            idle_since=successor.interval.since,
        )
        preparation = self._preparation = outcome.preparation
        identity = ExactOwner.from_record(preparation.owner) if preparation is not None else None
        self._complete(decision, outcome.status, identity)
        if outcome.status is not EffectStatus.SUCCEEDED:
            return self._preparation_failed_locked(outcome.error)
        assert preparation is not None
        self._set_owner_fields(preparation.owner, None)
        return preparation

    def _start_preparation(self, preparation: PreparedIdleJob) -> dict[str, Any]:
        """Spawn outside admission, then reacquire it to verify durable ownership."""
        action = self._state.pending_action
        assert action is not None and action.kind is ActionKind.SPAWN
        decision = Decision(self._state, action, "preparing")
        outcome = spawn_prepared_idle_job(preparation)
        if preparation.child is not None:
            self._children.append(preparation.child)
        identity = ExactOwner.from_record(preparation.owner)
        self._complete(decision, outcome.status, identity)
        if preparation.spawn_state is SpawnState.REVOKED:
            stop = PendingStop("training_demand", None, identity)
            self._clear_idle_interval(stop.reason, previous=decision.successor, stop=stop)
            return self._report(state="stopping", reason=stop.reason)
        if outcome.status is not EffectStatus.SUCCEEDED:
            with idle_job_guard(self.root, blocking=False) as acquired:
                if not acquired:
                    return self._blocked("cleanup_uncertain")
                return self._preparation_failed_locked(outcome.error)

        action = self._state.pending_action
        assert action is not None and action.kind is ActionKind.VERIFY_SPAWN
        decision = Decision(self._state, action, "preparing")
        try:
            with idle_job_guard(self.root, blocking=False) as acquired:
                if not acquired:
                    status = EffectStatus.UNCERTAIN
                else:
                    current = self._read_local_before(
                        lambda: read_idle_job_ownership(self.root), time.monotonic() + IDLE_DECISION_SECONDS
                    )
                    status = EffectStatus.SUCCEEDED if current == preparation.owner else EffectStatus.REJECTED
        except _LOCAL_ERRORS:
            status = EffectStatus.UNCERTAIN
        self._complete(decision, status, identity)
        if status is EffectStatus.SUCCEEDED:
            return self._report(state="waiting", reason="preparing")
        if status is EffectStatus.REJECTED:
            return self._blocked("ownership_changed", previous=decision.successor)
        return self._defer_stop(PendingStop("unknown_demand", None, identity), previous=decision.successor)

    def _admit_idle(
        self,
        authorization: IdleAuthorization,
        owner: dict[str, Any] | None,
        observation: _ConfigObservation,
        gpus: _GpuObservation,
        *,
        previous: SupervisorState,
        launch_allowed: bool,
        boot_id: str,
        now_wall: float,
    ) -> dict[str, Any] | PreparedIdleJob:
        """Recheck local identity and reservation state before committing this turn."""
        handoffs = getattr(self.runtime, "pending_launch_handoffs", None)
        with ExitStack() as admission:
            with authorization.local_fences(admission, self.root, handoffs, previous.handoff_revision):
                local = self._observe_local_idle_locked(owner, observation, gpus, authorization.deadline, previous)
                owner = local.owner
                prepared = self._preparation
                owner_facts = None
                if owner is not None:
                    permit_state = (
                        prepared.permit_state(time.monotonic()) if prepared else policy.PermitState.UNAVAILABLE
                    )
                    owner_facts = policy.OwnerObservation(
                        ExactOwner.from_record(owner),
                        owner["phase"],
                        permit_state,
                        prepared is not None and prepared.ready,
                    )
                facts = policy.IdleObservation(
                    local.key,
                    self._now(),
                    now_wall,
                    observation.config.idle_delay_seconds,
                    launch_allowed,
                    authorization.handoff_revision,
                    owner_facts,
                    local.reason,
                )
                decision = policy.decide(self._state, facts, previous=previous)
                action = decision.action
                if action is not None and action.kind is ActionKind.STOP and local.reason is None:
                    raise IdleDecisionRejected("demand_census_unknown")
                if local.reason is None:
                    target = ready_until = None
                    if owner is not None and owner["phase"] == "prepared":
                        if prepared is None:
                            raise IdleDecisionRejected("demand_census_unknown")
                        self._read_local_before(
                            lambda: prepared.verify_identity(previous.interval, local.key), authorization.deadline
                        )
                        if not prepared.permit_sent:
                            ready_until = prepared.ready_until
                            if prepared.endpoint is None:
                                raise IdleDecisionRejected("demand_census_unknown")
                            if action is not None and action.kind is ActionKind.DELIVER_PERMIT:
                                target = IdlePermitTarget(
                                    prepared,
                                    prepared.endpoint,
                                    owner["instance_id"],
                                    local.demand_revision,
                                    ready_until,
                                )
                    permit = authorization.authorize_local(ready_until=ready_until, permit_target=target)
                    if permit is not None:
                        assert prepared is not None and action is not None and owner_facts is not None
                        self._commit_decision(decision)
                        try:
                            prepared.deliver_permit(permit, local.demand_revision)
                        except _LOCAL_ERRORS:
                            self._complete(decision, EffectStatus.UNCERTAIN, owner_facts.identity)
                            raise
                        self._complete(decision, EffectStatus.SUCCEEDED, owner_facts.identity)
                        return self._reporter.without_publication(self._payload(state="waiting", reason="preparing"))
            return self._apply_idle_decision_locked(
                decision, local, observation.config, gpus.resolved, launch_allowed, boot_id
            )

    def tick(
        self,
        observation: DemandObservation,
        gpu_policy: GpuReservationPolicy | None = None,
        *,
        gpu_view: GpuPolicyView | None = None,
        launch_allowed: bool = True,
        agent_instance_id: str | None = None,
        demand_detail: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Advance supervision once and return the flat status payload."""
        previous = self._state
        self._state = policy.interrupt(previous)
        try:
            deadline = time.monotonic() + IDLE_DECISION_SECONDS
            self._reporter.begin_turn(observation, demand_detail, agent_instance_id=agent_instance_id)
            return self._advance(observation, gpu_policy, gpu_view, launch_allowed, deadline, previous)
        except Exception:
            stop = (
                PendingStop("busy", None)
                if observation.demand == "busy"
                else PendingStop("unknown_demand", "observation_failed")
            )
            self._clear_idle_interval(stop.check or stop.reason, previous=previous, stop=stop)
            self._close_prepared_permit()
            raise
        finally:
            self._reporter.end_turn()

    def _advance(
        self,
        facts: DemandObservation,
        gpu_policy: GpuReservationPolicy | None,
        gpu_view: GpuPolicyView | None,
        launch_allowed: bool,
        decision_deadline: float,
        previous: SupervisorState,
    ) -> dict[str, Any]:
        self._children = [child for child in self._children if child.poll() is None]
        try:
            boot_id = current_boot_id()
            now_wall = self._wall_now()
        except (OSError, RuntimeError, TypeError, ValueError):
            reason = "busy" if facts.demand == "busy" else "unknown_demand"
            return self._blocked(
                "boot_identity_unavailable",
                previous=previous,
                stop=PendingStop(reason, None if reason == "busy" else facts.check or "observation_failed"),
            )
        if self._state_corrupt:
            return self._blocked("malformed_state", previous=previous)

        try:
            observation = self._load_config()
            config = observation.config
        except _LOCAL_ERRORS:
            status = self._settle_stop(None, PendingStop("config_invalid", None), previous=previous)
            assert status is not None
            return status
        self._configured_gpu_ids = config.gpu_ids
        self._config_revision = config.revision

        reason = policy.stop_reason(facts, enabled=config.enabled)
        if previous.pending_stop is not None or reason is not None:
            check = facts.check if reason == "unknown_demand" else None
            stop = PendingStop(reason, check) if reason is not None else previous.pending_stop
            assert stop is not None
            status = self._settle_stop(
                config,
                stop,
                previous=previous,
                resume_if_unowned=reason is None,
            )
            if status is not None:
                return status
            previous = self._state

        handoffs = getattr(self.runtime, "pending_launch_handoffs", None)
        if isinstance(handoffs, LaunchHandoffState):
            with handoffs.read_guard(blocking=False) as acquired:
                revision, pending = handoffs.snapshot() if acquired else (None, True)
        else:
            revision, pending = None, True
        if pending:
            return self._reject_idle_decision(
                config,
                None,
                DemandObservation("unknown", "launch_handoff_pending"),
                previous=previous,
                owner_known=False,
            )

        # An unavailable selector requires local stopping even while admission is contested.
        try:
            if (
                not isinstance(gpu_policy, GpuReservationPolicy)
                or not isinstance(gpu_view, GpuPolicyView)
                or gpu_view.visible_status != "available"
            ):
                raise ValueError("GPU policy visibility is unavailable")
            resolved = resolve_idle_job_gpus(config.gpu_ids, gpu_view.visible_gpu_ids)
            gpus = _GpuObservation(resolved, self._policy_key(gpu_view, resolved), gpu_policy)
        except ValueError:
            status = self._settle_stop(config, PendingStop("gpu_policy_unavailable", None), previous=previous)
            assert status is not None
            return status

        stop = PendingStop("unknown_demand", "demand_census_unknown")
        try:
            with idle_job_guard(self.root, blocking=False) as acquired:
                if not acquired:
                    return self._defer_stop(stop, previous=previous)
                result = self._reconcile_locked(deadline=decision_deadline)
                if result.reason is not None:
                    if isinstance(result.target, UnobservedOwner) and self._local_owner is not None:
                        stop = stop.observed(self._local_owner)
                    decision = policy.decide(
                        self._state,
                        policy.StopObservation(stop, result.target, reconciliation_error=result.reason),
                        previous=previous,
                    )
                    self._commit_decision(decision)
                    self._close_prepared_permit()
                    return self._report(state="blocked", reason=decision.reason)
        except IdleDecisionRejected:
            return self._defer_stop(stop, previous=previous)
        except _LOCAL_ERRORS:
            return self._blocked("ownership_reconciliation_failed", previous=previous, stop=stop)

        owner = result.owner
        if result.released:
            self._clear_idle_interval(self._last_exit.get("reason") or "natural_exit", previous=previous)
            previous = self._state
        try:
            preparation = self._preparation
            if preparation is not None and preparation.endpoint is not None and not preparation.ready:
                preparation.ready = poll_idle_launch_ready(preparation.endpoint)
            authorization = IdleAuthorization(decision_deadline, revision)
            result = self._admit_idle(
                authorization,
                owner,
                observation,
                gpus,
                previous=previous,
                launch_allowed=launch_allowed,
                boot_id=boot_id,
                now_wall=now_wall,
            )
        except IdleDecisionRejected as exc:
            return self._reject_idle_decision(config, owner, DemandObservation("unknown", str(exc)), previous=previous)
        except (*_LOCAL_ERRORS, AttributeError):
            return self._reject_idle_decision(
                config, owner, DemandObservation("unknown", "demand_census_unknown"), previous=previous
            )
        if isinstance(result, PreparedIdleJob):
            return self._start_preparation(result)
        return result

    @property
    def has_local_instance(self) -> bool:
        return self._local_owner is not None

    def pending_wait_seconds(self, wait_seconds: float) -> float:
        """Revisit a gated candidate without sleeping for the full daemon interval."""
        preparation = self._preparation
        if preparation is not None and (preparation.endpoint is not None or preparation.permit_sent):
            if time.monotonic() >= preparation.ready_until:
                return wait_seconds
            return min(wait_seconds, SUPERVISOR_POLL_SECONDS)
        return wait_seconds

    def shutdown(self, timeout: float | None = None, *, timeout_seconds: float | None = None) -> bool:
        """Request ``agent_stop`` and wait a bounded period for ownership release."""
        if timeout is not None and timeout_seconds is not None:
            raise ValueError("provide timeout or timeout_seconds, not both")
        if timeout_seconds is not None:
            timeout = timeout_seconds
        if timeout is None:
            try:
                timeout = self._load_config().config.stop_timeout_seconds + DEFAULT_SHUTDOWN_EXTRA_SECONDS
            except _LOCAL_ERRORS:
                timeout = 15.0
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(float(timeout)):
            raise ValueError("timeout must be a finite nonnegative number")
        timeout = max(0.0, float(timeout))
        deadline = self._now() + timeout
        self._close_prepared_permit()
        self._clear_idle_interval("agent_stop")
        try:
            current_boot_id()
        except (OSError, RuntimeError, TypeError, ValueError):
            return False

        stop = PendingStop("agent_stop", None)
        while True:
            if timeout > 0 and self._now() >= deadline:
                return False
            try:
                self._children = [child for child in self._children if child.poll() is None]
                with idle_job_guard(self.root, blocking=False) as acquired:
                    if acquired:
                        budget = IDLE_DECISION_SECONDS
                        if timeout > 0:
                            budget = min(budget, deadline - self._now())
                            if budget <= 0:
                                return False
                        attempt = self._stop_attempt_locked(
                            stop, replace_pending=True, deadline=time.monotonic() + budget
                        )
                        if attempt.blocked:
                            return False
                        if isinstance(attempt.target, AbsentOwner):
                            break
            except IdleDecisionRejected:
                pass
            except _LOCAL_ERRORS:
                return False
            remaining = deadline - self._now()
            if timeout == 0 or remaining <= 0:
                return False
            self._sleep(min(SUPERVISOR_POLL_SECONDS, remaining))

        if self._local_reader is not None:
            self._local_reader.close()
            self._local_reader = None
        self._supervision_active = False
        for child in self._children:
            child.poll()
        self._report(state="disabled", reason="agent_stop")
        return True


__all__ = ["IDLE_JOB_STATUS_VERSION", "IdleJobSupervisor", "idle_job_status"]
