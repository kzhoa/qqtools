"""Shared execution claim, lease renewal, launch authorization, launch gate consume, and unconsumed close.

Consolidates online and offline claim transitions into one capability-gated service.
Never imports ``dependency_graph``, ``cleanup``, or ``execution_lifecycle``, and never
acquires ``DEPENDENCY_GRAPH(30)``.
"""

from __future__ import annotations

import logging
import secrets
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal

from .. import kernel, storage
from ._common import DECISION_INDEX_KIND as _DECISION_INDEX_KIND
from ._common import DECISION_INDEX_PAGE_MAX_BYTES as _DECISION_INDEX_PAGE_MAX_BYTES
from ._common import MAX_PLAN_RETRIES as _MAX_PLAN_RETRIES
from ._common import normalize_utc_pair as _normalize_utc
from ._common import require_type as _require_type
from .config import MAX_LAUNCH_HANDOFF_TIMEOUT_SECONDS, MIN_LAUNCH_HANDOFF_TIMEOUT_SECONDS, ProjectConfigStore
from .events import DomainEvent, GatherSlotUpdatedEvent, ProjectReasonCode, TaskUpsertedEvent, project_reason
from .gather import (
    GatherSlotSnapshot,
    GatherStore,
    _GatherCasLost,
    _GatherCasUnknown,
    _matches_binding,
    check_gather_eligibility,
)
from .group_cell import GroupAggregate, GroupCellStore
from .layout import (
    ATTEMPT_ARCHIVE_MAX_BYTES,
    CLAIM_ARCHIVE_MAX_BYTES,
    DECISION_COLD_MAX_BYTES,
    DEPENDENCY_GRAPH_MAX_BYTES,
    DEPENDENCY_TX_MAX_BYTES,
    LEASE_MAX_BYTES,
    MACHINE_DECLARATION_MAX_BYTES,
    ProjectLayout,
    observation_shard_scope_key,
    ready_owner_scope_key,
)
from .lease import (
    LeasePolicyStore,
    TaskLeaseRecord,
    archive_clock_observation,
    claim_holder_matches_actor,
    is_live_agent_actor,
    read_task_lease,
    write_task_lease,
)
from .locks import LockSpec, ProjectLockManager
from .obligations import ObligationStore
from .registration import MachineDeclaration, RegistrationRecord, RegistrationStore
from .scope_fence import ScopeFenceStore, ScopeTouch
from .submission_pages import SubmissionPagesStore
from .task_cell import (
    PageChainRoot,
    ReleaseDueRecord,
    TaskActiveClaim,
    TaskActor,
    TaskAggregate,
    TaskCellStore,
    TaskCurrentAttempt,
    TxDecisionRecord,
)
from .tx import ProjectTx

CommitClaimStatus = Literal["committed", "replayed", "rejected", "conflict", "unknown"]
RenewLeaseStatus = Literal["renewed", "rejected", "conflict", "unknown"]
AuthorizeLaunchStatus = Literal["authorized", "replayed", "rejected", "conflict", "unknown"]
CloseLaunchStatus = Literal["closed_unconsumed", "replayed", "already_consumed", "not_active", "conflict", "unknown"]

_LOGGER = logging.getLogger(__name__)
_CLOSE_LAUNCH_CAPABILITIES: Final[kernel.PrincipalCapabilities] = (
    kernel.PrincipalCapabilities.PUBLISH_EXECUTION_STATE | kernel.PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
)
_UNCONSUMED_REVOKE_OP_KINDS: Final[frozenset[str]] = frozenset(
    {"close_unconsumed", "close_unconsumed_launch", "expire_prelaunch", "expire_prelaunch_claim"}
)
_CONDITIONAL_REVOKE_OP_KINDS: Final[frozenset[str]] = frozenset(
    {"supersede", "supersede_active_attempt", "terminal_attempt", "commit_terminal"}
)
_PHASE_TO_PREREQ_STATUS: Final[Mapping[str, kernel.PrerequisiteStatus]] = {
    "succeeded": kernel.PrerequisiteStatus.SUCCEEDED,
    "failed": kernel.PrerequisiteStatus.FAILED,
    "cancelled": kernel.PrerequisiteStatus.CANCELLED,
    "queued": kernel.PrerequisiteStatus.QUEUED,
    "blocked": kernel.PrerequisiteStatus.QUEUED,
}


class _PlanChanged(Exception):
    """Raised under lock when pre-planned lock/scope targets changed."""


class _EarlyExit(Exception):
    """Raised inside ``publish_task_via_tx`` before any scope touch or CAS write."""

    def __init__(self, outcome: Any) -> None:
        super().__init__("early exit")
        self.outcome = outcome


def _default_now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _freeze_optional_map(value: Mapping[str, Any] | None, name: str) -> Mapping[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise kernel.ValidationError(f"invalid_{name}", f"{name} must be a Mapping or None.")
    return MappingProxyType(dict(value))


def _ensure_all_acquired(acquisitions: tuple[storage.LockAcquisition, ...]) -> None:
    failed = next((item for item in acquisitions if not item.acquired), None)
    if failed is None:
        return
    contended = failed.reason == "contended"
    code = "lock_contended" if contended else "lock_unavailable"
    reason = ProjectReasonCode.LOCK_CONTENDED if contended else ProjectReasonCode.TX_INDETERMINATE
    raise kernel.FailClosedError(
        code,
        f"Lock {failed.reason}: {failed.key.canonical_path}",
        reason=project_reason(reason),
    )


def _map_unknown_reason(unknown: storage.Unknown) -> kernel.ReasonRef:
    reason_lower = unknown.reason.lower()
    if "durab" in reason_lower or "fsync" in reason_lower:
        return project_reason(ProjectReasonCode.DURABILITY_UNKNOWN)
    if unknown.stage == "verify_unknown" or "causal_verification" in reason_lower:
        return project_reason(ProjectReasonCode.CAUSAL_VERIFICATION_INDETERMINATE)
    return project_reason(ProjectReasonCode.TX_INDETERMINATE)


def _is_durability_or_indeterminate_error(exc: BaseException) -> bool:
    if isinstance(
        exc,
        (
            kernel.CapabilityDeniedError,
            kernel.ValidationError,
            storage.IoBoundaryViolationError,
            storage.ReadOnlyViolationError,
            storage.MutationFenceError,
            storage.LockOrderViolationError,
        ),
    ):
        return False
    return isinstance(exc, (kernel.FailClosedError, storage.CellDurabilityError, storage.StorageError, OSError))


def _reason_for_error(exc: BaseException) -> kernel.ReasonRef:
    if isinstance(exc, kernel.FailClosedError) and exc.reason is not None:
        return exc.reason
    if isinstance(exc, (storage.CellDurabilityError, OSError)):
        return project_reason(ProjectReasonCode.DURABILITY_UNKNOWN)
    return project_reason(ProjectReasonCode.TX_INDETERMINATE)


def _actor_claim_matches(
    claim: TaskActiveClaim,
    actor: kernel.VerifiedActor,
    machine_name: kernel.MachineName,
) -> bool:
    if claim.machine_name != machine_name or actor.machine_name != machine_name:
        return False
    if actor.runtime_id is not None and claim.runtime_id != actor.runtime_id:
        return False
    if actor.registration_generation is not None and claim.registration_generation != actor.registration_generation:
        return False
    return True


def _claim_identity_matches(
    task: TaskAggregate,
    *,
    attempt_id: kernel.AttemptId,
    fencing_token: kernel.FencingToken,
    machine_name: kernel.MachineName,
    acquisition_id: kernel.AcquisitionId,
) -> bool:
    claim = task.active_claim
    attempt = task.current_attempt
    return (
        claim is not None
        and attempt is not None
        and claim.attempt_id == attempt_id
        and attempt.attempt_id == attempt_id
        and claim.fencing_token == fencing_token
        and claim.machine_name == machine_name
        and claim.acquisition_id == acquisition_id
    )


def _claimant_matches_task(
    task: TaskAggregate,
    claimant: kernel.LaunchClaimant,
    *,
    project_id: kernel.ProjectId,
    machine_name: kernel.MachineName,
    expected_host_id: kernel.HostId | None = None,
) -> bool:
    claim = task.active_claim
    attempt = task.current_attempt
    return (
        claimant.project_id == project_id
        and claim is not None
        and attempt is not None
        and claim.attempt_id == claimant.attempt_id
        and attempt.attempt_id == claimant.attempt_id
        and claim.fencing_token == claimant.fencing_token
        and claim.acquisition_id == claimant.acquisition_id
        and claim.runtime_id == claimant.runtime_id
        and claim.registration_generation == claimant.binding_gen
        and claim.machine_name == machine_name
        and expected_host_id is not None
        and claimant.host_id == expected_host_id
        and attempt.launch_id == claimant.launch_id
        and claim.authority_mode is kernel.AuthorityMode.HOLDER_BOUND
        and task.phase == "running"
        and not task.control.cleanup_pending
        and task.control.cleanup_op_id is None
    )


def _build_revocation_proof(
    task_id: kernel.TaskId,
    claimant: kernel.LaunchClaimant,
    *,
    proof_kind: str,
    reason_code: str,
    task: TaskAggregate | None = None,
    tombstone_rev: int | None = None,
    cleanup_obligation_id: str | None = None,
    decision: TxDecisionRecord | None = None,
    archive_ref: str | None = None,
) -> Mapping[str, Any]:
    proof: dict[str, Any] = {
        "proof_kind": proof_kind,
        "reason": reason_code,
        "task_id": task_id.value,
        "requested_attempt_id": claimant.attempt_id.value,
        "requested_fencing_token": claimant.fencing_token.value,
        "requested_launch_id": claimant.launch_id.value,
    }
    if tombstone_rev is not None:
        proof["final_task_rev"] = tombstone_rev
    if cleanup_obligation_id is not None:
        proof["cleanup_obligation_id"] = cleanup_obligation_id
    if archive_ref is not None:
        proof["archive_ref"] = archive_ref
    if task is not None:
        proof["task_rev"] = None if task.rev is None else task.rev.value
        proof["task_phase"] = task.phase
        proof["fencing_epoch"] = task.fencing_epoch
        proof["active_fencing_token"] = None if task.active_claim is None else task.active_claim.fencing_token.value
        proof["attempt_phase"] = None if task.current_attempt is None else task.current_attempt.phase
        proof["active_launch_id"] = (
            None
            if task.current_attempt is None or task.current_attempt.launch_id is None
            else task.current_attempt.launch_id.value
        )
    if decision is not None:
        proof["decision_tx_id"] = decision.tx_id.value
        proof["decision_op_kind"] = decision.op_kind
        proof["decision_outcome"] = decision.outcome
        proof["decision_rev"] = decision.rev
        if "launch_was_unconsumed" in decision.summary:
            proof["launch_was_unconsumed"] = decision.summary["launch_was_unconsumed"]
    return MappingProxyType(proof)


def _decision_matches_attempt(decision: TxDecisionRecord, claimant: kernel.LaunchClaimant) -> bool:
    if decision.outcome != "committed":
        return False
    if decision.summary.get("attempt_id") != claimant.attempt_id.value:
        return False
    if decision.summary.get("fencing_token") != claimant.fencing_token.value:
        return False
    if "launch_id" in decision.summary and decision.summary["launch_id"] != claimant.launch_id.value:
        return False
    return True


def _group_barrier_blocks_seq(group: GroupAggregate, group_seq: int | None) -> bool:
    if group_seq is None:
        return False
    return any(b.state == "active" and group_seq <= b.high_watermark for b in group.cancellation_barriers)


def _project_reason_code(code: str) -> kernel.ReasonRef:
    return kernel.ReasonRef(namespace="project", code=code)


def _current_boot_id_and_monotonic() -> tuple[str | None, float]:
    try:
        return storage.current_process_scope().boot_id, time.monotonic()
    except OSError:
        return None, time.monotonic()


def _clock_boot_and_mono(
    explicit_ts: datetime | str | None,
    explicit_mono: float | None,
) -> tuple[str | None, float | None]:
    if explicit_mono is not None:
        return _current_boot_id_and_monotonic()[0], explicit_mono
    if explicit_ts is None:
        return _current_boot_id_and_monotonic()
    return None, None


def _validate_clock_observation_for_lease(
    obs: kernel.ClockObservation,
    policy: kernel.LeasePolicy,
    *,
    now_dt: datetime,
    now_monotonic: float | None = None,
    current_boot_id: str | None = None,
) -> tuple[kernel.ReasonRef | None, float | None]:
    if obs.provider not in policy.clock_provider_priority:
        return _project_reason_code("clock_provider_disallowed"), None
    wall_age = (now_dt - obs.observed_at).total_seconds()
    if -wall_age > policy.max_clock_skew_seconds:
        return _project_reason_code("clock_observation_in_future"), None
    if wall_age > policy.clock_observation_max_age_seconds:
        return _project_reason_code("clock_observation_stale"), None
    effective_margin = max(obs.provider_margin_seconds, policy.clock_provider_margin_seconds)
    wall_bound = obs.observed_bound_seconds + max(0.0, wall_age) * obs.max_drift_rate + effective_margin
    if now_monotonic is not None and current_boot_id is not None and obs.boot_id.value == current_boot_id:
        if now_monotonic < obs.monotonic_observed_at:
            return _project_reason_code("clock_monotonic_regression"), None
        mono_age = now_monotonic - obs.monotonic_observed_at
        if wall_age + policy.max_clock_skew_seconds < mono_age:
            return _project_reason_code("clock_wall_rollback"), None
        if mono_age > policy.clock_observation_max_age_seconds:
            return _project_reason_code("clock_observation_stale"), None
        rollback_delta = max(0.0, mono_age - wall_age)
        mono_bound = obs.observed_bound_seconds + mono_age * obs.max_drift_rate + effective_margin
        conservative_bound = max(mono_bound + rollback_delta, wall_bound)
    else:
        conservative_bound = wall_bound
    if conservative_bound > policy.max_clock_skew_seconds:
        return _project_reason_code("clock_bound_exceeds_policy"), None
    return None, conservative_bound


class _PreLinkRejected(Exception):
    """Internal control-flow signal raised inside CAS before_link_check to abort cleanly before os.link."""

    def __init__(self, reason: kernel.ReasonRef) -> None:
        super().__init__(reason.qualified)
        self.reason = reason


def _derive_consume_tx_id(claimant: kernel.LaunchClaimant) -> kernel.TxId:
    digest = storage.canonical_json_digest(
        {
            "op": "consume_launch",
            "attempt_id": claimant.attempt_id.value,
            "fencing_token": claimant.fencing_token.value,
            "launch_id": claimant.launch_id.value,
            "runner_nonce": claimant.runner_nonce.value,
        }
    )
    return kernel.TxId(f"cl-{digest[:16]}")


def _derive_release_effect_id(
    task_id: kernel.TaskId,
    attempt_id: kernel.AttemptId,
    fencing_token: kernel.FencingToken,
    tx_id: kernel.TxId,
) -> str:
    digest = storage.canonical_json_digest(
        {
            "task_id": task_id.value,
            "attempt_id": attempt_id.value,
            "fencing_token": fencing_token.value,
            "tx_id": tx_id.value,
        }
    )
    return f"rel-{digest[:16]}"


def _validate_lease_expiry(
    *,
    now_dt: datetime,
    now_str: str,
    explicit_expires_at: datetime | str | None,
    explicit_ttl_seconds: float | None,
    policy_ttl_seconds: int | None,
) -> str:
    if explicit_expires_at is not None and explicit_ttl_seconds is not None:
        raise kernel.ValidationError(
            "conflicting_lease_expiry",
            "Specify at most one of lease_expires_at or lease_ttl_seconds.",
        )
    if explicit_expires_at is not None:
        exp_dt, exp_str = _normalize_utc(explicit_expires_at, "lease_expires_at")
        if exp_dt < now_dt:
            raise kernel.ValidationError(
                "invalid_lease_window",
                f"lease_expires_at ({exp_str}) must be >= timestamp ({now_str}).",
            )
        return exp_str
    if explicit_ttl_seconds is not None:
        ttl = kernel.require_finite_float(explicit_ttl_seconds, "lease_ttl_seconds")
        if ttl <= 0.0:
            raise kernel.ValidationError("invalid_lease_ttl", f"lease_ttl_seconds must be > 0, got {ttl}.")
        return kernel.format_utc_seconds(now_dt + timedelta(seconds=ttl))
    assert policy_ttl_seconds is not None
    return kernel.format_utc_seconds(now_dt + timedelta(seconds=policy_ttl_seconds))


def _task_upsert_event(
    task: TaskAggregate,
    tx_id: kernel.TxId,
    *,
    entered_terminal: bool,
) -> TaskUpsertedEvent:
    assert task.rev is not None
    owner = ready_owner_scope_key(task.placement, group_name=task.group_name)
    return TaskUpsertedEvent(
        task_id=task.task_id,
        task_rev=task.rev,
        tx_id=tx_id,
        previous_ready_owner=owner,
        current_ready_owner=owner,
        entered_terminal=entered_terminal,
        snapshot=task,
    )


@dataclass(frozen=True, slots=True)
class CommitClaimRequest:
    """Request to claim a queued Task onto a machine."""

    task_id: kernel.TaskId
    tx_id: kernel.TxId
    machine_name: kernel.MachineName
    acquisition_id: kernel.AcquisitionId
    assigned_gpus: tuple[int, ...] = ()
    assigned_cpus: int = 0
    authority_mode: kernel.AuthorityMode = kernel.AuthorityMode.BOUNDED_LEASE
    clock_observation: kernel.ClockObservation | None = None
    lease_expires_at: datetime | str | None = None
    lease_ttl_seconds: float | None = None
    admitted_as_borrow: bool = False
    machine_view: kernel.MachineView | None = None
    group_gpu_usage: int = 0
    group_gpu_limit: int | None = None
    expected_group_worker_set_epoch: int | None = None
    expected_worker_state_epoch: int | None = None
    gather_target_group_gpu_usage: int | None = None
    gather_target_group_name: str | None = None
    updated_at: datetime | str | None = None
    expected_task_rev: kernel.ExpectedRevision | None = None
    claim_digest: kernel.Digest | None = None
    now_monotonic: float | None = None

    def __post_init__(self) -> None:
        if self.now_monotonic is not None:
            object.__setattr__(
                self, "now_monotonic", kernel.require_finite_float(self.now_monotonic, "now_monotonic", min_value=0.0)
            )
        _require_type("task_id", self.task_id, kernel.TaskId)
        _require_type("tx_id", self.tx_id, kernel.TxId)
        _require_type("machine_name", self.machine_name, kernel.MachineName)
        _require_type("acquisition_id", self.acquisition_id, kernel.AcquisitionId)
        object.__setattr__(self, "assigned_gpus", kernel.canonical_gpu_ids(self.assigned_gpus, allow_empty=True))
        kernel.require_strict_int(self.assigned_cpus, "assigned_cpus", min_value=0)
        _require_type("authority_mode", self.authority_mode, kernel.AuthorityMode)
        _require_type("clock_observation", self.clock_observation, kernel.ClockObservation, optional=True)
        if self.authority_mode is kernel.AuthorityMode.HOLDER_BOUND:
            if (
                self.clock_observation is not None
                or self.lease_expires_at is not None
                or self.lease_ttl_seconds is not None
            ):
                raise kernel.ValidationError(
                    "claim_requires_bounded_lease",
                    f"CommitClaimRequest with {self.authority_mode!r} forbids clock_observation and lease expiry fields.",
                )
        elif self.authority_mode is not kernel.AuthorityMode.BOUNDED_LEASE:
            raise kernel.ValidationError(
                "claim_requires_bounded_lease",
                f"CommitClaimRequest requires AuthorityMode.BOUNDED_LEASE or HOLDER_BOUND, got {self.authority_mode!r}.",
            )
        elif self.clock_observation is None:
            raise kernel.ValidationError(
                "missing_clock_observation",
                "BOUNDED_LEASE CommitClaimRequest requires clock_observation.",
            )
        if self.lease_expires_at is not None:
            _, exp_str = _normalize_utc(self.lease_expires_at, "lease_expires_at")
            object.__setattr__(self, "lease_expires_at", exp_str)
        if self.lease_ttl_seconds is not None:
            ttl = kernel.require_finite_float(self.lease_ttl_seconds, "lease_ttl_seconds")
            if ttl <= 0.0:
                raise kernel.ValidationError("invalid_lease_ttl", f"lease_ttl_seconds must be > 0, got {ttl}.")
            object.__setattr__(self, "lease_ttl_seconds", ttl)
        if self.lease_expires_at is not None and self.lease_ttl_seconds is not None:
            raise kernel.ValidationError(
                "conflicting_lease_expiry",
                "Specify at most one of lease_expires_at or lease_ttl_seconds.",
            )
        kernel.require_strict_bool(self.admitted_as_borrow, "admitted_as_borrow")
        _require_type("machine_view", self.machine_view, kernel.MachineView, optional=True)
        kernel.require_strict_int(self.group_gpu_usage, "group_gpu_usage", min_value=0)
        if self.group_gpu_limit is not None:
            kernel.require_strict_int(self.group_gpu_limit, "group_gpu_limit", min_value=0)
        if self.expected_group_worker_set_epoch is not None:
            kernel.require_strict_int(
                self.expected_group_worker_set_epoch, "expected_group_worker_set_epoch", min_value=0
            )
        if self.expected_worker_state_epoch is not None:
            kernel.require_strict_int(self.expected_worker_state_epoch, "expected_worker_state_epoch", min_value=0)
        if self.gather_target_group_gpu_usage is not None:
            kernel.require_strict_int(self.gather_target_group_gpu_usage, "gather_target_group_gpu_usage", min_value=0)
        if self.gather_target_group_name is not None:
            kernel.require_bounded_utf8(self.gather_target_group_name, "gather_target_group_name", max_bytes=128)
        if self.updated_at is not None:
            _, ts_str = _normalize_utc(self.updated_at, "updated_at")
            object.__setattr__(self, "updated_at", ts_str)
        _require_type("expected_task_rev", self.expected_task_rev, kernel.ExpectedRevision, optional=True)
        _require_type("claim_digest", self.claim_digest, kernel.Digest, optional=True)


@dataclass(frozen=True, slots=True)
class CommitClaimOutcome:
    """Result returned by ``ExecutionClaimService.commit_claim``."""

    status: CommitClaimStatus
    task_id: kernel.TaskId
    tx_id: kernel.TxId
    task: TaskAggregate | None = None
    active_claim: TaskActiveClaim | None = None
    lease: TaskLeaseRecord | None = None
    gather_slot: GatherSlotSnapshot | None = None
    decision: TxDecisionRecord | None = None
    reason: kernel.ReasonRef | None = None
    events: tuple[DomainEvent, ...] = ()

    def __post_init__(self) -> None:
        if type(self.status) is not str or self.status not in {
            "committed",
            "replayed",
            "rejected",
            "conflict",
            "unknown",
        }:
            raise kernel.ValidationError("invalid_commit_claim_status", f"Invalid status: {self.status!r}.")
        _require_type("task_id", self.task_id, kernel.TaskId)
        _require_type("tx_id", self.tx_id, kernel.TxId)
        _require_type("task", self.task, TaskAggregate, optional=True)
        _require_type("active_claim", self.active_claim, TaskActiveClaim, optional=True)
        _require_type("lease", self.lease, TaskLeaseRecord, optional=True)
        _require_type("gather_slot", self.gather_slot, GatherSlotSnapshot, optional=True)
        _require_type("decision", self.decision, TxDecisionRecord, optional=True)
        _require_type("reason", self.reason, kernel.ReasonRef, optional=True)
        object.__setattr__(self, "events", tuple(self.events))


@dataclass(frozen=True, slots=True)
class RenewLeaseRequest:
    """Request to renew a pre-launch ``bounded_lease`` without mutating the Task cell."""

    task_id: kernel.TaskId
    attempt_id: kernel.AttemptId
    fencing_token: kernel.FencingToken
    machine_name: kernel.MachineName
    acquisition_id: kernel.AcquisitionId
    clock_observation: kernel.ClockObservation | None = None
    lease_seq: int | None = None
    lease_expires_at: datetime | str | None = None
    lease_ttl_seconds: float | None = None
    renewed_at: datetime | str | None = None
    now_monotonic: float | None = None

    def __post_init__(self) -> None:
        if self.now_monotonic is not None:
            object.__setattr__(
                self, "now_monotonic", kernel.require_finite_float(self.now_monotonic, "now_monotonic", min_value=0.0)
            )
        _require_type("task_id", self.task_id, kernel.TaskId)
        _require_type("attempt_id", self.attempt_id, kernel.AttemptId)
        if self.attempt_id.task_id != self.task_id:
            raise kernel.ValidationError("attempt_task_mismatch", "attempt_id does not belong to task_id.")
        _require_type("fencing_token", self.fencing_token, kernel.FencingToken)
        _require_type("machine_name", self.machine_name, kernel.MachineName)
        _require_type("acquisition_id", self.acquisition_id, kernel.AcquisitionId)
        _require_type("clock_observation", self.clock_observation, kernel.ClockObservation, optional=True)
        if self.lease_seq is not None:
            kernel.require_strict_int(self.lease_seq, "lease_seq", min_value=1)
        if self.lease_expires_at is not None:
            _, exp_str = _normalize_utc(self.lease_expires_at, "lease_expires_at")
            object.__setattr__(self, "lease_expires_at", exp_str)
        if self.lease_ttl_seconds is not None:
            ttl = kernel.require_finite_float(self.lease_ttl_seconds, "lease_ttl_seconds")
            if ttl <= 0.0:
                raise kernel.ValidationError("invalid_lease_ttl", f"lease_ttl_seconds must be > 0, got {ttl}.")
            object.__setattr__(self, "lease_ttl_seconds", ttl)
        if self.lease_expires_at is not None and self.lease_ttl_seconds is not None:
            raise kernel.ValidationError(
                "conflicting_lease_expiry",
                "Specify at most one of lease_expires_at or lease_ttl_seconds.",
            )
        if self.renewed_at is not None:
            _, ts_str = _normalize_utc(self.renewed_at, "renewed_at")
            object.__setattr__(self, "renewed_at", ts_str)


@dataclass(frozen=True, slots=True)
class RenewLeaseOutcome:
    """Result returned by ``ExecutionClaimService.renew_attempt_lease``."""

    status: RenewLeaseStatus
    task_id: kernel.TaskId
    attempt_id: kernel.AttemptId
    fencing_token: kernel.FencingToken
    lease: TaskLeaseRecord | None = None
    task_rev: kernel.Revision | None = None
    reason: kernel.ReasonRef | None = None

    def __post_init__(self) -> None:
        if type(self.status) is not str or self.status not in {"renewed", "rejected", "conflict", "unknown"}:
            raise kernel.ValidationError("invalid_renew_lease_status", f"Invalid status: {self.status!r}.")
        _require_type("task_id", self.task_id, kernel.TaskId)
        _require_type("attempt_id", self.attempt_id, kernel.AttemptId)
        _require_type("fencing_token", self.fencing_token, kernel.FencingToken)
        _require_type("lease", self.lease, TaskLeaseRecord, optional=True)
        _require_type("task_rev", self.task_rev, kernel.Revision, optional=True)
        _require_type("reason", self.reason, kernel.ReasonRef, optional=True)


@dataclass(frozen=True, slots=True)
class AuthorizeLaunchRequest:
    """Request to transition a matching claimed attempt to ``starting`` / ``holder_bound``."""

    task_id: kernel.TaskId
    tx_id: kernel.TxId
    attempt_id: kernel.AttemptId
    fencing_token: kernel.FencingToken
    machine_name: kernel.MachineName
    acquisition_id: kernel.AcquisitionId
    launch_id: kernel.LaunchId
    launch_handoff_timeout_seconds: float | None = None
    caller_clock: kernel.ClockObservation | None = None
    updated_at: datetime | str | None = None
    expected_task_rev: kernel.ExpectedRevision | None = None
    now_monotonic: float | None = None

    def __post_init__(self) -> None:
        if self.now_monotonic is not None:
            object.__setattr__(
                self, "now_monotonic", kernel.require_finite_float(self.now_monotonic, "now_monotonic", min_value=0.0)
            )
        _require_type("task_id", self.task_id, kernel.TaskId)
        _require_type("tx_id", self.tx_id, kernel.TxId)
        _require_type("attempt_id", self.attempt_id, kernel.AttemptId)
        if self.attempt_id.task_id != self.task_id:
            raise kernel.ValidationError("attempt_task_mismatch", "attempt_id does not belong to task_id.")
        _require_type("fencing_token", self.fencing_token, kernel.FencingToken)
        _require_type("machine_name", self.machine_name, kernel.MachineName)
        _require_type("acquisition_id", self.acquisition_id, kernel.AcquisitionId)
        _require_type("launch_id", self.launch_id, kernel.LaunchId)
        if self.launch_handoff_timeout_seconds is not None:
            timeout = kernel.require_finite_float(
                self.launch_handoff_timeout_seconds,
                "launch_handoff_timeout_seconds",
            )
            if not (MIN_LAUNCH_HANDOFF_TIMEOUT_SECONDS <= timeout <= MAX_LAUNCH_HANDOFF_TIMEOUT_SECONDS):
                raise kernel.ValidationError(
                    "invalid_handoff_timeout",
                    f"handoff timeout must be within [{MIN_LAUNCH_HANDOFF_TIMEOUT_SECONDS:g}, {MAX_LAUNCH_HANDOFF_TIMEOUT_SECONDS:g}], got {timeout}.",
                )
            object.__setattr__(self, "launch_handoff_timeout_seconds", timeout)
        _require_type("caller_clock", self.caller_clock, kernel.ClockObservation, optional=True)
        if self.updated_at is not None:
            _, ts_str = _normalize_utc(self.updated_at, "updated_at")
            object.__setattr__(self, "updated_at", ts_str)
        _require_type("expected_task_rev", self.expected_task_rev, kernel.ExpectedRevision, optional=True)


@dataclass(frozen=True, slots=True)
class AuthorizeLaunchOutcome:
    """Result returned by ``ExecutionClaimService.authorize_launch``."""

    status: AuthorizeLaunchStatus
    task_id: kernel.TaskId
    tx_id: kernel.TxId
    launch_id: kernel.LaunchId | None = None
    task: TaskAggregate | None = None
    active_claim: TaskActiveClaim | None = None
    decision: TxDecisionRecord | None = None
    reason: kernel.ReasonRef | None = None
    events: tuple[DomainEvent, ...] = ()

    def __post_init__(self) -> None:
        if type(self.status) is not str or self.status not in {
            "authorized",
            "replayed",
            "rejected",
            "conflict",
            "unknown",
        }:
            raise kernel.ValidationError("invalid_authorize_launch_status", f"Invalid status: {self.status!r}.")
        _require_type("task_id", self.task_id, kernel.TaskId)
        _require_type("tx_id", self.tx_id, kernel.TxId)
        _require_type("launch_id", self.launch_id, kernel.LaunchId, optional=True)
        _require_type("task", self.task, TaskAggregate, optional=True)
        _require_type("active_claim", self.active_claim, TaskActiveClaim, optional=True)
        _require_type("decision", self.decision, TxDecisionRecord, optional=True)
        _require_type("reason", self.reason, kernel.ReasonRef, optional=True)
        object.__setattr__(self, "events", tuple(self.events))


@dataclass(frozen=True, slots=True)
class ConsumeLaunchOutcome:
    """Four-state result returned by ``ExecutionClaimService.consume_launch``."""

    status: kernel.ConsumeLaunchStatus
    task_id: kernel.TaskId
    attempt_id: kernel.AttemptId
    fencing_token: kernel.FencingToken
    launch_id: kernel.LaunchId
    winner_claimant: kernel.LaunchClaimant | None = None
    winner_proof: Mapping[str, Any] | None = None
    revocation_proof: Mapping[str, Any] | None = None
    reason: kernel.ReasonRef | None = None
    task: TaskAggregate | None = None
    decision: TxDecisionRecord | None = None
    events: tuple[DomainEvent, ...] = ()

    def __post_init__(self) -> None:
        _require_type("status", self.status, kernel.ConsumeLaunchStatus)
        _require_type("task_id", self.task_id, kernel.TaskId)
        _require_type("attempt_id", self.attempt_id, kernel.AttemptId)
        _require_type("fencing_token", self.fencing_token, kernel.FencingToken)
        _require_type("launch_id", self.launch_id, kernel.LaunchId)
        _require_type("winner_claimant", self.winner_claimant, kernel.LaunchClaimant, optional=True)
        _require_type("reason", self.reason, kernel.ReasonRef, optional=True)
        _require_type("task", self.task, TaskAggregate, optional=True)
        _require_type("decision", self.decision, TxDecisionRecord, optional=True)
        object.__setattr__(self, "winner_proof", _freeze_optional_map(self.winner_proof, "winner_proof"))
        object.__setattr__(self, "revocation_proof", _freeze_optional_map(self.revocation_proof, "revocation_proof"))
        object.__setattr__(self, "events", tuple(self.events))

        if self.status is kernel.ConsumeLaunchStatus.FIRST_GRANTED:
            if self.winner_claimant is None or self.revocation_proof is not None:
                raise kernel.ValidationError(
                    "invalid_consume_outcome",
                    "first_granted requires winner_claimant and forbids revocation_proof.",
                )
        elif self.status is kernel.ConsumeLaunchStatus.ALREADY_CONSUMED:
            if self.revocation_proof is not None:
                raise kernel.ValidationError(
                    "invalid_consume_outcome",
                    "already_consumed forbids revocation_proof.",
                )
        elif self.status is kernel.ConsumeLaunchStatus.REVOKED:
            if self.revocation_proof is None or self.winner_claimant is not None:
                raise kernel.ValidationError(
                    "invalid_consume_outcome",
                    "revoked requires revocation_proof and forbids winner_claimant.",
                )
        else:
            if self.winner_claimant is not None or self.winner_proof is not None or self.revocation_proof is not None:
                raise kernel.ValidationError(
                    "invalid_consume_outcome",
                    "unknown forbids winner_claimant, winner_proof, and revocation_proof.",
                )


@dataclass(frozen=True, slots=True)
class CloseUnconsumedLaunchRequest:
    """Request to close an unconsumed ``starting`` launch and emit ``ReleaseDue``."""

    task_id: kernel.TaskId
    tx_id: kernel.TxId
    attempt_id: kernel.AttemptId
    fencing_token: kernel.FencingToken
    machine_name: kernel.MachineName
    acquisition_id: kernel.AcquisitionId
    launch_id: kernel.LaunchId
    reason: str = "launch_closed_unconsumed"
    effect_id: str | None = None
    updated_at: datetime | str | None = None

    def __post_init__(self) -> None:
        _require_type("task_id", self.task_id, kernel.TaskId)
        _require_type("tx_id", self.tx_id, kernel.TxId)
        _require_type("attempt_id", self.attempt_id, kernel.AttemptId)
        if self.attempt_id.task_id != self.task_id:
            raise kernel.ValidationError("attempt_task_mismatch", "attempt_id does not belong to task_id.")
        _require_type("fencing_token", self.fencing_token, kernel.FencingToken)
        _require_type("machine_name", self.machine_name, kernel.MachineName)
        _require_type("acquisition_id", self.acquisition_id, kernel.AcquisitionId)
        _require_type("launch_id", self.launch_id, kernel.LaunchId)
        kernel.require_bounded_utf8(self.reason, "reason", max_bytes=256)
        if self.effect_id is not None:
            kernel.require_identifier(self.effect_id, "effect_id")
        if self.updated_at is not None:
            _, ts_str = _normalize_utc(self.updated_at, "updated_at")
            object.__setattr__(self, "updated_at", ts_str)


@dataclass(frozen=True, slots=True)
class CloseLaunchOutcome:
    """Result returned by ``ExecutionClaimService.close_unconsumed_launch``."""

    status: CloseLaunchStatus
    task_id: kernel.TaskId
    tx_id: kernel.TxId
    release_due: ReleaseDueRecord | None = None
    winner_claimant: kernel.LaunchClaimant | None = None
    task: TaskAggregate | None = None
    decision: TxDecisionRecord | None = None
    reason: kernel.ReasonRef | None = None
    events: tuple[DomainEvent, ...] = ()

    def __post_init__(self) -> None:
        if type(self.status) is not str or self.status not in {
            "closed_unconsumed",
            "replayed",
            "already_consumed",
            "not_active",
            "conflict",
            "unknown",
        }:
            raise kernel.ValidationError("invalid_close_launch_status", f"Invalid status: {self.status!r}.")
        _require_type("task_id", self.task_id, kernel.TaskId)
        _require_type("tx_id", self.tx_id, kernel.TxId)
        _require_type("release_due", self.release_due, ReleaseDueRecord, optional=True)
        _require_type("winner_claimant", self.winner_claimant, kernel.LaunchClaimant, optional=True)
        _require_type("task", self.task, TaskAggregate, optional=True)
        _require_type("decision", self.decision, TxDecisionRecord, optional=True)
        _require_type("reason", self.reason, kernel.ReasonRef, optional=True)
        object.__setattr__(self, "events", tuple(self.events))


class ExecutionClaimService:
    """Shared claim, pre-launch lease renewal, launch authorization, consume, and close service."""

    def __init__(
        self,
        layout: ProjectLayout | Path,
        *,
        project_id: kernel.ProjectId | str,
        storage: storage.DurableStore,
        locks: ProjectLockManager | None = None,
        task_store: TaskCellStore | None = None,
        group_store: GroupCellStore | None = None,
        gather_store: GatherStore | None = None,
        registration_store: RegistrationStore | None = None,
        obligation_store: ObligationStore | None = None,
        scope_fences: ScopeFenceStore | None = None,
        project_tx: ProjectTx | None = None,
        config_store: ProjectConfigStore | None = None,
        lease_policy_store: LeasePolicyStore | None = None,
        submission_pages: SubmissionPagesStore | None = None,
        staging: storage.StagingArea | None = None,
        now_fn: Callable[[], datetime] = _default_now_utc,
    ) -> None:
        if not callable(now_fn):
            raise kernel.ValidationError("invalid_now_fn", "now_fn must be callable.")
        self._now_fn = now_fn
        self._layout = layout if type(layout) is ProjectLayout else ProjectLayout(layout)
        self._project_id = project_id if type(project_id) is kernel.ProjectId else kernel.ProjectId(project_id)
        self._storage = storage
        self._locks = locks if locks is not None else ProjectLockManager(self._layout)
        self._staging = (
            staging if staging is not None else storage.StagingArea(self._layout.tmp_dir, "project", "claim")
        )
        self._tasks = (
            task_store
            if task_store is not None
            else TaskCellStore(self._layout, storage=self._storage, locks=self._locks, staging=self._staging)
        )
        self._groups = (
            group_store
            if group_store is not None
            else GroupCellStore(self._layout, storage=self._storage, locks=self._locks, staging=self._staging)
        )
        self._registrations = (
            registration_store
            if registration_store is not None
            else RegistrationStore(self._layout, storage=self._storage, locks=self._locks, staging=self._staging)
        )
        self._obligations = (
            obligation_store
            if obligation_store is not None
            else ObligationStore(self._layout, storage=self._storage, locks=self._locks, staging=self._staging)
        )
        self._scope_fences = (
            scope_fences
            if scope_fences is not None
            else ScopeFenceStore(self._layout, project_id=self._project_id, storage=self._storage, locks=self._locks)
        )
        self._config = (
            config_store
            if config_store is not None
            else ProjectConfigStore(self._layout, storage=self._storage, locks=self._locks)
        )
        self._lease_policies = (
            lease_policy_store
            if lease_policy_store is not None
            else LeasePolicyStore(self._layout, storage=self._storage, locks=self._locks)
        )
        self._submissions = (
            submission_pages
            if submission_pages is not None
            else SubmissionPagesStore(self._layout, storage=self._storage, locks=self._locks, staging=self._staging)
        )
        self._tx = (
            project_tx
            if project_tx is not None
            else ProjectTx(
                self._layout,
                project_id=self._project_id,
                storage=self._storage,
                locks=self._locks,
                scope_fences=self._scope_fences,
                config_store=self._config,
            )
        )
        self._gathers = (
            gather_store
            if gather_store is not None
            else GatherStore(
                self._layout,
                project_id=self._project_id,
                storage=self._storage,
                locks=self._locks,
                task_store=self._tasks,
                group_store=self._groups,
                registration_store=self._registrations,
                scope_fences=self._scope_fences,
                project_tx=self._tx,
                staging=self._staging,
            )
        )

    def _publish_task_cas_and_classify(
        self,
        *,
        task: TaskAggregate,
        bounded: TaskAggregate,
        tx_id: kernel.TxId,
        nonce: str,
        expected_subject_kind: kernel.TxSubjectKind,
        expected_op_kind: str,
        expected_input_digest: kernel.Digest,
        before_link_check: Callable[[], None] | None = None,
    ) -> tuple[
        Literal["won", "replayed", "conflict", "unknown"],
        TaskAggregate | None,
        TxDecisionRecord | None,
        kernel.ReasonRef | None,
    ]:
        assert task.rev is not None and task.cell_incarnation is not None
        cell = self._tasks.cell(task.task_id)
        cas_res = cell.cas_publish(
            task.rev.value,
            bounded.to_payload(),
            tx_id=tx_id.value,
            commit_nonce=nonce,
            causal_chain_verifier=self._tasks.build_causal_chain_verifier(task.task_id),
            expected_incarnation=task.cell_incarnation.value,
            before_link_check=before_link_check,
        )
        if isinstance(cas_res, storage.Won):
            readback = cell.read_version(cas_res.proof.rev, ensure_durable=False)
            committed_task = (
                TaskAggregate.from_cell_snapshot(readback.snapshot)
                if isinstance(readback, storage.CellReadPresent)
                else replace(
                    bounded,
                    rev=kernel.Revision(cas_res.proof.rev),
                    cell_incarnation=kernel.Incarnation(cas_res.proof.cell_incarnation),
                )
            )
            return "won", committed_task, None, None
        if isinstance(cas_res, storage.Lost):
            reread = self._tasks.read_task(task.task_id, ensure_durable=True)
            if reread is not None:
                replay = self._lookup_decision_checked(
                    reread,
                    tx_id,
                    expected_subject_kind=expected_subject_kind,
                    expected_op_kind=expected_op_kind,
                    expected_input_digest=expected_input_digest,
                )
                if replay is not None and replay.outcome == "committed":
                    return "replayed", reread, replay, None
            return "conflict", None, None, project_reason(ProjectReasonCode.CAS_CONFLICT)
        return "unknown", None, None, _map_unknown_reason(cas_res)

    def _lookup_decision_checked(
        self,
        task: TaskAggregate,
        tx_id: kernel.TxId,
        *,
        expected_subject_kind: kernel.TxSubjectKind,
        expected_op_kind: str,
        expected_input_digest: kernel.Digest,
    ) -> TxDecisionRecord | None:
        existing = self._tasks.lookup_tx_decision(task.task_id, tx_id, snapshot=task, ensure_durable=False)
        if existing is None:
            return None
        if (
            existing.subject_kind != expected_subject_kind
            or existing.op_kind != expected_op_kind
            or existing.input_digest != expected_input_digest
        ):
            raise kernel.ConflictError(
                "tx_decision_conflict",
                f"Decision for tx_id={tx_id.value!r} conflicts with {expected_op_kind!r}.",
                reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
            )
        return existing

    def _enter_and_mark_tx_touches(
        self,
        stack: ExitStack,
        tx_touches: Sequence[tuple[ScopeTouch, kernel.TxId]],
        *,
        updated_at: str,
        actor: kernel.VerifiedActor,
    ) -> None:
        if not tx_touches:
            return
        all_scopes = sorted({touch.scope_key for touch, _ in tx_touches})
        specs = tuple(LockSpec(self._locks.scope_key(key), mode="exclusive") for key in all_scopes)
        _ensure_all_acquired(stack.enter_context(self._locks.acquire_specs(specs)))
        seen: set[tuple[kernel.ScopeKey, kernel.TxId]] = set()
        for touch, tx_id in sorted(tx_touches, key=lambda item: (item[0].scope_key, item[1].value)):
            pair = (touch.scope_key, tx_id)
            if pair in seen:
                continue
            seen.add(pair)
            self._scope_fences.mark_pending_pre_write(
                touch,
                tx_id=tx_id,
                updated_at=updated_at,
                actor=actor,
                bump_on_existing=True,
            )

    def _enter_and_mark_scopes(
        self,
        stack: ExitStack,
        touches: Sequence[ScopeTouch],
        *,
        tx_id: kernel.TxId,
        updated_at: str,
        actor: kernel.VerifiedActor,
    ) -> None:
        self._enter_and_mark_tx_touches(
            stack,
            [(touch, tx_id) for touch in touches],
            updated_at=updated_at,
            actor=actor,
        )

    def _cas_gather_slot_idle(
        self,
        current_slot: GatherSlotSnapshot,
        *,
        tx_id: kernel.TxId,
        actor: kernel.VerifiedActor,
        updated_at: str,
    ) -> GatherSlotSnapshot | None:
        cell = self._gathers.cell(current_slot.machine_name)
        exp_rev = 0 if current_slot.rev is None else current_slot.rev.value
        exp_inc = None if current_slot.cell_incarnation is None else current_slot.cell_incarnation.value
        target_rev = exp_rev + 1
        nonce = secrets.token_hex(16)
        next_gen = current_slot.generation if current_slot.generation >= 1 else 1
        idle_slot = GatherSlotSnapshot(
            machine_name=current_slot.machine_name,
            phase="IDLE",
            generation=next_gen,
            updated_at=updated_at,
            actor={
                "principal": actor.principal.value,
                "machine_name": actor.machine_name.value,
                "runtime_id": None if actor.runtime_id is None else actor.runtime_id.value,
            },
        )
        outcome = cell.cas_publish(
            exp_rev,
            idle_slot.to_payload(),
            tx_id=tx_id.value,
            commit_nonce=nonce,
            causal_chain_verifier=lambda hr, _tx, n: cell.verify_hash_chain_membership(hr, target_rev, n),
            expected_incarnation=exp_inc,
        )
        if isinstance(outcome, storage.Won):
            readback = cell.read_version(outcome.proof.rev, ensure_durable=False)
            if isinstance(readback, storage.CellReadPresent):
                return GatherSlotSnapshot.from_cell_snapshot(readback.snapshot)
            return replace(
                idle_slot,
                rev=kernel.Revision(outcome.proof.rev),
                cell_incarnation=kernel.Incarnation(outcome.proof.cell_incarnation),
            )
        _LOGGER.warning(
            "Gather slot IDLE CAS did not win after claim commit on %s: %s",
            current_slot.machine_name.value,
            outcome,
        )
        return None

    def _check_submission_visibility(self, task: TaskAggregate) -> kernel.ReasonRef | None:
        if task.submission_op_id is None:
            return None
        manifest = self._submissions.read_manifest(task.submission_op_id, ensure_durable=True)
        if manifest is None or manifest.state == "PREPARED":
            return _project_reason_code("submission_not_committed")
        if manifest.state == "ABORTED":
            return _project_reason_code("submission_aborted")
        if manifest.state != "COMMITTED":
            return _project_reason_code("submission_not_committed")
        return None

    def _has_unmaterialized_dependency_edit(self, task: TaskAggregate) -> bool:
        """Check whether the authoritative dependency-graph cell holds an unmaterialized edit for ``task``.

        Reads the graph cell and any newer ``tx/*.json`` records directly without acquiring
        ``DEPENDENCY_GRAPH(30)`` or importing ``dependency_graph``.
        """
        cell = storage.VersionedCasCell(
            self._layout.dependency_graph_dir,
            self._staging,
            max_bytes=DEPENDENCY_GRAPH_MAX_BYTES,
        )
        res = cell.read_latest(ensure_durable=False)
        if isinstance(res, storage.CellReadEmpty):
            return False
        if isinstance(res, storage.CellReadIndeterminate):
            return True
        payload = res.snapshot.payload
        unmat_refs = payload.get("unmaterialized_tx_refs")
        if not unmat_refs:
            return False
        if type(unmat_refs) not in (list, tuple):
            return True
        task_id_str = task.task_id.value
        for ref_entry in unmat_refs:
            if not isinstance(ref_entry, Mapping):
                return True
            ref_graph_rev = ref_entry.get("graph_rev")
            if type(ref_graph_rev) is not int or ref_graph_rev <= 0:
                return True
            if ref_graph_rev <= task.dependency_graph_rev:
                continue
            cursor_ref = ref_entry.get("tx_ref")
            cursor_digest = ref_entry.get("tx_digest")
            if type(cursor_ref) is not str or not cursor_ref.startswith("tx/"):
                return True
            seen_refs: set[str] = set()
            while cursor_ref is not None:
                if (
                    type(cursor_ref) is not str
                    or not cursor_ref.startswith("tx/")
                    or cursor_ref in seen_refs
                    or type(cursor_digest) is not str
                    or len(cursor_digest) != 64
                ):
                    return True
                try:
                    int(cursor_digest, 16)
                except ValueError:
                    return True
                seen_refs.add(cursor_ref)
                tx_path = self._layout.dependency_graph_dir / cursor_ref
                try:
                    tx_page = storage.read_immutable_page(
                        tx_path,
                        max_bytes=DEPENDENCY_TX_MAX_BYTES,
                        expected_sha256=cursor_digest,
                        ensure_durable=True,
                    )
                except (storage.IoBoundaryViolationError, storage.ReadOnlyViolationError, storage.MutationFenceError):
                    raise
                except (kernel.FailClosedError, storage.StorageError, OSError):
                    return True
                if not isinstance(tx_page, Mapping):
                    return True
                items = tx_page.get("items")
                if type(items) is not list:
                    return True
                for item in items:
                    if not isinstance(item, Mapping):
                        return True
                    item_tid = item.get("task_id")
                    item_deps = item.get("depends_on")
                    if type(item_tid) is not str or not item_tid:
                        return True
                    if type(item_deps) is not list or any(type(dep) is not str for dep in item_deps):
                        return True
                    if item_tid == task_id_str:
                        return True
                prev = tx_page.get("prev_page")
                if prev is None:
                    cursor_ref = None
                    cursor_digest = None
                elif isinstance(prev, Mapping):
                    next_ref = prev.get("ref")
                    next_digest = prev.get("digest")
                    if type(next_ref) is not str or type(next_digest) is not str:
                        return True
                    cursor_ref = next_ref
                    cursor_digest = next_digest
                else:
                    return True
        return False

    def _check_dependency_readiness(self, task: TaskAggregate) -> kernel.ReasonRef | None:
        """Evaluate prerequisite readiness without Rank 30 or importing ``dependency_graph``."""
        try:
            if self._has_unmaterialized_dependency_edit(task):
                return _project_reason_code("dependency_blocked")
        except (storage.IoBoundaryViolationError, storage.ReadOnlyViolationError, storage.MutationFenceError):
            raise
        except (kernel.FailClosedError, storage.StorageError, OSError):
            return _project_reason_code("dependency_blocked")
        try:
            prereq_ids = self._tasks.resolve_depends_on_task_ids(task)
        except (storage.IoBoundaryViolationError, storage.ReadOnlyViolationError, storage.MutationFenceError):
            raise
        except (kernel.FailClosedError, storage.StorageError, OSError):
            return _project_reason_code("dependency_blocked")
        if not prereq_ids:
            return None

        evidence: dict[kernel.TaskId, kernel.PrerequisiteEvidence] = {}
        for prereq_id in prereq_ids:
            try:
                if self._tasks.has_tombstone(prereq_id):
                    status = kernel.PrerequisiteStatus.CLEANING
                else:
                    prereq = self._tasks.read_task(prereq_id, ensure_durable=True)
                    if prereq is None:
                        status = kernel.PrerequisiteStatus.MISSING
                    elif prereq.control.cleanup_pending or prereq.control.cleanup_op_id is not None:
                        status = kernel.PrerequisiteStatus.CLEANING
                    elif prereq.submission_op_id is not None and self._check_submission_visibility(prereq) is not None:
                        status = kernel.PrerequisiteStatus.UNCOMMITTED
                    elif prereq.phase == "running":
                        if prereq.current_attempt is not None and prereq.current_attempt.phase == "claimed":
                            status = kernel.PrerequisiteStatus.CLAIMED
                        elif prereq.current_attempt is not None and prereq.current_attempt.phase == "starting":
                            status = kernel.PrerequisiteStatus.STARTING
                        else:
                            status = kernel.PrerequisiteStatus.RUNNING
                    else:
                        status = _PHASE_TO_PREREQ_STATUS.get(prereq.phase, kernel.PrerequisiteStatus.MALFORMED)
            except (storage.IoBoundaryViolationError, storage.ReadOnlyViolationError, storage.MutationFenceError):
                raise
            except (kernel.FailClosedError, storage.StorageError, OSError):
                status = kernel.PrerequisiteStatus.MALFORMED
            evidence[prereq_id] = kernel.PrerequisiteEvidence(task_id=prereq_id, status=status)

        gate = kernel.evaluate_dependency_gate(evidence)
        if gate.state is not kernel.DependencyGateState.READY:
            return _project_reason_code("dependency_blocked")
        return None

    def _iter_all_task_decisions(self, task: TaskAggregate) -> tuple[TxDecisionRecord, ...]:
        """Return hot and verified cold ``tx_decisions`` for ``task`` (raises on corruption/indeterminate)."""
        records: list[TxDecisionRecord] = list(task.tx_decisions.hot.values())
        root: PageChainRoot | None = task.tx_decisions.cold_index_root
        if task.tx_decisions.cold_count == 0 or root is None:
            return tuple(records)
        if task.cell_incarnation is None or task.rev is None:
            raise kernel.FailClosedError(
                "tx_decision_index_unavailable",
                "Task head missing cell_incarnation/rev for cold decision scan.",
                reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
            )
        base_dir = self._layout.task_dir(task.task_id)
        seen_pages: set[str] = set()
        indexed_entries: list[tuple[kernel.TxId, str]] = []
        cursor: PageChainRoot | None = root
        expected_index = root.page_index
        while cursor is not None:
            if cursor.page_ref in seen_pages:
                raise kernel.FailClosedError(
                    "tx_decision_index_unavailable",
                    "Cycle detected in decision index chain.",
                    reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
                )
            seen_pages.add(cursor.page_ref)
            raw_page = storage.read_immutable_page(
                base_dir / cursor.page_ref,
                max_bytes=_DECISION_INDEX_PAGE_MAX_BYTES,
                expected_sha256=cursor.digest.value,
                ensure_durable=True,
            )
            header = storage.require_mapping_exact_keys(
                raw_page,
                frozenset({"schema_format", "kind", "task_id", "page_index", "prev_page", "items"}),
                record_type=_DECISION_INDEX_KIND,
            )
            if (
                header["kind"] != _DECISION_INDEX_KIND
                or header["task_id"] != task.task_id.value
                or header["page_index"] != expected_index
                or type(header["items"]) is not list
            ):
                raise kernel.FailClosedError(
                    "tx_decision_index_unavailable",
                    f"Corrupt decision index page {cursor.page_ref}.",
                    reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
                )
            for item in header["items"]:
                entry = storage.require_mapping_exact_keys(
                    item, frozenset({"tx_id", "sha256"}), record_type="tx_decision_index_entry"
                )
                indexed_entries.append((kernel.TxId(entry["tx_id"]), kernel.Digest(entry["sha256"]).value))
            prev_raw = header["prev_page"]
            if prev_raw is None:
                cursor = None
            else:
                pm = storage.require_mapping_exact_keys(
                    prev_raw, frozenset({"page_ref", "page_index", "digest"}), record_type="decisions.prev_page"
                )
                cursor = PageChainRoot(pm["page_ref"], pm["page_index"], kernel.Digest(pm["digest"]), 1)
            expected_index -= 1
        if len(indexed_entries) != task.tx_decisions.cold_count:
            raise kernel.FailClosedError(
                "tx_decision_index_unavailable",
                f"Cold decision index count mismatch ({len(indexed_entries)} != {task.tx_decisions.cold_count}).",
                reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
            )
        for tx_id, expected_sha in indexed_entries:
            cold_path = self._layout.task_decision_file(task.task_id, tx_id)
            raw = self._storage.read_bytes_limited(
                cold_path, max_bytes=DECISION_COLD_MAX_BYTES, record_type="tx_decision_cold"
            )
            if storage.sha256_bytes(raw) != expected_sha:
                raise kernel.FailClosedError(
                    "tx_decision_cold_corrupt",
                    f"Cold decision SHA-256 mismatch at {cold_path}.",
                    reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
                )
            self._storage.ensure_file_and_parent_durable(
                cold_path, expected_sha256=expected_sha, max_bytes=DECISION_COLD_MAX_BYTES
            )
            decoded = storage.decode_strict_json_object(
                raw, max_bytes=DECISION_COLD_MAX_BYTES, record_type="tx_decision_cold"
            )
            rec, cold_inc = TxDecisionRecord.from_cold_with_incarnation(decoded)
            if rec.tx_id != tx_id or cold_inc != task.cell_incarnation or rec.rev > task.rev.value:
                raise kernel.FailClosedError(
                    "tx_decision_cold_corrupt",
                    f"Cold decision provenance mismatch for {tx_id.value!r}.",
                    reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
                )
            records.append(rec)
        return tuple(records)

    def _current_utc(self) -> datetime:
        current = self._now_fn()
        if type(current) is not datetime or current.tzinfo is not timezone.utc:
            raise kernel.ValidationError("invalid_now_fn_value", "now_fn must return a UTC-aware datetime.")
        return current

    def _verify_winning_last_archive_revocation(
        self,
        task: TaskAggregate,
        claimant: kernel.LaunchClaimant,
    ) -> str | None:
        """Verify winning ``task.last_archive_ref`` digest and unconsumed attempt match (ignores orphans)."""
        if task.last_archive_ref is None:
            return None
        verified = self._tasks.verify_winning_archive_pair(task, ensure_durable=False)
        claim_data = verified.claim_data
        attempt_data = verified.attempt_data
        if (
            claim_data.get("task_id") == task.task_id.value
            and claim_data.get("attempt_id") == claimant.attempt_id.value
            and claim_data.get("fencing_token") == claimant.fencing_token.value
            and (claim_data.get("launch_was_unconsumed") is True or claim_data.get("launch_consumed") is False)
            and attempt_data.get("task_id") == task.task_id.value
            and attempt_data.get("attempt_id") == claimant.attempt_id.value
            and attempt_data.get("fencing_token") == claimant.fencing_token.value
            and (attempt_data.get("launch_was_unconsumed") is True or attempt_data.get("launch_consumed") is False)
        ):
            self._storage.ensure_file_and_parent_durable(verified.claim_path, max_bytes=CLAIM_ARCHIVE_MAX_BYTES)
            self._storage.ensure_file_and_parent_durable(verified.attempt_path, max_bytes=ATTEMPT_ARCHIVE_MAX_BYTES)
            return verified.ref.claim_ref
        return None

    def _evaluate_claim_eligibility(
        self,
        req: CommitClaimRequest,
        *,
        task: TaskAggregate,
        group: GroupAggregate | None,
        gather_slot: GatherSlotSnapshot,
        registration: RegistrationRecord | None,
        actor: kernel.VerifiedActor,
        target_task: TaskAggregate | None = None,
        target_tombstone: bool = False,
        target_group: GroupAggregate | None = None,
    ) -> tuple[bool, bool, bool, bool, kernel.ReasonRef | None]:
        """Return ``(eligible, clear_overlay, clear_slot, clear_target_overlay, reject_reason)``."""
        if task.phase != "queued":
            return False, False, False, False, project_reason(ProjectReasonCode.VALIDATION_FAILED)
        if task.active_claim is not None or task.current_attempt is not None:
            return False, False, False, False, project_reason(ProjectReasonCode.CAS_CONFLICT)
        if task.control.cleanup_pending or task.control.cleanup_op_id is not None:
            return False, False, False, False, project_reason(ProjectReasonCode.VALIDATION_FAILED)
        if task.scheduling.paused:
            return False, False, False, False, project_reason(ProjectReasonCode.VALIDATION_FAILED)
        if task.control.cancellation_requested_at is not None or task.control.cancellation_op_id is not None:
            return False, False, False, False, project_reason(ProjectReasonCode.VALIDATION_FAILED)

        sub_reason = self._check_submission_visibility(task)
        if sub_reason is not None:
            return False, False, False, False, sub_reason

        dep_reason = self._check_dependency_readiness(task)
        if dep_reason is not None:
            return False, False, False, False, dep_reason

        if registration is None:
            return False, False, False, False, _project_reason_code("machine_not_registered")
        if (
            registration.status != "eligible"
            or registration.runtime_id != actor.runtime_id
            or registration.registration_generation != actor.registration_generation
        ):
            return False, False, False, False, _project_reason_code("registration_ineligible")

        if task.spec_ref.lane is kernel.Lane.GPU:
            if len(req.assigned_gpus) != task.spec_ref.requested_gpus or req.assigned_cpus != 0:
                return False, False, False, False, project_reason(ProjectReasonCode.VALIDATION_FAILED)
        elif req.assigned_gpus or req.assigned_cpus != (task.spec_ref.requested_cpus or 0):
            return False, False, False, False, project_reason(ProjectReasonCode.VALIDATION_FAILED)

        if task.placement.mode is kernel.PlacementMode.MACHINES and req.machine_name not in task.placement.machines:
            return False, False, False, False, project_reason(ProjectReasonCode.VALIDATION_FAILED)

        if task.group_name is not None:
            if group is None or group.name != task.group_name or group.dispatch_state != "active":
                return False, False, False, False, project_reason(ProjectReasonCode.VALIDATION_FAILED)
            worker = group.worker_set.get(req.machine_name.value)
            if worker is None or worker.state != "active":
                return False, False, False, False, project_reason(ProjectReasonCode.VALIDATION_FAILED)
            if (
                req.expected_group_worker_set_epoch is not None
                and group.worker_set_epoch != req.expected_group_worker_set_epoch
            ):
                return False, False, False, False, project_reason(ProjectReasonCode.CAS_CONFLICT)
            if req.expected_worker_state_epoch is not None and worker.state_epoch != req.expected_worker_state_epoch:
                return False, False, False, False, project_reason(ProjectReasonCode.CAS_CONFLICT)
            expected_role = "borrow" if req.admitted_as_borrow else "primary"
            if worker.scheduling_role != expected_role:
                return False, False, False, False, project_reason(ProjectReasonCode.CAS_CONFLICT)
            if task.spec_ref.lane is kernel.Lane.GPU:
                if worker.gpu_limit_gpus is not None and (
                    req.machine_view is None or not req.machine_view.group_usage_known
                ):
                    return False, False, False, False, kernel.ReasonRef("scheduler", "group_usage_unknown")
                if not kernel.fits_worker_gpu_limit(
                    task.spec_ref.requested_gpus,
                    worker.gpu_limit_gpus,
                    used=req.group_gpu_usage,
                ):
                    return False, False, False, False, project_reason(ProjectReasonCode.VALIDATION_FAILED)
            if _group_barrier_blocks_seq(group, task.group_seq):
                return False, False, False, False, project_reason(ProjectReasonCode.VALIDATION_FAILED)
        elif task.placement.mode is kernel.PlacementMode.GROUP:
            return False, False, False, False, project_reason(ProjectReasonCode.VALIDATION_FAILED)

        binding = task.scheduling.gather
        if binding is not None and binding.target_machine != req.machine_name:
            return False, False, False, False, project_reason(ProjectReasonCode.CAS_CONFLICT)

        clear_overlay = binding is not None and binding.target_machine == req.machine_name
        clear_slot = False
        clear_target_overlay = False
        if gather_slot.phase == "ARMING":
            new_target = gather_slot.arming_new_target
            matches_self = (
                new_target is not None
                and new_target.task_id == req.task_id
                and gather_slot.arming_old_target is None
                and (
                    binding is None
                    or (binding.gather_id == new_target.gather_id and binding.generation == new_target.generation)
                )
            )
            if not matches_self:
                return False, False, False, False, project_reason(ProjectReasonCode.CAS_CONFLICT)
            clear_slot = True
        elif gather_slot.phase == "ACTIVE":
            active = gather_slot.active_target
            assert active is not None
            if active.task_id == req.task_id:
                if binding is not None and (
                    binding.gather_id != active.gather_id or binding.generation != active.generation
                ):
                    return False, False, False, False, project_reason(ProjectReasonCode.CAS_CONFLICT)
                clear_slot = True
            elif task.spec_ref.lane is kernel.Lane.GPU:
                target_eligible, _ = check_gather_eligibility(
                    target_task,
                    has_tombstone=target_tombstone,
                    machine_name=req.machine_name,
                    group=target_group,
                    allow_existing_target=active,
                    require_existing_target=True,
                )
                if not target_eligible:
                    clear_target_overlay = (
                        target_task is not None
                        and not target_tombstone
                        and _matches_binding(target_task, req.machine_name, active)
                    )
                    clear_slot = True
                else:
                    if req.gather_target_group_name is not None and (
                        active.group_name is None or req.gather_target_group_name != active.group_name.value
                    ):
                        return False, False, False, False, project_reason(ProjectReasonCode.CAS_CONFLICT)
                    if (
                        req.machine_view is not None
                        and active.group_name is not None
                        and active.group_name in req.machine_view.group_gpu_usage
                    ):
                        gather_group_gpu_usage = req.machine_view.group_gpu_usage[active.group_name]
                    elif req.gather_target_group_gpu_usage is not None:
                        gather_group_gpu_usage = req.gather_target_group_gpu_usage
                    elif active.group_name is not None and task.group_name == active.group_name:
                        gather_group_gpu_usage = req.group_gpu_usage
                    else:
                        gather_group_gpu_usage = 0
                    target_worker = (
                        None if target_group is None else target_group.worker_set.get(req.machine_name.value)
                    )
                    gather_group_gpu_limit = (
                        target_worker.gpu_limit_gpus if target_worker is not None else req.group_gpu_limit
                    )
                    if (
                        active.group_name is not None
                        and gather_group_gpu_limit is not None
                        and req.gather_target_group_gpu_usage is None
                        and (req.machine_view is None or not req.machine_view.group_usage_known)
                    ):
                        return False, False, False, False, kernel.ReasonRef("scheduler", "group_usage_unknown")
                    view = (
                        req.machine_view
                        if req.machine_view is not None
                        else kernel.MachineView(machine_name=req.machine_name)
                    )
                    decision = kernel.evaluate_gather_policy(
                        view,
                        requested_gpus=gather_slot.requested_gpus or 1,
                        group_gpu_usage=gather_group_gpu_usage,
                        group_gpu_limit=gather_group_gpu_limit,
                        target_task_id=active.task_id,
                        target_group_name=active.group_name,
                        authority_known=req.machine_view is not None,
                    )
                    comp = kernel.evaluate_gather_competitor_admission(
                        decision,
                        competitor_gpus=task.spec_ref.requested_gpus,
                        same_group=task.group_name == active.group_name,
                        machine_view=req.machine_view,
                        competitor_task_id=req.task_id,
                    )
                    if not comp.allowed:
                        return (
                            False,
                            False,
                            False,
                            False,
                            comp.reason or project_reason(ProjectReasonCode.CAS_CONFLICT),
                        )
        return True, clear_overlay, clear_slot, clear_target_overlay, None

    def commit_claim(
        self,
        req: CommitClaimRequest,
        *,
        actor: kernel.VerifiedActor,
        fence: storage.MutationFence | None = None,
    ) -> CommitClaimOutcome:
        """Claim a queued Task under ``10(SH) -> [40(EX)] -> 50(EX) -> [60(EX)] -> [67(SH)] -> 81(EX)``."""
        _require_type("req", req, CommitClaimRequest)
        _require_type("actor", actor, kernel.VerifiedActor)
        _require_type("fence", fence, storage.MutationFence, optional=True)
        actor.require(kernel.PrincipalCapabilities.CLAIM_AND_RENEW, operation="commit_claim")
        assert actor.runtime_id is not None and actor.registration_generation is not None

        now_dt, updated_ts = _normalize_utc(req.updated_at, "updated_at")
        canonical_fields: dict[str, Any] = {
            "op": "commit_claim",
            "task_id": req.task_id.value,
            "tx_id": req.tx_id.value,
            "machine_name": req.machine_name.value,
            "acquisition_id": req.acquisition_id.value,
            "assigned_gpus": list(req.assigned_gpus),
            "assigned_cpus": req.assigned_cpus,
            "authority_mode": req.authority_mode.value,
            "admitted_as_borrow": req.admitted_as_borrow,
            "runtime_id": actor.runtime_id.value,
            "registration_generation": actor.registration_generation.value,
        }
        if req.claim_digest is not None:
            canonical_fields["claim_digest"] = req.claim_digest.value
        input_digest = kernel.Digest(storage.canonical_json_digest(canonical_fields))
        # N03: Always hold PROJECT_CONFIG(69, SH) through obs:<shard> pending intent write and
        # Task CAS classification so concurrent lease-policy mutations cannot race new claims.

        for _ in range(_MAX_PLAN_RETRIES):
            self._locks.assert_stack_empty()
            if self._tasks.has_tombstone(req.task_id):
                return CommitClaimOutcome(
                    status="rejected",
                    task_id=req.task_id,
                    tx_id=req.tx_id,
                    reason=project_reason(ProjectReasonCode.TASK_CLEANED),
                )
            pre_task = self._tasks.read_task(req.task_id, ensure_durable=False)
            if pre_task is None:
                return CommitClaimOutcome(
                    status="rejected",
                    task_id=req.task_id,
                    tx_id=req.tx_id,
                    reason=project_reason(ProjectReasonCode.TASK_NOT_FOUND),
                )
            pre_group = pre_task.group_name
            pre_gather_slot = self._gathers.read_gather_slot(req.machine_name, ensure_durable=False)
            need_gather = (
                pre_task.spec_ref.lane is kernel.Lane.GPU
                or pre_task.scheduling.gather is not None
                or pre_gather_slot.phase != "IDLE"
            )
            pre_target_task_id: kernel.TaskId | None = None
            pre_target_group: kernel.GroupName | None = None
            if (
                pre_task.spec_ref.lane is kernel.Lane.GPU
                and pre_gather_slot.phase == "ACTIVE"
                and pre_gather_slot.active_target is not None
                and pre_gather_slot.active_target.task_id != req.task_id
            ):
                pre_target_task_id = pre_gather_slot.active_target.task_id
                pre_target_group = pre_gather_slot.active_target.group_name
                if pre_target_group is None and not self._tasks.has_tombstone(pre_target_task_id):
                    pre_target_task = self._tasks.read_task(pre_target_task_id, ensure_durable=False)
                    if pre_target_task is not None:
                        pre_target_group = pre_target_task.group_name
            need_machine = self._layout.machine_lock_file(req.machine_name).exists()

            specs: list[LockSpec] = [LockSpec(self._locks.schema_key(), mode="shared", create=False)]
            planned_groups = {g for g in (pre_group, pre_target_group) if g is not None}
            for grp_name in sorted(planned_groups, key=lambda g: g.value):
                specs.append(LockSpec(self._locks.group_key(grp_name), mode="exclusive"))
            planned_tasks = {req.task_id}
            if pre_target_task_id is not None:
                planned_tasks.add(pre_target_task_id)
            for tid in sorted(planned_tasks, key=lambda t: t.value):
                specs.append(LockSpec(self._locks.task_key(tid), mode="exclusive"))
            if need_gather:
                specs.append(LockSpec(self._locks.gather_key(req.machine_name), mode="exclusive"))
            if need_machine:
                specs.append(LockSpec(self._locks.machine_key(req.machine_name), mode="shared", create=False))
            specs.append(LockSpec(self._locks.project_config_key(), mode="shared", create=False))

            committed_outcome: CommitClaimOutcome | None = None
            try:
                with ExitStack() as stack:
                    stack.enter_context(storage.fenced_mutations(fence))
                    if self._tx.require_class_a_for_multiwriter:
                        self._config.require_multiwriter_qualified()
                    _ensure_all_acquired(stack.enter_context(self._locks.acquire_specs(specs)))
                    if self._tx.require_class_a_for_multiwriter:
                        self._config.require_multiwriter_qualified()

                    if self._tasks.has_tombstone(req.task_id):
                        return CommitClaimOutcome(
                            status="rejected",
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            reason=project_reason(ProjectReasonCode.TASK_CLEANED),
                        )
                    task = self._tasks.read_task(req.task_id, ensure_durable=True)
                    if task is None:
                        return CommitClaimOutcome(
                            status="rejected",
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            reason=project_reason(ProjectReasonCode.TASK_NOT_FOUND),
                        )
                    if task.group_name != pre_group:
                        raise _PlanChanged()

                    existing = self._lookup_decision_checked(
                        task,
                        req.tx_id,
                        expected_subject_kind=kernel.TxSubjectKind.COMMIT_CLAIM,
                        expected_op_kind="commit_claim",
                        expected_input_digest=input_digest,
                    )
                    if existing is not None:
                        if existing.outcome == "sealed_rejected":
                            return CommitClaimOutcome(
                                status="rejected",
                                task_id=req.task_id,
                                tx_id=req.tx_id,
                                task=task,
                                decision=existing,
                                reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
                            )
                        orig_attempt = existing.summary.get("attempt_id")
                        orig_token = existing.summary.get("fencing_token")
                        orig_acq = existing.summary.get("acquisition_id")
                        claim_match = (
                            task.active_claim is not None
                            and task.active_claim.attempt_id.value == orig_attempt
                            and task.active_claim.fencing_token.value == orig_token
                            and (orig_acq is None or task.active_claim.acquisition_id.value == orig_acq)
                        )
                        replayed_claim = task.active_claim if claim_match else None
                        lease_rec = (
                            read_task_lease(
                                self._layout,
                                storage=self._storage,
                                task_id=req.task_id,
                                fencing_token=replayed_claim.fencing_token,
                            )
                            if replayed_claim is not None
                            and replayed_claim.authority_mode is kernel.AuthorityMode.BOUNDED_LEASE
                            else None
                        )
                        return CommitClaimOutcome(
                            status="replayed",
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            task=task,
                            active_claim=replayed_claim,
                            lease=lease_rec,
                            decision=existing,
                        )

                    if req.expected_task_rev is not None and task.rev != req.expected_task_rev.value:
                        return CommitClaimOutcome(
                            status="conflict",
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            task=task,
                            reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
                        )

                    gather_slot = (
                        self._gathers.read_gather_slot(req.machine_name, ensure_durable=True)
                        if need_gather
                        else self._gathers.read_gather_slot(req.machine_name, ensure_durable=False)
                    )
                    if not need_gather and (task.scheduling.gather is not None or gather_slot.phase != "IDLE"):
                        raise _PlanChanged()
                    if not need_machine and self._layout.machine_lock_file(req.machine_name).exists():
                        raise _PlanChanged()

                    group = (
                        None
                        if task.group_name is None
                        else self._groups.read_group(task.group_name, ensure_durable=True)
                    )
                    registration = (
                        self._registrations.read_machine_registration(req.machine_name, ensure_durable=True)
                        if need_machine
                        else None
                    )
                    # Check Rank 70(SH) cleanly before acquiring Rank 81(EX) scopes.
                    if self._obligations.has_active_obligation("task_cleanup", req.task_id.value):
                        return CommitClaimOutcome(
                            status="rejected",
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            task=task,
                            reason=project_reason(ProjectReasonCode.VALIDATION_FAILED),
                        )

                    target_tombstone = False
                    target_task: TaskAggregate | None = None
                    target_group: GroupAggregate | None = None
                    if (
                        task.spec_ref.lane is kernel.Lane.GPU
                        and gather_slot.phase == "ACTIVE"
                        and gather_slot.active_target is not None
                        and gather_slot.active_target.task_id != req.task_id
                    ):
                        active_ref = gather_slot.active_target
                        if active_ref.task_id != pre_target_task_id:
                            raise _PlanChanged()
                        target_tombstone = self._tasks.has_tombstone(active_ref.task_id)
                        if not target_tombstone:
                            target_task = self._tasks.read_task(active_ref.task_id, ensure_durable=True)
                        if target_task is not None:
                            locked_target_group = target_task.group_name
                            if locked_target_group != pre_target_group:
                                raise _PlanChanged()
                            if locked_target_group is not None:
                                target_group = (
                                    group
                                    if (group is not None and group.name == locked_target_group)
                                    else self._groups.read_group(locked_target_group, ensure_durable=True)
                                )

                    eligible, clear_overlay, clear_slot, clear_target_overlay, reject_reason = (
                        self._evaluate_claim_eligibility(
                            req,
                            task=task,
                            group=group,
                            gather_slot=gather_slot,
                            registration=registration,
                            actor=actor,
                            target_task=target_task,
                            target_tombstone=target_tombstone,
                            target_group=target_group,
                        )
                    )
                    if not eligible:
                        return CommitClaimOutcome(
                            status="rejected",
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            task=task,
                            reason=reject_reason,
                        )

                    assert task.rev is not None and task.cell_incarnation is not None
                    target_rev = task.rev.value + 1
                    fencing_token = kernel.FencingToken(task.fencing_epoch + 1)
                    attempt_number = task.next_attempt_number
                    attempt_id = kernel.AttemptId(req.task_id, attempt_number)
                    nonce = secrets.token_hex(16)

                    eval_now = self._current_utc() if req.updated_at is None else now_dt
                    if req.updated_at is None:
                        updated_ts = kernel.format_utc_seconds(eval_now)
                    clock_evidence: dict[str, Any] | None = None
                    lease_exp_ts: str | None = None
                    conservative_bound: float | None = None
                    obs = req.clock_observation
                    if req.authority_mode is kernel.AuthorityMode.BOUNDED_LEASE:
                        assert obs is not None
                        lease_policy = self._lease_policies.read_lease_policy()
                        obs_boot_id, obs_mono = _clock_boot_and_mono(req.updated_at, req.now_monotonic)
                        obs_reason, conservative_bound = _validate_clock_observation_for_lease(
                            obs,
                            lease_policy,
                            now_dt=eval_now,
                            now_monotonic=obs_mono,
                            current_boot_id=obs_boot_id,
                        )
                        if obs_reason is not None or conservative_bound is None:
                            return CommitClaimOutcome(
                                status="rejected",
                                task_id=req.task_id,
                                tx_id=req.tx_id,
                                task=task,
                                reason=obs_reason,
                            )
                        policy_ttl = (
                            lease_policy.ttl_seconds
                            if (req.lease_expires_at is None and req.lease_ttl_seconds is None)
                            else None
                        )
                        lease_exp_ts = _validate_lease_expiry(
                            now_dt=eval_now,
                            now_str=updated_ts,
                            explicit_expires_at=req.lease_expires_at,
                            explicit_ttl_seconds=req.lease_ttl_seconds,
                            policy_ttl_seconds=policy_ttl,
                        )
                        clock_evidence = {
                            "observation_id": obs.observation_id,
                            "provider": obs.provider.value,
                            "bound_seconds": conservative_bound,
                        }

                    owner_scope = ready_owner_scope_key(task.placement, group_name=task.group_name)
                    tx_touches: list[tuple[ScopeTouch, kernel.TxId]] = [
                        (
                            ScopeTouch(
                                scope_key=owner_scope,
                                entity_kind="task",
                                subject_kind=kernel.TxSubjectKind.COMMIT_CLAIM,
                                subject_id=req.task_id.value,
                                min_source_rev=target_rev,
                                op_kind="commit_claim",
                            ),
                            req.tx_id,
                        ),
                        (
                            ScopeTouch(
                                scope_key=observation_shard_scope_key(req.task_id),
                                entity_kind="task",
                                subject_kind=kernel.TxSubjectKind.COMMIT_CLAIM,
                                subject_id=req.task_id.value,
                                min_source_rev=target_rev,
                                op_kind="commit_claim",
                            ),
                            req.tx_id,
                        ),
                    ]
                    rel_tx_id: kernel.TxId | None = None
                    if clear_target_overlay and target_task is not None and target_task.rev is not None:
                        rel_tx_id = kernel.TxId(f"gth-rel-{secrets.token_hex(8)}")
                        target_next_rev = target_task.rev.value + 1
                        target_owner_scope = ready_owner_scope_key(
                            target_task.placement, group_name=target_task.group_name
                        )
                        tx_touches.append(
                            (
                                ScopeTouch(
                                    scope_key=target_owner_scope,
                                    entity_kind="task",
                                    subject_kind=None,
                                    subject_id=target_task.task_id.value,
                                    min_source_rev=target_next_rev,
                                    op_kind="gather_auto_release",
                                ),
                                rel_tx_id,
                            )
                        )
                        tx_touches.append(
                            (
                                ScopeTouch(
                                    scope_key=observation_shard_scope_key(target_task.task_id),
                                    entity_kind="task",
                                    subject_kind=None,
                                    subject_id=target_task.task_id.value,
                                    min_source_rev=target_next_rev,
                                    op_kind="gather_auto_release",
                                ),
                                rel_tx_id,
                            )
                        )
                    if clear_slot:
                        next_gather_rev = 1 if gather_slot.rev is None else gather_slot.rev.value + 1
                        tx_touches.append(
                            (
                                ScopeTouch(
                                    scope_key=kernel.ScopeKey(f"ready:gather.{req.machine_name.value}"),
                                    entity_kind="gather",
                                    subject_kind=None,
                                    subject_id=req.machine_name.value,
                                    min_source_rev=next_gather_rev,
                                    op_kind="gather_clear_on_claim",
                                    domain_meta_updates={"gather_rev": next_gather_rev},
                                ),
                                req.tx_id,
                            )
                        )
                    self._enter_and_mark_tx_touches(stack, tx_touches, updated_at=updated_ts, actor=actor)

                    # G-15 authority-first: clear an ineligible target's matching Gather overlay BEFORE
                    # claiming the competitor or clearing the machine slot.
                    released_target_events: list[DomainEvent] = []
                    if clear_target_overlay and target_task is not None:
                        assert rel_tx_id is not None
                        try:
                            cleared_target = self._gathers._cas_task_gather_overlay(
                                target_task,
                                None,
                                tx_id=rel_tx_id,
                                actor=actor,
                                updated_at=updated_ts,
                                op_id=gather_slot.op_id,
                            )
                        except _GatherCasLost:
                            raise _PlanChanged()
                        except _GatherCasUnknown as exc:
                            return CommitClaimOutcome(
                                status="unknown",
                                task_id=req.task_id,
                                tx_id=req.tx_id,
                                reason=exc.reason_ref,
                            )
                        released_target_events.append(
                            _task_upsert_event(cleared_target, rel_tx_id, entered_terminal=False)
                        )

                    new_claim = TaskActiveClaim(
                        attempt_id=attempt_id,
                        attempt_number=attempt_number,
                        fencing_token=fencing_token,
                        machine_name=req.machine_name,
                        runtime_id=actor.runtime_id,
                        registration_generation=actor.registration_generation,
                        acquisition_id=req.acquisition_id,
                        assigned_gpus=req.assigned_gpus,
                        assigned_cpus=req.assigned_cpus,
                        authority_mode=req.authority_mode,
                        clock_evidence=clock_evidence,
                        initial_lease_expires_at=lease_exp_ts,
                        group_dispatch_epoch=None if group is None else group.dispatch_epoch,
                        group_worker_set_epoch=None if group is None else group.worker_set_epoch,
                        admitted_as_borrow=req.admitted_as_borrow,
                        termination_decision=None,
                    )
                    new_attempt = TaskCurrentAttempt(
                        attempt_id=attempt_id,
                        attempt_number=attempt_number,
                        phase="claimed",
                        launch_id=None,
                        launch_authorized_at=None,
                        launch_handoff_timeout_seconds=None,
                        launch_consumed=False,
                        launch_claimant=None,
                        process_identity=None,
                        timestamps={"claimed_at": updated_ts},
                    )
                    claim_summary: dict[str, Any] = {
                        "attempt_id": attempt_id.value,
                        "fencing_token": fencing_token.value,
                        "machine_name": req.machine_name.value,
                        "acquisition_id": req.acquisition_id.value,
                    }
                    if req.claim_digest is not None:
                        claim_summary["claim_digest"] = req.claim_digest.value
                    decision = TxDecisionRecord(
                        tx_id=req.tx_id,
                        subject_kind=kernel.TxSubjectKind.COMMIT_CLAIM,
                        op_kind="commit_claim",
                        outcome="committed",
                        commit_nonce=nonce,
                        input_digest=input_digest,
                        rev=target_rev,
                        summary=claim_summary,
                    )
                    new_sched = replace(
                        task.scheduling,
                        ready_generation=task.scheduling.ready_generation + 1,
                        gather=None if clear_overlay else task.scheduling.gather,
                    )
                    bounded, pre_commit = self._tasks.prepare_overflows(
                        task,
                        tx_id=req.tx_id,
                        add_decisions=(decision,),
                        phase="running",
                        phase_reason=None,
                        phase_changed_at=updated_ts,
                        scheduling=new_sched,
                        fencing_epoch=fencing_token.value,
                        next_attempt_number=attempt_number + 1,
                        active_claim=new_claim,
                        current_attempt=new_attempt,
                        updated_at=updated_ts,
                        actor=TaskActor.from_verified(actor),
                    )
                    pre_commit()
                    if obs is not None:
                        archive_clock_observation(
                            self._layout,
                            storage=self._storage,
                            machine_name=req.machine_name,
                            observation_id=obs.observation_id,
                            observation=obs,
                        )

                    lease_record: TaskLeaseRecord | None = None
                    if req.authority_mode is kernel.AuthorityMode.BOUNDED_LEASE:
                        assert obs is not None and lease_exp_ts is not None and conservative_bound is not None
                        lease_record = write_task_lease(
                            self._layout,
                            storage=self._storage,
                            locks=self._locks,
                            record=TaskLeaseRecord(
                                task_id=req.task_id,
                                attempt_id=attempt_id,
                                fencing_token=fencing_token,
                                machine_name=req.machine_name,
                                lease_seq=1,
                                renewed_at=updated_ts,
                                lease_expires_at=lease_exp_ts,
                                clock_observation_id=obs.observation_id,
                                clock_error_bound_seconds=conservative_bound,
                            ),
                            allow_orphan_initial_replace=(task.active_claim is None),
                        )

                    cas_status, res_task, replay, cas_reason = self._publish_task_cas_and_classify(
                        task=task,
                        bounded=bounded,
                        tx_id=req.tx_id,
                        nonce=nonce,
                        expected_subject_kind=kernel.TxSubjectKind.COMMIT_CLAIM,
                        expected_op_kind="commit_claim",
                        expected_input_digest=input_digest,
                    )
                    if lease_record is not None and cas_status in {"conflict", "replayed"}:
                        keep_lease = (
                            cas_status == "replayed"
                            and res_task is not None
                            and res_task.active_claim is not None
                            and res_task.active_claim.fencing_token == fencing_token
                        )
                        if not keep_lease:
                            try:
                                self._layout.task_lease_file(req.task_id, fencing_token).unlink()
                            except OSError:
                                pass
                    if cas_status == "won":
                        assert res_task is not None
                        committed_task = res_task
                        events: list[DomainEvent] = [
                            *released_target_events,
                            _task_upsert_event(committed_task, req.tx_id, entered_terminal=False),
                        ]
                        cleared_slot: GatherSlotSnapshot | None = None
                        if clear_slot:
                            cleared_slot = self._cas_gather_slot_idle(
                                gather_slot,
                                tx_id=req.tx_id,
                                actor=actor,
                                updated_at=updated_ts,
                            )
                            if cleared_slot is not None and cleared_slot.rev is not None:
                                events.append(
                                    GatherSlotUpdatedEvent(
                                        machine_name=req.machine_name,
                                        gather_rev=cleared_slot.rev,
                                        tx_id=req.tx_id,
                                        phase=cleared_slot.phase,
                                        affected_task_ids=(req.task_id,),
                                    )
                                )
                        committed_outcome = CommitClaimOutcome(
                            status="committed",
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            task=committed_task,
                            active_claim=committed_task.active_claim,
                            lease=lease_record,
                            gather_slot=cleared_slot,
                            decision=committed_task.tx_decisions.hot.get(req.tx_id.value, decision),
                            events=tuple(events),
                        )
                    elif cas_status == "replayed":
                        assert res_task is not None
                        orig_attempt = None if replay is None else replay.summary.get("attempt_id")
                        orig_token = None if replay is None else replay.summary.get("fencing_token")
                        orig_acq = None if replay is None else replay.summary.get("acquisition_id")
                        claim_match = (
                            replay is not None
                            and res_task.active_claim is not None
                            and res_task.active_claim.attempt_id.value == orig_attempt
                            and res_task.active_claim.fencing_token.value == orig_token
                            and (orig_acq is None or res_task.active_claim.acquisition_id.value == orig_acq)
                        )
                        replayed_claim = res_task.active_claim if claim_match else None
                        replayed_lease = (
                            read_task_lease(
                                self._layout,
                                storage=self._storage,
                                task_id=req.task_id,
                                fencing_token=replayed_claim.fencing_token,
                            )
                            if replayed_claim is not None
                            and replayed_claim.authority_mode is kernel.AuthorityMode.BOUNDED_LEASE
                            else None
                        )
                        return CommitClaimOutcome(
                            status="replayed",
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            task=res_task,
                            active_claim=replayed_claim,
                            lease=replayed_lease,
                            decision=replay,
                        )
                    else:
                        return CommitClaimOutcome(
                            status=cas_status,
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            reason=cas_reason,
                        )
            except _PlanChanged:
                continue

            assert committed_outcome is not None
            self._tx.dispatch_committed_events(
                committed_outcome.events,
                tx_id=req.tx_id,
                updated_at=updated_ts,
                emit_hint_on_empty=False,
            )
            return committed_outcome

        return CommitClaimOutcome(
            status="conflict",
            task_id=req.task_id,
            tx_id=req.tx_id,
            reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
        )

    def renew_attempt_lease(
        self,
        req: RenewLeaseRequest,
        *,
        actor: kernel.VerifiedActor,
        fence: storage.MutationFence | None = None,
    ) -> RenewLeaseOutcome:
        """Renew ``lease.<fencing_token>.json`` under ``10(SH) -> 50(EX)`` with zero Task rev bump."""
        _require_type("req", req, RenewLeaseRequest)
        _require_type("actor", actor, kernel.VerifiedActor)
        _require_type("fence", fence, storage.MutationFence, optional=True)
        actor.require(kernel.PrincipalCapabilities.CLAIM_AND_RENEW, operation="renew_attempt_lease")

        now_dt, renewed_ts = _normalize_utc(req.renewed_at, "renewed_at")
        need_policy = req.lease_expires_at is None and req.lease_ttl_seconds is None
        specs: list[LockSpec] = [
            LockSpec(self._locks.schema_key(), mode="shared", create=False),
            LockSpec(self._locks.task_key(req.task_id), mode="exclusive"),
            LockSpec(self._locks.project_config_key(), mode="shared", create=False),
        ]

        self._locks.assert_stack_empty()
        with storage.fenced_mutations(fence):
            if self._tx.require_class_a_for_multiwriter:
                self._config.require_multiwriter_qualified()
            with self._locks.acquire_specs(specs) as acqs:
                _ensure_all_acquired(acqs)
                if self._tx.require_class_a_for_multiwriter:
                    self._config.require_multiwriter_qualified()

                if self._tasks.has_tombstone(req.task_id):
                    return RenewLeaseOutcome(
                        status="rejected",
                        task_id=req.task_id,
                        attempt_id=req.attempt_id,
                        fencing_token=req.fencing_token,
                        reason=project_reason(ProjectReasonCode.TASK_CLEANED),
                    )
                try:
                    task = self._tasks.read_task(req.task_id, ensure_durable=True)
                except Exception as exc:
                    if _is_durability_or_indeterminate_error(exc):
                        return RenewLeaseOutcome(
                            status="unknown",
                            task_id=req.task_id,
                            attempt_id=req.attempt_id,
                            fencing_token=req.fencing_token,
                            reason=_reason_for_error(exc),
                        )
                    raise
                if task is None:
                    return RenewLeaseOutcome(
                        status="rejected",
                        task_id=req.task_id,
                        attempt_id=req.attempt_id,
                        fencing_token=req.fencing_token,
                        reason=project_reason(ProjectReasonCode.TASK_NOT_FOUND),
                    )
                if (
                    task.phase != "running"
                    or not _claim_identity_matches(
                        task,
                        attempt_id=req.attempt_id,
                        fencing_token=req.fencing_token,
                        machine_name=req.machine_name,
                        acquisition_id=req.acquisition_id,
                    )
                    or task.active_claim is None
                    or task.current_attempt is None
                    or not _actor_claim_matches(task.active_claim, actor, req.machine_name)
                    or task.current_attempt.phase != "claimed"
                    or task.active_claim.authority_mode is not kernel.AuthorityMode.BOUNDED_LEASE
                ):
                    return RenewLeaseOutcome(
                        status="rejected",
                        task_id=req.task_id,
                        attempt_id=req.attempt_id,
                        fencing_token=req.fencing_token,
                        task_rev=task.rev,
                        reason=project_reason(ProjectReasonCode.VALIDATION_FAILED),
                    )

                lease_policy = self._lease_policies.read_lease_policy()
                if req.clock_observation is None:
                    return RenewLeaseOutcome(
                        status="rejected",
                        task_id=req.task_id,
                        attempt_id=req.attempt_id,
                        fencing_token=req.fencing_token,
                        task_rev=task.rev,
                        reason=_project_reason_code("missing_clock_observation"),
                    )
                wall_now = self._current_utc()
                eval_now = wall_now if req.renewed_at is None else now_dt
                expiry_check_now = wall_now if req.renewed_at is None else max(now_dt, wall_now)
                if req.renewed_at is None:
                    renewed_ts = kernel.format_utc_seconds(eval_now)
                obs = req.clock_observation
                obs_boot_id, obs_mono = _clock_boot_and_mono(req.renewed_at, req.now_monotonic)
                obs_reason, bound_seconds = _validate_clock_observation_for_lease(
                    obs,
                    lease_policy,
                    now_dt=eval_now,
                    now_monotonic=obs_mono,
                    current_boot_id=obs_boot_id,
                )
                if obs_reason is not None or bound_seconds is None:
                    return RenewLeaseOutcome(
                        status="rejected",
                        task_id=req.task_id,
                        attempt_id=req.attempt_id,
                        fencing_token=req.fencing_token,
                        task_rev=task.rev,
                        reason=obs_reason,
                    )
                obs_id = obs.observation_id

                policy_ttl = lease_policy.ttl_seconds if need_policy else None
                lease_exp_ts = _validate_lease_expiry(
                    now_dt=eval_now,
                    now_str=renewed_ts,
                    explicit_expires_at=req.lease_expires_at,
                    explicit_ttl_seconds=req.lease_ttl_seconds,
                    policy_ttl_seconds=policy_ttl,
                )
                existing = read_task_lease(
                    self._layout,
                    storage=self._storage,
                    task_id=req.task_id,
                    fencing_token=req.fencing_token,
                )
                if existing is None:
                    return RenewLeaseOutcome(
                        status="rejected",
                        task_id=req.task_id,
                        attempt_id=req.attempt_id,
                        fencing_token=req.fencing_token,
                        task_rev=task.rev,
                        reason=_project_reason_code("lease_missing"),
                    )
                if not kernel.is_bounded_lease_current(
                    kernel.parse_utc_strict(existing.lease_expires_at),
                    bound_seconds,
                    now_utc=expiry_check_now,
                ):
                    return RenewLeaseOutcome(
                        status="rejected",
                        task_id=req.task_id,
                        attempt_id=req.attempt_id,
                        fencing_token=req.fencing_token,
                        task_rev=task.rev,
                        reason=_project_reason_code("lease_expired"),
                    )
                next_seq = req.lease_seq if req.lease_seq is not None else existing.lease_seq + 1
                candidate = TaskLeaseRecord(
                    task_id=req.task_id,
                    attempt_id=req.attempt_id,
                    fencing_token=req.fencing_token,
                    machine_name=req.machine_name,
                    lease_seq=next_seq,
                    renewed_at=renewed_ts,
                    lease_expires_at=lease_exp_ts,
                    clock_observation_id=obs_id,
                    clock_error_bound_seconds=bound_seconds,
                )
                existing_exp_dt = kernel.parse_utc_strict(existing.lease_expires_at)

                def _revalidate_renewal_before_replace() -> None:
                    check_wall_now = self._current_utc()
                    check_eval_now = check_wall_now if req.renewed_at is None else now_dt
                    check_expiry_now = check_wall_now if req.renewed_at is None else max(now_dt, check_wall_now)
                    check_boot_id, check_mono = _clock_boot_and_mono(req.renewed_at, req.now_monotonic)
                    check_reason, check_bound = _validate_clock_observation_for_lease(
                        obs,
                        lease_policy,
                        now_dt=check_eval_now,
                        now_monotonic=check_mono,
                        current_boot_id=check_boot_id,
                    )
                    if check_reason is not None or check_bound is None:
                        raise _PreLinkRejected(check_reason or _project_reason_code("clock_bound_exceeds_policy"))
                    if not kernel.is_bounded_lease_current(existing_exp_dt, check_bound, now_utc=check_expiry_now):
                        raise _PreLinkRejected(_project_reason_code("lease_expired"))

                try:
                    written = write_task_lease(
                        self._layout,
                        storage=self._storage,
                        locks=self._locks,
                        record=candidate,
                        before_replace=_revalidate_renewal_before_replace,
                    )
                except _PreLinkRejected as exc:
                    return RenewLeaseOutcome(
                        status="rejected",
                        task_id=req.task_id,
                        attempt_id=req.attempt_id,
                        fencing_token=req.fencing_token,
                        task_rev=task.rev,
                        reason=exc.reason,
                    )
                except kernel.ConflictError:
                    return RenewLeaseOutcome(
                        status="conflict",
                        task_id=req.task_id,
                        attempt_id=req.attempt_id,
                        fencing_token=req.fencing_token,
                        task_rev=task.rev,
                        reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
                    )
                return RenewLeaseOutcome(
                    status="renewed",
                    task_id=req.task_id,
                    attempt_id=req.attempt_id,
                    fencing_token=req.fencing_token,
                    lease=written,
                    task_rev=task.rev,
                )

    def authorize_launch(
        self,
        req: AuthorizeLaunchRequest,
        *,
        actor: kernel.VerifiedActor,
        fence: storage.MutationFence | None = None,
    ) -> AuthorizeLaunchOutcome:
        """Transition a matching claimed bounded-lease attempt to ``starting`` / ``holder_bound``."""
        _require_type("req", req, AuthorizeLaunchRequest)
        _require_type("actor", actor, kernel.VerifiedActor)
        _require_type("fence", fence, storage.MutationFence, optional=True)
        actor.require(kernel.PrincipalCapabilities.CLAIM_AND_RENEW, operation="authorize_launch")

        # Keep caller-supplied metadata timestamp separate from trusted in-lock evaluation time.
        caller_updated_ts = _normalize_utc(req.updated_at, "updated_at")[1] if req.updated_at is not None else None
        input_digest = kernel.Digest(
            storage.canonical_json_digest(
                {
                    "op": "authorize_launch",
                    "task_id": req.task_id.value,
                    "tx_id": req.tx_id.value,
                    "attempt_id": req.attempt_id.value,
                    "fencing_token": req.fencing_token.value,
                    "machine_name": req.machine_name.value,
                    "acquisition_id": req.acquisition_id.value,
                    "launch_id": req.launch_id.value,
                }
            )
        )

        for _ in range(_MAX_PLAN_RETRIES):
            self._locks.assert_stack_empty()
            if self._tasks.has_tombstone(req.task_id):
                return AuthorizeLaunchOutcome(
                    status="rejected",
                    task_id=req.task_id,
                    tx_id=req.tx_id,
                    reason=project_reason(ProjectReasonCode.TASK_CLEANED),
                )
            pre_task = self._tasks.read_task(req.task_id, ensure_durable=False)
            if pre_task is None:
                return AuthorizeLaunchOutcome(
                    status="rejected",
                    task_id=req.task_id,
                    tx_id=req.tx_id,
                    reason=project_reason(ProjectReasonCode.TASK_NOT_FOUND),
                )
            pre_group = pre_task.group_name
            specs: list[LockSpec] = [LockSpec(self._locks.schema_key(), mode="shared", create=False)]
            if pre_group is not None:
                specs.append(LockSpec(self._locks.group_key(pre_group), mode="exclusive"))
            specs.append(LockSpec(self._locks.task_key(req.task_id), mode="exclusive"))
            specs.append(LockSpec(self._locks.machine_key(req.machine_name), mode="shared", create=False))
            specs.append(LockSpec(self._locks.project_config_key(), mode="shared", create=False))

            committed_outcome: AuthorizeLaunchOutcome | None = None
            try:
                with ExitStack() as stack:
                    stack.enter_context(storage.fenced_mutations(fence))
                    if self._tx.require_class_a_for_multiwriter:
                        self._config.require_multiwriter_qualified()
                    _ensure_all_acquired(stack.enter_context(self._locks.acquire_specs(specs)))
                    if self._tx.require_class_a_for_multiwriter:
                        self._config.require_multiwriter_qualified()

                    if self._tasks.has_tombstone(req.task_id):
                        return AuthorizeLaunchOutcome(
                            status="rejected",
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            reason=project_reason(ProjectReasonCode.TASK_CLEANED),
                        )
                    task = self._tasks.read_task(req.task_id, ensure_durable=True)
                    if task is None:
                        return AuthorizeLaunchOutcome(
                            status="rejected",
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            reason=project_reason(ProjectReasonCode.TASK_NOT_FOUND),
                        )
                    if task.group_name != pre_group:
                        raise _PlanChanged()

                    existing = self._lookup_decision_checked(
                        task,
                        req.tx_id,
                        expected_subject_kind=kernel.TxSubjectKind.AUTHORIZE_LAUNCH,
                        expected_op_kind="authorize_launch",
                        expected_input_digest=input_digest,
                    )
                    if existing is not None:
                        if existing.outcome == "sealed_rejected":
                            return AuthorizeLaunchOutcome(
                                status="rejected",
                                task_id=req.task_id,
                                tx_id=req.tx_id,
                                task=task,
                                decision=existing,
                                reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
                            )
                        return AuthorizeLaunchOutcome(
                            status="replayed",
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            launch_id=req.launch_id,
                            task=task,
                            active_claim=task.active_claim,
                            decision=existing,
                        )

                    if req.expected_task_rev is not None and task.rev != req.expected_task_rev.value:
                        return AuthorizeLaunchOutcome(
                            status="conflict",
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            task=task,
                            active_claim=task.active_claim,
                            reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
                        )

                    if (
                        task.phase != "running"
                        or task.control.terminate_running
                        or task.control.cleanup_pending
                        or task.control.cleanup_op_id is not None
                        or task.control.cancellation_requested_at is not None
                        or task.control.cancellation_op_id is not None
                        or not _claim_identity_matches(
                            task,
                            attempt_id=req.attempt_id,
                            fencing_token=req.fencing_token,
                            machine_name=req.machine_name,
                            acquisition_id=req.acquisition_id,
                        )
                        or task.active_claim is None
                        or task.current_attempt is None
                        or not _actor_claim_matches(task.active_claim, actor, req.machine_name)
                        or task.current_attempt.phase != "claimed"
                        or task.active_claim.authority_mode
                        not in (kernel.AuthorityMode.BOUNDED_LEASE, kernel.AuthorityMode.HOLDER_BOUND)
                    ):
                        return AuthorizeLaunchOutcome(
                            status="rejected",
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            task=task,
                            active_claim=task.active_claim,
                            reason=project_reason(ProjectReasonCode.VALIDATION_FAILED),
                        )

                    registration = self._registrations.read_machine_registration(req.machine_name, ensure_durable=True)
                    if (
                        registration is None
                        or registration.status != "eligible"
                        or (actor.runtime_id is not None and registration.runtime_id != actor.runtime_id)
                        or (
                            actor.registration_generation is not None
                            and registration.registration_generation != actor.registration_generation
                        )
                        or registration.runtime_id != task.active_claim.runtime_id
                        or registration.registration_generation != task.active_claim.registration_generation
                    ):
                        return AuthorizeLaunchOutcome(
                            status="rejected",
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            task=task,
                            active_claim=task.active_claim,
                            reason=_project_reason_code("registration_ineligible"),
                        )

                    if task.group_name is not None:
                        group = self._groups.read_group(task.group_name, ensure_durable=True)
                        if group is None or group.name != task.group_name or group.dispatch_state != "active":
                            return AuthorizeLaunchOutcome(
                                status="rejected",
                                task_id=req.task_id,
                                tx_id=req.tx_id,
                                task=task,
                                active_claim=task.active_claim,
                                reason=_project_reason_code("group_not_active"),
                            )
                        worker = group.worker_set.get(req.machine_name.value)
                        if worker is None or worker.state != "active":
                            return AuthorizeLaunchOutcome(
                                status="rejected",
                                task_id=req.task_id,
                                tx_id=req.tx_id,
                                task=task,
                                active_claim=task.active_claim,
                                reason=_project_reason_code("worker_not_active"),
                            )
                        if _group_barrier_blocks_seq(group, task.group_seq):
                            return AuthorizeLaunchOutcome(
                                status="rejected",
                                task_id=req.task_id,
                                tx_id=req.tx_id,
                                task=task,
                                active_claim=task.active_claim,
                                reason=_project_reason_code("group_cancelled"),
                            )

                    current_now = self._current_utc()
                    updated_ts = (
                        caller_updated_ts
                        if caller_updated_ts is not None
                        else kernel.format_utc_seconds(current_now.replace(microsecond=0))
                    )
                    if task.active_claim.authority_mode is kernel.AuthorityMode.BOUNDED_LEASE:
                        lease_policy = self._lease_policies.read_lease_policy()
                        try:
                            lease_rec = read_task_lease(
                                self._layout,
                                storage=self._storage,
                                task_id=req.task_id,
                                fencing_token=req.fencing_token,
                            )
                            if lease_rec is not None:
                                self._storage.ensure_file_and_parent_durable(
                                    self._layout.task_lease_file(req.task_id, req.fencing_token),
                                    max_bytes=LEASE_MAX_BYTES,
                                )
                        except Exception as exc:
                            if _is_durability_or_indeterminate_error(exc):
                                return AuthorizeLaunchOutcome(
                                    status="unknown",
                                    task_id=req.task_id,
                                    tx_id=req.tx_id,
                                    task=task,
                                    active_claim=task.active_claim,
                                    reason=_reason_for_error(exc),
                                )
                            raise
                        if lease_rec is None:
                            return AuthorizeLaunchOutcome(
                                status="rejected",
                                task_id=req.task_id,
                                tx_id=req.tx_id,
                                task=task,
                                active_claim=task.active_claim,
                                reason=_project_reason_code("lease_missing"),
                            )
                        if (
                            lease_rec.task_id != req.task_id
                            or lease_rec.attempt_id != req.attempt_id
                            or lease_rec.fencing_token != req.fencing_token
                            or lease_rec.machine_name != req.machine_name
                        ):
                            return AuthorizeLaunchOutcome(
                                status="rejected",
                                task_id=req.task_id,
                                tx_id=req.tx_id,
                                task=task,
                                active_claim=task.active_claim,
                                reason=_project_reason_code("lease_identity_mismatch"),
                            )
                        if req.caller_clock is None:
                            return AuthorizeLaunchOutcome(
                                status="rejected",
                                task_id=req.task_id,
                                tx_id=req.tx_id,
                                task=task,
                                active_claim=task.active_claim,
                                reason=_project_reason_code("missing_clock_observation"),
                            )
                        clock_boot_id, clock_mono = _clock_boot_and_mono(req.updated_at, req.now_monotonic)
                        clock_reason, holder_bound = _validate_clock_observation_for_lease(
                            req.caller_clock,
                            lease_policy,
                            now_dt=current_now,
                            now_monotonic=clock_mono,
                            current_boot_id=clock_boot_id,
                        )
                        if clock_reason is not None or holder_bound is None:
                            return AuthorizeLaunchOutcome(
                                status="rejected",
                                task_id=req.task_id,
                                tx_id=req.tx_id,
                                task=task,
                                active_claim=task.active_claim,
                                reason=clock_reason,
                            )
                        if not kernel.is_bounded_lease_current(
                            kernel.parse_utc_strict(lease_rec.lease_expires_at),
                            holder_bound,
                            now_utc=current_now,
                        ):
                            return AuthorizeLaunchOutcome(
                                status="rejected",
                                task_id=req.task_id,
                                tx_id=req.tx_id,
                                task=task,
                                active_claim=task.active_claim,
                                reason=_project_reason_code("lease_expired"),
                            )

                    assert task.rev is not None and task.cell_incarnation is not None
                    target_rev = task.rev.value + 1
                    nonce = secrets.token_hex(16)
                    scope_touch = ScopeTouch(
                        scope_key=observation_shard_scope_key(req.task_id),
                        entity_kind="task",
                        subject_kind=kernel.TxSubjectKind.AUTHORIZE_LAUNCH,
                        subject_id=req.task_id.value,
                        min_source_rev=target_rev,
                        op_kind="authorize_launch",
                    )
                    self._enter_and_mark_scopes(
                        stack, (scope_touch,), tx_id=req.tx_id, updated_at=updated_ts, actor=actor
                    )

                    handoff_timeout = (
                        req.launch_handoff_timeout_seconds
                        if req.launch_handoff_timeout_seconds is not None
                        else self._config.read_launch_handoff_policy().handoff_timeout_seconds
                    )
                    if not (
                        MIN_LAUNCH_HANDOFF_TIMEOUT_SECONDS <= handoff_timeout <= MAX_LAUNCH_HANDOFF_TIMEOUT_SECONDS
                    ):
                        return AuthorizeLaunchOutcome(
                            status="rejected",
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            task=task,
                            active_claim=task.active_claim,
                            reason=_project_reason_code("invalid_handoff_timeout"),
                        )
                    updated_claim = replace(
                        task.active_claim,
                        authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
                        clock_evidence=None,
                        initial_lease_expires_at=None,
                    )
                    updated_attempt = replace(
                        task.current_attempt,
                        phase="starting",
                        launch_id=req.launch_id,
                        launch_authorized_at=updated_ts,
                        launch_handoff_timeout_seconds=handoff_timeout,
                        launch_consumed=False,
                        launch_claimant=None,
                        timestamps={**dict(task.current_attempt.timestamps), "launch_authorized_at": updated_ts},
                    )
                    decision = TxDecisionRecord(
                        tx_id=req.tx_id,
                        subject_kind=kernel.TxSubjectKind.AUTHORIZE_LAUNCH,
                        op_kind="authorize_launch",
                        outcome="committed",
                        commit_nonce=nonce,
                        input_digest=input_digest,
                        rev=target_rev,
                        summary={
                            "attempt_id": req.attempt_id.value,
                            "fencing_token": req.fencing_token.value,
                            "launch_id": req.launch_id.value,
                        },
                    )
                    bounded, pre_commit = self._tasks.prepare_overflows(
                        task,
                        tx_id=req.tx_id,
                        add_decisions=(decision,),
                        active_claim=updated_claim,
                        current_attempt=updated_attempt,
                        updated_at=updated_ts,
                        actor=TaskActor.from_verified(actor),
                    )
                    pre_commit()

                    # Revalidate trusted clock immediately before CAS and again inside _cell_entry_lock before os.link.
                    pre_link_check: Callable[[], None] | None = None
                    if task.active_claim.authority_mode is kernel.AuthorityMode.BOUNDED_LEASE:
                        assert req.caller_clock is not None
                        caller_clock_ref = req.caller_clock
                        lease_exp_dt = kernel.parse_utc_strict(lease_rec.lease_expires_at)

                        def _revalidate_lease_pre_link() -> None:
                            check_now = self._current_utc()
                            check_boot_id, check_mono = _clock_boot_and_mono(req.updated_at, req.now_monotonic)
                            check_reason, check_bound = _validate_clock_observation_for_lease(
                                caller_clock_ref,
                                lease_policy,
                                now_dt=check_now,
                                now_monotonic=check_mono,
                                current_boot_id=check_boot_id,
                            )
                            if check_reason is not None or check_bound is None:
                                raise _PreLinkRejected(
                                    check_reason or _project_reason_code("clock_bound_exceeds_policy")
                                )
                            if not kernel.is_bounded_lease_current(lease_exp_dt, check_bound, now_utc=check_now):
                                raise _PreLinkRejected(_project_reason_code("lease_expired"))

                        try:
                            _revalidate_lease_pre_link()
                        except _PreLinkRejected as exc:
                            return AuthorizeLaunchOutcome(
                                status="rejected",
                                task_id=req.task_id,
                                tx_id=req.tx_id,
                                task=task,
                                active_claim=task.active_claim,
                                reason=exc.reason,
                            )
                        pre_link_check = _revalidate_lease_pre_link

                    try:
                        cas_status, res_task, replay, cas_reason = self._publish_task_cas_and_classify(
                            task=task,
                            bounded=bounded,
                            tx_id=req.tx_id,
                            nonce=nonce,
                            expected_subject_kind=kernel.TxSubjectKind.AUTHORIZE_LAUNCH,
                            expected_op_kind="authorize_launch",
                            expected_input_digest=input_digest,
                            before_link_check=pre_link_check,
                        )
                    except _PreLinkRejected as exc:
                        return AuthorizeLaunchOutcome(
                            status="rejected",
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            task=task,
                            active_claim=task.active_claim,
                            reason=exc.reason,
                        )
                    if cas_status == "won":
                        assert res_task is not None
                        committed_task = res_task
                        events = (_task_upsert_event(committed_task, req.tx_id, entered_terminal=False),)
                        committed_outcome = AuthorizeLaunchOutcome(
                            status="authorized",
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            launch_id=req.launch_id,
                            task=committed_task,
                            active_claim=committed_task.active_claim,
                            decision=committed_task.tx_decisions.hot.get(req.tx_id.value, decision),
                            events=events,
                        )
                    elif cas_status == "replayed":
                        assert res_task is not None
                        return AuthorizeLaunchOutcome(
                            status="replayed",
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            launch_id=req.launch_id,
                            task=res_task,
                            active_claim=res_task.active_claim,
                            decision=replay,
                        )
                    else:
                        return AuthorizeLaunchOutcome(
                            status=cas_status,
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            reason=cas_reason,
                        )
            except _PlanChanged:
                continue

            assert committed_outcome is not None
            self._tx.dispatch_committed_events(
                committed_outcome.events,
                tx_id=req.tx_id,
                updated_at=updated_ts,
                emit_hint_on_empty=False,
            )
            return committed_outcome

        return AuthorizeLaunchOutcome(
            status="conflict",
            task_id=req.task_id,
            tx_id=req.tx_id,
            reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
        )

    def _classify_consume_snapshot(
        self,
        claimant: kernel.LaunchClaimant,
        *,
        task: TaskAggregate | None,
        tombstone_rev: int | None,
        cleanup_obligation_id: str | None,
        machine_name: kernel.MachineName,
        expected_host_id: kernel.HostId | None = None,
    ) -> ConsumeLaunchOutcome | None:
        task_id = claimant.attempt_id.task_id
        if tombstone_rev is not None:
            return ConsumeLaunchOutcome(
                status=kernel.ConsumeLaunchStatus.REVOKED,
                task_id=task_id,
                attempt_id=claimant.attempt_id,
                fencing_token=claimant.fencing_token,
                launch_id=claimant.launch_id,
                revocation_proof=_build_revocation_proof(
                    task_id,
                    claimant,
                    proof_kind="tombstone",
                    reason_code="task_cleaned",
                    tombstone_rev=tombstone_rev,
                    cleanup_obligation_id=cleanup_obligation_id,
                ),
                reason=project_reason(ProjectReasonCode.TASK_CLEANED),
            )
        if task is None:
            # Missing Task without a durable tombstone cannot prove revocation.
            return ConsumeLaunchOutcome(
                status=kernel.ConsumeLaunchStatus.UNKNOWN,
                task_id=task_id,
                attempt_id=claimant.attempt_id,
                fencing_token=claimant.fencing_token,
                launch_id=claimant.launch_id,
                reason=project_reason(ProjectReasonCode.TASK_NOT_FOUND),
            )
        if _claimant_matches_task(
            task,
            claimant,
            project_id=self._project_id,
            machine_name=machine_name,
            expected_host_id=expected_host_id,
        ):
            assert task.current_attempt is not None
            if task.current_attempt.launch_consumed:
                return ConsumeLaunchOutcome(
                    status=kernel.ConsumeLaunchStatus.ALREADY_CONSUMED,
                    task_id=task_id,
                    attempt_id=claimant.attempt_id,
                    fencing_token=claimant.fencing_token,
                    launch_id=claimant.launch_id,
                    winner_claimant=task.current_attempt.launch_claimant,
                    task=task,
                )
            if task.current_attempt.phase == "starting":
                return None
            return ConsumeLaunchOutcome(
                status=kernel.ConsumeLaunchStatus.REVOKED,
                task_id=task_id,
                attempt_id=claimant.attempt_id,
                fencing_token=claimant.fencing_token,
                launch_id=claimant.launch_id,
                task=task,
                revocation_proof=_build_revocation_proof(
                    task_id,
                    claimant,
                    proof_kind="active_claim_not_starting",
                    reason_code="attempt_not_starting",
                    task=task,
                ),
                reason=project_reason(ProjectReasonCode.VALIDATION_FAILED),
            )

        # Active claim does not match: require durable attempt-specific evidence.
        try:
            detached = self._tasks.iter_detached_live_attempts(task_id, snapshot=task, ensure_durable=True)
            for entry in detached:
                if (
                    entry.attempt_id == claimant.attempt_id
                    and entry.fencing_token == claimant.fencing_token
                    and entry.launch_id == claimant.launch_id
                    and entry.machine_name == machine_name
                    and entry.acquisition_id == claimant.acquisition_id
                ):
                    return ConsumeLaunchOutcome(
                        status=kernel.ConsumeLaunchStatus.ALREADY_CONSUMED,
                        task_id=task_id,
                        attempt_id=claimant.attempt_id,
                        fencing_token=claimant.fencing_token,
                        launch_id=claimant.launch_id,
                        winner_proof={
                            "proof_kind": "detached_live_attempt",
                            "attempt_id": entry.attempt_id.value,
                            "fencing_token": entry.fencing_token.value,
                            "launch_id": entry.launch_id.value,
                            "superseded_tx_id": entry.superseded_tx_id.value,
                            "settled_ref": entry.settled_ref,
                        },
                        task=task,
                    )

            all_decisions = self._iter_all_task_decisions(task)
            for rec in all_decisions:
                if _decision_matches_attempt(rec, claimant) and rec.op_kind == "consume_launch":
                    return ConsumeLaunchOutcome(
                        status=kernel.ConsumeLaunchStatus.ALREADY_CONSUMED,
                        task_id=task_id,
                        attempt_id=claimant.attempt_id,
                        fencing_token=claimant.fencing_token,
                        launch_id=claimant.launch_id,
                        winner_proof={
                            "proof_kind": "tx_decision",
                            "tx_id": rec.tx_id.value,
                            "op_kind": rec.op_kind,
                            "rev": rec.rev,
                            "attempt_id": claimant.attempt_id.value,
                            "fencing_token": claimant.fencing_token.value,
                        },
                        task=task,
                        decision=rec,
                    )
            for rec in all_decisions:
                if _decision_matches_attempt(rec, claimant) and (
                    rec.op_kind in _UNCONSUMED_REVOKE_OP_KINDS
                    or (
                        rec.op_kind in _CONDITIONAL_REVOKE_OP_KINDS and rec.summary.get("launch_was_unconsumed") is True
                    )
                ):
                    return ConsumeLaunchOutcome(
                        status=kernel.ConsumeLaunchStatus.REVOKED,
                        task_id=task_id,
                        attempt_id=claimant.attempt_id,
                        fencing_token=claimant.fencing_token,
                        launch_id=claimant.launch_id,
                        task=task,
                        decision=rec,
                        revocation_proof=_build_revocation_proof(
                            task_id,
                            claimant,
                            proof_kind="tx_decision",
                            reason_code=rec.op_kind,
                            task=task,
                            decision=rec,
                        ),
                        reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
                    )
            archive_ref = self._verify_winning_last_archive_revocation(task, claimant)
            if archive_ref is not None:
                return ConsumeLaunchOutcome(
                    status=kernel.ConsumeLaunchStatus.REVOKED,
                    task_id=task_id,
                    attempt_id=claimant.attempt_id,
                    fencing_token=claimant.fencing_token,
                    launch_id=claimant.launch_id,
                    task=task,
                    revocation_proof=_build_revocation_proof(
                        task_id,
                        claimant,
                        proof_kind="last_archive_ref",
                        reason_code="claim_archived_unconsumed",
                        task=task,
                        archive_ref=archive_ref,
                    ),
                    reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
                )
        except Exception as exc:
            if _is_durability_or_indeterminate_error(exc):
                return ConsumeLaunchOutcome(
                    status=kernel.ConsumeLaunchStatus.UNKNOWN,
                    task_id=task_id,
                    attempt_id=claimant.attempt_id,
                    fencing_token=claimant.fencing_token,
                    launch_id=claimant.launch_id,
                    task=task,
                    reason=_reason_for_error(exc),
                )
            raise

        # Live winning Task head explicitly shows this exact active attempt binds a different
        # launch_id, runtime_id, binding_gen, or registered host_id (before consumption), or
        # lacks authoritative host evidence (fail-closed UNKNOWN).
        if (
            task.active_claim is not None
            and task.current_attempt is not None
            and task.active_claim.attempt_id == claimant.attempt_id
            and task.active_claim.fencing_token == claimant.fencing_token
            and task.active_claim.machine_name == machine_name
            and task.active_claim.acquisition_id == claimant.acquisition_id
            and not task.current_attempt.launch_consumed
        ):
            mismatch_reason: str | None = None
            if task.active_claim.runtime_id != claimant.runtime_id:
                mismatch_reason = "runtime_id_mismatch"
            elif task.active_claim.registration_generation != claimant.binding_gen:
                mismatch_reason = "binding_gen_mismatch"
            elif task.current_attempt.launch_id != claimant.launch_id:
                mismatch_reason = "launch_id_mismatch"
            elif expected_host_id is not None and claimant.host_id != expected_host_id:
                mismatch_reason = "host_id_mismatch"
            if mismatch_reason is not None:
                return ConsumeLaunchOutcome(
                    status=kernel.ConsumeLaunchStatus.REVOKED,
                    task_id=task_id,
                    attempt_id=claimant.attempt_id,
                    fencing_token=claimant.fencing_token,
                    launch_id=claimant.launch_id,
                    task=task,
                    revocation_proof=_build_revocation_proof(
                        task_id,
                        claimant,
                        proof_kind="active_claim_mismatch",
                        reason_code=mismatch_reason,
                        task=task,
                    ),
                    reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
                )
            if expected_host_id is None:
                return ConsumeLaunchOutcome(
                    status=kernel.ConsumeLaunchStatus.UNKNOWN,
                    task_id=task_id,
                    attempt_id=claimant.attempt_id,
                    fencing_token=claimant.fencing_token,
                    launch_id=claimant.launch_id,
                    task=task,
                    reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
                )

        return ConsumeLaunchOutcome(
            status=kernel.ConsumeLaunchStatus.UNKNOWN,
            task_id=task_id,
            attempt_id=claimant.attempt_id,
            fencing_token=claimant.fencing_token,
            launch_id=claimant.launch_id,
            task=task,
            reason=project_reason(ProjectReasonCode.TX_INDETERMINATE),
        )

    def consume_launch(
        self,
        claimant: kernel.LaunchClaimant,
        *,
        actor: kernel.VerifiedActor,
        updated_at: datetime | str | None = None,
        mutation_fence: storage.MutationFence | None = None,
    ) -> ConsumeLaunchOutcome:
        """Consume the shared launch gate once under ``10(SH) -> 50(EX) [+ 69(SH)] -> 81(EX)``.

        Records ``TxDecisionRecord(subject_kind=TxSubjectKind.AUTHORIZE_LAUNCH, op_kind="consume_launch")``
        because ``kernel.TxSubjectKind`` freezes the 6 canonical subject kinds.
        """
        _require_type("claimant", claimant, kernel.LaunchClaimant)
        _require_type("actor", actor, kernel.VerifiedActor)
        _require_type("mutation_fence", mutation_fence, storage.MutationFence, optional=True)
        actor.require(kernel.PrincipalCapabilities.CONSUME_LAUNCH_GATE, operation="consume_launch")

        task_id = claimant.attempt_id.task_id
        _, updated_ts = _normalize_utc(updated_at, "updated_at")
        tx_id = _derive_consume_tx_id(claimant)
        input_digest = kernel.Digest(
            storage.canonical_json_digest(
                {
                    "op": "consume_launch",
                    **claimant.to_mapping(),
                    "machine_name": actor.machine_name.value,
                }
            )
        )

        if claimant.project_id != self._project_id:
            return ConsumeLaunchOutcome(
                status=kernel.ConsumeLaunchStatus.REVOKED,
                task_id=task_id,
                attempt_id=claimant.attempt_id,
                fencing_token=claimant.fencing_token,
                launch_id=claimant.launch_id,
                revocation_proof=_build_revocation_proof(
                    task_id, claimant, proof_kind="project_id_mismatch", reason_code="project_id_mismatch"
                ),
                reason=project_reason(ProjectReasonCode.VALIDATION_FAILED),
            )

        for _ in range(_MAX_PLAN_RETRIES):
            try:
                tomb = self._tasks.read_tombstone(task_id, ensure_durable=False)
                if tomb is not None:
                    return self._classify_consume_snapshot(
                        claimant,
                        task=None,
                        tombstone_rev=tomb.final_task_rev.value,
                        cleanup_obligation_id=tomb.cleanup_obligation_id.value,
                        machine_name=actor.machine_name,
                    )  # type: ignore[return-value]
                pre_task = self._tasks.read_task(task_id, ensure_durable=False)
                if pre_task is None:
                    return self._classify_consume_snapshot(
                        claimant,
                        task=None,
                        tombstone_rev=None,
                        cleanup_obligation_id=None,
                        machine_name=actor.machine_name,
                    )  # type: ignore[return-value]
            except Exception as exc:
                if _is_durability_or_indeterminate_error(exc):
                    return ConsumeLaunchOutcome(
                        status=kernel.ConsumeLaunchStatus.UNKNOWN,
                        task_id=task_id,
                        attempt_id=claimant.attempt_id,
                        fencing_token=claimant.fencing_token,
                        launch_id=claimant.launch_id,
                        reason=_reason_for_error(exc),
                    )
                raise

            assert pre_task.rev is not None
            target_rev = pre_task.rev.value + 1
            scope_touch = ScopeTouch(
                scope_key=observation_shard_scope_key(task_id),
                entity_kind="task",
                subject_kind=kernel.TxSubjectKind.AUTHORIZE_LAUNCH,
                subject_id=task_id.value,
                min_source_rev=target_rev,
                op_kind="consume_launch",
            )
            nonce = secrets.token_hex(16)

            def _read_expected_host_id() -> kernel.HostId | None:
                decl_path = self._layout.machine_record_file(actor.machine_name)
                try:
                    raw = self._storage.read_json_limited(
                        decl_path,
                        max_bytes=MACHINE_DECLARATION_MAX_BYTES,
                        record_type="machine_declaration",
                    )
                    decl = MachineDeclaration.from_dict(raw)
                except (FileNotFoundError, OSError, storage.StorageError, kernel.QexpError):
                    return None
                if decl.machine_name != actor.machine_name:
                    return None
                return decl.host_id

            def _build_update(
                current: TaskAggregate | None,
            ) -> tuple[TaskAggregate, Callable[[], None], Sequence[DomainEvent]]:
                expected_host_id = _read_expected_host_id()
                tomb_locked = self._tasks.read_tombstone(task_id, ensure_durable=True)
                if tomb_locked is not None:
                    raise _EarlyExit(
                        self._classify_consume_snapshot(
                            claimant,
                            task=None,
                            tombstone_rev=tomb_locked.final_task_rev.value,
                            cleanup_obligation_id=tomb_locked.cleanup_obligation_id.value,
                            machine_name=actor.machine_name,
                            expected_host_id=expected_host_id,
                        )
                    )
                terminal = self._classify_consume_snapshot(
                    claimant,
                    task=current,
                    tombstone_rev=None,
                    cleanup_obligation_id=None,
                    machine_name=actor.machine_name,
                    expected_host_id=expected_host_id,
                )
                if terminal is not None:
                    raise _EarlyExit(terminal)
                assert current is not None and current.rev is not None and current.current_attempt is not None
                if current.rev.value + 1 != target_rev:
                    raise _PlanChanged()
                updated_attempt = replace(
                    current.current_attempt,
                    launch_consumed=True,
                    launch_claimant=claimant,
                    timestamps={**dict(current.current_attempt.timestamps), "launch_consumed_at": updated_ts},
                )
                decision = TxDecisionRecord(
                    tx_id=tx_id,
                    subject_kind=kernel.TxSubjectKind.AUTHORIZE_LAUNCH,
                    op_kind="consume_launch",
                    outcome="committed",
                    commit_nonce=nonce,
                    input_digest=input_digest,
                    rev=target_rev,
                    summary={
                        "attempt_id": claimant.attempt_id.value,
                        "fencing_token": claimant.fencing_token.value,
                        "launch_id": claimant.launch_id.value,
                    },
                )
                bounded, pre_commit = self._tasks.prepare_overflows(
                    current,
                    tx_id=tx_id,
                    add_decisions=(decision,),
                    current_attempt=updated_attempt,
                    updated_at=updated_ts,
                    actor=TaskActor.from_verified(actor),
                )
                preview = replace(bounded, rev=kernel.Revision(target_rev))
                return bounded, pre_commit, (_task_upsert_event(preview, tx_id, entered_terminal=False),)

            try:
                pub = self._tasks.publish_task_via_tx(
                    self._tx,
                    task_id,
                    expected_rev=kernel.ExpectedRevision(pre_task.rev),
                    tx_id=tx_id,
                    build_update=_build_update,
                    scope_touches=(scope_touch,),
                    extra_locks=(),
                    actor=actor,
                    updated_at=updated_ts,
                    commit_nonce=nonce,
                    expected_incarnation=pre_task.cell_incarnation,
                    mutation_fence=mutation_fence,
                    expected_subject_kind=kernel.TxSubjectKind.AUTHORIZE_LAUNCH,
                    expected_input_digest=input_digest,
                )
            except _EarlyExit as exit_exc:
                return exit_exc.outcome
            except _PlanChanged:
                continue
            except Exception as exc:
                if _is_durability_or_indeterminate_error(exc):
                    return ConsumeLaunchOutcome(
                        status=kernel.ConsumeLaunchStatus.UNKNOWN,
                        task_id=task_id,
                        attempt_id=claimant.attempt_id,
                        fencing_token=claimant.fencing_token,
                        launch_id=claimant.launch_id,
                        reason=_reason_for_error(exc),
                    )
                raise

            if pub.outcome == "won":
                cell_inc = pre_task.cell_incarnation if pub.task is None else pub.task.cell_incarnation
                rev_val = target_rev if pub.winner_rev is None else pub.winner_rev.value
                winner_proof = {
                    "cell_incarnation": cell_inc.value,
                    "rev": rev_val,
                    "tx_id": tx_id.value,
                    "commit_nonce": nonce,
                }
                return ConsumeLaunchOutcome(
                    status=kernel.ConsumeLaunchStatus.FIRST_GRANTED,
                    task_id=task_id,
                    attempt_id=claimant.attempt_id,
                    fencing_token=claimant.fencing_token,
                    launch_id=claimant.launch_id,
                    winner_claimant=claimant,
                    winner_proof=winner_proof,
                    task=pub.task,
                    decision=pub.decision,
                    events=pub.events,
                )
            if pub.outcome == "replayed":
                replayed = pub.task
                classified = self._classify_consume_snapshot(
                    claimant,
                    task=replayed,
                    tombstone_rev=None,
                    cleanup_obligation_id=None,
                    machine_name=actor.machine_name,
                    expected_host_id=_read_expected_host_id(),
                )
                if classified is not None:
                    return classified
                return ConsumeLaunchOutcome(
                    status=kernel.ConsumeLaunchStatus.UNKNOWN,
                    task_id=task_id,
                    attempt_id=claimant.attempt_id,
                    fencing_token=claimant.fencing_token,
                    launch_id=claimant.launch_id,
                    task=replayed,
                    decision=pub.decision,
                    reason=project_reason(ProjectReasonCode.TX_INDETERMINATE),
                )
            if pub.outcome == "lost":
                try:
                    tomb_after = self._tasks.read_tombstone(task_id, ensure_durable=True)
                    task_after = None if tomb_after is not None else self._tasks.read_task(task_id, ensure_durable=True)
                except Exception as exc:
                    if _is_durability_or_indeterminate_error(exc):
                        return ConsumeLaunchOutcome(
                            status=kernel.ConsumeLaunchStatus.UNKNOWN,
                            task_id=task_id,
                            attempt_id=claimant.attempt_id,
                            fencing_token=claimant.fencing_token,
                            launch_id=claimant.launch_id,
                            reason=_reason_for_error(exc),
                        )
                    raise
                classified = self._classify_consume_snapshot(
                    claimant,
                    task=task_after,
                    tombstone_rev=None if tomb_after is None else tomb_after.final_task_rev.value,
                    cleanup_obligation_id=None if tomb_after is None else tomb_after.cleanup_obligation_id.value,
                    machine_name=actor.machine_name,
                    expected_host_id=_read_expected_host_id(),
                )
                if classified is not None:
                    return classified
                continue
            return ConsumeLaunchOutcome(
                status=kernel.ConsumeLaunchStatus.UNKNOWN,
                task_id=task_id,
                attempt_id=claimant.attempt_id,
                fencing_token=claimant.fencing_token,
                launch_id=claimant.launch_id,
                reason=pub.unknown_reason or project_reason(ProjectReasonCode.TX_INDETERMINATE),
            )

        return ConsumeLaunchOutcome(
            status=kernel.ConsumeLaunchStatus.UNKNOWN,
            task_id=task_id,
            attempt_id=claimant.attempt_id,
            fencing_token=claimant.fencing_token,
            launch_id=claimant.launch_id,
            reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
        )

    def close_unconsumed_launch(
        self,
        req: CloseUnconsumedLaunchRequest,
        *,
        actor: kernel.VerifiedActor,
        fence: storage.MutationFence | None = None,
    ) -> CloseLaunchOutcome:
        """Close an unconsumed launch and bind ``ReleaseDue`` under ``10(SH) -> [40(EX)] -> 50(EX) -> 81(EX)``."""
        _require_type("req", req, CloseUnconsumedLaunchRequest)
        _require_type("actor", actor, kernel.VerifiedActor)
        _require_type("fence", fence, storage.MutationFence, optional=True)
        if not (actor.capabilities & _CLOSE_LAUNCH_CAPABILITIES):
            raise kernel.CapabilityDeniedError(
                principal=actor.principal,
                delegator=actor.delegator,
                required=_CLOSE_LAUNCH_CAPABILITIES,
                granted=actor.capabilities,
                operation="close_unconsumed_launch",
            )

        _, updated_ts = _normalize_utc(req.updated_at, "updated_at")
        effect_id = (
            req.effect_id
            if req.effect_id is not None
            else _derive_release_effect_id(req.task_id, req.attempt_id, req.fencing_token, req.tx_id)
        )
        input_digest = kernel.Digest(
            storage.canonical_json_digest(
                {
                    "op": "close_unconsumed",
                    "task_id": req.task_id.value,
                    "tx_id": req.tx_id.value,
                    "attempt_id": req.attempt_id.value,
                    "fencing_token": req.fencing_token.value,
                    "machine_name": req.machine_name.value,
                    "acquisition_id": req.acquisition_id.value,
                    "launch_id": req.launch_id.value,
                    "reason": req.reason,
                    "effect_id": effect_id,
                }
            )
        )

        for _ in range(_MAX_PLAN_RETRIES):
            self._locks.assert_stack_empty()
            if self._tasks.has_tombstone(req.task_id):
                return CloseLaunchOutcome(
                    status="not_active",
                    task_id=req.task_id,
                    tx_id=req.tx_id,
                    reason=project_reason(ProjectReasonCode.TASK_CLEANED),
                )
            pre_task = self._tasks.read_task(req.task_id, ensure_durable=False)
            if pre_task is None:
                return CloseLaunchOutcome(
                    status="not_active",
                    task_id=req.task_id,
                    tx_id=req.tx_id,
                    reason=project_reason(ProjectReasonCode.TASK_NOT_FOUND),
                )
            pre_group = pre_task.group_name
            specs: list[LockSpec] = [LockSpec(self._locks.schema_key(), mode="shared", create=False)]
            if pre_group is not None:
                specs.append(LockSpec(self._locks.group_key(pre_group), mode="exclusive"))
            specs.append(LockSpec(self._locks.task_key(req.task_id), mode="exclusive"))
            if self._tx.require_class_a_for_multiwriter:
                specs.append(LockSpec(self._locks.project_config_key(), mode="shared", create=False))

            committed_outcome: CloseLaunchOutcome | None = None
            try:
                with ExitStack() as stack:
                    stack.enter_context(storage.fenced_mutations(fence))
                    if self._tx.require_class_a_for_multiwriter:
                        self._config.require_multiwriter_qualified()
                    _ensure_all_acquired(stack.enter_context(self._locks.acquire_specs(specs)))
                    if self._tx.require_class_a_for_multiwriter:
                        self._config.require_multiwriter_qualified()

                    if self._tasks.has_tombstone(req.task_id):
                        return CloseLaunchOutcome(
                            status="not_active",
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            reason=project_reason(ProjectReasonCode.TASK_CLEANED),
                        )
                    task = self._tasks.read_task(req.task_id, ensure_durable=True)
                    if task is None:
                        return CloseLaunchOutcome(
                            status="not_active",
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            reason=project_reason(ProjectReasonCode.TASK_NOT_FOUND),
                        )
                    if task.group_name != pre_group:
                        raise _PlanChanged()

                    existing = self._lookup_decision_checked(
                        task,
                        req.tx_id,
                        expected_subject_kind=kernel.TxSubjectKind.TERMINAL_ATTEMPT,
                        expected_op_kind="close_unconsumed",
                        expected_input_digest=input_digest,
                    )
                    if existing is not None:
                        if existing.outcome == "sealed_rejected":
                            return CloseLaunchOutcome(
                                status="not_active",
                                task_id=req.task_id,
                                tx_id=req.tx_id,
                                task=task,
                                decision=existing,
                                reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
                            )
                        replay_eff = existing.summary.get("effect_id")
                        replay_rel = (
                            self._tasks.read_release_due(
                                req.task_id,
                                replay_eff,
                                snapshot=task,
                                ensure_durable=False,
                            )
                            if type(replay_eff) is str
                            else None
                        )
                        return CloseLaunchOutcome(
                            status="replayed",
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            release_due=replay_rel,
                            task=task,
                            decision=existing,
                        )

                    if (
                        not _claim_identity_matches(
                            task,
                            attempt_id=req.attempt_id,
                            fencing_token=req.fencing_token,
                            machine_name=req.machine_name,
                            acquisition_id=req.acquisition_id,
                        )
                        or task.active_claim is None
                        or task.current_attempt is None
                        or task.current_attempt.launch_id != req.launch_id
                    ):
                        return CloseLaunchOutcome(
                            status="not_active",
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            task=task,
                            reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
                        )

                    if is_live_agent_actor(actor) and not claim_holder_matches_actor(
                        task.active_claim, actor, req.machine_name
                    ):
                        return CloseLaunchOutcome(
                            status="not_active",
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            task=task,
                            reason=_project_reason_code("claim_holder_mismatch"),
                        )

                    if task.current_attempt.launch_consumed:
                        return CloseLaunchOutcome(
                            status="already_consumed",
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            winner_claimant=task.current_attempt.launch_claimant,
                            task=task,
                            reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
                        )
                    if task.current_attempt.phase != "starting":
                        return CloseLaunchOutcome(
                            status="not_active",
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            task=task,
                            reason=project_reason(ProjectReasonCode.VALIDATION_FAILED),
                        )

                    assert task.rev is not None and task.cell_incarnation is not None
                    claim = task.active_claim
                    attempt = task.current_attempt
                    target_rev = task.rev.value + 1
                    target_phase: Literal["failed", "cancelled"] = (
                        "cancelled" if task.control.terminate_running else "failed"
                    )
                    nonce = secrets.token_hex(16)

                    owner_scope = ready_owner_scope_key(task.placement, group_name=task.group_name)
                    touches = (
                        ScopeTouch(
                            scope_key=owner_scope,
                            entity_kind="task",
                            subject_kind=kernel.TxSubjectKind.TERMINAL_ATTEMPT,
                            subject_id=req.task_id.value,
                            min_source_rev=target_rev,
                            op_kind="close_unconsumed",
                        ),
                        ScopeTouch(
                            scope_key=observation_shard_scope_key(req.task_id),
                            entity_kind="task",
                            subject_kind=kernel.TxSubjectKind.TERMINAL_ATTEMPT,
                            subject_id=req.task_id.value,
                            min_source_rev=target_rev,
                            op_kind="close_unconsumed",
                        ),
                    )
                    self._enter_and_mark_scopes(stack, touches, tx_id=req.tx_id, updated_at=updated_ts, actor=actor)

                    claim_archive_payload = {
                        "task_id": req.task_id.value,
                        "attempt_id": claim.attempt_id.value,
                        "fencing_token": claim.fencing_token.value,
                        "machine_name": claim.machine_name.value,
                        "runtime_id": claim.runtime_id.value,
                        "registration_generation": claim.registration_generation.value,
                        "acquisition_id": claim.acquisition_id.value,
                        "assigned_gpus": list(claim.assigned_gpus),
                        "assigned_cpus": claim.assigned_cpus,
                        "authority_mode": claim.authority_mode.value,
                        "launch_consumed": False,
                        "launch_was_unconsumed": True,
                        "closed_tx_id": req.tx_id.value,
                        "closed_at": updated_ts,
                        "reason": req.reason,
                    }
                    attempt_archive_payload = {
                        "task_id": req.task_id.value,
                        "attempt_id": attempt.attempt_id.value,
                        "attempt_number": attempt.attempt_number,
                        "fencing_token": claim.fencing_token.value,
                        "launch_id": req.launch_id.value,
                        "launch_consumed": False,
                        "launch_was_unconsumed": True,
                        "terminal_phase": target_phase,
                        "closed_tx_id": req.tx_id.value,
                        "closed_at": updated_ts,
                        "reason": req.reason,
                        "timestamps": dict(attempt.timestamps),
                    }
                    archive_ref = self._tasks.write_archive_pair(
                        req.task_id,
                        attempt.attempt_number,
                        claim.fencing_token,
                        req.tx_id,
                        attempt_archive_payload,
                        claim_archive_payload,
                    )

                    release_digest = kernel.Digest(
                        storage.canonical_json_digest(
                            {
                                "effect_id": effect_id,
                                "acquisition_id": req.acquisition_id.value,
                                "machine_name": req.machine_name.value,
                                "attempt_id": req.attempt_id.value,
                                "fencing_token": req.fencing_token.value,
                                "reason": req.reason,
                                "source_tx_id": req.tx_id.value,
                                "source_rev": target_rev,
                            }
                        )
                    )
                    release_due = ReleaseDueRecord(
                        effect_id=effect_id,
                        acquisition_id=req.acquisition_id,
                        machine_name=req.machine_name,
                        attempt_id=req.attempt_id,
                        fencing_token=req.fencing_token,
                        reason=req.reason,
                        source_tx_id=req.tx_id,
                        source_rev=target_rev,
                        payload_digest=release_digest,
                    )
                    decision = TxDecisionRecord(
                        tx_id=req.tx_id,
                        subject_kind=kernel.TxSubjectKind.TERMINAL_ATTEMPT,
                        op_kind="close_unconsumed",
                        outcome="committed",
                        commit_nonce=nonce,
                        input_digest=input_digest,
                        rev=target_rev,
                        summary={
                            "attempt_id": req.attempt_id.value,
                            "fencing_token": req.fencing_token.value,
                            "launch_was_unconsumed": True,
                            "effect_id": effect_id,
                            "phase": target_phase,
                            "archive_attempt_ref": archive_ref.attempt_ref,
                            "archive_claim_ref": archive_ref.claim_ref,
                            "archive_digest": archive_ref.digest.value,
                        },
                    )
                    bounded, pre_commit = self._tasks.prepare_overflows(
                        task,
                        tx_id=req.tx_id,
                        add_decisions=(decision,),
                        add_releases=(release_due,),
                        phase=target_phase,
                        phase_reason=req.reason,
                        phase_changed_at=updated_ts,
                        fencing_epoch=task.fencing_epoch + 1,
                        active_claim=None,
                        current_attempt=None,
                        last_archive_ref=archive_ref,
                        updated_at=updated_ts,
                        actor=TaskActor.from_verified(actor),
                    )
                    pre_commit()

                    cas_status, res_task, replay, cas_reason = self._publish_task_cas_and_classify(
                        task=task,
                        bounded=bounded,
                        tx_id=req.tx_id,
                        nonce=nonce,
                        expected_subject_kind=kernel.TxSubjectKind.TERMINAL_ATTEMPT,
                        expected_op_kind="close_unconsumed",
                        expected_input_digest=input_digest,
                    )
                    if cas_status == "won":
                        assert res_task is not None
                        committed_task = res_task
                        events = (_task_upsert_event(committed_task, req.tx_id, entered_terminal=True),)
                        committed_outcome = CloseLaunchOutcome(
                            status="closed_unconsumed",
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            release_due=release_due,
                            task=committed_task,
                            decision=committed_task.tx_decisions.hot.get(req.tx_id.value, decision),
                            events=events,
                        )
                    elif cas_status == "replayed":
                        assert res_task is not None and replay is not None
                        replay_eff = replay.summary.get("effect_id")
                        replay_rel = (
                            self._tasks.read_release_due(
                                req.task_id,
                                replay_eff,
                                snapshot=res_task,
                                ensure_durable=False,
                            )
                            if type(replay_eff) is str
                            else None
                        )
                        return CloseLaunchOutcome(
                            status="replayed",
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            release_due=replay_rel,
                            task=res_task,
                            decision=replay,
                        )
                    else:
                        return CloseLaunchOutcome(
                            status=cas_status,
                            task_id=req.task_id,
                            tx_id=req.tx_id,
                            reason=cas_reason,
                        )
            except _PlanChanged:
                continue

            assert committed_outcome is not None
            self._tx.dispatch_committed_events(
                committed_outcome.events,
                tx_id=req.tx_id,
                updated_at=updated_ts,
                emit_hint_on_empty=False,
            )
            return committed_outcome

        return CloseLaunchOutcome(
            status="conflict",
            task_id=req.task_id,
            tx_id=req.tx_id,
            reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
        )


__all__ = (
    "AuthorizeLaunchOutcome",
    "AuthorizeLaunchRequest",
    "CloseLaunchOutcome",
    "CloseUnconsumedLaunchRequest",
    "CommitClaimOutcome",
    "CommitClaimRequest",
    "ConsumeLaunchOutcome",
    "ExecutionClaimService",
    "RenewLeaseOutcome",
    "RenewLeaseRequest",
)
