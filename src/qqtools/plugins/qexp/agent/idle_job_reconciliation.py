"""Classify one validated Idle Job ownership sample without applying effects."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from .idle_job_policy import AbsentOwner, ExactOwner, StopTarget, UnobservedOwner
from .idle_job_process import IdleJobProcessObservation

_PROCESS_RECORD_ERRORS = {
    "foreign_instance": "foreign_instance",
    "foreign_intent": "foreign_instance",
    "foreign_supervisor": "foreign_instance",
    "foreign_process": "foreign_process",
    "invalid_intent": "malformed_process",
    "unreadable_intent": "malformed_process",
    "missing_intent": "malformed_process",
    "invalid_supervisor": "malformed_process",
    "unreadable_supervisor": "malformed_process",
    "invalid_process": "malformed_process",
    "unreadable_process": "malformed_process",
    "missing_instance": "cleanup_uncertain",
    "unreadable_instance": "cleanup_uncertain",
    "invalid_instance": "cleanup_uncertain",
    "missing_boot": "cleanup_uncertain",
    "unreadable_boot": "cleanup_uncertain",
    "invalid_boot": "cleanup_uncertain",
    "invalid_exit": "cleanup_uncertain",
    "unreadable_exit": "cleanup_uncertain",
}
_PENDING_HELPER_REASONS = {"parent_present", "lock_held"}
_UNCERTAIN_PROBE_REASONS = {
    "read_failed",
    "unsupported_probe",
    "invalid_process_stat",
    "invalid_identity",
    "unreadable_lock",
}


@dataclass(frozen=True, slots=True)
class OwnershipSample:
    """The validated owner record and process observation from one bounded read."""

    owner: dict[str, Any] | None
    process: IdleJobProcessObservation | None = None
    error: str | None = None

    @property
    def target(self) -> StopTarget:
        if self.owner is not None:
            return ExactOwner.from_record(self.owner)
        if self.error is not None or self.process is not None:
            return UnobservedOwner()
        return AbsentOwner()


@dataclass(frozen=True, slots=True)
class Reconciliation:
    """The sampled facts and the one result they support."""

    kind: Literal["changed", "empty", "blocked", "active", "seal", "promote", "release"]
    sample: OwnershipSample
    reason: str | None = None
    process: dict[str, Any] | None = None
    stop_allowed: bool = False
    released: bool = False

    @property
    def owner(self) -> dict[str, Any] | None:
        return self.sample.owner

    @property
    def target(self) -> StopTarget:
        return self.sample.target


def classify(sample: OwnershipSample, *, expected: StopTarget, runtime_id: str, may_seal: bool) -> Reconciliation:
    """Choose a result for one sample, using only exact local failed-spawn or reap proof for sealing."""
    owner = sample.owner
    target = sample.target
    if isinstance(target, UnobservedOwner):
        return Reconciliation("blocked", sample, sample.error or "malformed_ownership")
    if not isinstance(expected, UnobservedOwner) and target != expected:
        return Reconciliation("changed", sample, "ownership_changed")
    if owner is None:
        return Reconciliation("empty", sample)
    if owner["runtime_id"] != runtime_id:
        return Reconciliation("blocked", sample, "foreign_ownership")

    observation = sample.process
    if sample.error is not None or observation is None:
        return Reconciliation("blocked", sample, sample.error or "cleanup_uncertain")
    phase = owner["phase"]
    reason = observation.reason
    registration = observation.registration
    public_error = _PROCESS_RECORD_ERRORS.get(reason or "")
    if public_error is not None:
        return Reconciliation(
            "blocked", sample, public_error, registration if public_error == "cleanup_uncertain" else None
        )
    if observation.command_started and registration is None:
        return Reconciliation("blocked", sample, "malformed_process")
    if observation.presence == "absent":
        if reason is not None:
            return Reconciliation("blocked", sample, "cleanup_uncertain")
        return Reconciliation("release", sample, process=registration)
    if phase == "running" and not observation.command_started:
        return Reconciliation("blocked", sample, "process_unregistered")
    if phase == "prepared" and observation.command_started:
        return Reconciliation("blocked", sample, "unexpected_command_start")
    process = registration if observation.command_started else None
    if observation.presence == "unknown":
        pending = reason in _PENDING_HELPER_REASONS
        stop_allowed = reason in _UNCERTAIN_PROBE_REASONS
        if may_seal and owner["version"] == 2 and registration is None and (pending or stop_allowed):
            return Reconciliation("seal", sample)
        if not pending:
            return Reconciliation("blocked", sample, "cleanup_uncertain", process, stop_allowed=stop_allowed)
    if phase == "launching" and observation.command_started:
        return Reconciliation("promote", sample, process=process, stop_allowed=True)
    return Reconciliation("active", sample, process=process, stop_allowed=True)
