"""Zero-``machine`` runner launch-gate port and immutable handoff DTOs.

Pure runner leaf: imports only stdlib and L0 ``kernel/`` so ``entry/runner.py``
never pulls ``machine/`` or ``project/`` into ``sys.modules``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

from ..kernel import (
    AcquisitionId,
    AttemptId,
    ConsumeLaunchStatus,
    FencingToken,
    GroupName,
    Incarnation,
    LaunchClaimant,
    LaunchId,
    MachineName,
    OperationId,
    ProjectId,
    ReasonRef,
    RuntimeId,
    TaskId,
    ValidationError,
    canonical_gpu_ids,
    require_strict_bool,
    require_strict_int,
)


def _require_exact_type(value: object, expected_type: type[Any], field_name: str) -> None:
    if type(value) is not expected_type:
        raise ValidationError(
            "type_mismatch",
            f"{field_name} must be a {expected_type.__name__}, got {type(value).__name__}.",
        )


def _freeze_mapping(value: object, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValidationError("type_mismatch", f"{field_name} must be a Mapping, got {type(value).__name__}.")
    return MappingProxyType(dict(value))


@dataclass(frozen=True, slots=True)
class RunnerClaimantSeed:
    """Identity seed supplied to the detached runner before OS scope discovery."""

    runtime_id: RuntimeId
    project_id: ProjectId
    binding_gen: Incarnation
    acquisition_id: AcquisitionId
    task_id: TaskId
    attempt_id: AttemptId
    attempt_number: int
    fencing_token: FencingToken
    launch_id: LaunchId

    def __post_init__(self) -> None:
        _require_exact_type(self.runtime_id, RuntimeId, "runtime_id")
        _require_exact_type(self.project_id, ProjectId, "project_id")
        _require_exact_type(self.binding_gen, Incarnation, "binding_gen")
        _require_exact_type(self.acquisition_id, AcquisitionId, "acquisition_id")
        _require_exact_type(self.task_id, TaskId, "task_id")
        _require_exact_type(self.attempt_id, AttemptId, "attempt_id")
        require_strict_int(self.attempt_number, "attempt_number", min_value=1)
        _require_exact_type(self.fencing_token, FencingToken, "fencing_token")
        _require_exact_type(self.launch_id, LaunchId, "launch_id")
        if self.attempt_id.task_id != self.task_id or self.attempt_id.attempt_number != self.attempt_number:
            raise ValidationError(
                "attempt_identity_mismatch",
                "attempt_id must match task_id and attempt_number.",
            )


@dataclass(frozen=True, slots=True)
class LaunchExecutionPayload:
    """Immutable launch parameters returned exclusively on ``first_granted``."""

    project_id: ProjectId
    task_id: TaskId
    attempt_id: AttemptId
    attempt_number: int
    acquisition_id: AcquisitionId
    fencing_token: FencingToken
    launch_id: LaunchId
    machine_name: MachineName
    group_name: GroupName | None
    command: tuple[str, ...]
    working_directory: str
    assigned_gpus: tuple[int, ...]
    is_cpu_only: bool
    submission_op_id: OperationId | None
    shared_log_path: Path

    def __post_init__(self) -> None:
        _require_exact_type(self.project_id, ProjectId, "project_id")
        _require_exact_type(self.task_id, TaskId, "task_id")
        _require_exact_type(self.attempt_id, AttemptId, "attempt_id")
        require_strict_int(self.attempt_number, "attempt_number", min_value=1)
        _require_exact_type(self.acquisition_id, AcquisitionId, "acquisition_id")
        _require_exact_type(self.fencing_token, FencingToken, "fencing_token")
        _require_exact_type(self.launch_id, LaunchId, "launch_id")
        _require_exact_type(self.machine_name, MachineName, "machine_name")
        if self.group_name is not None:
            _require_exact_type(self.group_name, GroupName, "group_name")
        if self.submission_op_id is not None:
            _require_exact_type(self.submission_op_id, OperationId, "submission_op_id")
        if self.attempt_id.task_id != self.task_id or self.attempt_id.attempt_number != self.attempt_number:
            raise ValidationError(
                "attempt_identity_mismatch",
                "attempt_id must match task_id and attempt_number.",
            )
        if type(self.command) is not tuple or not self.command:
            raise ValidationError("invalid_command", "command must be a non-empty tuple of strings.")
        for idx, part in enumerate(self.command):
            if type(part) is not str or "\x00" in part:
                raise ValidationError("invalid_command", f"command[{idx}] must be a str without NUL bytes.")
        if not self.command[0]:
            raise ValidationError("invalid_command", "command[0] must not be empty.")
        if type(self.working_directory) is not str or not self.working_directory or "\x00" in self.working_directory:
            raise ValidationError(
                "invalid_working_directory",
                "working_directory must be a non-empty str without NUL bytes.",
            )
        require_strict_bool(self.is_cpu_only, "is_cpu_only")
        if type(self.assigned_gpus) is not tuple:
            raise ValidationError("invalid_assigned_gpus", "assigned_gpus must be a tuple of strict ints.")
        gpus = canonical_gpu_ids(self.assigned_gpus, allow_empty=True)
        if self.assigned_gpus != gpus:
            raise ValidationError(
                "invalid_assigned_gpus",
                "assigned_gpus must be strictly ascending unique nonnegative ints.",
            )
        if self.is_cpu_only and gpus:
            raise ValidationError("invalid_assigned_gpus", "CPU-only launch payload must have empty assigned_gpus.")
        if not self.is_cpu_only and not gpus:
            raise ValidationError("invalid_assigned_gpus", "GPU launch payload must specify at least one GPU.")
        if not isinstance(self.shared_log_path, Path):
            raise ValidationError("invalid_shared_log_path", "shared_log_path must be a Path.")


@dataclass(frozen=True, slots=True)
class ConsumeLaunchResult:
    """Validated four-state outcome of ``RunnerLaunchGatePort.consume_launch``."""

    status: ConsumeLaunchStatus
    claimant: LaunchClaimant | None = None
    payload: LaunchExecutionPayload | None = None
    winner_proof: Mapping[str, Any] | None = None
    revocation_proof: Mapping[str, Any] | None = None
    reason: ReasonRef | None = None

    def __post_init__(self) -> None:
        if type(self.status) is not ConsumeLaunchStatus:
            raise ValidationError(
                "invalid_consume_status",
                f"status must be a ConsumeLaunchStatus, got {type(self.status).__name__}.",
            )
        if self.claimant is not None:
            _require_exact_type(self.claimant, LaunchClaimant, "claimant")
        if self.payload is not None:
            _require_exact_type(self.payload, LaunchExecutionPayload, "payload")
        if self.reason is not None:
            _require_exact_type(self.reason, ReasonRef, "reason")

        if self.status is ConsumeLaunchStatus.FIRST_GRANTED:
            if self.claimant is None or self.payload is None or self.winner_proof is None:
                raise ValidationError(
                    "incomplete_first_granted",
                    "first_granted requires claimant, payload, and winner_proof.",
                )
            if self.revocation_proof is not None or self.reason is not None:
                raise ValidationError(
                    "unexpected_first_granted_field",
                    "first_granted must not include revocation_proof or reason.",
                )
            if (
                self.claimant.project_id != self.payload.project_id
                or self.claimant.acquisition_id != self.payload.acquisition_id
                or self.claimant.attempt_id != self.payload.attempt_id
                or self.claimant.fencing_token != self.payload.fencing_token
                or self.claimant.launch_id != self.payload.launch_id
            ):
                raise ValidationError(
                    "claimant_payload_mismatch",
                    "first_granted claimant and payload identity fields must match.",
                )
            object.__setattr__(self, "winner_proof", _freeze_mapping(self.winner_proof, "winner_proof"))
            return

        if self.status is ConsumeLaunchStatus.ALREADY_CONSUMED:
            if (
                self.payload is not None
                or self.winner_proof is not None
                or self.revocation_proof is not None
                or self.reason is not None
            ):
                raise ValidationError(
                    "unexpected_already_consumed_field",
                    "already_consumed allows only optional winner claimant.",
                )
            return

        if self.status is ConsumeLaunchStatus.REVOKED:
            if self.claimant is not None or self.payload is not None or self.winner_proof is not None:
                raise ValidationError(
                    "unexpected_revoked_field",
                    "revoked must not include claimant, payload, or winner_proof.",
                )
            if self.revocation_proof is None:
                raise ValidationError("incomplete_revoked", "revoked requires revocation_proof.")
            object.__setattr__(
                self,
                "revocation_proof",
                _freeze_mapping(self.revocation_proof, "revocation_proof"),
            )
            return

        # ConsumeLaunchStatus.UNKNOWN
        if (
            self.claimant is not None
            or self.payload is not None
            or self.winner_proof is not None
            or self.revocation_proof is not None
        ):
            raise ValidationError(
                "unexpected_unknown_field",
                "unknown must not include claimant, payload, winner_proof, or revocation_proof.",
            )


class RunnerLaunchGatePort(Protocol):
    """Narrow port injected into ``execution.runner`` by ``entry/runner.py``."""

    def consume_launch(self, claimant: LaunchClaimant) -> ConsumeLaunchResult:
        """Consume the shared launch gate once with zero local locks held."""
        ...

    def load_task_env(self, task_id: TaskId, submission_op_id: OperationId) -> Mapping[str, Any] | None:
        """Load the immutable submission ``task_env`` document outside local locks.

        Implementations should translate expected read, decode, size, and schema
        failures into ``TaskEnvResolutionError``; the runner also fails closed
        (guardian ``EX_CONFIG=78``) on ``StrictJsonError``, ``RecordSizeError``,
        ``SymlinkRejectedError``, ``InvalidFileTypeError``,
        ``EvidenceCorruptError``, ``ValueError``, ``TypeError``, and ``OSError``
        so malformed task-env input never escapes after ``intent.json``.
        Unrelated lock, mutation, and I/O-boundary errors propagate uncaught.
        """
        ...

    def prepare_progress_env(
        self,
        payload: LaunchExecutionPayload,
        *,
        wrapper_start_ticks: int,
    ) -> Mapping[str, str] | None:
        """Build bounded ``QEXP_PROGRESS_*`` env entries without importing ``app.progress``."""
        ...


__all__ = (
    "ConsumeLaunchResult",
    "LaunchExecutionPayload",
    "RunnerClaimantSeed",
    "RunnerLaunchGatePort",
)
