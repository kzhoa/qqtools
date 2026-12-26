"""Immutable DTOs and structured errors for ``qexp.app.commands``."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from ...kernel import AttemptId, ExpectedRevision, FencingToken, MachineName, ProjectId, ReasonRef, Revision, TaskId
from ...projections.coverage import CoverageEnvelope
from ...storage.codec import freeze_json_value, thaw_json_value

UNSET: Any = object()

ProjectSource = Literal["cli", "environment", "manifest_ancestor", "cwd_ancestor", "saved", "sole_registered"]
TargetKind = Literal["exact_id", "unique_prefix", "last_pointer", "phase_handle", "exact_name", "glob", "substring"]
BatchMutationStatus = Literal["applied", "skipped", "conflict", "not_found", "failed"]
SubmissionCommandOutcome = Literal["committed", "rejected", "pending", "unknown", "preview"]
UpOutcome = Literal["ready", "planned", "partial", "failed"]
DownOutcome = Literal["stopped", "drained", "disabled", "partial", "failed"]
DrainOutcome = Literal["drained", "partial", "timed_out", "failed"]


def _empty_map() -> Mapping[str, Any]:
    return MappingProxyType({})


def _freeze_map(value: Mapping[str, Any] | None, field_name: str = "details") -> Mapping[str, Any]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise TypeError(f"{field_name} must be a mapping, got {type(value).__name__}.")
    return freeze_json_value(value, field_name=field_name)


def _thaw_map(value: Mapping[str, Any] | None, field_name: str = "details") -> dict[str, Any]:
    return {} if value is None else thaw_json_value(value, field_name=field_name)


def _reason_dict(reason: ReasonRef | None) -> dict[str, str] | None:
    return None if reason is None else {"namespace": reason.namespace, "code": reason.code}


def _coverage_dict(envelope: CoverageEnvelope | None) -> dict[str, Any] | None:
    if envelope is None:
        return None
    return {
        "state": envelope.state.value,
        "verdict": envelope.verdict.value,
        "reason": _reason_dict(envelope.reason),
        "dirty_scope_ids": [scope.value for scope in envelope.dirty_scope_ids],
        "omitted_count": envelope.omitted_count,
        "overflow_count": envelope.overflow_count,
        "full_rescan_required": envelope.full_rescan_required,
    }


def _encode_value(value: Any) -> Any:
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, ReasonRef):
        return _reason_dict(value)
    if isinstance(value, CoverageEnvelope):
        return _coverage_dict(value)
    if isinstance(value, _DictModel):
        return value.to_dict()
    if isinstance(value, Mapping):
        return thaw_json_value(value, field_name="mapping")
    if isinstance(value, tuple):
        return [_encode_value(item) for item in value]
    if hasattr(value, "value"):
        return _encode_value(value.value)
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _encode_value(getattr(value, f.name)) for f in fields(value)}
    return value


class _DictModel:
    """Mixin providing canonical ``to_dict()`` serialization for frozen dataclass DTOs."""

    __slots__ = ()

    def to_dict(self) -> dict[str, Any]:
        return {f.name: _encode_value(getattr(self, f.name)) for f in fields(self)}  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class RemediationStep(_DictModel):
    """Actionable remediation suggestion attached to command errors."""

    label: str
    command: str | None = None
    detail: str | None = None


class CommandError(Exception):
    """Structured L4 command error carrying exit code, reason, and remediation hints."""

    default_code: str = "command_error"
    default_exit_code: int = 1

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        exit_code: int | None = None,
        reason: ReasonRef | None = None,
        remediation: Sequence[RemediationStep] = (),
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = self.default_code if code is None else code
        self.message = message
        self.exit_code = self.default_exit_code if exit_code is None else exit_code
        self.reason = reason
        self.remediation = tuple(remediation)
        self.details = _freeze_map(details, field_name="details")

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "exit_code": self.exit_code,
            "reason": _reason_dict(self.reason),
            "remediation": [step.to_dict() for step in self.remediation],
            "details": _thaw_map(self.details, field_name="details"),
        }


class UsageError(CommandError):
    """Invalid CLI input, manifest schema, or non-executable target selector (exit 2)."""

    default_code = "usage_error"
    default_exit_code = 2


class OperationalError(CommandError):
    """Runtime, project-state, or fail-closed coverage/context error (exit 1)."""

    default_code = "operational_error"
    default_exit_code = 1


@dataclass(frozen=True, slots=True)
class TargetCandidate(_DictModel):
    """Compact task candidate surfaced during ambiguous selector resolution."""

    task_id: TaskId
    name: str = ""
    phase: str = ""
    group_name: str | None = None
    created_at: str | None = None


class AmbiguousTargetError(UsageError):
    """Selector matched multiple tasks; carries structured candidates for prompting or JSON."""

    default_code = "ambiguous_target"
    default_exit_code = 2

    def __init__(
        self,
        selector: str,
        candidates: Sequence[TargetCandidate],
        *,
        message: str | None = None,
        truncated: bool = False,
        reason: ReasonRef | None = None,
        remediation: Sequence[RemediationStep] = (),
        details: Mapping[str, Any] | None = None,
    ) -> None:
        self.selector = selector
        self.candidates = tuple(candidates)
        self.truncated = truncated
        merged = _thaw_map(details, field_name="details")
        merged.setdefault("selector", selector)
        merged.setdefault("candidates", [item.to_dict() for item in self.candidates])
        merged.setdefault("truncated", truncated)
        text = (
            message or f"Target {selector!r} matched multiple tasks ({len(self.candidates)}{'+' if truncated else ''})."
        )
        super().__init__(
            text,
            code=self.default_code,
            exit_code=self.default_exit_code,
            reason=reason,
            remediation=remediation,
            details=merged,
        )


class TimeoutCommandError(OperationalError):
    """Command exceeded its bounded wall-clock timeout (exit 124)."""

    default_code = "command_timeout"
    default_exit_code = 124

    def __init__(
        self,
        message: str,
        *,
        timeout_seconds: float | None = None,
        code: str | None = None,
        reason: ReasonRef | None = None,
        remediation: Sequence[RemediationStep] = (),
        details: Mapping[str, Any] | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        merged = _thaw_map(details, field_name="details")
        if timeout_seconds is not None:
            merged.setdefault("timeout_seconds", timeout_seconds)
        super().__init__(
            message,
            code=code or self.default_code,
            exit_code=self.default_exit_code,
            reason=reason,
            remediation=remediation,
            details=merged,
        )


@dataclass(frozen=True, slots=True)
class ProjectResolution(_DictModel):
    """Resolved Format-7 project control root and discovery provenance."""

    shared_root: Path
    project_root: Path
    project_id: ProjectId | None
    source: ProjectSource
    machine_name: MachineName | None = None
    binding_enabled: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        data = _DictModel.to_dict(self)
        del data["binding_enabled"]
        return data


@dataclass(frozen=True, slots=True)
class SavedContextRecord(_DictModel):
    """Persisted default project context saved by ``qexp use``."""

    shared_root: str
    project_id: str | None = None
    updated_at: str | None = None
    schema_version: int = 1


@dataclass(frozen=True, slots=True)
class LastPointerRecord(_DictModel):
    """Per-project ``@last`` submission pointer record."""

    project_id: str
    task_id: str
    updated_at: str
    group_name: str | None = None
    schema_version: int = 1


@dataclass(frozen=True, slots=True)
class FrozenTaskTarget(_DictModel):
    """Pre-write snapshot used for confirmation prompts and lock-time CAS revalidation."""

    task_id: TaskId
    expected_task_rev: ExpectedRevision
    phase: str
    attempt_id: AttemptId | None = None
    fencing_token: FencingToken | None = None
    summary: str = ""
    failed_attempt_id: AttemptId | None = None
    group_name: str | None = None


@dataclass(frozen=True, slots=True)
class TargetResolution(_DictModel):
    """Outcome of resolving a CLI task selector."""

    selector: str
    kind: TargetKind
    task_id: TaskId | None = None
    task_ids: tuple[TaskId, ...] = ()
    phase_handle: str | None = None
    candidates: tuple[TargetCandidate, ...] = ()
    coverage: CoverageEnvelope | None = None
    note: str | None = None
    truncated: bool = False


@dataclass(frozen=True, slots=True)
class BatchMutationItem(_DictModel):
    """Per-task outcome inside a batch mutation command."""

    task_id: TaskId
    status: BatchMutationStatus
    message: str = ""
    reason: ReasonRef | None = None
    expected_rev: ExpectedRevision | None = None
    new_rev: Revision | None = None
    details: Mapping[str, Any] = field(default_factory=_empty_map)

    def __post_init__(self) -> None:
        object.__setattr__(self, "details", _freeze_map(self.details, field_name="details"))


@dataclass(frozen=True, slots=True)
class BatchMutationResult(_DictModel):
    """Aggregated outcome across a batch of targeted task mutations."""

    operation: str
    items: tuple[BatchMutationItem, ...]
    requested_count: int
    applied_count: int
    skipped_count: int
    failed_count: int
    conflict_count: int = 0
    aborted: bool = False
    summary: str = ""


@dataclass(frozen=True, slots=True)
class SubmissionCommandResult(_DictModel):
    """Command-level result for ``run``, ``submit``, or ``clone``."""

    mode: Literal["command", "file"]
    outcome: SubmissionCommandOutcome
    project: ProjectResolution | None
    operation_id: str | None
    idempotency_key: str | None
    group_name: str | None
    task_ids: tuple[str, ...]
    prepared_rev: int | None = None
    preview: Mapping[str, Any] | None = None
    activation: Mapping[str, Any] | None = None
    warnings: tuple[str, ...] = ()
    error: Mapping[str, Any] | None = None
    group_source: Literal["cli", "manifest", "inherited", "none"] | None = None
    group_disposition: str | None = None
    operation_state: str | None = None
    submitted_tasks: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        for attr in ("preview", "activation", "error"):
            val = getattr(self, attr)
            if val is not None:
                object.__setattr__(self, attr, _freeze_map(val, field_name=attr))

    def to_dict(self) -> dict[str, Any]:
        """Serialize to canonical v1 submission JSON object."""
        proj = self.project
        if proj is None:
            project_obj = None
        else:
            project_root_str = os.fspath(proj.project_root) if proj.project_root else ""
            project_obj = {
                "path": project_root_str,
                "project_root": project_root_str,
                "source": proj.source,
            }
        group_source = self.group_source
        if group_source is None:
            group_source = "none" if self.group_name is None else None
        group_obj = {
            "name": self.group_name,
            "source": group_source,
            "disposition": self.group_disposition if self.outcome == "committed" else None,
        }
        op_state = self.operation_state
        if self.operation_id is not None and op_state is None:
            if self.outcome == "committed":
                op_state = "COMMITTED"
            elif self.outcome == "rejected":
                op_state = "ABORTED"
        op_obj = None if self.operation_id is None else {"id": self.operation_id, "state": op_state}
        return {
            "schema_version": 1,
            "mode": self.mode,
            "outcome": self.outcome,
            "project": project_obj,
            "group": group_obj,
            "operation": op_obj,
            "idempotency_key": self.idempotency_key,
            "task_ids": list(self.task_ids) if self.outcome == "committed" else [],
            "preview": _encode_value(self.preview) if self.outcome == "preview" else None,
            "error": _encode_value(self.error),
        }


@dataclass(frozen=True, slots=True)
class AdoptionDisclosure(_DictModel):
    """Read-only disclosure of active claims held by a superseded registration."""

    adopted: bool = False
    machine_name: str | None = None
    previous_runtime_id: str | None = None
    previous_registration_generation: str | None = None
    new_registration_generation: str | None = None
    active_claims_verified: bool = True
    active_claims_status: Literal["verified", "unknown"] = "verified"
    active_claims: tuple[Mapping[str, Any], ...] = ()
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if type(self.active_claims_verified) is not bool:
            raise TypeError(f"active_claims_verified must be a bool, got {type(self.active_claims_verified).__name__}.")
        expected_status: Literal["verified", "unknown"] = "verified" if self.active_claims_verified else "unknown"
        if self.active_claims_status != expected_status:
            raise ValueError(
                f"active_claims_status must be {expected_status!r} when "
                f"active_claims_verified is {self.active_claims_verified!r}."
            )
        frozen_claims = tuple(
            _freeze_map(item, field_name=f"active_claims[{i}]") for i, item in enumerate(self.active_claims)
        )
        object.__setattr__(self, "active_claims", frozen_claims)
        object.__setattr__(self, "warnings", tuple(self.warnings))

    def to_payload_fields(self) -> dict[str, Any]:
        return {
            "adopted": self.adopted,
            "previous_runtime_id": self.previous_runtime_id,
            "previous_registration_generation": self.previous_registration_generation,
            "adopted_active_claims": [_thaw_map(c, field_name="active_claim") for c in self.active_claims],
            "adopted_active_claims_verified": self.active_claims_verified,
            "adopted_active_claims_status": self.active_claims_status,
            "adoption_warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class ProjectRegistrationResult(_DictModel):
    """Project registration binding paired with optional adoption disclosure."""

    binding: Any
    adoption: AdoptionDisclosure | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.binding.to_dict(),
            **(self.adoption.to_payload_fields() if self.adoption is not None else {}),
            **({"adoption": self.adoption.to_dict()} if self.adoption is not None else {}),
        }


@dataclass(frozen=True, slots=True)
class UpPlan(_DictModel):
    """Planned actions for bringing a project and local agent up."""

    project: ProjectResolution
    runtime_root: str
    init_project: bool = False
    register_project: bool = False
    enable_project: bool = False
    start_agent: bool = False
    steps: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class UpResult(_DictModel):
    """Result of executing an :class:`UpPlan`."""

    outcome: UpOutcome
    plan: UpPlan
    completed_steps: tuple[str, ...] = ()
    agent_started: bool = False
    agent_status: str | None = None
    warnings: tuple[str, ...] = ()
    adoption: AdoptionDisclosure | None = None

    def to_dict(self) -> dict[str, Any]:
        out = {f.name: _encode_value(getattr(self, f.name)) for f in fields(self)}
        if self.adoption is not None:
            out.update(self.adoption.to_payload_fields())
        return out


@dataclass(frozen=True, slots=True)
class DrainResult(_DictModel):
    """Outcome of draining local attempts for a project."""

    outcome: DrainOutcome
    project: ProjectResolution
    drained_attempts: int = 0
    remaining_attempts: int = 0
    stopped_task_ids: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    details: Mapping[str, Any] = field(default_factory=_empty_map)

    def __post_init__(self) -> None:
        object.__setattr__(self, "details", _freeze_map(self.details, field_name="details"))


@dataclass(frozen=True, slots=True)
class DownResult(_DictModel):
    """Outcome of ``qexp down``."""

    outcome: DownOutcome
    project: ProjectResolution | None
    agent_stopped: bool = False
    project_disabled: bool = False
    drain: DrainResult | None = None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class WaitResult(_DictModel):
    """Outcome of waiting on one task."""

    task_id: str
    terminal: bool
    phase: str
    elapsed_seconds: float
    timed_out: bool = False
    attempt_id: str | None = None
    exit_code: int | None = None
    coverage: CoverageEnvelope | None = None
    summary: str = ""


@dataclass(frozen=True, slots=True)
class MultiWaitResult(_DictModel):
    """Aggregated outcome of waiting on multiple tasks."""

    results: tuple[WaitResult, ...]
    all_terminal: bool
    timed_out: bool = False
    elapsed_seconds: float = 0.0
    succeeded_count: int = 0
    failed_count: int = 0
    cancelled_count: int = 0
    pending_count: int = 0


@dataclass(frozen=True, slots=True)
class RootConfig(_DictModel):
    """Explicit root configuration handle for programmatic Python callers."""

    shared_root: Path
    runtime_root: Path | None = None
    project_id: ProjectId | None = None
    machine_name: MachineName | None = None


@dataclass(frozen=True, slots=True)
class ConfigUpdateResult(_DictModel):
    """Outcome of updating a machine or project configuration key."""

    scope: str
    key: str
    previous_value: Any = None
    new_value: Any = None
    changed: bool = True
    source_path: str | None = None
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "previous_value", freeze_json_value(self.previous_value, field_name="previous_value"))
        object.__setattr__(self, "new_value", freeze_json_value(self.new_value, field_name="new_value"))


@dataclass(frozen=True, slots=True)
class MountQualificationCommandResult(_DictModel):
    """Outcome of ``qexp admin qualify-mount``."""

    shared_root: str
    qualification_class: str
    qualified: bool
    report_path: str | None = None
    checks: tuple[Mapping[str, Any], ...] = ()
    warnings: tuple[str, ...] = ()
    summary: str = ""
    report_digest: str | None = None
    qualified_at: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "checks", tuple(_freeze_map(item, field_name=f"checks[{i}]") for i, item in enumerate(self.checks))
        )


__all__ = (
    "UNSET",
    "AdoptionDisclosure",
    "AmbiguousTargetError",
    "BatchMutationItem",
    "BatchMutationResult",
    "BatchMutationStatus",
    "CommandError",
    "ConfigUpdateResult",
    "DownOutcome",
    "DownResult",
    "DrainOutcome",
    "DrainResult",
    "FrozenTaskTarget",
    "LastPointerRecord",
    "MountQualificationCommandResult",
    "MultiWaitResult",
    "OperationalError",
    "ProjectRegistrationResult",
    "ProjectResolution",
    "ProjectSource",
    "RemediationStep",
    "RootConfig",
    "SavedContextRecord",
    "SubmissionCommandOutcome",
    "SubmissionCommandResult",
    "TargetCandidate",
    "TargetKind",
    "TargetResolution",
    "TimeoutCommandError",
    "UpOutcome",
    "UpPlan",
    "UpResult",
    "UsageError",
    "WaitResult",
)
