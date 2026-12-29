"""Frozen immutable ViewModels for ``qexp.app.queries``.

Directly consumes and re-exports ``projections.coverage.vector.CoverageEnvelope``
and ``CoverageState`` (zero duplicate coverage definitions) and uses
``storage.codec`` helpers for deep freezing and strict JSON-safe ``to_dict()``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from functools import lru_cache
from types import MappingProxyType, UnionType
from typing import Any, Union, get_args, get_origin, get_type_hints

from ...kernel import ReasonRef, ScopeKey, ValidationError, require_finite_float
from ...kernel import require_strict_bool as _k_bool
from ...kernel import require_strict_int as _k_int
from ...projections.coverage.vector import CoverageEnvelope, CoverageState
from ...storage import StrictJsonError, freeze_json_value, thaw_json_value

_EMPTY_MAP: Mapping[str, Any] = MappingProxyType({})
_EMPTY_OK_STR: frozenset[str] = frozenset({"summary", "content", "message"})
_SIGNED_INT: frozenset[str] = frozenset({"exit_code", "queue_rank"})
_MIN1_INT: frozenset[str] = frozenset({"attempt_number", "fencing_token", "pid", "protocol_version", "schema_format"})
_VALID_STOP_REASONS: frozenset[str] = frozenset({"exhausted", "page_full", "budget_exhausted", "candidate_limit"})
_VALID_OWNERSHIP_STATES: frozenset[str] = frozenset({"supervised", "unsupervised", "unknown"})


def _req_type(name: str, val: object, expected: type[Any], *, opt: bool = False) -> None:
    if not (opt and val is None) and type(val) is not expected:
        raise ValidationError(f"invalid_{name}", f"{name} must be {expected.__name__}, got {type(val).__name__}.")


def _req_str(name: str, val: object, *, opt: bool = False, non_empty: bool = False) -> None:
    if opt and val is None:
        return
    if type(val) is not str or (non_empty and not val):
        raise ValidationError(f"invalid_{name}", f"{name} must be {'non-empty ' if non_empty else ''}str.")


def _freeze_map(name: str, val: object, *, opt: bool = False) -> Mapping[str, Any] | None:
    if opt and val is None:
        return None
    if not isinstance(val, Mapping):
        raise ValidationError(f"invalid_{name}", f"{name} must be a Mapping, got {type(val).__name__}.")
    try:
        return freeze_json_value(val, field_name=name)  # type: ignore[no-any-return]
    except StrictJsonError as exc:
        raise ValidationError(f"invalid_{name}", str(exc)) from exc


def _unwrap_optional(tp: Any, owner: type[Any], name: str) -> tuple[Any, bool]:
    origin = get_origin(tp)
    if origin is UnionType or origin is Union:
        non_none = [arg for arg in get_args(tp) if arg is not type(None)]
        if len(non_none) != 1 or len(non_none) == len(get_args(tp)):
            raise TypeError(f"Unsupported union annotation {tp!r} on {owner.__name__}.{name}")
        return non_none[0], True
    return tp, False


@lru_cache(maxsize=None)
def _resolved_field_specs(cls: type[Any]) -> tuple[tuple[str, Any, bool], ...]:
    hints = get_type_hints(cls)
    return tuple((f.name, *_unwrap_optional(hints[f.name], cls, f.name)) for f in fields(cls))


def _req_seq(name: str, val: object, elem_tp: Any) -> tuple[Any, ...]:
    if isinstance(val, (str, bytes, bytearray)) or not isinstance(val, Sequence):
        raise ValidationError(f"invalid_{name}", f"{name} must be a sequence.")
    return tuple(_check_typed(f"{name}[{i}]", item, elem_tp, allow_empty=True) for i, item in enumerate(val))


def _freeze_typed_map(name: str, val: object, val_tp: Any) -> Mapping[str, Any]:
    if not isinstance(val, Mapping):
        raise ValidationError(f"invalid_{name}", f"{name} must be a Mapping.")
    for key in val:
        _req_str(f"{name}_key", key, non_empty=True)
    return MappingProxyType({key: _check_typed(f"{name}.{key}", val[key], val_tp) for key in sorted(val)})


def _check_typed(name: str, val: object, base: Any, *, opt: bool = False, allow_empty: bool = False) -> Any:
    if opt and val is None:
        return None
    if base is str:
        _req_str(name, val, non_empty=(not opt and not allow_empty))
        return val
    if base is int:
        return _k_int(val, name) if name in _SIGNED_INT else _k_int(val, name, min_value=1 if name in _MIN1_INT else 0)
    if base is bool:
        return _k_bool(val, name)
    if base is float:
        if require_finite_float(val, name) < 0.0:
            raise ValidationError(f"invalid_{name}", f"{name} must be >= 0.0, got {val!r}.")
        return val
    if isinstance(base, type) and (base in _EXTERNAL_EXACT_TYPES or issubclass(base, _ViewModelBase)):
        _req_type(name, val, base)
        return val
    origin, args = get_origin(base), get_args(base)
    if origin is Mapping and len(args) == 2 and args[0] is str:
        return _freeze_map(name, val) if args[1] is Any else _freeze_typed_map(name, val, args[1])
    if origin is tuple and len(args) == 2 and args[1] is Ellipsis:
        return _req_seq(name, val, args[0])
    raise TypeError(f"Unregistered ViewModel type annotation {base!r} for {name}")


def _validate_and_freeze(obj: Any) -> None:
    """Validate and deeply freeze every dataclass field strictly from its resolved type hints."""
    for name, base, opt in _resolved_field_specs(type(obj)):
        cur = getattr(obj, name)
        checked = _check_typed(name, cur, base, opt=opt, allow_empty=(name in _EMPTY_OK_STR))
        if checked is not cur:
            object.__setattr__(obj, name, checked)


def _serialize_value(value: Any) -> Any:
    """Recursively convert ViewModels, ``ReasonRef``, ``CoverageEnvelope``, and containers to JSON-safe values."""
    if value is None or type(value) in (bool, int, float, str):
        return value
    if type(value) is ScopeKey:
        return value.value
    if isinstance(value, Enum):
        return _serialize_value(value.value)
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _serialize_value(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {str(k): _serialize_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_serialize_value(item) for item in value]
    raise ValidationError("unserializable_view_value", f"Unsupported ViewModel value type: {type(value).__name__}.")


class _ViewModelBase:
    __slots__ = ()

    def __post_init__(self) -> None:
        _validate_and_freeze(self)

    def to_dict(self) -> dict[str, Any]:
        """Return a canonical, ``StrictJsonCodec``-validated plain dictionary representation."""
        try:
            validated = thaw_json_value(_serialize_value(self), field_name=type(self).__name__)
        except StrictJsonError as exc:
            raise ValidationError("invalid_view_serialization", str(exc)) from exc
        if type(validated) is not dict:
            raise ValidationError("invalid_view_serialization", f"{type(self).__name__} must serialize to dict.")
        return validated


@dataclass(frozen=True, slots=True, kw_only=True)
class _EnvelopeView(_ViewModelBase):
    coverage: CoverageEnvelope
    reason: ReasonRef | None = None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class _MetaEnvelopeView(_EnvelopeView):
    meta: ObservationMeta | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class _HintedEnvelopeView(_MetaEnvelopeView):
    hints: tuple[HintAction, ...] = ()


# Shared building blocks
@dataclass(frozen=True, slots=True)
class ObservationMeta(_ViewModelBase):
    observed_at: str | None = None
    project_id: str | None = None
    shared_root: str | None = None
    runtime_root: str | None = None
    machine_name: str | None = None
    coverage: CoverageEnvelope | None = None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class HintAction(_ViewModelBase):
    label: str
    command: str | None = None
    reason: ReasonRef | None = None


@dataclass(frozen=True, slots=True)
class OwnershipObservationView(_ViewModelBase, Mapping[str, Any]):
    state: str
    unsupervised: bool
    task_id: str
    attempt_id: str | None = None
    machine_name: str | None = None
    claim_runtime_id: str | None = None
    claim_registration_generation: str | None = None
    registration_status: str | None = None
    registration_runtime_id: str | None = None
    registration_generation: str | None = None
    reason: ReasonRef | None = None
    detail: str | None = None

    def __post_init__(self) -> None:
        _ViewModelBase.__post_init__(self)
        if self.state not in _VALID_OWNERSHIP_STATES:
            raise ValidationError("invalid_ownership_state", f"Invalid ownership state: {self.state!r}.")
        if self.unsupervised != (self.state == "unsupervised"):
            raise ValidationError(
                "invalid_ownership_unsupervised",
                f"unsupervised={self.unsupervised!r} inconsistent with state={self.state!r}.",
            )

    def __getitem__(self, key: str) -> Any:
        if any(f.name == key for f in fields(self)):
            return getattr(self, key)
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return (f.name for f in fields(self))

    def __len__(self) -> int:
        return len(fields(self))


@dataclass(frozen=True, slots=True)
class ProgressView(_ViewModelBase):
    status: str
    source: str | None = None
    protocol_version: int | None = None
    activity: Mapping[str, Any] | None = None
    overall: Mapping[str, Any] | None = None
    metrics: Mapping[str, Any] | None = None
    completeness: Mapping[str, Any] | None = None
    reported_at: str | None = None
    advanced_at: str | None = None
    eta_seconds: float | None = None
    reason: ReasonRef | None = None
    detail: str | None = None
    observation_state: str = "unavailable"


@dataclass(frozen=True, slots=True)
class AttemptSummaryView(_ViewModelBase):
    attempt_id: str
    task_id: str
    attempt_number: int
    phase: str
    machine_name: str | None = None
    lane: str | None = None
    started_at: str | None = None
    ended_at: str | None = None
    exit_code: int | None = None
    reason: ReasonRef | None = None


@dataclass(frozen=True, slots=True)
class AttemptDetailView(AttemptSummaryView):
    gpu_ids: tuple[int, ...] = ()
    cpu_slots: int | None = None
    fencing_token: int | None = None
    launch_id: str | None = None
    log_path: str | None = None
    evidence: Mapping[str, Any] | None = None
    progress: ProgressView | None = None


# Tasks domain (app/queries/tasks.py)
@dataclass(frozen=True, slots=True)
class TaskShowView(_HintedEnvelopeView):
    task_id: str
    name: str
    phase: str
    group_name: str | None = None
    lane: str | None = None
    paused: bool = False
    requested_gpus: int = 0
    requested_cpus: int | None = None
    queue_rank: int | None = None
    placement_mode: str | None = None
    placement_machines: tuple[str, ...] = ()
    created_at: str | None = None
    phase_changed_at: str | None = None
    current_attempt: AttemptDetailView | None = None
    attempt_count: int = 0
    progress: ProgressView | None = None
    dependencies: tuple[str, ...] = ()
    blocking_dependencies: tuple[str, ...] = ()
    observation_state: str = "available"
    command: tuple[str, ...] | None = None
    ownership_observation: OwnershipObservationView | None = None
    group_priority: str | None = None
    expedited: bool = False
    effective_priority: str | None = None


@dataclass(frozen=True, slots=True)
class TaskListView(_MetaEnvelopeView):
    items: tuple[Mapping[str, Any], ...]
    total_matched: int | None = None
    scanned_count: int = 0
    filters: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_MAP)
    next_cursor: str | None = None
    has_more: bool = False
    stop_reason: str = "exhausted"


@dataclass(frozen=True, slots=True)
class _PageView(_MetaEnvelopeView):
    items: tuple[Mapping[str, Any], ...]
    next_cursor: str | None = None
    has_more: bool = False
    total_matched: int | None = None
    scanned_count: int = 0
    stop_reason: str = "exhausted"

    def __post_init__(self) -> None:
        _MetaEnvelopeView.__post_init__(self)
        if self.stop_reason not in _VALID_STOP_REASONS:
            raise ValidationError("invalid_stop_reason", f"Invalid stop_reason: {self.stop_reason!r}.")


@dataclass(frozen=True, slots=True)
class TaskPageView(_PageView):
    pass


@dataclass(frozen=True, slots=True)
class TaskWhyView(_HintedEnvelopeView):
    task_id: str
    phase: str
    ready: bool = False
    summary: str = ""
    reasons: tuple[str, ...] = ()
    blocking_dependencies: tuple[str, ...] = ()
    satisfied_dependencies: tuple[str, ...] = ()
    group_name: str | None = None
    group_dispatch_state: str | None = None
    failure_log_tail: str | None = None
    last_attempt: AttemptSummaryView | None = None
    ownership_observation: OwnershipObservationView | None = None


@dataclass(frozen=True, slots=True)
class TaskAttemptsView(_EnvelopeView):
    task_id: str
    attempts: tuple[AttemptSummaryView, ...]
    total_count: int | None = 0
    next_cursor: str | None = None
    has_more: bool = False


@dataclass(frozen=True, slots=True)
class TaskLogRangeView(_EnvelopeView):
    task_id: str
    attempt_id: str | None
    log_path: str | None
    content: str
    offset: int
    bytes_read: int
    total_bytes: int | None
    eof: bool


# Summary domain (app/queries/summary.py)
@dataclass(frozen=True, slots=True)
class TaskReadinessView(_HintedEnvelopeView):
    task_id: str
    found: bool
    ready: bool
    phase: str | None = None
    paused: bool | None = None
    group_name: str | None = None
    group_dispatch_state: str | None = None
    lane: str | None = None
    reasons: tuple[str, ...] = ()
    blocking_dependencies: tuple[str, ...] = ()
    satisfied_dependencies: tuple[str, ...] = ()
    group_priority: str | None = None
    expedited: bool = False
    effective_priority: str | None = None
    queue_rank: int | None = None


@dataclass(frozen=True, slots=True)
class PsSummaryView(_HintedEnvelopeView):
    phase_counts: Mapping[str, int]
    paused_queued_count: int
    total_tasks: int
    active_sample: tuple[Mapping[str, Any], ...] = ()
    recent_failed_sample: tuple[Mapping[str, Any], ...] = ()
    recent_terminal_sample: tuple[Mapping[str, Any], ...] = ()
    sampled_tasks: tuple[Mapping[str, Any], ...] = ()
    project_name: str | None = None
    group_filter: str | None = None


@dataclass(frozen=True, slots=True)
class HistoryPageView(_PageView):
    phase_filter: str | None = None
    group_filter: str | None = None
    page_size: int | None = None


@dataclass(frozen=True, slots=True)
class ProjectStatusView(_HintedEnvelopeView):
    project_id: str | None
    shared_root: str
    schema_format: int | None
    phase_counts: Mapping[str, int] = field(default_factory=lambda: _EMPTY_MAP)
    total_tasks: int = 0
    registered_machines: tuple[str, ...] = ()
    mount_qualified: bool | None = None
    readiness: tuple[TaskReadinessView, ...] = ()


# Queue domain (app/queries/queue.py)
@dataclass(frozen=True, slots=True)
class QueueSharedPoolSummary(_ViewModelBase):
    scope_key: str
    owner_key: str
    bucket_name: str
    lane: str
    width: int
    entry_count: int


@dataclass(frozen=True, slots=True)
class QueueMachineSummary(_ViewModelBase):
    machine_name: str
    registration_status: str | None
    capacity_known: bool
    visible_gpus: tuple[int, ...] = ()
    usable_gpus: int = 0
    free_cpus: int = 0
    gather: Mapping[str, Any] | None = None
    candidates: tuple[Mapping[str, Any], ...] = ()
    warnings: tuple[str, ...] = ()
    gpu_capacity_known: bool | None = None


@dataclass(frozen=True, slots=True)
class QueueIdleSummary(_ViewModelBase):
    configured_enabled: bool | None = None
    capability_status: str = "unknown"
    training_admission_impact: str = "none"
    lease_phase: str | None = None
    resolved_gpu_ids: tuple[int, ...] = ()
    blocking_reasons: tuple[ReasonRef, ...] = ()
    advisory_state: str | None = None
    detail: str | None = None
    reason: ReasonRef | None = None


@dataclass(frozen=True, slots=True)
class QueueView(_HintedEnvelopeView):
    machines: tuple[QueueMachineSummary, ...] = ()
    lanes: Mapping[str, tuple[Mapping[str, Any], ...]] = field(default_factory=lambda: _EMPTY_MAP)
    owners: Mapping[str, tuple[Mapping[str, Any], ...]] = field(default_factory=lambda: _EMPTY_MAP)
    paused_queued_task_ids: tuple[str, ...] = ()
    shared_pools: tuple[QueueSharedPoolSummary, ...] = ()
    waiting_breakdown: Mapping[str, tuple[str, ...]] = field(default_factory=lambda: _EMPTY_MAP)
    gather_statuses: tuple[Mapping[str, Any], ...] = ()
    gather_recommendations: tuple[str, ...] = ()
    idle_summary: QueueIdleSummary | None = None
    budget_exhausted: bool = False
    file_reads: int = 0
    task_hydrations: int = 0
    bytes_read: int = 0


# Groups & Machines domain (app/queries/groups.py)
@dataclass(frozen=True, slots=True)
class GroupListView(_MetaEnvelopeView):
    groups: tuple[Mapping[str, Any], ...]
    total_count: int = 0


@dataclass(frozen=True, slots=True)
class GroupShowView(_HintedEnvelopeView):
    group_name: str
    dispatch_state: str
    worker_count: int = 0
    workers: tuple[Mapping[str, Any], ...] = ()
    active_barriers: int = 0
    phase_counts: Mapping[str, int] = field(default_factory=lambda: _EMPTY_MAP)
    pending_submission: bool = False
    priority: str = "normal"


@dataclass(frozen=True, slots=True)
class GroupWorkersView(_EnvelopeView):
    group_name: str
    workers: tuple[Mapping[str, Any], ...]
    total_count: int = 0


@dataclass(frozen=True, slots=True)
class MachineListView(_MetaEnvelopeView):
    machines: tuple[Mapping[str, Any], ...]
    total_count: int = 0


@dataclass(frozen=True, slots=True)
class MachineDetailView(_HintedEnvelopeView):
    machine_name: str
    registration_status: str | None = None
    snapshot_age_seconds: float | None = None
    visible_gpus: tuple[int, ...] = ()
    usable_gpus: int | None = None
    free_cpus: int | None = None
    groups: tuple[str, ...] = ()
    agent_state: Mapping[str, Any] | None = None
    gpu_state: Mapping[str, Any] | None = None
    summary_state: Mapping[str, Any] | None = None


# Agent & Machine Health domain (app/queries/agent_health.py)
@dataclass(frozen=True, slots=True, kw_only=True)
class _HealthStatusView(_HintedEnvelopeView):
    runtime_root: str
    lifecycle_state: str | None = None
    summary_health_state: str = "unknown"
    telemetry_coverage: str = "unavailable"
    progress_evidence_stale: bool = False
    idle_summary: QueueIdleSummary | None = None
    reasons: tuple[ReasonRef, ...] = ()


@dataclass(frozen=True, slots=True)
class MachineStatusView(_HealthStatusView):
    healthy: bool
    machine_name: str | None = None
    runtime_id: str | None = None
    agent_mode: str | None = None
    agent_running: bool | None = None
    gpu_policy: Mapping[str, Any] | None = None
    cpu_policy: Mapping[str, Any] | None = None
    held_gpu_ids: tuple[int, ...] = ()
    held_cpu_slots: int = 0
    intake: str = "unknown"
    recovery: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_MAP)
    requires_action: bool = False
    roster_known: bool = False
    projects: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_MAP)
    issues: tuple[Mapping[str, Any], ...] = ()
    capabilities: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_MAP)


@dataclass(frozen=True, slots=True)
class AgentStatusView(_HealthStatusView):
    instance_id: str | None = None
    pid: int | None = None
    boot_id: str | None = None
    process_alive: bool | None = None
    sample_seq: int | None = None
    lanes: Mapping[str, str] = field(default_factory=lambda: _EMPTY_MAP)
    gpu_probe: Mapping[str, Any] | None = None
    active_fault_count: int = 0
    overflow_count: int = 0
    cli_version: str | None = None
    agent_version: str | None = None
    version_mismatch: bool = False
    projects: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True, slots=True)
class AgentDiagnosticsView(_EnvelopeView):
    runtime_root: str
    mode: str
    telemetry_coverage: str = "unavailable"
    summary_health_state: str = "unknown"
    overflow_count: int = 0
    full_rescan_required: bool = False
    items: tuple[Mapping[str, Any], ...] = ()
    next_cursor: str | None = None
    reasons: tuple[ReasonRef, ...] = ()


@dataclass(frozen=True, slots=True)
class ReservationsView(_EnvelopeView):
    runtime_root: str
    held_gpu_ids: tuple[int, ...] = ()
    held_cpu_slots: int = 0
    hot_count: int = 0
    drain_shared_count: int = 0
    cleanup_count: int = 0
    total_entries: int = 0
    backpressure_active: bool = False
    capacity_uncertain: bool = False
    census_complete: bool = False
    by_project_gpus: Mapping[str, tuple[int, ...]] = field(default_factory=lambda: _EMPTY_MAP)
    by_project_cpus: Mapping[str, int] = field(default_factory=lambda: _EMPTY_MAP)


# Doctor & Admin Read-Only domain (app/queries/doctor.py)
@dataclass(frozen=True, slots=True)
class DoctorCheckItem(_ViewModelBase):
    name: str
    status: str
    summary: str
    detail: str | None = None
    reason: ReasonRef | None = None
    fix_hint: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class _DoctorView(_HintedEnvelopeView):
    healthy: bool
    checks: tuple[DoctorCheckItem, ...] = ()


@dataclass(frozen=True, slots=True)
class MachineDoctorView(_DoctorView):
    runtime_root: str
    intake: str = "unknown"
    recovery: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_MAP)
    requires_action: bool = False
    roster_known: bool = False
    projects: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_MAP)
    issues: tuple[Mapping[str, Any], ...] = ()
    capabilities: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_MAP)


@dataclass(frozen=True, slots=True)
class ProjectDoctorView(_DoctorView):
    shared_root: str
    project_id: str | None = None
    schema_format: int | None = None
    optional_actions: tuple[Mapping[str, Any], ...] = ()
    capabilities: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_MAP)


@dataclass(frozen=True, slots=True)
class IntegrityVerifyView(_EnvelopeView):
    shared_root: str
    verified: bool
    checks: tuple[DoctorCheckItem, ...] = ()
    findings: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True, slots=True)
class BindingInspectView(_EnvelopeView):
    runtime_root: str
    project_id: str | None = None
    shared_root: str | None = None
    canonical_shared_root: str | None = None
    binding_gen: str | None = None
    enabled: bool | None = None
    local_state: Mapping[str, Any] | None = None
    shared_state: Mapping[str, Any] | None = None
    consistent: bool | None = None


@dataclass(frozen=True, slots=True)
class OperationInspectView(_EnvelopeView):
    operation_id: str
    kind: str | None = None
    status: str | None = None
    phase: str | None = None
    detail: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class ReadyIndexInspectView(_EnvelopeView):
    shared_root: str
    owner_count: int = 0
    owners: tuple[Mapping[str, Any], ...] = ()
    dirty_scopes: tuple[str, ...] = ()
    catalog_present: bool = False


@dataclass(frozen=True, slots=True)
class UpgradeStatusView(_EnvelopeView):
    shared_root: str
    schema_format: int | None
    active_upgrade: bool
    status: str
    message: str = ""


@dataclass(frozen=True, slots=True)
class PrelaunchObservationView(_EnvelopeView):
    project_id: str | None
    attempt_id: str | None
    status: str
    intent_pending: bool = False
    launch_aborted_status: str | None = None
    responsibility_state: str | None = None
    evidence: Mapping[str, Any] | None = None


_EXTERNAL_EXACT_TYPES: frozenset[type[Any]] = frozenset({CoverageEnvelope, ReasonRef})

__all__ = (
    "AgentDiagnosticsView",
    "AgentStatusView",
    "AttemptDetailView",
    "AttemptSummaryView",
    "BindingInspectView",
    "CoverageEnvelope",
    "CoverageState",
    "DoctorCheckItem",
    "GroupListView",
    "GroupShowView",
    "GroupWorkersView",
    "HintAction",
    "HistoryPageView",
    "IntegrityVerifyView",
    "MachineDetailView",
    "MachineDoctorView",
    "MachineListView",
    "MachineStatusView",
    "ObservationMeta",
    "OperationInspectView",
    "OwnershipObservationView",
    "PrelaunchObservationView",
    "ProgressView",
    "ProjectDoctorView",
    "ProjectStatusView",
    "PsSummaryView",
    "QueueIdleSummary",
    "QueueMachineSummary",
    "QueueSharedPoolSummary",
    "QueueView",
    "ReadyIndexInspectView",
    "ReservationsView",
    "TaskAttemptsView",
    "TaskListView",
    "TaskLogRangeView",
    "TaskPageView",
    "TaskReadinessView",
    "TaskShowView",
    "TaskWhyView",
    "UpgradeStatusView",
)
