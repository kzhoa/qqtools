"""Zero-write bounded queue inspection snapshot builder."""

from __future__ import annotations

import heapq
import os
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any, Final, Literal

from ... import kernel, project, storage
from .. import coverage, observation
from ..dependencies.index import read_task_depends_on_blob
from . import layout
from .index import ReadyIndex, ReadyOwnerManifest

PASS_ERR = (storage.IoBoundaryViolationError, storage.ReadOnlyViolationError)
_CORRUPT_ERRORS = (
    coverage.ProjectionUnavailableError,
    storage.StrictJsonError,
    storage.BlobCorruptionError,
    storage.JournalCorruptionError,
)
RERR = (*_CORRUPT_ERRORS, kernel.FailClosedError, storage.StorageError, OSError)

_ATTEMPT_PHASE_TO_PREREQ_STATUS: Final[dict[str, kernel.PrerequisiteStatus]] = {
    "claimed": kernel.PrerequisiteStatus.CLAIMED,
    "starting": kernel.PrerequisiteStatus.STARTING,
    "running": kernel.PrerequisiteStatus.RUNNING,
}
_GATHER_RECOMMENDATION_MESSAGES: Final[dict[kernel.GatherPolicyState, str]] = {
    kernel.GatherPolicyState.PERMANENTLY_INFEASIBLE: "release permanently infeasible gather slot",
    kernel.GatherPolicyState.EXTERNAL_VRAM_SUSPENDED: "gather suspended by external VRAM hold",
    kernel.GatherPolicyState.LOCAL_QUOTA_DRAINING: "draining group quota for gather target",
    kernel.GatherPolicyState.ACCUMULATING: "accumulating GPUs for gather target",
    kernel.GatherPolicyState.UNRESOLVED: "gather evidence unresolved; inspect machine snapshot",
}
_WAITING_BREAKDOWN_KEYS: Final[dict[str, str]] = {
    "dependencies_waiting": "dependencies_waiting",
    "dependencies_blocked": "dependencies_blocked",
    "waiting_capacity": "gpu_waiting",
    "waiting_cpus": "cpu_waiting",
    "gather_blocked": "gather_blocked",
    "group_limit": "group_limit_blocked",
}
_CATALOG_SCOPE_KEY: Final[kernel.ScopeKey] = kernel.ScopeKey("ready:catalog")
_TERMINAL_PHASE_TO_PREREQ_STATUS: Final[dict[str, kernel.PrerequisiteStatus]] = {
    "succeeded": kernel.PrerequisiteStatus.SUCCEEDED,
    "failed": kernel.PrerequisiteStatus.FAILED,
    "cancelled": kernel.PrerequisiteStatus.CANCELLED,
}

CandidateStatus = Literal[
    "runnable",
    "unknown_capacity",
    "waiting_capacity",
    "waiting_cpus",
    "dependencies_waiting",
    "dependencies_blocked",
    "gather_blocked",
    "gather_target",
    "group_limit",
    "paused",
    "ineligible",
]


@dataclass(frozen=True, slots=True)
class QueueInspectQuery:
    """Filter and view options for ``QueueEngine.inspect_queue``."""

    worker: str | None = None
    group: str | None = None
    local_machine_name: str | None = None
    include_gather_hints: bool = True
    allow_shared_summary_fallback: bool = True
    lane: Literal["gpu", "cpu"] | None = None

    def __post_init__(self) -> None:
        if self.worker is not None:
            kernel.MachineName(self.worker)
        if self.group is not None:
            kernel.GroupName(self.group)
        if self.local_machine_name is not None:
            kernel.MachineName(self.local_machine_name)
        if self.lane is not None and (type(self.lane) is not str or self.lane not in {"gpu", "cpu"}):
            raise kernel.ValidationError("invalid_lane", f"lane must be 'gpu', 'cpu', or None, got {self.lane!r}.")
        kernel.require_strict_bool(self.include_gather_hints, "include_gather_hints")
        kernel.require_strict_bool(self.allow_shared_summary_fallback, "allow_shared_summary_fallback")


@dataclass(frozen=True, slots=True)
class QueueInspectBudget:
    """Bounded read limits enforced across queue inspection."""

    max_machines: int = 64
    max_candidates_per_route: int = 64
    max_file_reads: int = 512
    max_task_hydrations: int = 256
    max_total_bytes: int = 8 * 1024 * 1024
    deadline_mono: float | None = None
    max_obs_operations: int = 2048

    def __post_init__(self) -> None:
        for field in fields(self):
            if field.name == "deadline_mono":
                continue
            kernel.require_strict_int(getattr(self, field.name), field.name, min_value=1)


@dataclass(frozen=True, slots=True)
class QueueCandidateView:
    """Bounded read-only view of one queued candidate for a machine."""

    task_id: str
    name: str
    group_name: str | None
    owner_key: str
    lane: Literal["gpu", "cpu"]
    width: int
    queue_rank: int
    role: Literal["primary", "borrow"]
    status: CandidateStatus
    reasons: tuple[str, ...] = ()
    blocking_dependencies: tuple[str, ...] = ()
    group_priority: str = "normal"
    expedited: bool = False
    effective_priority: str = "normal"


@dataclass(frozen=True, slots=True)
class QueueGatherStatus:
    """Per-machine Gather slot summary and policy recommendation."""

    machine_name: str
    phase: Literal["IDLE", "ARMING", "ACTIVE", "UNKNOWN"]
    target_task_id: str | None = None
    target_group_name: str | None = None
    requested_gpus: int | None = None
    policy_state: str | None = None
    reason: str | None = None
    recommendation: str | None = None


@dataclass(frozen=True, slots=True)
class QueueMachineView:
    """Per-machine summary included inside ``QueueSnapshot``."""

    machine_name: str
    registration_status: str | None
    capacity_known: bool
    visible_gpus: tuple[int, ...]
    usable_gpus: int
    free_cpus: int
    gather: QueueGatherStatus
    candidates: tuple[QueueCandidateView, ...] = ()
    warnings: tuple[str, ...] = ()
    gpu_capacity_known: bool | None = None


@dataclass(frozen=True, slots=True)
class QueueSharedPoolView:
    """Bucket-level summary for one shared ready pool."""

    scope_key: str
    owner_key: str
    bucket_name: str
    lane: Literal["gpu", "cpu"]
    width: int
    entry_count: int


@dataclass(frozen=True, slots=True)
class QueueWaitingBreakdown:
    """Categorized task IDs explaining why queued tasks are waiting."""

    dependencies_waiting: tuple[str, ...] = ()
    dependencies_blocked: tuple[str, ...] = ()
    cpu_waiting: tuple[str, ...] = ()
    gpu_waiting: tuple[str, ...] = ()
    gather_blocked: tuple[str, ...] = ()
    group_limit_blocked: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class QueueSnapshot:
    """Immutable read-only queue inspection snapshot with explicit ``CoverageEnvelope``."""

    coverage: coverage.CoverageEnvelope
    machines: tuple[QueueMachineView, ...]
    lanes: Mapping[str, tuple[QueueCandidateView, ...]]
    owners: Mapping[str, tuple[QueueCandidateView, ...]]
    paused_queued_task_ids: tuple[str, ...]
    shared_pools: tuple[QueueSharedPoolView, ...]
    waiting_breakdown: QueueWaitingBreakdown
    gather_statuses: tuple[QueueGatherStatus, ...]
    gather_recommendations: tuple[str, ...]
    budget_exhausted: bool
    warnings: tuple[str, ...]
    file_reads: int
    task_hydrations: int
    bytes_read: int
    project_id: str | None = None

    def __post_init__(self) -> None:
        if type(self.coverage) is not coverage.CoverageEnvelope:
            raise kernel.ValidationError("invalid_coverage", "coverage must be a CoverageEnvelope.")
        object.__setattr__(self, "lanes", MappingProxyType({k: tuple(v) for k, v in sorted(self.lanes.items())}))
        object.__setattr__(self, "owners", MappingProxyType({k: tuple(v) for k, v in sorted(self.owners.items())}))
        kernel.require_strict_bool(self.budget_exhausted, "budget_exhausted")


class _BudgetExhausted(Exception):
    pass


class _Meter:
    def __init__(self, budget: QueueInspectBudget) -> None:
        self.budget = budget
        self.files = 0
        self.tasks = 0
        self.nbytes = 0
        self.exhausted = False
        self.deadline = time.monotonic() + 2.0 if budget.deadline_mono is None else budget.deadline_mono

    def _trip(self, exceeded: bool) -> None:
        if exceeded or self.exhausted or time.monotonic() > self.deadline:
            self.exhausted = True
            raise _BudgetExhausted

    def on_io(self, name: str, amount: int) -> None:
        if name == "store.read_bytes":
            self.files += 1
            self.nbytes += amount
            self.exhausted |= self.files > self.budget.max_file_reads or self.nbytes > self.budget.max_total_bytes

    def admit_read(self, max_bytes: int) -> bool:
        if (
            self.exhausted
            or time.monotonic() > self.deadline
            or self.files + 1 > self.budget.max_file_reads
            or self.nbytes + max_bytes > self.budget.max_total_bytes
        ):
            self.exhausted = True
            return False
        return True

    def admit_cas_attempt(self, max_bytes: int) -> Callable[[int], None] | None:
        if not self.admit_read(max_bytes):
            return None
        return lambda _actual_bytes: None

    def admit_deadline(self) -> bool:
        if self.exhausted or time.monotonic() > self.deadline:
            self.exhausted = True
            return False
        return True

    def path_size(self, path: Any) -> int:
        self._trip(False)
        try:
            is_dir = os.path.isdir(path)
            versions = (
                sorted(n for n in os.listdir(path) if n.startswith("v") and n.endswith(".json")) if is_dir else None
            )
            if is_dir and not versions:
                return 0
            target = path / versions[-1] if versions else path
            return os.lstat(target).st_size
        except OSError:
            return 0

    def read(
        self,
        path_or_paths: Any,
        fn: Callable[..., Any],
        *args: Any,
        min_files: int = 1,
        extra_bytes: int = 0,
        **kwargs: Any,
    ) -> Any:
        self._trip(False)
        if isinstance(path_or_paths, tuple):
            paths = path_or_paths
        elif path_or_paths is None:
            paths = ()
        else:
            paths = (path_or_paths,)
        next_files = self.files + max(min_files, len(paths))
        next_bytes = self.nbytes + extra_bytes + sum(self.path_size(p) for p in paths)
        self._trip(next_files > self.budget.max_file_reads or next_bytes > self.budget.max_total_bytes)
        result = fn(*args, **kwargs)
        self._trip(False)
        return result

    def task(self) -> None:
        self._trip(self.tasks >= self.budget.max_task_hydrations)
        self.tasks += 1


def err_env(exc: BaseException, scopes: Sequence[kernel.ScopeKey] = ()) -> coverage.CoverageEnvelope:
    """Convert a read or corruption exception into an honest ``CoverageEnvelope``."""
    is_corrupt = isinstance(exc, _CORRUPT_ERRORS)
    verdict = kernel.ProofVerdict.CORRUPT if is_corrupt else kernel.ProofVerdict.UNVERIFIED
    code = (
        coverage.ProjectionReasonCode.DIGEST_MISMATCH if is_corrupt else coverage.ProjectionReasonCode.INDEX_UNAVAILABLE
    )
    reason = (getattr(exc, "reason", None) or code.to_ref()) if is_corrupt else code.to_ref()
    return coverage.CoverageEnvelope(coverage.CoverageState.UNVERIFIED, verdict, reason, tuple(sorted(set(scopes))))


def _safe_listdir(path: Any) -> list[str]:
    """Return sorted directory entries, or ``[]`` only when the path does not exist."""
    try:
        return sorted(os.listdir(path))
    except FileNotFoundError:
        return []


def task_lane_width(task: project.TaskAggregate) -> tuple[Literal["gpu", "cpu"], int]:
    """Return canonical ``(lane, width)`` tuple for a task aggregate."""
    spec = task.spec_ref
    if spec.lane is kernel.Lane.GPU:
        return ("gpu", spec.requested_gpus)
    return ("cpu", spec.requested_cpus or 0)


def bucket_matches(elig: str, machine_name: str, subsets: Mapping[str, tuple[str, ...]]) -> bool | None:
    """Return True/False for machine eligibility, or ``None`` if a subset ID is missing."""
    if elig == "any":
        return True
    if elig.startswith("m."):
        return elig[2:] == machine_name
    if elig.startswith("sub."):
        members = subsets.get(elig[4:])
        return None if members is None else (machine_name in members)
    return False


def _opt_call(fn: Callable[[str], Any], raw: str) -> Any:
    try:
        return fn(raw)
    except kernel.ValidationError:
        return None


def _parse_optional_utc(raw: object) -> datetime | None:
    if type(raw) is not str:
        return None
    try:
        return kernel.parse_utc_strict(raw)
    except kernel.ValidationError:
        return None


def _parse_owner_scope_key(raw_owner: str) -> kernel.ScopeKey | None:
    try:
        scope_key = kernel.ScopeKey(f"ready:{raw_owner}")
        layout.owner_key_from_scope_key(scope_key)
        return scope_key
    except kernel.ValidationError:
        return None


def discover_owner_scopes(
    project_layout: project.ProjectLayout,
    *,
    machine: kernel.MachineName | None = None,
    reader: project.ProjectTruthReader | None = None,
) -> list[kernel.ScopeKey]:
    """Discover ready owner scopes from scope dirs, owner indexes, and group cells."""
    skip_names = {"catalog", "manifests", "pages", "dirs", ".tmp"}
    dirs = (project_layout.scheduling_scopes_dir, project_layout.ready_indexes_dir / "owners")
    raw_owners = {
        entry
        for directory in dirs
        for entry in _safe_listdir(directory)
        if entry not in skip_names and not entry.startswith("gather.")
    }
    for group_entry in _safe_listdir(project_layout.groups_dir):
        group_name = _opt_call(kernel.GroupName, group_entry)
        if group_name is None:
            continue
        owner_key = f"group.{group_name.value}"
        if owner_key in raw_owners:
            continue
        group = None if (machine is None or reader is None) else reader.read_group(group_name, ensure_durable=False)
        if machine is None or reader is None or (group and machine.value in group.worker_set and group.next_seq > 1):
            raw_owners.add(owner_key)
    out: list[kernel.ScopeKey] = []
    for owner in sorted(raw_owners):
        if machine and owner.startswith("machine.") and owner[8:] != machine.value:
            continue
        scope_key = _parse_owner_scope_key(owner)
        if scope_key is not None:
            out.append(scope_key)
    return out


def read_task_prereqs(task: project.TaskAggregate, reader: project.ProjectTruthReader) -> tuple[kernel.TaskId, ...]:
    """Return a task's prerequisite IDs, resolving blob overflow when present."""
    return read_task_depends_on_blob(task, reader, allow_list_subclass=True)


def prereq_evidence(prereq_id: kernel.TaskId, reader: project.ProjectTruthReader) -> kernel.PrerequisiteEvidence:
    """Read live status evidence for one direct prerequisite task."""
    prereq = reader.read_task(prereq_id, ensure_durable=False)
    if prereq is None:
        tombstone = reader.read_task_tombstone(prereq_id, ensure_durable=False)
        status = kernel.PrerequisiteStatus.CLEANING if tombstone else kernel.PrerequisiteStatus.MISSING
        return kernel.PrerequisiteEvidence(prereq_id, status)
    mapped = _TERMINAL_PHASE_TO_PREREQ_STATUS.get(prereq.phase)
    if mapped is not None:
        return kernel.PrerequisiteEvidence(prereq_id, mapped)
    status = (
        _ATTEMPT_PHASE_TO_PREREQ_STATUS[prereq.current_attempt.phase]
        if prereq.current_attempt
        else kernel.PrerequisiteStatus.QUEUED
    )
    return kernel.PrerequisiteEvidence(prereq_id, status)


def task_control_ineligible(task: project.TaskAggregate) -> bool:
    """Return True if live task phase, claim, pause, cancel, or cleanup blocks scheduling."""
    control = task.control
    flags = (task.phase != "queued", task.scheduling.paused, task.active_claim, task.current_attempt)
    ctrl_flags = (
        control.cancellation_requested_at,
        control.cancellation_op_id,
        control.cleanup_pending,
        control.cleanup_op_id,
    )
    return any(flags) or any(ctrl_flags)


def eval_gather_slot(
    slot: project.GatherSlotSnapshot,
    machine: kernel.MachineName,
    machine_view: kernel.MachineView,
    usage_map: Mapping[kernel.GroupName, int],
    reader: project.ProjectTruthReader,
    dep_hook: Callable[[project.TaskAggregate], tuple[bool, bool]] | None = None,
) -> kernel.GatherPolicyDecision | None:
    """Evaluate a machine's Gather slot (returning ``None`` when ``IDLE``)."""
    if slot.phase == "IDLE":
        return None
    ref = slot.arming_new_target if slot.phase == "ARMING" else slot.active_target
    assert ref is not None
    limit: int | None = None
    infeasible = False
    authority_known = slot.phase == "ACTIVE"
    if authority_known:
        target = reader.read_task(ref.task_id, ensure_durable=False)
        tombstone = None if target else reader.read_task_tombstone(ref.task_id, ensure_durable=False)
        gather_binding = target.scheduling.gather if target else None
        bad_binding = not gather_binding or (
            gather_binding.target_machine,
            gather_binding.gather_id,
            gather_binding.generation,
        ) != (machine, ref.gather_id, ref.generation)
        bad_placement = bool(
            target
            and target.placement.mode is kernel.PlacementMode.MACHINES
            and machine not in target.placement.machines
        )
        infeasible = bool(
            tombstone
            or not target
            or task_control_ineligible(target)
            or target.spec_ref.lane is not kernel.Lane.GPU
            or bad_binding
            or bad_placement
        )
        if not infeasible and target and target.group_name:
            group = reader.read_group(target.group_name, ensure_durable=False)
            worker = group.worker_set.get(machine.value) if group else None
            infeasible = not group or group.dispatch_state != "active" or not worker or worker.state != "active"
            limit = None if (infeasible or not worker) else worker.gpu_limit_gpus
        if not infeasible and target and dep_hook:
            authority_known, infeasible = dep_hook(target)
    used_gpus = usage_map.get(ref.group_name, 0) if ref.group_name else 0
    requested_gpus = slot.requested_gpus or 1
    return kernel.evaluate_gather_policy(
        machine_view,
        requested_gpus=requested_gpus,
        group_gpu_usage=used_gpus,
        group_gpu_limit=limit,
        target_task_id=ref.task_id,
        target_group_name=ref.group_name,
        target_structurally_infeasible=infeasible,
        authority_known=authority_known,
    )


def _merge_envs(envs: list[coverage.CoverageEnvelope], *, exhausted: bool) -> coverage.CoverageEnvelope:
    dirty = tuple(sorted({sk for env in envs for sk in env.dirty_scope_ids}))
    omitted = sum(env.omitted_count for env in envs)
    overflow = sum(env.overflow_count for env in envs)
    rescan = any(env.full_rescan_required for env in envs)
    for state in (coverage.CoverageState.UNVERIFIED, coverage.CoverageState.INCOMPLETE):
        hit = next((env for env in envs if env.state is state), None)
        if hit is not None:
            return coverage.CoverageEnvelope(state, hit.verdict, hit.reason, dirty, omitted, overflow, rescan)
    partial = next((env for env in envs if env.state is coverage.CoverageState.PARTIAL), None)
    if exhausted or partial is not None:
        reason = None if exhausted else partial.reason  # type: ignore[union-attr]
        return coverage.CoverageEnvelope(
            coverage.CoverageState.PARTIAL,
            kernel.ProofVerdict.INCOMPLETE,
            reason,
            dirty,
            omitted,
            overflow,
            rescan or exhausted,
        )
    return coverage.CoverageEnvelope(coverage.CoverageState.VERIFIED, kernel.ProofVerdict.VERIFIED)


@dataclass(frozen=True, slots=True)
class _CandidateOwnerMeta:
    group: project.GroupAggregate | None
    worker_entry: project.GroupWorkerEntry | None
    role: Literal["primary", "borrow"]
    owner_key: str


def _classify(
    ctx: _InspectContext,
    task: project.TaskAggregate,
    machine_view: kernel.MachineView,
    owner_meta: _CandidateOwnerMeta,
    gather_decision: kernel.GatherPolicyDecision | None,
    usable_gpus: int,
) -> QueueCandidateView:
    lane, width = task_lane_width(task)
    group_name = task.group_name.value if task.group_name else None
    reader = ctx.reader
    meter = ctx.meter

    def _view(
        status: CandidateStatus,
        reasons: tuple[str, ...] = (),
        blocking_dependencies: tuple[str, ...] = (),
    ) -> QueueCandidateView:
        group_priority = owner_meta.group.priority.value if owner_meta.group is not None else "normal"
        expedited = task.scheduling.expedited
        return QueueCandidateView(
            task_id=task.task_id.value,
            name=task.name,
            group_name=group_name,
            owner_key=owner_meta.owner_key,
            lane=lane,
            width=width,
            queue_rank=task.scheduling.queue_rank,
            role=owner_meta.role,
            status=status,
            reasons=reasons,
            blocking_dependencies=blocking_dependencies,
            group_priority=group_priority,
            expedited=expedited,
            effective_priority=kernel.effective_priority_label(group_priority, expedited=expedited),
        )

    if task.scheduling.paused:
        return _view("paused", ("task_paused",))
    if task_control_ineligible(task):
        return _view("ineligible", ("not_runnable",), (f"phase:{task.phase}",))
    blob_ref = task.depends_on_blob_ref
    project_layout = reader.layout
    prereqs = (
        meter.read(project_layout.blob_file(blob_ref.digest), read_task_prereqs, task, reader)
        if blob_ref
        else task.depends_on_task_ids
    )
    evidence: dict[kernel.TaskId, kernel.PrerequisiteEvidence] = {}
    for prereq_id in prereqs:
        meter.task()
        evidence[prereq_id] = meter.read(
            project_layout.task_dir(prereq_id),
            prereq_evidence,
            prereq_id,
            reader,
            extra_bytes=meter.path_size(project_layout.tombstone_file(prereq_id)),
        )
    blocking = tuple(
        sorted(pid.value for pid, item in evidence.items() if item.status is not kernel.PrerequisiteStatus.SUCCEEDED)
    )
    dep_state = kernel.evaluate_dependency_gate(evidence).state if evidence else kernel.DependencyGateState.READY
    if dep_state is kernel.DependencyGateState.WAITING:
        return _view("dependencies_waiting", ("dependencies_waiting",), blocking)
    if dep_state in {kernel.DependencyGateState.BLOCKED, kernel.DependencyGateState.INVALID}:
        return _view("dependencies_blocked", (f"dependencies_{dep_state.value}",), blocking)
    if lane == "cpu":
        if not machine_view.is_lane_capacity_known("cpu"):
            return _view("unknown_capacity", ("capacity_unknown",), blocking)
        over = width > machine_view.unreserved_cpu_capacity
        return _view("waiting_cpus" if over else "runnable", ("waiting_cpus",) if over else (), blocking)
    used_gpus = machine_view.group_gpu_usage.get(task.group_name, 0) if task.group_name else 0
    gpu_limit = owner_meta.worker_entry.gpu_limit_gpus if owner_meta.worker_entry else None
    if owner_meta.group is not None and owner_meta.group.dispatch_state != "active":
        return _view("ineligible", ("group_paused",), blocking)
    if gather_decision is not None and gather_decision.target_task_id == task.task_id:
        return _view(
            "runnable" if gather_decision.target_runnable else "gather_target",
            (gather_decision.state.value,),
            blocking,
        )
    if not machine_view.is_lane_capacity_known("gpu"):
        return _view("unknown_capacity", ("capacity_unknown",), blocking)
    if width > usable_gpus:
        return _view("waiting_capacity", ("waiting_gpus",), blocking)
    if gpu_limit is not None and not machine_view.group_usage_known:
        return _view("unknown_capacity", ("group_usage_unknown",), blocking)
    if not kernel.fits_worker_gpu_limit(width, gpu_limit, used=used_gpus):
        return _view("group_limit", ("group_gpu_limit",), blocking)
    if gather_decision is not None:
        same_group = task.group_name is not None and task.group_name == gather_decision.target_group_name
        competitor = kernel.evaluate_gather_competitor_admission(
            gather_decision,
            competitor_gpus=width,
            same_group=same_group,
            machine_view=machine_view,
            competitor_task_id=task.task_id,
        )
        if not competitor.allowed:
            reason_text = competitor.reason.qualified if competitor.reason else "held_by_gather"
            return _view("gather_blocked", (reason_text,), blocking)
    return _view("runnable", (), blocking)


@dataclass(slots=True)
class _InspectCursor:
    owner_meta: _CandidateOwnerMeta
    owner_dir: Any
    cow: coverage.CowPageStore
    meta: layout.BucketMeta
    page_idx: int
    entries: tuple[layout.BucketEntry, ...] | None = None
    entry_idx: int = 0


_HEAP_ENTRY: Final[int] = 0
_HEAP_PAGE: Final[int] = 1


@dataclass(slots=True)
class _InspectContext:
    ready_index: ReadyIndex
    reader: project.ProjectTruthReader
    meter: _Meter
    budget: QueueInspectBudget
    envelopes: list[coverage.CoverageEnvelope]
    project_id: kernel.ProjectId | None = None
    lane: Literal["gpu", "cpu"] | None = None
    route_truncated: bool = False
    manifests: Mapping[kernel.ScopeKey, ReadyOwnerManifest] = MappingProxyType({})
    groups: Mapping[str, project.GroupAggregate | None] = MappingProxyType({})

    def load_manifests(
        self,
        scopes: Sequence[kernel.ScopeKey],
        warnings: list[str],
        *,
        captured_vector: coverage.CoverageVector | None = None,
    ) -> list[QueueSharedPoolView]:
        manifests: dict[kernel.ScopeKey, ReadyOwnerManifest] = {}
        groups: dict[str, project.GroupAggregate | None] = {}
        pools: list[QueueSharedPoolView] = []
        ready_index = self.ready_index
        reader = self.reader
        meter = self.meter
        captured_by_scope = (
            {} if captured_vector is None else {entry.scope_key: entry for entry in captured_vector.entries}
        )
        try:
            if scopes and meter.exhausted:
                raise _BudgetExhausted
            for scope_key in scopes:
                manifest: ReadyOwnerManifest | None = None
                try:
                    if (captured := captured_by_scope.get(scope_key)) is not None:
                        view_root, view_root_digest = captured.view_root, captured.view_root_digest
                    else:
                        fence = reader.read_scope_fence(
                            scope_key,
                            ensure_durable=False,
                            admit_attempt=meter.admit_cas_attempt,
                            admit_meta_batch=meter.admit_deadline,
                        )
                        if not fence:
                            continue
                        view_root, view_root_digest = fence.view_root, fence.view_root_digest
                    if not view_root:
                        continue
                    manifest = ready_index.read_owner_manifest(
                        scope_key,
                        view_root=view_root,
                        view_root_digest=view_root_digest,
                        admit_read=meter.admit_read,
                        project_id=self.project_id,
                    )
                    assert manifest is not None
                    manifests[scope_key] = manifest
                    pools.extend(
                        QueueSharedPoolView(
                            scope_key=scope_key.value,
                            owner_key=manifest.owner_key,
                            bucket_name=bucket_name,
                            lane=meta.address.lane,
                            width=meta.address.width,
                            entry_count=meta.entry_count,
                        )
                        for bucket_name, meta in sorted(manifest.buckets.items())
                    )
                    if manifest.owner_key.startswith("group.") and (group_str := manifest.owner_key[6:]) not in groups:
                        group_key = kernel.GroupName(group_str)
                        groups[group_str] = meter.read(
                            ready_index.layout.group_dir(group_key),
                            reader.read_group,
                            group_key,
                            ensure_durable=False,
                        )
                except (*PASS_ERR, _BudgetExhausted):
                    raise
                except RERR as exc:
                    if (isinstance(exc, kernel.FailClosedError) and exc.code == "budget_exhausted") or (
                        isinstance(exc, coverage.ProjectionUnavailableError)
                        and exc.reason == coverage.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref()
                    ):
                        meter.exhausted = True
                        self.envelopes.append(
                            coverage.CoverageEnvelope(
                                coverage.CoverageState.INCOMPLETE,
                                kernel.ProofVerdict.INCOMPLETE,
                                coverage.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref(),
                                (scope_key,),
                            )
                        )
                        raise _BudgetExhausted from exc
                    self.envelopes.append(err_env(exc, (scope_key,)))
                    if scope_key not in manifests:
                        warnings.append(f"{scope_key.value}: manifest_unreadable")
                    elif manifest is not None and manifest.owner_key.startswith("group."):
                        groups[manifest.owner_key[6:]] = None
        except _BudgetExhausted:
            warnings.append("budget_exhausted_during_manifests")
        self.manifests = manifests
        self.groups = groups
        return pools

    def _resolve_remote_machine_view(
        self,
        machine: kernel.MachineName,
        registration: project.RegistrationRecord,
        now_utc: datetime,
    ) -> kernel.MachineView | None:
        if registration.status != "eligible":
            return None
        lease_dt = _parse_optional_utc(registration.lease_expires_at)
        reg_dt = _parse_optional_utc(registration.registered_at)
        if lease_dt is None or lease_dt <= now_utc or reg_dt is None:
            return None
        try:
            summary = self.meter.read(
                self.reader.layout.machine_state_file(machine, "summary"),
                self.reader.read_machine_state,
                machine,
                "summary",
            )
            if not isinstance(summary, Mapping):
                return None
            if "stop_snapshot" in summary and summary["stop_snapshot"] is not False:
                return None
            raw_obs = summary["observed_at"] if "observed_at" in summary else summary.get("updated_at")
            obs_dt = _parse_optional_utc(raw_obs)
            if obs_dt is None or obs_dt < reg_dt:
                return None
            decoded = project.decode_machine_summary_details(
                machine,
                summary,
                max_gpu_count=kernel.MAX_GPU_INDEX + 1,
            )
            return None if decoded is None else decoded.machine_view
        except (*PASS_ERR, _BudgetExhausted):
            raise
        except (*RERR, kernel.ValidationError, TypeError):
            return None

    def read_machine_head(
        self,
        machine: kernel.MachineName,
        machine_view: kernel.MachineView | None,
        include_hints: bool,
        machine_warnings: list[str],
        *,
        allow_shared_summary_fallback: bool = True,
        now_utc: datetime | None = None,
    ) -> tuple[str | None, QueueGatherStatus, kernel.GatherPolicyDecision | None, kernel.MachineView]:
        reader = self.reader
        meter = self.meter
        reg_status: str | None = None
        project_layout = reader.layout
        resolved_view = (
            machine_view if machine_view is not None else kernel.MachineView(machine_name=machine, capacity_known=False)
        )
        try:
            registration: project.RegistrationRecord | None = None
            try:
                registration = meter.read(
                    None,
                    reader.read_machine_registration,
                    machine,
                    extra_bytes=project.REGISTRATION_MAX_BYTES,
                    ensure_durable=False,
                )
                reg_status = registration.status if registration else None
            except RERR:
                machine_warnings.append("registration_unreadable")
            if machine_view is None and allow_shared_summary_fallback and registration is not None:
                remote_view = self._resolve_remote_machine_view(
                    machine,
                    registration,
                    datetime.now(timezone.utc) if now_utc is None else now_utc,
                )
                if remote_view is not None:
                    resolved_view = remote_view
            slot = meter.read(
                project_layout.gather_dir(machine),
                reader.read_gather_slot,
                machine,
                ensure_durable=False,
            )
            active_target = slot.active_target if slot.phase == "ACTIVE" else None
            if active_target is not None:
                target_paths: tuple[Any, ...] = (
                    project_layout.task_dir(active_target.task_id),
                    *([project_layout.group_dir(active_target.group_name)] if active_target.group_name else []),
                )
                extra_bytes = meter.path_size(project_layout.tombstone_file(active_target.task_id))
            else:
                target_paths = ()
                extra_bytes = 0
            gather_decision = meter.read(
                target_paths,
                eval_gather_slot,
                slot,
                machine,
                resolved_view,
                resolved_view.group_gpu_usage,
                reader,
                min_files=len(target_paths),
                extra_bytes=extra_bytes,
            )
            if slot.phase == "IDLE" or gather_decision is None:
                return reg_status, QueueGatherStatus(machine_name=machine.value, phase="IDLE"), None, resolved_view
            target_ref = slot.arming_new_target if slot.phase == "ARMING" else slot.active_target
            assert target_ref is not None
            msg = (
                "recover interrupted ARMING gather slot"
                if slot.phase == "ARMING"
                else _GATHER_RECOMMENDATION_MESSAGES.get(gather_decision.state)
            )
            recommendation = f"{machine.value}: {msg}" if (include_hints and msg) else None
            group_name = target_ref.group_name.value if target_ref.group_name else None
            reason_text = gather_decision.reason.qualified if gather_decision.reason else None
            status = QueueGatherStatus(
                machine_name=machine.value,
                phase=slot.phase,
                target_task_id=target_ref.task_id.value,
                target_group_name=group_name,
                requested_gpus=slot.requested_gpus or 1,
                policy_state=gather_decision.state.value,
                reason=reason_text,
                recommendation=recommendation,
            )
            return reg_status, status, gather_decision, resolved_view
        except PASS_ERR:
            raise
        except (_BudgetExhausted, *RERR) as exc:
            reason = "budget_exhausted" if isinstance(exc, _BudgetExhausted) else "gather_unreadable"
            machine_warnings.append(
                reason if reason == "budget_exhausted" else f"gather_unreadable:{type(exc).__name__}"
            )
            if not isinstance(exc, _BudgetExhausted):
                self.envelopes.append(err_env(exc, (kernel.ScopeKey(f"ready:gather.{machine.value}"),)))
            return (
                reg_status,
                QueueGatherStatus(machine_name=machine.value, phase="UNKNOWN", reason=reason),
                None,
                resolved_view,
            )

    def scan_machine(
        self,
        machine: kernel.MachineName,
        machine_view: kernel.MachineView,
        gather_decision: kernel.GatherPolicyDecision | None,
        usable_gpus: int,
        machine_warnings: list[str],
    ) -> list[QueueCandidateView]:
        candidates: list[QueueCandidateView] = []
        if self.project_id is None:
            return candidates
        ready_index = self.ready_index
        reader = self.reader
        meter = self.meter
        limit = self.budget.max_candidates_per_route
        heap: list[tuple[int, int, int, str, int, int, _InspectCursor]] = []
        seq = 0
        try:
            for scope_key, manifest in sorted(self.manifests.items()):
                owner_key = manifest.owner_key
                group: project.GroupAggregate | None = None
                worker_entry: project.GroupWorkerEntry | None = None
                role: Literal["primary", "borrow"] = "primary"
                if owner_key.startswith("machine.") and owner_key[8:] != machine.value:
                    continue
                if owner_key.startswith("group."):
                    group = self.groups.get(owner_key[6:])
                    worker_entry = group.worker_set.get(machine.value) if group else None
                    if not group or not worker_entry or worker_entry.state != "active":
                        continue
                    role = "primary" if worker_entry.scheduling_role == "primary" else "borrow"
                owner_meta = _CandidateOwnerMeta(
                    group=group,
                    worker_entry=worker_entry,
                    role=role,
                    owner_key=owner_key,
                )
                role_rank = kernel.admission_role_rank(
                    kernel.AdmissionRole.PRIMARY if role == "primary" else kernel.AdmissionRole.BORROW
                )
                group_priority = group.priority if group is not None else kernel.GroupPriority.NORMAL
                owner_dir = layout.ready_owner_dir(ready_index.layout, owner_key)
                cow = coverage.CowPageStore(owner_dir, project_id=self.project_id, domain="ready", scope_key=scope_key)
                for _bucket_name, meta in sorted(manifest.buckets.items()):
                    if self.lane is not None and meta.address.lane != self.lane:
                        continue
                    if not meta.page_refs or not bucket_matches(
                        meta.address.eligibility_key, machine.value, manifest.subsets
                    ):
                        continue
                    _, band = layout.stream_priority_prefix(role_rank, group_priority, expedited=meta.address.expedited)
                    qrank, tid = layout.page_min_sort_key(meta.page_refs[0])
                    cursor = _InspectCursor(owner_meta, owner_dir, cow, meta, 0)
                    heapq.heappush(heap, (role_rank, band, qrank, tid, _HEAP_PAGE, seq, cursor))
                    seq += 1

            while heap:
                if len(candidates) >= limit:
                    self.route_truncated = True
                    machine_warnings.append("candidate_limit_reached")
                    break
                role_rank, band, _qrank, _tid, kind, _seq, cursor = heapq.heappop(heap)
                if kind == _HEAP_PAGE:
                    page_ref = cursor.meta.page_refs[cursor.page_idx]
                    page = meter.read(
                        cursor.owner_dir / page_ref.page_path,
                        cursor.cow.read_page,
                        page_ref.page_path,
                        expected_digest=page_ref.content_digest,
                    )
                    entries = tuple(layout.BucketEntry.from_dict(item) for item in page.entries)
                    if entries:
                        first = entries[0]
                        next_cursor = _InspectCursor(
                            cursor.owner_meta, cursor.owner_dir, cursor.cow, cursor.meta, cursor.page_idx, entries, 0
                        )
                        heapq.heappush(
                            heap,
                            (role_rank, band, first.queue_rank, first.task_id.value, _HEAP_ENTRY, seq, next_cursor),
                        )
                        seq += 1
                    elif cursor.page_idx + 1 < len(cursor.meta.page_refs):
                        next_pidx = cursor.page_idx + 1
                        nq, nt = layout.page_min_sort_key(cursor.meta.page_refs[next_pidx])
                        next_cursor = _InspectCursor(
                            cursor.owner_meta, cursor.owner_dir, cursor.cow, cursor.meta, next_pidx
                        )
                        heapq.heappush(heap, (role_rank, band, nq, nt, _HEAP_PAGE, seq, next_cursor))
                        seq += 1
                    continue

                assert cursor.entries is not None
                entry = cursor.entries[cursor.entry_idx]
                if cursor.entry_idx + 1 < len(cursor.entries):
                    next_eidx = cursor.entry_idx + 1
                    nxt = cursor.entries[next_eidx]
                    next_cursor = _InspectCursor(
                        cursor.owner_meta,
                        cursor.owner_dir,
                        cursor.cow,
                        cursor.meta,
                        cursor.page_idx,
                        cursor.entries,
                        next_eidx,
                    )
                    heapq.heappush(
                        heap, (role_rank, band, nxt.queue_rank, nxt.task_id.value, _HEAP_ENTRY, seq, next_cursor)
                    )
                    seq += 1
                elif cursor.page_idx + 1 < len(cursor.meta.page_refs):
                    next_pidx = cursor.page_idx + 1
                    nq, nt = layout.page_min_sort_key(cursor.meta.page_refs[next_pidx])
                    next_cursor = _InspectCursor(
                        cursor.owner_meta, cursor.owner_dir, cursor.cow, cursor.meta, next_pidx
                    )
                    heapq.heappush(heap, (role_rank, band, nq, nt, _HEAP_PAGE, seq, next_cursor))
                    seq += 1

                meter.task()
                task = meter.read(
                    reader.layout.task_dir(entry.task_id),
                    reader.read_task,
                    entry.task_id,
                    ensure_durable=False,
                )
                if task is not None and task.scheduling.expedited == cursor.meta.address.expedited:
                    candidates.append(
                        _classify(self, task, machine_view, cursor.owner_meta, gather_decision, usable_gpus)
                    )
        except PASS_ERR:
            raise
        except _BudgetExhausted:
            machine_warnings.append("budget_exhausted")
        except RERR as exc:
            self.envelopes.append(err_env(exc, tuple(self.manifests)))
            machine_warnings.append(f"scan_error:{type(exc).__name__}")
        return candidates

    def capture_ready_coverage(
        self,
        verifier: coverage.CoverageVerifier | None,
        scopes: Sequence[kernel.ScopeKey],
        vector_before: coverage.CoverageVector | None = None,
    ) -> coverage.CoverageVector | None:
        finalize_only = vector_before is not None
        if verifier is None or self.meter.exhausted:
            return None
        try:
            if hasattr(verifier, "_reader") and verifier._reader.cached_project_id is None:
                if not self.meter.admit_read(project.IDENTITY_MAX_BYTES):
                    self.envelopes.append(
                        coverage.CoverageEnvelope(
                            coverage.CoverageState.INCOMPLETE,
                            kernel.ProofVerdict.INCOMPLETE,
                            coverage.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref(),
                            tuple(scopes) or (_CATALOG_SCOPE_KEY,),
                        )
                    )
                    return None
                verifier._reader.read_project_identity()
            if finalize_only:
                check = verifier.finalize_proof(
                    vector_before,
                    admit_attempt=self.meter.admit_cas_attempt,
                    admit_meta_batch=self.meter.admit_deadline,
                )
                if time.monotonic() > self.meter.deadline:
                    self.meter.exhausted = True
                    self.envelopes.append(
                        coverage.CoverageEnvelope(
                            coverage.CoverageState.INCOMPLETE,
                            kernel.ProofVerdict.INCOMPLETE,
                            coverage.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref(),
                            tuple(scopes) or (_CATALOG_SCOPE_KEY,),
                        )
                    )
                    return None
                self.envelopes.append(check.envelope)
                if check.reason == coverage.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref():
                    self.meter.exhausted = True
                return None
            check, vector = verifier.capture_vector_checked(
                "ready",
                tuple(scopes),
                admit_attempt=self.meter.admit_cas_attempt,
                admit_meta_batch=self.meter.admit_deadline,
            )
            if time.monotonic() > self.meter.deadline:
                self.meter.exhausted = True
                self.envelopes.append(
                    coverage.CoverageEnvelope(
                        coverage.CoverageState.INCOMPLETE,
                        kernel.ProofVerdict.INCOMPLETE,
                        coverage.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref(),
                        tuple(scopes) or (_CATALOG_SCOPE_KEY,),
                    )
                )
                return None
            if check.verdict is not kernel.ProofVerdict.VERIFIED:
                self.envelopes.append(check.envelope)
                if check.reason == coverage.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref():
                    self.meter.exhausted = True
                return None
            return vector
        except PASS_ERR:
            raise
        except _BudgetExhausted:
            return None
        except RERR as exc:
            self.envelopes.append(err_env(exc, tuple(scopes) or (_CATALOG_SCOPE_KEY,)))
            return None


def build_queue_snapshot(
    ready_index: ReadyIndex,
    query: QueueInspectQuery | None = None,
    *,
    obs_query_store: observation.ObservationQueryStore | None = None,
    machine_views: Mapping[str, kernel.MachineView] = MappingProxyType({}),
    budget: QueueInspectBudget | None = None,
    verifier: coverage.CoverageVerifier | None = None,
    reader: project.ProjectTruthReader | None = None,
) -> QueueSnapshot:
    """Build a bounded, zero-write ``QueueSnapshot`` compatible with ``storage.read_only_guard()``."""
    resolved_query = query or QueueInspectQuery()
    resolved_budget = budget or QueueInspectBudget()
    project_layout = ready_index.layout
    warnings: list[str] = []
    meter = _Meter(resolved_budget)
    durable = storage.DurableStore()
    locks = project.ProjectLockManager(project_layout)
    resolved_reader = reader or project.ProjectTruthReader(project_layout, storage=durable, locks=locks)
    envelopes: list[coverage.CoverageEnvelope] = []
    resolved_verifier = verifier
    project_id: kernel.ProjectId | None = None
    scopes: list[kernel.ScopeKey] = []
    paused_ids: tuple[str, ...] = ()
    machine_outputs: list[QueueMachineView] = []
    gather_outputs: list[QueueGatherStatus] = []
    gather_recommendations: list[str] = []
    lane_candidates: dict[str, list[QueueCandidateView]] = {"gpu": [], "cpu": []}
    owner_candidates: dict[str, list[QueueCandidateView]] = {}
    waiting_map: dict[str, set[str]] = {key: set() for key in _WAITING_BREAKDOWN_KEYS.values()}

    with storage.observe_storage_io(on_count=meter.on_io):
        try:
            project_id = meter.read(project_layout.identity_file, resolved_reader.read_project_identity).project_id
            resolved_verifier = resolved_verifier or coverage.CoverageVerifier(
                project_layout,
                project_id=project_id,
                reader=resolved_reader,
                storage=durable,
                locks=locks.hierarchy,
            )
        except PASS_ERR:
            raise
        except _BudgetExhausted:
            warnings.append("budget_exhausted_during_init")
        except RERR as exc:
            if resolved_verifier is None:
                envelopes.append(err_env(exc, (_CATALOG_SCOPE_KEY,)))

        resolved_obs_qs = obs_query_store or observation.ObservationQueryStore(
            observation.ObservationIndex(
                project_layout,
                project_id=project_id,
                storage=durable,
                locks=locks,
                reader=resolved_reader,
            ),
            verifier=resolved_verifier,
            reader=resolved_reader,
            storage=durable,
            locks=locks,
        )

        ctx = _InspectContext(
            ready_index=ready_index,
            reader=resolved_reader,
            meter=meter,
            budget=resolved_budget,
            envelopes=envelopes,
            project_id=project_id,
            lane=resolved_query.lane,
        )
        if resolved_query.worker:
            machine_names = [kernel.MachineName(resolved_query.worker)]
        else:
            try:
                entries = meter.read(None, _safe_listdir, project_layout.machines_dir)
            except _BudgetExhausted:
                entries = []
            disk_machines = {parsed.value for entry in entries if (parsed := _opt_call(kernel.MachineName, entry))}
            extra_machines = {resolved_query.local_machine_name} if resolved_query.local_machine_name else set()
            machine_names = sorted(kernel.MachineName(n) for n in ({*machine_views} | extra_machines | disk_machines))
            if len(machine_names) > resolved_budget.max_machines:
                meter.exhausted = True
                warnings.append("machine_list_truncated")
            machine_names = machine_names[: resolved_budget.max_machines]

        catalog = None if meter.exhausted else ctx.capture_ready_coverage(resolved_verifier, ())
        vector_before = None
        changed = coverage.CoverageEnvelope(
            coverage.CoverageState.UNVERIFIED,
            kernel.ProofVerdict.STALE,
            coverage.ProjectionReasonCode.VECTOR_CHANGED.to_ref(),
        )

        ungrouped = 0

        def capture_active(rows: Iterator[observation.ActiveIndexRow]) -> None:
            nonlocal vector_before, ungrouped
            owners: set[kernel.ScopeKey] = set()
            for row in rows:
                meter._trip(False)
                if row.group_name is None:
                    ungrouped += 1
                else:
                    owners.add(kernel.ScopeKey(f"ready:group.{row.group_name}"))
            if ungrouped:
                # Only these Ready owners can route ungrouped work to the displayed machines.
                keys = [kernel.ScopeKey("ready:standalone")]
                keys.extend(kernel.ScopeKey(f"ready:machine.{m.value}") for m in machine_names)
                owners.update(key for key in keys if project_layout.scope_dir(key).is_dir())
            scopes.extend(sorted(owners))
            gather_keys = (kernel.ScopeKey(f"ready:gather.{m.value}") for m in machine_names)
            gathers = [key for key in gather_keys if project_layout.scope_dir(key).is_dir()]
            vector_before = ctx.capture_ready_coverage(resolved_verifier, (*scopes, *gathers))
            if (
                vector_before is not None
                and catalog is not None
                and vector_before.catalog_entry != catalog.catalog_entry
            ):
                envelopes.append(changed)

        remaining_files = resolved_budget.max_file_reads - meter.files
        remaining_bytes = resolved_budget.max_total_bytes - meter.nbytes
        remaining_ms = int(min(meter.deadline - time.monotonic(), sys.maxsize) * 1000)
        if meter.exhausted or remaining_files <= 0 or remaining_bytes <= 0 or remaining_ms <= 0:
            meter.exhausted = True
            warnings.append("budget_exhausted_during_paused_query")
            envelopes.append(
                coverage.CoverageEnvelope(
                    coverage.CoverageState.INCOMPLETE,
                    kernel.ProofVerdict.INCOMPLETE,
                    coverage.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref(),
                )
            )
        else:
            obs_budget = kernel.WorkBudget(
                kernel.WorkBudgetPolicy(
                    items_limit=resolved_budget.max_candidates_per_route,
                    operations_limit=resolved_budget.max_obs_operations,
                    bytes_limit=remaining_bytes,
                    soft_deadline_ms=remaining_ms,
                    minimum_batch_size=1,
                    initial_batch_size=1,
                ),
                clock_ns=time.monotonic_ns,
            )
            try:
                paused_ids, paused_env = resolved_obs_qs.query_paused_queued(
                    group=resolved_query.group,
                    limit=resolved_budget.max_candidates_per_route,
                    budget=obs_budget,
                    inspect_active=capture_active,
                    admit_read=meter.admit_read,
                )
                envelopes.append(paused_env)
                if paused_env.reason == coverage.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref():
                    meter.exhausted = True
            except _BudgetExhausted:
                meter.exhausted = True
            if meter.exhausted:
                warnings.append("budget_exhausted_during_queue_query")

        pools = ctx.load_manifests(scopes, warnings, captured_vector=vector_before)
        if ungrouped and not resolved_query.worker and not meter.exhausted:
            # An unregistered target may be absent from the machine list.
            if sum(p.entry_count for p in pools if not p.owner_key.startswith("group.")) != ungrouped:
                envelopes.append(
                    coverage.CoverageEnvelope(coverage.CoverageState.UNVERIFIED, kernel.ProofVerdict.UNVERIFIED)
                )
        now_utc = datetime.now(timezone.utc)
        for machine in machine_names:
            machine_warnings: list[str] = []
            reg_status, gather_status, gather_decision, resolved_view = ctx.read_machine_head(
                machine,
                machine_views.get(machine.value),
                resolved_query.include_gather_hints,
                machine_warnings,
                allow_shared_summary_fallback=resolved_query.allow_shared_summary_fallback,
                now_utc=now_utc,
            )
            gather_outputs.append(gather_status)
            if gather_status.recommendation:
                gather_recommendations.append(gather_status.recommendation)
            usable_gpus = (
                min(kernel.compute_usable_gpus(resolved_view)[2], resolved_view.unreserved_gpu_capacity)
                if resolved_view.is_lane_capacity_known("gpu")
                else 0
            )
            if gather_status.phase == "UNKNOWN":
                candidates = []
            else:
                candidates = ctx.scan_machine(machine, resolved_view, gather_decision, usable_gpus, machine_warnings)
            for candidate in candidates:
                lane_candidates[candidate.lane].append(candidate)
                owner_candidates.setdefault(candidate.owner_key, []).append(candidate)
                waiting_key = _WAITING_BREAKDOWN_KEYS.get(candidate.status)
                if waiting_key is not None:
                    waiting_map[waiting_key].add(candidate.task_id)
            machine_outputs.append(
                QueueMachineView(
                    machine_name=machine.value,
                    registration_status=reg_status,
                    capacity_known=resolved_view.capacity_known,
                    visible_gpus=resolved_view.visible_gpus,
                    usable_gpus=usable_gpus,
                    free_cpus=resolved_view.unreserved_cpu_capacity,
                    gather=gather_status,
                    candidates=tuple(candidates),
                    warnings=tuple(machine_warnings),
                    gpu_capacity_known=resolved_view.gpu_capacity_known,
                )
            )
        if vector_before is not None:
            ctx.capture_ready_coverage(
                resolved_verifier, tuple(e.scope_key for e in vector_before.entries), vector_before
            )

    lanes = {lane: tuple(items) for lane, items in lane_candidates.items()}
    owners = {owner: tuple(items) for owner, items in sorted(owner_candidates.items())}
    waiting_breakdown = QueueWaitingBreakdown(
        dependencies_waiting=tuple(sorted(waiting_map["dependencies_waiting"])),
        dependencies_blocked=tuple(sorted(waiting_map["dependencies_blocked"])),
        cpu_waiting=tuple(sorted(waiting_map["cpu_waiting"])),
        gpu_waiting=tuple(sorted(waiting_map["gpu_waiting"])),
        gather_blocked=tuple(sorted(waiting_map["gather_blocked"])),
        group_limit_blocked=tuple(sorted(waiting_map["group_limit_blocked"])),
    )
    exhausted = meter.exhausted or ctx.route_truncated
    merged_env = _merge_envs(envelopes, exhausted=exhausted)
    return QueueSnapshot(
        coverage=merged_env,
        machines=tuple(machine_outputs),
        lanes=lanes,
        owners=owners,
        paused_queued_task_ids=paused_ids,
        shared_pools=tuple(pools),
        waiting_breakdown=waiting_breakdown,
        gather_statuses=tuple(gather_outputs),
        gather_recommendations=tuple(gather_recommendations),
        budget_exhausted=exhausted,
        warnings=tuple(warnings),
        file_reads=meter.files,
        task_hydrations=meter.tasks,
        bytes_read=meter.nbytes,
        project_id=project_id.value if project_id else None,
    )


__all__ = (
    "CandidateStatus",
    "QueueCandidateView",
    "QueueGatherStatus",
    "QueueInspectBudget",
    "QueueInspectQuery",
    "QueueMachineView",
    "QueueSharedPoolView",
    "QueueSnapshot",
    "QueueWaitingBreakdown",
    "build_queue_snapshot",
)
